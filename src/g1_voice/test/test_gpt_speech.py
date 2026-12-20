"""Tests for the Unitree GPT question recordings and the command preview."""

import base64
import json
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from g1_voice.gpt_speech import (  # noqa: E402
    interpret, MAX_GAP_SEC, SpeechAssembler, strip_wake_phrase)
from g1_voice.gpt_transcriber import TranscriberProcess  # noqa: E402

try:
    from g1_navigation_ai.skills.skill_logic import parse_spoken_command
except ImportError:
    parse_spoken_command = None

AUDIO = bytes(range(256)) * 400


def messages(audio=AUDIO, uid=7, wav=True, size=65536):
    """Build one copy of a question as the robot sends it (recorded 2026-12-20)."""
    text = base64.b64encode(audio).decode()
    pieces = [text[i:i + size] for i in range(0, len(text), size)]
    result = []
    for index, piece in enumerate(pieces):
        data = {'uid': uid, 'state': 'finish' if index == len(pieces) - 1 else 'continue',
                'md5': 0, 'idx': index, 'length': len(piece), 'total': len(pieces),
                'totalLength': len(text), 'speech': piece}
        if wav:
            data['dataType'] = 'wav'
        result.append(json.dumps(data))
    return result


class AssemblerTest(unittest.TestCase):

    def setUp(self):
        self.now = 0.0
        self.assembler = SpeechAssembler(clock=lambda: self.now)

    def feed(self, parameters):
        return [r for r in map(self.assembler.feed, parameters) if r != (None, None)]

    def test_question_sent_as_mp3_and_wav_is_heard_once(self):
        mp3 = messages(b'mp3' * 20000, wav=False)
        for uid in (7, 8):   # the WAV copy has the same or the next uid
            wav = messages(uid=uid)
            self.assertGreater(len(wav), 1)
            self.assertEqual(self.feed(mp3 + wav), [(AUDIO, None)])
            self.assertEqual(self.feed(wav[:1] + mp3 + wav[1:]), [(AUDIO, None)])

    def test_single_piece_and_unaligned_pieces(self):
        self.assertEqual(self.feed(messages(b'RIFF' * 99)), [(b'RIFF' * 99, None)])
        self.assertEqual(self.feed(messages(size=1001)), [(AUDIO, None)])

    def test_missing_piece_is_reported(self):
        parameters = messages(size=30000)
        del parameters[1]
        (audio, problem), = self.feed(parameters)
        self.assertIsNone(audio)
        self.assertIn('incomplete', problem)

    def test_unfinished_question_does_not_leak_into_the_next(self):
        self.assertEqual(self.feed(messages(uid=1)[:1]), [])
        self.assertEqual(self.feed(messages(uid=2)), [(AUDIO, None)])
        self.assertEqual(self.feed(messages(uid=3, size=1000)[:50]), [])
        self.now += MAX_GAP_SEC + 1
        self.assertEqual(self.feed(messages(uid=3)), [(AUDIO, None)])

    def test_unknown_layout_is_described_without_content(self):
        (audio, problem), = self.feed([json.dumps(
            {'state': 'finish', 'secret': 'my private words', 'n': 3})])
        self.assertIsNone(audio)
        self.assertIn('secret', problem)
        self.assertIn('str[16]', problem)
        self.assertNotIn('private', problem)

    def test_bad_input(self):
        wrong = json.loads(messages(b'abc')[0])
        for parameter in ('', 'x', '[]', '3', None,
                          json.dumps(dict(wrong, speech='@@@@')),
                          json.dumps(dict(wrong, idx=5)),
                          json.dumps(dict(wrong, totalLength=10 ** 9))):
            audio, problem = self.assembler.feed(parameter)
            self.assertIsNone(audio)
            self.assertTrue(problem)


class InterpretTest(unittest.TestCase):

    def intent(self, text):
        return interpret(text, parse_spoken_command)['intent']

    def test_wake_phrase(self):
        self.assertEqual(strip_wake_phrase('Hey, robot, what do you see?'), 'what do you see?')
        self.assertEqual(strip_wake_phrase('Robot. Stop.'), 'Stop.')
        self.assertEqual(strip_wake_phrase('What is a robot?'), 'What is a robot?')

    def test_stop_scene_and_approach(self):
        self.assertEqual(self.intent('Hey robot, stop!'), 'stop')
        self.assertEqual(self.intent('Hey, robot, what do you see?'), 'describe_scene')
        result = interpret('Hey, robot, go to the chair.', parse_spoken_command)
        self.assertEqual(result['intent'], 'approach')
        self.assertIn('chair', result['would_request']['target'])

    @unittest.skipIf(parse_spoken_command is None, 'g1_navigation_ai not available')
    def test_walk_and_turn(self):
        self.assertEqual(
            interpret('Hey, robot, turn left 30 degrees.', parse_spoken_command)['would_request'],
            {'skill': 'turn', 'args': {'degrees': 30.0}})
        self.assertEqual(self.intent('Robot, walk forward one meter'), 'walk')
        self.assertEqual(self.intent('Obróć się w prawo'), 'turn')

    def test_negated_movement_is_not_a_command(self):
        for text in ("Don't go to the chair", 'Do not walk forward', 'Never turn left',
                     'go to the chair but not now', 'Nie idź do krzesła',
                     'Nie idź do przodu', 'Go to the door, don’t stop'):
            with self.subTest(text=text):
                self.assertEqual(self.intent(text), 'none')

    def test_conversation_is_not_a_command(self):
        for text in ('Tell me a joke', 'Why did you stop talking?', 'Go to the next topic',
                     'What is the weather today?', '', 'How do I turn a page'):
            with self.subTest(text=text):
                self.assertEqual(self.intent(text), 'none')


def fake_serve(connection, options):
    """Stand in for the Whisper process: b'die' ends it, b'bad' is an error."""
    while True:
        recording, _ = connection.recv()
        if recording == b'die':
            return
        if recording != b'hang':
            connection.send((recording != b'bad', recording.decode()))


class TranscriberProcessTest(unittest.TestCase):

    def test_survives_errors_exits_and_hangs(self):
        call = TranscriberProcess({}, target=fake_serve, timeout=5.0)
        self.addCleanup(call.close)
        self.assertEqual(call(b'one', 30), 'one')
        for recording in (b'bad', b'die', b'hang'):
            with self.assertRaises(RuntimeError):
                call(recording, 30)
            self.assertEqual(call(b'again', 30), 'again')
        process = call.process
        call.close()
        self.assertFalse(process.is_alive())
        self.assertEqual(call(b'later', 30), 'later')


class PreviewOnlyTest(unittest.TestCase):

    def test_node_has_one_publisher_and_no_clients(self):
        path = os.path.join(os.path.dirname(__file__), '..', 'g1_voice',
                            'gpt_command_preview_node.py')
        with open(path) as f:
            source = f.read()
        self.assertEqual(source.count('create_publisher('), 1)
        self.assertIsNone(re.search(r'create_client|ActionClient|create_service|unitree_sdk',
                                    source))


if __name__ == '__main__':
    unittest.main()
