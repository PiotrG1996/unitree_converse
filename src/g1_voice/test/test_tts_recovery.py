"""One failed phrase must not silence the phrases after it."""

import os
import queue
import sys
import threading
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from test_tts_turns import Msg, tts_node  # noqa: E402


class FakePlayer:
    """Plays at once; fails on the audio of a text in ``broken``."""

    stream_open = False

    def __init__(self):
        self.broken, self.heard = set(), []

    def play(self, pcm):
        text = pcm.decode('utf-8', 'replace')
        if text in self.broken:
            raise RuntimeError('timeout')
        self.heard.append(text)

    def end(self):
        pass


class FakeTTS:
    """The real queueing and both real worker loops, without ROS, Piper or a speaker."""

    def __init__(self):
        self.voices = {'en': '', 'pl': ''}
        self.first_clause_words = 0
        self.turn_timeout = 90.0
        self.continuous_mode = False
        self.speak_enabled = True
        self.no_voice = set()   # texts that cannot be synthesized
        self.triggers = []
        self._turns = tts_node.deque()
        self._queue, self._audio = queue.Queue(), queue.Queue()
        self._pending, self._pending_lock = 0, threading.Lock()
        self._player = FakePlayer()
        self.trigger_pub = types.SimpleNamespace(publish=self.triggers.append)
        self._set_speaking = self._synthesize = lambda *args: None
        self._guess_language = tts_node.TTSNode._guess_language
        for name in ('_on_transcript', '_on_response', '_on_say', '_on_vlm_reply', '_put',
                     '_split', '_emit', '_enqueue_text', '_synth_worker', '_play_worker',
                     '_next_audio', '_finish_playback', '_item_done', '_log_reply_timing'):
            setattr(self, name, getattr(tts_node.TTSNode, name).__get__(self))
        for loop in (self._synth_worker, self._play_worker):
            threading.Thread(target=loop, daemon=True).start()

    def _render(self, text, language):
        if text in self.no_voice:
            raise RuntimeError('piper produced no audio')
        return text.encode()

    def get_logger(self):
        return types.SimpleNamespace(**dict.fromkeys(('info', 'warn', 'error'), lambda m: None))

    def heard(self):
        """Wait until everything queued is done; the texts that were played."""
        end = time.monotonic() + 5.0
        while self._pending and time.monotonic() < end:
            time.sleep(0.005)
        assert not self._pending, 'the queue never drained'
        return [t for t in self._player.heard if t.strip('\x00')]


class RecoveryTest(unittest.TestCase):

    def setUp(self):
        ros = mock.patch.object(tts_node, 'rclpy', types.SimpleNamespace(ok=lambda: True))
        ros.start()
        self.addCleanup(ros.stop)
        self.tts = FakeTTS()

    def break_at(self, kind, text):
        (self.tts.no_voice if kind == 'synthesis' else self.tts._player.broken).add(text)

    def test_say_text_after_a_failed_phrase(self):
        for kind in ('synthesis', 'playback'):
            self.tts = FakeTTS()
            self.break_at(kind, 'One.')
            for text in ('One. Two.', 'Three.', 'Four.'):
                self.tts._on_say(Msg(text))
            # The rest of the failed phrase is skipped, the next ones are not.
            self.assertEqual(self.tts.heard(), ['Three.', 'Four.'], kind)
            self.assertEqual(self.tts.triggers, [], kind)

    def test_a_reply_after_a_failed_phrase(self):
        for kind in ('synthesis', 'playback'):
            self.tts = FakeTTS()
            self.break_at(kind, 'One.')
            self.tts._on_say(Msg('One.'))
            self.tts._on_transcript(Msg('Hi.'))
            self.tts._on_response(Msg('Answer.'))
            self.assertEqual(self.tts.heard(), ['Answer.'], kind)

    def test_a_vlm_answer_after_a_failed_one(self):
        self.break_at('playback', 'One.')
        self.tts._on_vlm_reply(Msg('One.'))
        self.tts._on_vlm_reply(Msg('Two.'))
        self.assertEqual(self.tts.heard(), ['Two.'])

    def test_a_phrase_does_not_start_listening(self):
        self.tts.continuous_mode = True
        self.tts._on_say(Msg('One.'))
        self.assertEqual((self.tts.heard(), self.tts.triggers), (['One.'], []))


if __name__ == '__main__':
    unittest.main()
