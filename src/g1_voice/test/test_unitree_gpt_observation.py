"""Tests for the read-only Unitree GPT observation event format."""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from g1_voice.unitree_gpt_observation import (  # noqa: E402
    encode_observation, parse_audio_asr)


class UnitreeAudioASRTest(unittest.TestCase):

    def test_extracts_asr_text(self):
        self.assertEqual(
            parse_audio_asr('{"text":"  go to the chair  ","language":"en"}'),
            'go to the chair')

    def test_ignores_playback_and_invalid_payloads(self):
        for payload in (
                '{"play_state":1}', '{"play_state":0,"text":"noise"}',
                'not json', '{"text":"  "}', '{"text":12}', '[]'):
            with self.subTest(payload=payload):
                self.assertIsNone(parse_audio_asr(payload))


class UnitreeObservationTest(unittest.TestCase):

    def test_event_is_marked_untrusted_and_non_actionable(self):
        event = json.loads(encode_observation(
            3, 'unitree_gpt_message', 'A chair is visible.',
            '2026-12-13T10:00:00.000Z'))

        self.assertEqual(event['sequence'], 3)
        self.assertEqual(event['source'], 'unitree_gpt_message')
        self.assertIsNone(event['request_id'])
        self.assertEqual(event['correlation'], 'timestamp_only')
        self.assertEqual(event['speaker'], 'unknown')
        self.assertEqual(event['assistant_mode'], 'unitree')
        self.assertEqual(event['trust'], 'untrusted_advisory')
        self.assertEqual(event['content'], 'A chair is visible.')
