"""Tests for bounded, local conversation event history."""

from datetime import datetime, timedelta, timezone
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from g1_voice.conversation_history import ConversationHistory  # noqa: E402


class ConversationHistoryTest(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(
            self.temp_dir.name, 'private', 'history.json')

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_persists_both_assistants_and_returns_chronological_json(self):
        history = ConversationHistory(self.path, max_records=5, retention_days=0)
        try:
            history.add('2026-12-12T20:00:00Z', 'unitree_gpt', 'unknown',
                        'unitree', 'Unitree text')
            history.add('2026-12-12T20:00:01Z', 'aletta_stt', 'user',
                        'aletta', 'User question')
            history.add('2026-12-12T20:00:02Z', 'aletta_llm', 'assistant',
                        'aletta', 'Aletta answer')

            events = history.recent()
            self.assertEqual(
                [event['source'] for event in events],
                ['unitree_gpt', 'aletta_stt', 'aletta_llm'])
            self.assertEqual(events[0]['speaker'], 'unknown')
            self.assertEqual(events[-1]['content'], 'Aletta answer')
            self.assertIn('"assistant_mode":"unitree"', history.recent_json())
        finally:
            history.close()

        reopened = ConversationHistory(self.path)
        try:
            self.assertEqual(len(reopened.recent()), 3)
        finally:
            reopened.close()

    def test_bounds_record_count_and_content_size(self):
        history = ConversationHistory(
            self.path, max_records=2, retention_days=0, max_content_chars=5)
        try:
            for index in range(3):
                history.add(
                    '2026-12-12T20:00:0%dZ' % index, 'unitree_gpt',
                    'unknown', 'unitree', 'response-%d' % index)
            events = history.recent()
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0]['content'], 'respo [truncated]')
            self.assertEqual(events[-1]['timestamp'], '2026-12-12T20:00:02Z')
        finally:
            history.close()

    def test_empty_content_is_not_stored(self):
        history = ConversationHistory(self.path)
        try:
            self.assertIsNone(history.add(
                '2026-12-12T20:00:00Z', 'aletta_llm', 'assistant',
                'aletta', '  '))
            self.assertEqual(history.recent(), [])
        finally:
            history.close()


class StorageTest(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.temp_dir.name, 'private', 'history.json')

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_file_and_directory_are_private(self):
        history = ConversationHistory(self.path)
        try:
            history.add('2026-12-12T20:00:00Z', 'aletta_stt', 'user', 'aletta', 'hi')
        finally:
            history.close()
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(os.path.dirname(self.path)).st_mode & 0o777, 0o700)
        self.assertEqual(os.listdir(os.path.dirname(self.path)), ['history.json'])

    def test_ids_keep_increasing_and_survive_reopening(self):
        history = ConversationHistory(self.path, max_records=2, retention_days=0)
        try:
            ids = [history.add('2026-12-12T20:00:0%dZ' % i, 's', 'u', 'aletta', 'x%d' % i)['id']
                   for i in range(3)]
        finally:
            history.close()
        self.assertEqual(ids, sorted(set(ids)))
        reopened = ConversationHistory(self.path, max_records=2, retention_days=0)
        try:
            newest = reopened.add('2026-12-12T20:00:09Z', 's', 'u', 'aletta', 'x9')['id']
            self.assertGreater(newest, ids[-1])
            self.assertEqual([e['content'] for e in reopened.recent()], ['x2', 'x9'])
        finally:
            reopened.close()

    def test_records_older_than_the_retention_period_are_dropped(self):
        now = datetime.now(timezone.utc)
        stamp = lambda days: (now - timedelta(days=days)).isoformat(  # noqa: E731
            timespec='milliseconds').replace('+00:00', 'Z')
        history = ConversationHistory(self.path, retention_days=7)
        try:
            history.add(stamp(30), 'aletta_stt', 'user', 'aletta', 'old')
            history.add(stamp(8), 'aletta_stt', 'user', 'aletta', 'also old')
            history.add(stamp(1), 'aletta_stt', 'user', 'aletta', 'recent')
            history.add('not a timestamp', 'aletta_stt', 'user', 'aletta', 'kept')
            self.assertEqual([e['content'] for e in history.recent()], ['recent', 'kept'])
        finally:
            history.close()

    def test_corrupt_file_is_kept_aside_and_a_new_history_starts(self):
        os.makedirs(os.path.dirname(self.path))
        with open(self.path, 'w') as handle:
            handle.write('{"conversation_events": {"1": {"content": ')   # cut off mid-write
        history = ConversationHistory(self.path, retention_days=0)
        try:
            self.assertIsNotNone(history.recovered_from)
            self.assertTrue(os.path.exists(history.recovered_from))
            self.assertEqual(history.recent(), [])
            history.add('2026-12-12T20:00:00Z', 'aletta_stt', 'user', 'aletta', 'works')
            self.assertEqual(len(history.recent()), 1)
        finally:
            history.close()

    def test_failed_write_leaves_the_previous_history_intact(self):
        history = ConversationHistory(self.path, retention_days=0)
        try:
            history.add('2026-12-12T20:00:00Z', 'aletta_stt', 'user', 'aletta', 'first')
            with mock.patch('os.replace', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    history.add('2026-12-12T20:00:01Z', 'aletta_stt', 'user', 'aletta', 'lost')
        finally:
            history.close()
        reopened = ConversationHistory(self.path, retention_days=0)
        try:
            self.assertEqual([e['content'] for e in reopened.recent()], ['first'])
            self.assertEqual(
                [n for n in os.listdir(os.path.dirname(self.path)) if n.startswith('.history-')],
                [])
        finally:
            reopened.close()

    def test_unicode_survives(self):
        history = ConversationHistory(self.path, retention_days=0)
        try:
            history.add('2026-12-12T20:00:00Z', 'aletta_stt', 'user', 'aletta',
                        'Zażółć gęślą jaźń')
            self.assertIn('Zażółć', history.recent_json())
        finally:
            history.close()
        with open(self.path, encoding='utf-8') as handle:
            self.assertIn('Zażółć', handle.read())   # not \u-escaped
