"""Prepared songs: format, playing one at a time, and stopping it."""

import json
import os
import queue
import sys
import threading
import time
import types
import unittest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from test_tts_turns import Msg, tts_node  # noqa: E402

from g1_voice import g1_audio_worker  # noqa: E402

SECOND = 2 * tts_node.PLAYBACK_RATE


class FakePlayer:
    """Counts what is sent; the speaker plays it in real time."""

    def __init__(self):
        self.stream_open = False
        self.sent = []
        self.stopped = 0
        self.play_end = 0.0

    def play(self, pcm):
        self.stream_open = True
        self.sent.append(len(pcm))
        self.play_end = max(self.play_end, time.monotonic()) + len(pcm) / SECOND

    def seconds_queued(self):
        return max(0.0, self.play_end - time.monotonic()) if self.stream_open else 0.0

    def stop(self):
        self.stopped += 1
        self.stream_open = False


class FakeTTS:

    def __init__(self):
        self._songs = tts_node.list_songs()
        self._song = None
        self._queue = queue.Queue()
        self._pending = 0
        self._pending_lock = threading.Lock()
        self.speak_enabled = True
        self._player = FakePlayer()
        self.status, self.songs, self.log = [], [], []
        self.songs_pub = types.SimpleNamespace(
            publish=lambda m: self.songs.append(json.loads(m.data)))
        self._set_speaking = self.status.append
        for name in ('_on_play_song', '_on_stop_song', '_publish_songs', '_sing', '_put'):
            setattr(self, name, getattr(tts_node.TTSNode, name).__get__(self))

    def get_logger(self):
        return types.SimpleNamespace(warn=self.log.append, error=self.log.append,
                                     info=self.log.append)

    def queue_song(self, seconds):
        self._song = tts_node._Song('test', b'\x00\x00' * int(seconds * SECOND / 2))
        return self._song


# Made with scripts/make_song.py: each must keep its score.
MADE_SONGS = ('cicha_noc', 'jingle_bells', 'kotek', 'silent_night', 'twinkle')


class SongTest(unittest.TestCase):

    def setUp(self):
        self.tts = FakeTTS()

    def test_every_song_is_playable_and_has_its_score(self):
        self.assertIn('kotek', self.tts._songs)
        for name, path in self.tts._songs.items():
            pcm = tts_node.load_song(path)
            # Sung by the robot: a score beside it. Without one it is a recording.
            sung = os.path.isfile(path[:-4] + '.json')
            self.assertTrue(5 < len(pcm) / SECOND < (60 if sung else 600), name)
            self.assertTrue(sung or name not in MADE_SONGS, name)

    def test_only_listed_songs_are_queued(self):
        for name in ('', 'nope', '../songs/kotek', '/etc/passwd', 'kotek.wav'):
            self.tts._on_play_song(Msg(name))
        self.assertTrue(self.tts._queue.empty())
        self.tts._on_play_song(Msg('kotek'))
        self.assertEqual(self.tts._queue.get().name, 'kotek')

    def test_one_song_at_a_time(self):
        self.tts._on_play_song(Msg('kotek'))
        self.tts._on_play_song(Msg('kotek'))
        self.assertEqual((self.tts._queue.qsize(), self.tts._pending), (1, 1))

    def test_song_plays_whole_and_is_reported(self):
        song = self.tts.queue_song(0.3)
        self.tts._sing(song)
        self.assertEqual(sum(self.tts._player.sent), len(song.pcm))
        self.assertEqual([s['playing'] for s in self.tts.songs], ['test', None])
        self.assertEqual((self.tts.status, self.tts._player.stopped), ([True], 0))
        self.assertIsNone(self.tts._song)

    def test_stop_cuts_it_short_at_once(self):
        song = self.tts.queue_song(20)
        threading.Timer(0.2, self.tts._on_stop_song, [Msg(True)]).start()
        start = time.monotonic()
        self.tts._sing(song)
        self.assertLess(time.monotonic() - start, 0.6)
        self.assertLess(sum(self.tts._player.sent), len(song.pcm) / 2)
        self.assertEqual(self.tts._player.stopped, 1)
        self.assertIsNone(self.tts._song)

    def test_stop_before_it_starts_and_mute(self):
        self.tts._on_play_song(Msg('kotek'))
        self.tts._on_stop_song(Msg(True))
        self.tts._sing(self.tts._queue.get())
        self.tts.speak_enabled = False
        self.tts._sing(self.tts.queue_song(1))
        self.assertEqual((self.tts._player.sent, self.tts.status), ([], []))
        self.tts._on_stop_song(Msg(True))   # nothing playing: ignored

    def test_a_failing_speaker_frees_the_song(self):
        def broken(pcm):
            raise RuntimeError('timeout')
        self.tts._player.play = broken
        self.tts._sing(self.tts.queue_song(1))
        self.assertIsNone(self.tts._song)

    def test_worker_stop_does_not_wait_for_the_audio(self):
        calls = []
        client = types.SimpleNamespace(
            PlayStream=lambda app, sid, pcm: (0, calls.append('play')),
            PlayStop=lambda app: calls.append('stop'))
        import io
        pcm = b'\x00' * 3 * SECOND
        stdin = io.BytesIO(json.dumps({'command': 'play', 'length': len(pcm)}).encode()
                           + b'\n' + pcm + b'{"command": "stop"}\n')
        replies = []
        start = time.monotonic()
        g1_audio_worker.serve(client, stdin, replies.append)
        self.assertLess(time.monotonic() - start, 0.5)
        self.assertEqual(calls[:2], ['play', 'stop'])
        self.assertEqual(replies, [{'ok': True}, {'ok': True}])


if __name__ == '__main__':
    unittest.main()
