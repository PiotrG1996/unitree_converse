"""g1_audio_worker: one speaker stream per reply, kept ahead of playback."""

import io
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from g1_voice.g1_audio_worker import (  # noqa: E402
    APP_NAME, MAX_CHUNK_BYTES, Streamer, serve, split_at_pauses)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        assert seconds >= 0
        self.now += seconds


class FakeClient:
    """Records PlayStream / PlayStop calls with the fake time they happened."""

    def __init__(self, clock, codes=None):
        self.clock = clock
        self.calls = []
        self.codes = list(codes or [])

    def PlayStream(self, app, stream_id, chunk):
        self.calls.append(('play', self.clock(), stream_id, len(chunk)))
        return (self.codes.pop(0) if self.codes else 0), None

    def PlayStop(self, app):
        assert app == APP_NAME
        self.calls.append(('stop', self.clock()))


def seconds(n):
    return b'\x00\x00' * int(16000 * n)


def make():
    clock = Clock()
    client = FakeClient(clock)
    return clock, client, Streamer(client, clock=clock, sleep=clock.sleep, lead=1.5, tail=0.5)


def test_sentences_of_one_reply_share_one_stream_without_a_stop_between_them():
    clock, client, streamer = make()

    streamer.play(seconds(2.5))
    streamer.play(seconds(1.0))
    streamer.end()

    plays = [c for c in client.calls if c[0] == 'play']
    assert len({c[2] for c in plays}) == 1                 # one stream id
    assert [c[0] for c in client.calls].count('stop') == 1
    assert client.calls[-1][0] == 'stop'


def test_a_sentence_up_to_the_limit_is_sent_in_one_playstream_call():
    clock, client, streamer = make()

    streamer.play(seconds(4.0))           # no 1 s chunk boundaries

    assert [c[3] for c in client.calls] == [len(seconds(4.0))]


def speech_with_pauses(total, pauses):
    """Loud 'speech' (s16le) with silent 50 ms gaps at the given seconds."""
    import numpy as np
    rng = np.random.RandomState(0)
    samples = (rng.randn(int(16000 * total)) * 3000).astype('<i2')
    for at in pauses:
        samples[int(16000 * at):int(16000 * (at + 0.05))] = 0
    return samples.tobytes()


def test_a_long_sentence_is_cut_in_the_pauses_between_words():
    pcm = speech_with_pauses(7.6, pauses=[1.0, 3.2, 6.1])

    pieces = split_at_pauses(pcm)

    assert b''.join(pieces) == pcm                          # nothing lost or added
    assert all(len(p) <= MAX_CHUNK_BYTES for p in pieces)
    assert all(len(p) % 2 == 0 for p in pieces)             # whole samples
    cuts = [sum(len(p) for p in pieces[:i]) / 32000.0 for i in range(1, len(pieces))]
    assert len(cuts) == 2
    assert 3.2 <= cuts[0] <= 3.25 and 6.1 <= cuts[1] <= 6.15    # inside the silent gaps


def test_a_sentence_without_pauses_still_respects_the_limit():
    pcm = speech_with_pauses(9.0, pauses=[])
    pieces = split_at_pauses(pcm)
    assert b''.join(pieces) == pcm
    assert all(len(p) <= MAX_CHUNK_BYTES for p in pieces) and len(pieces) == 3


def test_next_sentence_waits_until_at_most_the_lead_is_queued():
    clock, client, streamer = make()
    start = clock()

    streamer.play(seconds(4.0))           # first sentence goes out at once
    streamer.play(seconds(3.0))           # sent when 1.5 s of the first remain

    first, second = client.calls
    assert first[1] == start
    assert second[1] == start + 4.0 - 1.5
    assert streamer.play_end == start + 7.0   # back to back: no gap, no overlap


def test_stop_comes_only_after_the_audio_has_played_out():
    clock, client, streamer = make()
    start = clock()

    streamer.play(seconds(3.0))
    streamer.end()

    stop_at = client.calls[-1][1]
    assert stop_at >= start + 3.0 + 0.5                       # played out, plus the tail


def test_a_late_sentence_restarts_the_schedule_on_the_same_stream():
    clock, client, streamer = make()
    streamer.play(seconds(1.0))
    clock.now += 5.0                                          # speaker idle meanwhile

    streamer.play(seconds(1.0))

    assert streamer.play_end == clock() + 1.0                 # not in the past
    assert len({c[2] for c in client.calls}) == 1


def test_each_reply_gets_a_new_stream():
    clock, client, streamer = make()
    streamer.play(seconds(0.5))
    streamer.end()
    streamer.play(seconds(0.5))
    streamer.end()
    ids = [c[2] for c in client.calls if c[0] == 'play']
    assert ids[0] != ids[1]


def test_end_without_audio_does_nothing():
    clock, client, streamer = make()
    streamer.end()
    assert client.calls == []


def run_protocol(client, commands):
    stdin = io.BytesIO()
    for message, payload in commands:
        stdin.write((json.dumps(message) + '\n').encode() + payload)
    stdin.seek(0)
    replies = []
    serve(client, stdin, replies.append)
    return replies


def test_protocol_play_play_end(monkeypatch):
    clock = Clock()
    client = FakeClient(clock)
    monkeypatch.setattr('time.sleep', clock.sleep)
    monkeypatch.setattr('time.monotonic', clock)
    pcm = seconds(0.5)

    replies = run_protocol(client, [
        ({'command': 'play', 'length': len(pcm)}, pcm),
        ({'command': 'play', 'length': len(pcm)}, pcm),
        ({'command': 'end'}, b''),
    ])

    assert replies == [{'ok': True}] * 3
    assert [c[0] for c in client.calls] == ['play', 'play', 'stop', 'stop']  # + stop at EOF


def test_protocol_reports_a_failed_chunk_and_stops_the_stream(monkeypatch):
    clock = Clock()
    client = FakeClient(clock, codes=[3102])
    monkeypatch.setattr('time.sleep', clock.sleep)
    monkeypatch.setattr('time.monotonic', clock)
    pcm = seconds(0.5)

    replies = run_protocol(client, [({'command': 'play', 'length': len(pcm)}, pcm)])

    assert replies == [{'ok': False, 'error': 'PlayStream returned 3102'}]
    assert client.calls[1][0] == 'stop'


def test_protocol_without_native_audio_acknowledges_everything():
    pcm = seconds(0.1)
    replies = run_protocol(None, [({'command': 'play', 'length': len(pcm)}, pcm),
                                  ({'command': 'end'}, b'')])
    assert replies == [{'ok': True}, {'ok': True}]
