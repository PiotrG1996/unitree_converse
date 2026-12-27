"""Quiet speech right after "Aletta": it starts a turn at a lower level (27 Dec 2026)."""

import os
import sys
import threading
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

pytest.importorskip('rclpy')
from g1_voice import stt_node  # noqa: E402
from g1_voice import voice_fsm as vf  # noqa: E402
from g1_voice.logic import EchoGuard, Endpointer  # noqa: E402

RATE, CHUNK = 16000, 2560        # 160 ms, like the G1 mic packets
SEC = CHUNK / RATE
ROOM = 0.004
QUIET = [0.029, 0.013, 0.018, 0.014, 0.009, 0.027, 0.013, 0.015, 0.017, 0.012]   # peaks 0.03


class Mic:
    """stt_node's recording on a clock of its own: chunk levels in, wake words at given times."""

    def __init__(self, monkeypatch, levels, wakes=(), **settings):
        self.now, self.levels, self.todo = 1000.0, list(levels), sorted(wakes)
        self.log, self.status = [], []
        clock = SimpleNamespace(time=lambda: self.now, monotonic=lambda: self.now,
                                sleep=lambda _s: None)
        monkeypatch.setattr(stt_node, 'time', clock)
        self.echo = EchoGuard(2.5, clock=clock.monotonic)
        self.node = SimpleNamespace(**dict(dict(
            sample_rate=RATE, silence_threshold=0.01, speech_start_threshold=0.02,
            named_start_threshold=0.012, named_window=8.0, wake_audio_offset=1.5,
            wake_trim_offset=0.2, wake_trim_max=1.5, silence_duration=1.2, max_wait=8.0,
            recording_duration=10.0, use_udp_mic=True, echo_tail=0.3, mic_ring_sec=4.0,
            _wakes=deque(maxlen=8), _start_wake=None, _last_audio_end=0.0, _abort=False,
            _fsm=vf.VoiceFsm(), _voice=None, _stop=threading.Event(), _echo=self.echo,
            _echo_lock=threading.Lock(), _stop_live=lambda: None,
            _start_live=lambda _from: ([], self), _publish_status=self.status.append,
            get_logger=lambda: SimpleNamespace(info=self.log.append, warn=self.log.append)),
            **settings))
        for name in ('_record', '_turn_start', '_named_at', '_trim_name',
                     '_run_turn'):
            setattr(self.node, name, getattr(stt_node.STTNode, name).__get__(self.node))

    def get(self, timeout=None):
        """Return the next mic packet; the wake word arrives when it is due."""
        self.now += SEC
        while self.todo and self.now - 1000.0 >= self.todo[0]:
            self.todo.pop(0)
            self.node._wakes.append(self.now)
        level = self.levels.pop(0) if self.levels else ROOM
        return np.full(CHUNK, level, dtype=np.float32)

    def turn(self):
        """Run a turn as the worker does."""
        self.node._fsm.listen()
        outcome = self.node._run_turn()
        self.node._fsm.end_turn(outcome)
        return outcome

    def record(self):
        audio, endpoint, _end = self.node._record(self.now)
        self.node._last_audio_end = self.now
        return audio, endpoint


NAME = [ROOM] * 6 + QUIET[:4] + [ROOM] * 2                 # said at 1.0-1.6 s, recognised at 2.1 s


def test_quiet_speech_alone_still_starts_nothing(monkeypatch):
    audio, endpoint = Mic(monkeypatch, [ROOM] * 6 + QUIET * 2).record()
    assert audio is None and endpoint.typical < 0.02


def test_quiet_speech_with_her_name_is_heard_whole(monkeypatch):
    mic = Mic(monkeypatch, NAME + QUIET, wakes=[2.1])
    audio, endpoint = mic.record()
    assert audio is not None and endpoint.onset_threshold == 0.012
    assert endpoint.onset <= 9 * CHUNK  # the name too, said before the detection
    assert audio.size >= (len(QUIET) + 4) * CHUNK


def test_the_question_in_the_next_turn_is_heard_too(monkeypatch):
    mic = Mic(monkeypatch, NAME + [ROOM] * 12 + QUIET, wakes=[2.1])
    assert mic.record()[0] is not None                      # "Aletta", then 1.2 s of silence
    audio, _endpoint = mic.record()
    assert audio is not None and np.isclose(audio, 0.029).any()


def test_long_after_her_name_the_level_is_the_old_one(monkeypatch):
    mic = Mic(monkeypatch, [ROOM] * 6 + QUIET * 2)
    mic.node._wakes.append(mic.now - 9.0)
    assert mic.record()[0] is None


def test_not_after_she_has_spoken(monkeypatch):
    mic = Mic(monkeypatch, [0.013] * 10)                    # her own voice fading
    mic.node._wakes.append(mic.now - 4.0)
    mic.echo.set('tts', True)
    mic.now += 1.0
    mic.echo.set('tts', False)
    assert mic.record()[0] is None
    mic.node._wakes.append(mic.now)                         # called again: listening closely again
    assert mic.node._named_at(mic.now) == mic.now


def test_room_noise_after_her_name_starts_nothing(monkeypatch):
    noise = [0.0114, 0.009, 0.0103, 0.004, 0.0114, 0.0114, 0.0103] * 7      # the loudest measured
    assert Mic(monkeypatch, noise, wakes=[1.0]).record()[0] is None


def test_a_click_before_her_name_is_no_speech(monkeypatch):
    levels = [ROOM] * 4 + [0.5, 0.011] + [ROOM] * 20
    assert Mic(monkeypatch, levels, wakes=[2.1]).record()[0] is None


def test_off(monkeypatch):
    assert Mic(monkeypatch, NAME + QUIET, wakes=[2.1], named_window=0.0).record()[0] is None


def test_only_the_name_is_no_empty_turn(monkeypatch):
    mic = Mic(monkeypatch, NAME, wakes=[2.1])
    assert mic.turn() == vf.NAME
    assert mic.turn() == vf.SILENT


def test_lowering_the_level_keeps_a_turn_that_has_started():
    ep = Endpointer(RATE, 0.01, onset_threshold=0.02)
    for level in [ROOM] * 5 + [0.05] * 8:
        ep.feed(level, CHUNK)
    onset, total = ep.onset, ep.total
    ep.hear_quietly(0.012)
    assert (ep.onset, ep.total, ep.onset_threshold) == (onset, total, 0.02)


class FakeVoice:
    """A voice detector that knows its chunks: 0.007 is a voice, however quiet; nothing else is."""

    def reset(self):
        self.seconds, self.voiced = 0.0, False

    def feed(self, chunk):
        self.voiced = bool(np.isclose(chunk[0], 0.007))
        self.seconds = self.seconds + SEC if self.voiced else 0.0
        return self.seconds

    def longest(self, audio):
        self.reset()
        return max([self.feed(audio[i:i + CHUNK]) for i in range(0, audio.size, CHUNK)] or [0.0])


def test_a_voice_starts_a_turn_at_any_level_and_keeps_it_going(monkeypatch):
    levels = [ROOM] * 10 + [0.007] * 12 + [ROOM] * 20
    assert Mic(monkeypatch, levels).record()[0] is None                        # by level: nothing
    mic = Mic(monkeypatch, levels, _voice=FakeVoice())
    mic.node._fsm.listen()
    audio, endpoint = mic.record()
    assert np.isclose(audio, 0.007).sum() == 12 * CHUNK and endpoint.by_voice
    assert endpoint.onset == 10 * CHUNK
    assert mic.node._fsm.state == vf.HEARING and mic.node._fsm.reason == 'a quiet voice'


def test_a_short_sound_like_a_voice_starts_nothing(monkeypatch):
    levels = ([ROOM] * 5 + [0.007] * 2) * 4 + [ROOM] * 40
    assert Mic(monkeypatch, levels, _voice=FakeVoice()).record()[0] is None


def test_a_command_begun_late_is_not_cut_off(monkeypatch):
    levels = [ROOM] * 48 + [0.007] * 12 + [ROOM] * 20                          # at 7.7 s of 8
    audio, _endpoint = Mic(monkeypatch, levels, _voice=FakeVoice()).record()
    assert np.isclose(audio, 0.007).sum() == 12 * CHUNK


def test_the_name_is_not_cut_inside_quiet_speech():
    node = SimpleNamespace(sample_rate=RATE, silence_threshold=0.01, _start_wake=None,
                           _wakes=[1001.9], wake_trim_offset=0.2, wake_trim_max=1.5,
                           get_logger=lambda: SimpleNamespace(info=lambda *_: None))
    audio = np.concatenate([np.full(int(RATE * s), level, dtype=np.float32) for s, level in (
        (1.0, 0.001), (0.5, 0.008), (1.5, 0.008))])                             # no pause at all
    out, cut = stt_node.STTNode._trim_name(node, audio, SimpleNamespace(onset=RATE), 1003.0)
    assert out.size == audio.size or cut <= 1.0
