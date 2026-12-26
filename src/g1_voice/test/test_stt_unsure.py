"""stt_node: a turn Whisper was unsure of is passed on as such, not dropped in silence."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

pytest.importorskip('rclpy')
from g1_voice import stt_node  # noqa: E402


class FakePub(list):
    def publish(self, msg):
        self.append(msg.data)


def turn(monkeypatch, node, *segments):
    """Run one turn whose decoding gives (text, no_speech, logprob) segments."""
    decoded = [SimpleNamespace(text=t, no_speech_prob=n, avg_logprob=p, start=0.0, end=1.0)
               for t, n, p in segments]
    monkeypatch.setattr(stt_node, 'choose_transcription', lambda *a, **k: (decoded, 'en'))
    monkeypatch.setattr(stt_node, 'has_speech', lambda *a, **k: True)
    return node._run_turn()


@pytest.fixture
def node():
    fake = SimpleNamespace(
        sample_rate=16000, silence_threshold=0.01, speech_start_threshold=0.02, language='auto',
        max_no_speech_prob=0.85, min_avg_logprob=-1.0, noisy_no_speech_prob=0.5,
        noisy_min_avg_logprob=-0.7, max_unsure_replies=3, reply_timeout=60.0, prompts={},
        _unsure_replies=0, _unitree_mode=False, _abort=False, continuous_mode=True,
        _session_language=None, _awaiting_reply_since=None,
        transcript_pub=FakePub(), unsure_pub=FakePub(), _transcribe=None, _detect=None,
        get_logger=lambda: SimpleNamespace(info=lambda *_: None),
        _publish_status=lambda _s: None, _dump_turn=lambda *a: None, _turn_start=lambda: 0.0,
        _record=lambda _s: (np.ones(16000, np.float32),
                            SimpleNamespace(trailing_silence=lambda: 1.2), 0.0),
        _trim_name=lambda audio, *_: (audio, None))
    for name in ('_run_turn', '_ask_about'):
        setattr(fake, name, getattr(stt_node.STTNode, name).__get__(fake))
    return fake


FORWARD = ('Move forward.', 0.33, -1.004)          # 2026-12-26 18:47:52


def test_unsure_speech_is_not_a_transcript_but_waits_for_an_answer(monkeypatch, node):
    assert turn(monkeypatch, node, FORWARD)
    assert node.unsure_pub == ['[USER_LANGUAGE:en]\nMove forward.'] and node.transcript_pub == []
    assert node._awaiting_reply_since is not None


def test_noise_and_the_unitree_assistant_get_no_question(monkeypatch, node):
    for segment in (('Thank you for watching.', 0.6, -1.1), ('Aletta.', 0.6, -1.1),
                    ('Move forward.', 0.9, -1.1)):
        assert not turn(monkeypatch, node, segment)
    node._unitree_mode = True
    assert not turn(monkeypatch, node, FORWARD)
    assert node.unsure_pub == []


def test_she_asks_at_most_three_times_in_a_row(monkeypatch, node):
    assert [turn(monkeypatch, node, FORWARD) for _ in range(4)] == [True, True, True, False]
    assert turn(monkeypatch, node, ('Turn left.', 0.1, -0.4))      # heard well
    assert node.transcript_pub == ['[USER_LANGUAGE:en]\nTurn left.']
    assert turn(monkeypatch, node, FORWARD)


def test_what_was_heard_well_is_used_alone(monkeypatch, node):
    assert turn(monkeypatch, node, ('Turn left.', 0.1, -0.4), ('Thank you.', 0.68, -0.89))
    assert node.transcript_pub == ['[USER_LANGUAGE:en]\nTurn left.'] and node.unsure_pub == []
