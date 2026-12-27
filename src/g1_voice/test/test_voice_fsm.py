"""The states of a spoken command (voice_fsm.py) and the voice detector's rules."""

import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from g1_voice import voice_fsm as vf  # noqa: E402
from g1_voice.voice_detector import START_SEC, VoiceDetector  # noqa: E402


@pytest.fixture
def made():
    now, seen = [0.0], []
    return vf.VoiceFsm(lambda s, r: seen.append((s, r)), 60.0, lambda: now[0]), now, seen


def test_a_command_from_the_name_to_the_answer(made):
    fsm, _now, seen = made
    fsm.open_session()
    fsm.listen()
    fsm.voice()
    fsm.understand()
    fsm.end_turn(vf.HEARD)
    assert fsm.answering() and not fsm.in_turn()
    fsm.answered()
    assert [s for s, _ in seen] == [vf.READY, vf.LISTENING, vf.HEARING, vf.UNDERSTANDING,
                                    vf.ANSWERING, vf.READY]
    fsm.close_session()
    assert fsm.state == vf.ASLEEP


@pytest.mark.parametrize('outcome', [vf.NAME, vf.SILENT, vf.UNCLEAR, vf.STOPPED, vf.FAILED])
def test_a_turn_without_words_leads_back_and_says_why(made, outcome):
    fsm, _now, seen = made
    fsm.open_session()
    fsm.listen()
    fsm.end_turn(outcome)
    assert seen[-1] == (vf.READY, vf.REASONS[outcome]) and fsm.outcome == outcome


def test_an_answer_that_never_comes_ends_by_itself(made):
    fsm, now, _seen = made
    fsm.open_session()
    fsm.listen()
    fsm.voice()
    fsm.understand()
    fsm.end_turn(vf.UNSURE, answer_timeout=10.0)
    now[0] = 9.0
    assert fsm.answering()
    now[0] = 10.0
    assert not fsm.answering() and fsm.state == vf.READY


def test_closing_the_session_waits_for_the_turn(made):
    fsm, _now, _seen = made
    fsm.open_session()
    fsm.listen()
    fsm.close_session()
    assert fsm.state == vf.LISTENING
    fsm.end_turn(vf.STOPPED)
    assert fsm.state == vf.ASLEEP


def test_what_is_not_allowed(made):
    fsm, _now, _seen = made
    for step in (fsm.voice, fsm.understand):
        with pytest.raises(vf.IllegalTransition):
            step()
    assert fsm.state == vf.ASLEEP


def test_no_order_of_events_gets_it_stuck():
    rng = random.Random(1)
    for _ in range(2000):
        now = [0.0]
        fsm = vf.VoiceFsm(clock=lambda: now[0])
        steps = [fsm.open_session, fsm.close_session, fsm.listen, fsm.voice, fsm.understand,
                 fsm.answered, fsm.answering] + [
                     lambda o=o: fsm.end_turn(o) for o in vf.REASONS
                     if o not in (vf.HEARD, vf.UNSURE)]
        for _ in range(30):
            try:
                rng.choice(steps)()
            except vf.IllegalTransition:
                pass
            now[0] += rng.random() * 30
        fsm.end_turn(vf.FAILED)         # as the worker does at the end of every turn
        now[0] += 61
        fsm.answering()
        assert fsm.state in (vf.READY, vf.ASLEEP)
        fsm.listen()                    # she can always listen again


def detector(scores):
    todo = list(scores)
    return VoiceDetector(lambda window, state: (todo.pop(0), state))


def feed(det, level, windows):
    return [det.feed(np.full(512, level, dtype=np.float32)) for _ in range(windows)]


def test_a_voice_must_last(made):
    out = feed(detector([0.9] * 10 + [0.1] + [0.9] * 11), 0.02, 22)
    assert max(out[:10]) < START_SEC and out[10] == 0.0 and out[-1] >= START_SEC


def test_the_room_itself_is_too_quiet_to_be_a_voice():
    assert max(feed(detector([0.9] * 40), 0.003, 40)) == 0.0
    assert max(feed(detector([0.9] * 40), 0.007, 40)) > START_SEC


def test_a_speaker_who_drops_their_voice_is_still_speaking():
    det = detector([0.9, 0.4, 0.2])
    assert [(feed(det, 0.02, 1), det.voiced)[1] for _ in range(3)] == [True, True, False]


def test_the_real_model_knows_silence():
    pytest.importorskip('onnxruntime')
    try:
        det = VoiceDetector()
    except Exception as exc:  # noqa: BLE001 - not installed here
        pytest.skip(str(exc))
    noise = np.random.default_rng(0).normal(0, 0.01, 16000 * 5).astype(np.float32)
    assert det.longest(noise) < START_SEC
