"""Camera-question, approach and skill state machines, against a fake ROS side."""

import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from g1_voice.refusals import refusal_phrase, UNKNOWN  # noqa: E402
from g1_voice.voice_actions import (  # noqa: E402
    confirm_phrase, mission_names, mission_phrase, MissionAnnouncer, SkillDispatcher,
    skill_phrase, unclear_movement_phrase, UnsureSpeech, VisionOrchestrator, yes_or_no)


class Future:
    def __init__(self, value=None, error=None):
        self.value, self.error, self.callbacks = value, error, []

    def add_done_callback(self, callback):
        self.callbacks.append(callback)

    def result(self):
        if self.error:
            raise self.error
        return self.value

    def finish(self):
        for callback in self.callbacks:
            callback(self)


class FakePorts:
    def __init__(self):
        self.time = 100.0
        self.aletta = True
        self.describe_is_ready = True
        self.server_ready = True
        self.events, self.replies, self.handoffs = [], [], []
        self.prompts, self.skills, self.describes, self.goals = [], [], [], []
        self.futures = []
        self.logs = []

    def now(self):
        return self.time

    def reply(self, language, text):
        self.replies.append((language, text))

    def event(self, request_id, source, event_type, status, content, image_header=None):
        self.events.append((event_type, status))

    def handoff(self, active):
        self.handoffs.append(active)

    def prompt(self, text):
        self.prompts.append(text)

    def robot_state(self):
        return '[ROBOT STATE]'

    def is_aletta_mode(self):
        return self.aletta

    def describe_ready(self):
        return self.describe_is_ready

    def describe(self, question, request_id):
        self.describes.append((question, request_id))
        future = Future()
        self.futures.append(future)
        return future

    def approach_server_ready(self):
        return self.server_ready

    def send_approach(self, request_id, target, question, dry_run):
        self.goals.append((request_id, target, question, dry_run))
        future = Future()
        self.futures.append(future)
        return future

    def skill(self, payload):
        self.skills.append(payload)

    def log_info(self, message):
        self.logs.append(('info', message))

    def log_warn(self, message):
        self.logs.append(('warn', message))

    def log_error(self, message):
        self.logs.append(('error', message))

    def log_debug(self, message):
        self.logs.append(('debug', message))


def make_vision(**kwargs):
    ports = FakePorts()
    return ports, VisionOrchestrator(ports, **kwargs)


def answer(description='A chair.', success=True):
    return Future(SimpleNamespace(
        success=success, description=description, message='no camera',
        request_id='', image_header=None))


def run_scene_to_llm(ports, vision):
    """Drive one camera question up to the point where the LLM is answering."""
    vision.request_scene('what do you see', 'en', 'scene-1')
    vision.on_handoff_status('ready')
    vision.on_vlm_status(False)
    vision.tick()
    assert vision.vlm_phase == 'query'
    future = answer()
    vision.vlm_description_future = future
    vision.on_description(future)
    assert vision.vlm_phase == 'releasing'
    vision.on_handoff_status('released')


# ------------------------------------------------------------ camera question
def test_scene_question_runs_handoff_describe_llm_answer_and_release():
    ports, vision = make_vision()

    vision.request_scene('what do you see', 'en', 'scene-1')
    assert (vision.vlm_phase, ports.handoffs) == ('handoff', [True])

    vision.tick()                       # not ready yet: nothing is sent
    assert ports.describes == []
    vision.on_handoff_status('ready')
    vision.on_vlm_status(False)
    vision.tick()
    assert ports.describes == [('Answer in English. User question: what do you see', 'scene-1')]
    assert vision.vlm_phase == 'query'

    vision.on_description(answer())                   # not the awaited future: stale
    assert vision.vlm_phase == 'query'
    future = answer('A chair and a table.')
    vision.vlm_description_future = future
    vision.on_description(future)
    assert (vision.vlm_phase, ports.handoffs) == ('releasing', [True, False])

    vision.on_handoff_status('released')
    assert vision.vlm_phase == 'llm_answering'
    assert 'A chair and a table.' in ports.prompts[0]
    assert ports.prompts[0].rstrip().endswith('User: what do you see')

    vision.on_tts_status('speaking')
    vision.on_tts_status('idle')
    assert vision.vlm_phase == 'idle'


def test_polish_question_asks_the_vlm_for_a_polish_answer():
    ports, vision = make_vision()
    vision.request_scene('co widzisz', 'pl', 'scene-1')
    vision.on_handoff_status('ready')
    vision.on_vlm_status(False)
    vision.tick()
    assert ports.describes[0][0].startswith('Odpowiedz po polsku.')


def test_late_description_response_after_timeout_is_ignored():
    ports, vision = make_vision()
    vision.vlm_phase = 'speaking'

    vision.on_description(Future(error=AssertionError('stale future must not be read')))

    assert ('debug', 'Ignoring stale VLM description response') in ports.logs


def test_describe_failure_is_spoken_and_the_lease_released_after_the_speech():
    ports, vision = make_vision()
    vision.request_scene('what do you see', 'en', 'scene-1')
    vision.on_handoff_status('ready')
    vision.on_vlm_status(False)
    vision.tick()
    failure = Future(error=RuntimeError('service died'))
    vision.vlm_description_future = failure

    vision.on_description(failure)

    assert vision.vlm_phase == 'speaking'
    assert 'cannot access the camera' in ports.replies[-1][1]
    vision.on_tts_status('speaking')
    vision.on_tts_status('idle')
    assert (vision.vlm_phase, ports.handoffs) == ('releasing', [True, False])
    vision.on_handoff_status('released')
    assert vision.vlm_phase == 'idle'


def test_handoff_failure_is_spoken():
    ports, vision = make_vision()
    vision.request_scene('what do you see', 'en', 'scene-1')

    vision.on_handoff_status('unload_failed')

    assert vision.vlm_phase == 'speaking'
    assert ('vlm_description', 'handoff_failed') in ports.events


def test_muted_tts_does_not_hold_the_lease():
    ports, vision = make_vision()
    vision.request_scene('q', 'en', 'scene-1')
    vision.on_handoff_status('unload_failed')
    ports.time += 3.5

    vision.on_tts_status('idle')          # no speaking edge ever arrived

    assert vision.vlm_phase == 'idle'     # handoff was never ready: nothing to wait for


def test_query_times_out_with_its_own_limit():
    ports, vision = make_vision(query_timeout=270.0)
    vision.request_scene('what do you see', 'en', 'scene-1')
    vision.on_handoff_status('ready')
    vision.on_vlm_status(False)
    vision.tick()
    ports.time += 200.0
    vision.tick()
    assert vision.vlm_phase == 'query'    # 200 s < 270 s
    ports.time += 100.0
    vision.tick()
    assert vision.vlm_phase == 'speaking'
    assert ('voice_request_timeout', 'timed_out') in ports.events


def test_other_phases_time_out_after_two_minutes():
    ports, vision = make_vision()
    vision.request_scene('q', 'en', 'scene-1')
    ports.time += 121.0
    vision.tick()
    assert vision.vlm_phase == 'speaking'


def test_llm_answer_without_speech_finishes_after_three_seconds():
    ports, vision = make_vision()
    run_scene_to_llm(ports, vision)
    vision.on_llm_response()
    ports.time += 2.0
    vision.tick()
    assert vision.vlm_phase == 'llm_answering'
    ports.time += 2.0
    vision.tick()
    assert vision.vlm_phase == 'idle'


def test_question_during_release_is_queued_and_started_afterwards():
    ports, vision = make_vision()
    vision.vlm_phase = 'releasing'

    vision.request_scene('first', 'en', 'q1')
    vision.request_scene('second', 'en', 'q2')    # only one can wait

    assert vision.vlm_queued_request[2] == 'q1'
    assert 'still switching modes' in ports.replies[-1][1]
    vision.on_handoff_status('released')          # no analysis: back to idle, queue starts
    assert vision.vlm_phase == 'handoff'
    assert vision.vlm_request_id == 'q1'


def test_queued_question_is_dropped_when_aletta_is_no_longer_active():
    ports, vision = make_vision()
    vision.vlm_phase = 'releasing'
    vision.request_scene('first', 'en', 'q1')
    ports.aletta = False

    vision.on_handoff_status('released')

    assert vision.vlm_phase == 'idle'


def test_busy_question_is_refused_politely():
    ports, vision = make_vision()
    vision.request_scene('first', 'en', 'q1')
    vision.request_scene('second', 'en', 'q2')
    assert ('vlm_request', 'rejected_busy') in ports.events
    assert 'still checking the camera' in ports.replies[-1][1]


def test_scene_description_request_needs_aletta_mode():
    ports, vision = make_vision()
    ports.aletta = False
    vision.speak_scene_description()
    assert 'Aletta mode' in ports.replies[-1][1]
    assert vision.vlm_phase == 'idle'
    ports.aletta = True
    vision.speak_scene_description()
    assert vision.vlm_phase == 'handoff'


# ------------------------------------------------------------------- approach
def accepted_handle():
    handle = SimpleNamespace(accepted=True, cancelled=[])
    handle.result_future = Future()
    handle.get_result_async = lambda: handle.result_future

    def cancel():
        future = Future()
        handle.cancelled.append(future)
        return future
    handle.cancel_goal_async = cancel
    return handle


def approach_result(success=True, message='ok'):
    return Future(SimpleNamespace(result=SimpleNamespace(
        request_id='a1', success=success, message=message, label='chair',
        final_distance_m=0.8, steps=3)))


def test_approach_success_flow_holds_and_releases_the_lease():
    ports, vision = make_vision()

    vision.start_approach(('the chair', ''), 'en', 'a1')
    assert ports.goals == [('a1', 'the chair', '', True)]       # dry run by default
    assert ports.handoffs == [True] and vision.approach_active()

    handle = accepted_handle()
    ports.futures[-1].value = handle
    ports.futures[-1].finish()
    assert vision.approach_active()

    handle.result_future.value = approach_result().value
    vision.on_approach_result(approach_result())
    assert not vision.approach_active()
    assert ports.handoffs == [True, False]
    assert ports.replies[-1] == ('en', 'Reached chair.')
    assert ('approach_result', 'success') in ports.events


def test_approach_goal_rejected_releases_the_lease():
    ports, vision = make_vision()
    vision.start_approach(('the chair', ''), 'pl', 'a1')

    vision.on_approach_goal(Future(SimpleNamespace(accepted=False)))

    assert not vision.approach_active()
    assert ports.handoffs == [True, False]
    assert ('approach_goal', 'rejected') in ports.events


def test_approach_goal_exception_releases_the_lease():
    ports, vision = make_vision()
    vision.start_approach(('the chair', ''), 'en', 'a1')

    vision.on_approach_goal(Future(error=RuntimeError('lost')))

    assert not vision.approach_active()
    assert ports.handoffs == [True, False]


def test_approach_dry_run_parameter_is_passed_on():
    ports, vision = make_vision(approach_dry_run=False)
    vision.start_approach(('the chair', ''), 'en', 'a1')
    assert ports.goals[0][3] is False


def test_approach_unavailable_server_is_reported_without_taking_the_lease():
    ports, vision = make_vision()
    ports.server_ready = False
    vision.start_approach(('the chair', ''), 'en', 'a1')
    assert ('approach_request', 'unavailable') in ports.events
    assert ports.handoffs == [] and not vision.approach_active()


def test_failed_approach_speaks_the_server_message():
    ports, vision = make_vision()
    vision.start_approach(('the chair', ''), 'en', 'a1')
    vision.on_approach_result(approach_result(
        success=False, message='the chair not found (not seen; looked all around)'))
    assert ports.replies[-1] == ('en', 'I do not see the chair anywhere.')


def test_stop_cancels_the_goal_and_releases_the_lease_once():
    ports, vision = make_vision()
    vision.start_approach(('the chair', ''), 'en', 'a1')
    handle = accepted_handle()
    vision.on_approach_goal(Future(handle))

    vision.stop_approach('en', 's1')
    vision.on_approach_result(approach_result(success=False, message='Cancelled.'))

    assert len(handle.cancelled) == 1
    assert ports.handoffs == [True, False]          # not released twice
    assert ('approach_cancel_request', 'submitted') in ports.events


def test_stop_without_an_approach_is_harmless():
    ports, vision = make_vision()
    vision.stop_approach('en', 's1')
    assert ports.handoffs == []
    assert ('approach_cancel_request', 'no_active_goal') in ports.events
    assert ports.replies[-1] == ('en', 'Stopping.')


# --------------------------------------------- the shared model lease
def test_scene_question_is_refused_while_an_approach_holds_the_lease():
    ports, vision = make_vision()
    vision.approach_request_id = 'approach-1'   # goal sent, not yet accepted

    vision.request_scene('what do you see', 'en', 'scene-1')

    assert ports.events == [('vlm_request', 'rejected_busy')]
    assert ports.handoffs == []                 # no second handoff request
    assert vision.vlm_phase == 'idle'


def test_approach_is_refused_while_a_scene_question_is_running():
    for phase in ('handoff', 'query', 'llm_answering', 'speaking', 'releasing'):
        ports, vision = make_vision()
        vision.vlm_phase = phase

        vision.start_approach(('the chair', ''), 'en', 'approach-1')

        assert ports.events == [('approach_request', 'rejected_busy')], phase
        assert ports.handoffs == [], phase
        assert vision.approach_request_id == '', phase


def test_approach_is_refused_while_a_scene_question_is_queued():
    ports, vision = make_vision()
    vision.vlm_queued_request = ('q', 'en', 'scene-2')

    vision.start_approach(('the chair', ''), 'en', 'approach-1')

    assert ports.events == [('approach_request', 'rejected_busy')]


def test_second_approach_is_refused_even_before_the_first_goal_is_accepted():
    ports, vision = make_vision()
    vision.start_approach(('the chair', ''), 'en', 'a1')
    vision.start_approach(('the door', ''), 'en', 'a2')
    assert len(ports.goals) == 1
    assert 'already approaching' in ports.replies[-1][1]


# --------------------------------------------------------------------- skills
def test_skill_phrases_en_pl():
    walk = {'skill': 'walk', 'args': {'forward_m': 1.5, 'left_m': 0.0}}
    assert skill_phrase(walk, 'en') == 'Walking 1.5 meters forward.'
    assert skill_phrase(walk, 'pl') == 'Idę 1,5 m do przodu.'
    assert skill_phrase({'skill': 'walk', 'args': {'forward_m': 0.0, 'left_m': -1.0}}, 'en') == \
        'Walking 1 meter to the right.'
    turn_right = {'skill': 'turn', 'args': {'degrees': -90.0}}
    assert skill_phrase(turn_right, 'pl') == 'Obracam się w prawo o 90 stopni.'
    assert skill_phrase({'skill': 'turn', 'args': {'degrees': 180.0}}, 'en') == 'Turning around.'


def status(request_id, state, message=''):
    return json.dumps({'id': request_id, 'skill': 'turn', 'state': state, 'message': message})


def test_skill_request_is_sent_and_announced_only_when_accepted():
    ports = FakePorts()
    skills = SkillDispatcher(ports)
    skills.request({'skill': 'turn', 'args': {'degrees': 90.0}}, 'en', 'k1')

    assert ports.skills == [{'id': 'k1', 'skill': 'turn', 'args': {'degrees': 90.0}}]
    assert ports.replies == []
    skills.on_status(status('k1', 'accepted'))
    skills.on_status(status('k1', 'accepted'))           # announced once
    assert ports.replies == [('en', 'Turning left 90 degrees.')]


def test_skill_status_speaks_failures_and_times_out_silent_servers():
    ports = FakePorts()
    skills = SkillDispatcher(ports)
    now = ports.time
    skills.pending = {'a': (now, 'en', 'Walking 5 meters forward.'),
                      'b': (now, 'pl', 'Obracam się w lewo o 90 stopni.'),
                      'c': (now - 5.0, 'en', 'Turning around.')}

    skills.on_status(status('a', 'rejected', 'walk distance 5.0 m is over the 3.0 m limit'))
    skills.on_status(status('b', 'accepted'))
    skills.on_status(status('zzz', 'failed', 'not ours'))
    skills.on_status('not json')
    skills.on_status('[1, 2]')
    skills.check_replies()

    assert ports.replies == [('en', 'That is too far. I can walk at most 3 meters at a time.'),
                             ('pl', 'Obracam się w lewo o 90 stopni.'),
                             ('en', 'Movement is not available right now.')]
    assert set(skills.pending) == {'b'}


def test_skill_stop_is_sent_immediately_and_silently():
    ports = FakePorts()
    SkillDispatcher(ports).stop('s1')
    assert ports.skills == [{'id': 's1', 'skill': 'stop', 'args': {}}]
    assert ports.replies == []


def test_find_phrase():
    find = {'skill': 'find_object', 'args': {'name': 'chair'}}
    assert skill_phrase(find, 'en') == 'Looking for: chair.'
    assert skill_phrase(find, 'pl') == 'Szukam: chair.'


def test_a_mission_asked_for_aloud():
    ports = FakePorts()
    skills = SkillDispatcher(ports)
    find = {'skill': 'start_mission', 'args': {'name': 'find_person'}}
    for rid, language in (('a', 'en'), ('b', 'pl'), ('c', 'en')):
        skills.request(find, language, rid)
        skills.on_status(status(rid, 'accepted'))
    skills.on_status(status('a', 'succeeded', 'started'))        # the rest is MissionAnnouncer's
    skills.on_status(status('b', 'canceled', 'stopped on request'))
    skills.on_status(status('c', 'rejected', 'only 0.8 m free ahead: 1.5 m needed'))
    assert ports.skills[0] == dict(find, id='a')
    assert ports.replies == [('en', 'Looking for a person. One moment, please.'),
                             ('pl', 'Szukam osoby. Chwileczkę.'),
                             ('en', 'Looking for a person. One moment, please.'),
                             ('en', 'I need more free floor in front of me.')]


def test_mission_names():
    assert mission_names('{"missions": [{"name": "find_person"}]}') == ('find_person',)
    for junk in ('', '[]', '{}', '{"missions": [1]}'):
        assert mission_names(junk) == ()


def test_no_end_of_a_mission_phrase_is_a_command():
    parse = pytest.importorskip('g1_navigation_ai.skills.skill_logic').parse_spoken_command
    for name in ('find_person', 'find_chair', 'clap_patrol'):
        for language in ('en', 'pl'):
            words = mission_phrase(name, language).split()
            for start in range(len(words)):
                assert parse(' '.join(words[start:])) is None


def test_no_part_of_the_unclear_movement_hint_is_a_command():
    parse = pytest.importorskip('g1_navigation_ai.skills.skill_logic').parse_spoken_command
    for language in ('en', 'pl'):
        words = unclear_movement_phrase(language).split()
        for start in range(len(words)):       # the microphone may catch the end of it
            assert parse(' '.join(words[start:])) is None


def test_sideways_phrases():
    left = {'skill': 'walk_side', 'args': {'left_m': 0.5}}
    right = {'skill': 'walk_side', 'args': {'left_m': -0.3}}
    assert skill_phrase(left, 'en') == 'Stepping 0.5 meters to the left.'
    assert skill_phrase(right, 'en') == 'Stepping 0.3 meters to the right.'
    assert skill_phrase(right, 'pl') == 'Idę bokiem 0,3 m w prawo.'


def test_a_way_cut_short_is_announced_with_its_real_length():
    ports = FakePorts()
    skills = SkillDispatcher(ports)
    skills.request({'skill': 'walk_back', 'args': {'distance_m': 2.0}}, 'en', 'a')
    skills.on_status(json.dumps({
        'id': 'a', 'skill': 'walk_back', 'state': 'accepted', 'message': '',
        'args': {'distance_m': 0.5, 'asked_m': 2.0}}))
    skills.request({'skill': 'walk_side', 'args': {'left_m': -1.0}}, 'pl', 'b')
    skills.on_status(json.dumps({
        'id': 'b', 'skill': 'walk_side', 'state': 'accepted', 'message': '',
        'args': {'left_m': -0.5, 'asked_m': 1.0}}))
    skills.request({'skill': 'walk_back', 'args': {'distance_m': 0.3}}, 'en', 'c')
    skills.on_status(json.dumps({
        'id': 'c', 'skill': 'walk_back', 'state': 'accepted', 'message': '',
        'args': {'distance_m': 0.3}}))
    assert ports.replies == [
        ('en', 'I can go 0.5 meters that way at a time. Walking 0.5 meters back.'),
        ('pl', 'W tę stronę mogę iść po 0,5 m. Idę bokiem 0,5 m w prawo.'),
        ('en', 'Walking 0.3 meters back.')]


PLAN = {'skill': 'plan', 'args': {'steps': [
    {'skill': 'turn', 'args': {'degrees': -100.0}},
    {'skill': 'walk', 'args': {'forward_m': 1.0, 'left_m': 0.0}}]}}


def test_a_combined_command_is_announced_whole_and_once():
    ports = FakePorts()
    skills = SkillDispatcher(ports)
    skills.request(PLAN, 'en', 'p')
    assert ports.skills == [dict(PLAN, id='p')]
    for step in ('step 1 of 2: turning -100 degrees', 'step 2 of 2: walking 1.0 m'):
        skills.on_status(json.dumps({'id': 'p', 'skill': 'plan', 'state': 'accepted',
                                     'message': step, 'args': PLAN['args']}))
    assert ports.replies == [('en', 'Turning right 100 degrees, then walking 1 meter forward.')]
    assert skill_phrase(PLAN, 'pl') == \
        'Obracam się w prawo o 100 stopni, potem idę 1 m do przodu.'
    skills.on_status(json.dumps({
        'id': 'p', 'skill': 'plan', 'state': 'failed',
        'message': 'step 2 of 2: stopped after 0.4 of 1.0 m: lidar: obstacle 0.15 m from the '
                   'body toward 0 deg'}))
    assert ports.replies[-1] == ('en', 'Step 2 did not work. I stopped after 0.4 meters. '
                                       'Something is too close in front of me.')


def test_a_step_cut_short_is_announced():
    ports = FakePorts()
    skills = SkillDispatcher(ports)
    skills.request(PLAN, 'en', 'p')
    args = {'steps': [PLAN['args']['steps'][0],
                      {'skill': 'walk_back', 'args': {'distance_m': 0.5, 'asked_m': 2.0}}]}
    skills.on_status(json.dumps({'id': 'p', 'skill': 'plan', 'state': 'accepted',
                                 'message': '', 'args': args}))
    assert ports.replies == [('en', 'I can go 0.5 meters that way at a time. '
                                    'Turning right 100 degrees, then walking 0.5 meters back.')]


def test_no_end_of_an_announced_plan_is_a_command():
    parse = pytest.importorskip('g1_navigation_ai.skills.skill_logic').parse_spoken_command
    back = {'skill': 'walk_back', 'args': {'distance_m': 0.5}}
    side = {'skill': 'walk_side', 'args': {'left_m': 0.5}}
    around = {'skill': 'turn', 'args': {'degrees': 180.0}}
    for steps in (PLAN['args']['steps'], [back, around], [around, side], [side, back]):
        for language in ('en', 'pl'):
            words = skill_phrase({'skill': 'plan', 'args': {'steps': steps}}, language).split()
            for start in range(len(words)):
                assert parse(' '.join(words[start:])) is None, words[start:]


def test_no_end_of_an_announced_gesture_is_a_command():
    parse = pytest.importorskip('g1_navigation_ai.skills.skill_logic').parse_spoken_command
    from g1_navigation_ai.skills.gestures import GESTURES
    for name in GESTURES:
        for language in ('en', 'pl'):
            words = skill_phrase({'skill': 'gesture', 'args': {'name': name}}, language).split()
            for start in range(len(words)):
                assert parse(' '.join(words[start:])) is None, words[start:]


def test_a_gesture_is_asked_for_and_announced_when_accepted():
    parse = pytest.importorskip('g1_navigation_ai.skills.skill_logic').parse_spoken_command
    ports = FakePorts()
    skills = SkillDispatcher(ports)
    skills.request(parse('Aletta, shake hands.'), 'en', 'a')
    assert not ports.replies
    skills.on_status(status('a', 'accepted', 'gesture shake_hand'))
    assert ports.replies == [('en', 'A handshake, here it comes.')]


# Messages as the skill server, the safety supervisor and the approach node write them
# -> a part of what Aletta says.
MONITOR = 'autonomy stopped (/approach_safety_monitor): '
STOP = 'obstacle stop (/approach_safety_monitor): '
REFUSALS = [
    ('refusing gesture 26: the robot is walking; gestures only while it stands still',
     'stand still'),
    ('refusing gesture 26: another gesture is still playing', 'still busy'),
    ('the arms are holding a gesture: release them first (99)', 'still busy'),
    ('refusing gesture 26: motion is not armed (arm it on the Teleop tab)', 'arm me'),
    ('refusing gesture 26: the e-stop is latched', 'emergency stop'),
    ('refusing gesture 26: robot mode FSM 1 does not allow gestures, needs one of [500, 501, 801] '
     '(stand the robot up first)', 'upright'),
    ('the gesture service is not running', 'do not answer'),
    (MONITOR + 'something low 0.30 m ahead', 'in the way'),
    (STOP + 'safe distance violation: 0.35 m < 0.40 m', 'in the way'),
    (STOP + 'safe distance violation: 0.35 m < 0.40 m; step back first', 'more room'),
    (STOP + 'the floor ends 0.40 m ahead', 'seems to end'),
    (STOP + 'something low 0.30 m ahead', 'in the way'),
    (STOP + 'floor ahead not visible (camera blinded, covered or turned away, '
     'or obstacle too close)',
     'camera is covered'),
    (STOP + 'no fresh free-space data', 'camera check'),
    ('obstacle monitor /approach_safety_monitor silent', 'camera check'),
    ('no obstacle monitor running', 'camera check'),
    ('the safety supervisor is not running', 'not running'),
    ('the emergency stop is latched', 'emergency stop is on'),
    ('the robot is not armed', 'not armed'),
    ('Autonomous Mode is off', 'Autonomous Mode is off'),
    ('movement is disabled on this robot (skill_server allow_motion false)', 'disabled'),
    ('bridge not healthy (no fresh lowstate)', 'no data from my body'),
    ('operator heartbeat lost', 'connection to the operator'),
    ('lidar shield: something 0.08 m from the body toward 95 deg', 'too close on my left'),
    ('lidar shield: no lidar reading around the robot', 'lidar is not working'),
    ('no lidar reading beside and behind the robot', 'lidar is not working'),
    ('stopped after 0.4 of 1.0 m: lidar: slowing, obstacle 0.94 m toward 15 deg',
     'I stopped after 0.4 meters. Something is too close in front of me.'),
    ('stopped after 0.3 of 0.5 m back: lidar: obstacle 0.15 m from the body toward 180 deg',
     'I stopped after 0.3 meters. Something is too close behind me.'),
    ('stopped after 0.2 of 0.5 m to the left: drifted 0.16 m off the line', 'drifting'),
    ('stopped after 0.0 of 0.5 m back: the robot does not follow the command', 'I tried'),
    ('the lidar cannot see to the left, something may be there', 'on my left side, so'),
    ('the lidar cannot see to the right, something may be there', 'on my right side, so'),
    ('the lidar cannot see behind the robot, something may be there', 'behind me, so'),
    ('the lidar sees nothing toward 270 deg, not even the floor', 'on my right side, so'),
    ('the robot did not move in 8 s (not armed, stopped by the safety supervisor, or blocked)',
     'I tried'),
    ('the robot did not turn in 5 s: the robot does not follow the command', 'I tried'),
    ('the robot did not turn in 5 s: the emergency stop is latched', 'emergency stop is on'),
    ('turned only 40 of 90 degrees in 20 s', 'finish the turn'),
    ('turn of 270 degrees is over the 180 degree limit', 'too large'),
    ('step 2 of 2: the robot is not armed', 'Step 2 did not work. I am not armed'),
    ('a plan of 6 steps is over the 5 step limit', 'too many steps'),
    ('lidar shield: something 0.08 m from the body toward 60 deg; the other way is free',
     'other side'),
    ('walking back 0.10 m is too short (at least 0.2 m)', 'too small'),
    ('no fresh odometry (is odom_bridge running?)', 'my position'),
    ('it is too dark for the camera, turn on a light', 'too dark'),
    ('YOLO cannot look for unicorn: not a COCO class', 'recognize unicorn'),
    ('chair not found (not seen; looked all around)', 'do not see chair'),
    ('something 0.30 m ahead and no way round (2 detours used)', 'in the way'),
    ('emergency stop: safe distance violation: 0.35 m < 0.40 m', 'in the way'),
    ('approach_object is not running', 'not running'),
    ('only 0.15 m free ahead right: 0.2 m needed all round', 'more room around me'),
    ('only 0.8 m free ahead: 1.5 m needed', 'free floor'),
    ('the camera does not see the way ahead', 'do not show me enough'),
    ('the head camera sends no pictures', 'do not show me enough'),
    ('find_person is still running', 'busy'),
]


def all_refusals():
    for message, _part in REFUSALS + [('internal error: KeyError(3)', '')]:
        for language in ('en', 'pl'):
            yield message, language, refusal_phrase(message, language)


@pytest.mark.parametrize('message, part', REFUSALS)
def test_refusals_are_plain(message, part):
    assert part in refusal_phrase(message, 'en')
    assert refusal_phrase(message, 'pl') not in UNKNOWN


def test_an_unforeseen_refusal_is_not_read_out():
    assert refusal_phrase('internal error: KeyError(3)', 'en') == UNKNOWN[0]
    assert refusal_phrase(None, 'pl') == UNKNOWN[1]


def test_no_technical_words_are_spoken():
    for _message, _language, text in all_refusals():
        assert not any(c in text for c in '/_()<>'), text


def test_no_end_of_a_refusal_is_a_command():
    parse = pytest.importorskip('g1_navigation_ai.skills.skill_logic').parse_spoken_command
    for _message, _language, text in all_refusals():
        words = text.split()
        for start in range(len(words)):       # the microphone may catch the end of it
            assert parse(' '.join(words[start:])) is None, words[start:]


def test_the_original_reason_stays_in_the_log():
    ports = FakePorts()
    skills = SkillDispatcher(ports)
    skills.pending = {'a': (None, 'en', '')}
    skills.on_status(status('a', 'failed', REFUSALS[0][0]))
    assert 'approach_safety_monitor' not in ports.replies[-1][1]
    assert any(REFUSALS[0][0] in str(line) for line in ports.logs)


# ------------------------------------------------------------- unsure speech
def make_unsure():
    parse = pytest.importorskip('g1_navigation_ai.skills.skill_logic').parse_spoken_command
    ports = FakePorts()
    ports.moves, ports.stops = [], []
    return ports, UnsureSpeech(
        ports, parse, lambda skill, language, request_id: ports.moves.append(skill),
        lambda language, request_id: ports.stops.append(request_id))


FORWARD = {'skill': 'walk', 'args': {'forward_m': 1.0, 'left_m': 0.0}}


def test_an_unsure_movement_is_asked_and_done_only_after_yes():
    ports, unsure = make_unsure()
    unsure.on_unsure('Move forward.', 'en', 'a')          # 2026-12-26, dropped in silence
    assert ports.replies == [('en', 'Did you say: move forward? Please answer yes or no.')]
    assert ports.moves == []
    assert unsure.on_transcript('Yes, please.', 'b')
    assert ports.moves == [FORWARD]
    assert not unsure.on_transcript('Yes.', 'c')          # once
    assert ports.moves == [FORWARD]


def test_no_silence_and_other_sentences_do_not_move():
    ports, unsure = make_unsure()
    unsure.on_unsure('Move forward.', 'en', 'a')
    assert unsure.on_transcript('No.', 'b')
    assert 'stay here' in ports.replies[-1][1]
    unsure.on_unsure('Move forward.', 'en', 'c')
    ports.time += 31.0
    assert not unsure.on_transcript('Yes.', 'd')          # too late
    unsure.on_unsure('Move forward.', 'en', 'e')
    assert not unsure.on_transcript('Turn left.', 'f')    # a new command: handled as usual
    assert not unsure.on_transcript('Yes.', 'g')
    assert ports.moves == []


def test_an_unsure_yes_is_not_a_yes_but_keeps_the_question():
    ports, unsure = make_unsure()
    unsure.on_unsure('Move forward.', 'en', 'a')
    unsure.on_unsure('Yes.', 'en', 'b')
    assert ports.replies[-1] == ('en', 'Please say that again.') and ports.moves == []
    assert unsure.on_transcript('Yes.', 'c') and ports.moves == [FORWARD]


def test_an_unsure_stop_stops_at_once():
    ports, unsure = make_unsure()
    unsure.on_unsure('Move forward.', 'en', 'a')
    unsure.on_unsure('Stop!', 'en', 'b')
    assert ports.stops == ['b'] and unsure.asked is None


def test_other_unsure_speech_is_asked_again():
    ports, unsure = make_unsure()
    unsure.on_unsure('Follow-up.', 'en', 'a')
    unsure.on_unsure('Dzięki za uwagę.', 'pl', 'b')
    assert ports.replies == [('en', 'Please say that again.'), ('pl', 'Proszę powtórzyć.')]


@pytest.mark.parametrize('text, answer', [
    ('Yes.', True), ('Yeah, do it.', True), ('Tak, proszę.', True), ('No, thank you.', False),
    ('Nie.', False), ('Yes or no.', None), ('Right.', None), ('Okay.', None), ('Thank you.', None),
    ('Yes, but later.', None), ('', None)])
def test_yes_or_no(text, answer):
    assert yes_or_no(text) is answer


def test_her_own_question_neither_moves_the_robot_nor_answers_itself():
    parse = pytest.importorskip('g1_navigation_ai.skills.skill_logic').parse_spoken_command
    for said, language in (('Aletta, move forward.', 'en'), ('Turn right and move forward', 'en'),
                           ('Cofnij się.', 'pl')):
        phrase = confirm_phrase(said, language)
        assert 'aletta' not in phrase.lower()             # not her wake word either
        words = phrase.split()
        for start in range(len(words)):
            end = ' '.join(words[start:])
            assert parse(end) is None and yes_or_no(end) is not True, end


# ---- missions started in the cockpit or a terminal

AHEAD = ('stopped after 0.9 of 1.0 m: obstacle stop (/approach_safety_monitor): safe distance '
         'violation: 0.37 m < 0.40 m; step back first')
RIGHT = ('turned only 86 of 178 degrees in 18 s: lidar shield: something 0.08 m from the body '
         'toward 289 deg; the other way is free')
MISSION_ENDS = (
    ('failed', 'round 3, step 1 of 6: still blocked: ' + AHEAD, 'in the way'),
    ('failed', 'stopped after round 1: the battery is at 19 %, under 20 %', 'battery'),
    ('failed', 'stopped after round 4: no battery reading', 'battery'),
    ('failed', 'the time limit of 300 s is over', 'too long'),
    ('failed', 'round 1, step 3 of 6: the arms were not lowered: no gesture service', 'arms'),
    ('failed', 'internal error, see the log', 'reason is in the log'),
    ('canceled', 'stopped in the cockpit', 'ended early'),
    ('succeeded', 'walked 1.0 m', 'complete'))


def announcer(language='en'):
    ports = FakePorts()
    return ports, MissionAnnouncer(ports, lambda: language)


def mission(state, reason='', result='', rid='m1', name='clap_patrol'):
    return json.dumps({'id': rid, 'mission': name, 'state': state, 'reason': reason,
                       'result': result})


def test_a_waiting_mission_asks_for_room_but_does_not_nag():
    ports, a = announcer()
    a.on_state(mission('RUNNING', 'started'))
    assert ports.replies == []
    a.on_state(mission('WAITING', AHEAD))
    a.on_state(mission('RUNNING', 'the way is clear again'))
    a.on_state(mission('WAITING', AHEAD.replace('0.37', '0.35')))
    assert ports.replies == [('en', 'Something is in the way in front of me. '
                                    'Could you give me some room, please?')]
    a.on_state(mission('WAITING', RIGHT))
    assert 'on my right side' in ports.replies[1][1]
    ports.time += 16.0
    a.on_state(mission('WAITING', RIGHT))
    assert len(ports.replies) == 3


@pytest.mark.parametrize('language, hello', [('en', 'Hello!'), ('pl', 'Cześć!')])
def test_a_person_who_is_found_is_greeted_with_the_gesture_once(language, hello):
    def seen(rid, *names, skill='gesture'):
        return json.dumps(dict(
            json.loads(mission('RUNNING', rid=rid)), sighted=names, skill=skill))
    ports, a = announcer(language)
    a.on_state(seen('m1'))
    a.on_state(seen('m1', 'chair'))
    a.on_state(seen('m1', 'person', skill='find_object'))
    assert ports.replies == []
    a.on_state(seen('m1', 'person'))
    a.on_state(seen('m1', 'chair', 'person'))
    assert ports.replies == [(language, hello)]
    a.on_state(seen('m2', 'person'))
    assert len(ports.replies) == 2


@pytest.mark.parametrize('result, reason, part', MISSION_ENDS)
def test_the_end_of_a_mission_is_said_once(result, reason, part):
    ports, a = announcer()
    a.on_state(mission('RUNNING'))
    for _ in range(2):
        a.on_state(mission('IDLE', reason, result))
    assert len(ports.replies) == 1 and part in ports.replies[0][1]


def test_nothing_is_said_about_old_missions_preparing_or_plans():
    ports, a = announcer()
    a.on_state(mission('IDLE', AHEAD, 'failed'))          # latched, from before this node started
    a.on_state(json.dumps({'state': 'PREPARING', 'mission': 'clap_patrol', 'reason': 'x'}))
    a.on_state(json.dumps({'state': 'IDLE', 'mission': '', 'reason': '', 'result': ''}))
    a.on_state(mission('WAITING', AHEAD, name='plan'))
    for junk in ('', '[]', 'null', '{"state": "WAITING"}'):
        a.on_state(junk)
    assert ports.replies == []


def test_no_end_of_an_announcement_is_a_command():
    from g1_voice.logic import is_movement_stop
    parse = pytest.importorskip('g1_navigation_ai.skills.skill_logic').parse_spoken_command
    for language in ('en', 'pl'):
        ports, a = announcer(language)
        for reason in (AHEAD, RIGHT):
            a.on_state(mission('WAITING', reason))
        for result, reason, _part in MISSION_ENDS:
            a.on_state(mission('RUNNING'))
            a.on_state(mission('IDLE', reason, result))
        assert len(ports.replies) == 2 + len(MISSION_ENDS)
        for _language, text in ports.replies:
            assert not any(c in text for c in '/_()<>'), text
            words = text.split()
            for start in range(len(words)):
                end = ' '.join(words[start:])
                assert parse(end) is None and not is_movement_stop(end), end
