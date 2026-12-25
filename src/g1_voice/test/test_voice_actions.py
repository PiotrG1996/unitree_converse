"""Camera-question, approach and skill state machines, against a fake ROS side."""

import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from g1_voice.voice_actions import (  # noqa: E402
    SkillDispatcher, VisionOrchestrator, skill_phrase)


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
    vision.on_approach_result(approach_result(success=False, message='Target not found.'))
    assert ports.replies[-1] == ('en', 'Target not found.')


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

    skills.on_status(status('a', 'rejected', 'over the 3.0 m limit'))
    skills.on_status(status('b', 'accepted'))
    skills.on_status(status('zzz', 'failed', 'not ours'))
    skills.on_status('not json')
    skills.on_status('[1, 2]')
    skills.check_replies()

    assert ports.replies == [('en', 'I cannot do that now: over the 3.0 m limit.'),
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
