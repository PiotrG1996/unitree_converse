"""
Spoken actions of robot_state_node: camera questions, approach goals, walk/turn skills.

ROS-free on purpose. The classes here hold the state machines and talk to the
outside only through a ``ports`` object (see ``Ports`` below), so they are
unit-tested with a fake; robot_state_node supplies the real one.

Camera questions (``VisionOrchestrator``) and approach goals share one model
lease: while either runs the LLM is unloaded and the VLM loaded (the Jetson
cannot hold both). Only one of them may hold the lease at a time.
"""

import json
import re
import unicodedata
import uuid

from g1_voice.logic import build_vlm_analysis_prompt, is_movement_stop
from g1_voice.refusals import refusal_phrase

VLM_PHASE_TIMEOUT_SEC = 120.0   # every phase but 'query' (which has its own limit)
SKILL_REPLY_TIMEOUT_SEC = 3.0   # the skill server did not answer at all
ASK_AGAIN_SEC = 15.0            # not the same request for room more often than this
CONFIRM_TIMEOUT_SEC = 30.0      # to answer "Did you say: ...?", from when it is asked


class Ports:
    """
    What the orchestrators need from ROS; robot_state_node implements it.

    Documentation only: the classes below never import or subclass it.

    * ``now()`` monotonic seconds
    * ``reply(language, text)`` speak text (not an LLM turn)
    * ``event(request_id, source, event_type, status, content, image_header=None)``
    * ``handoff(active)`` ask assistant_mode_node to unload (True) / reload (False) the LLM
    * ``prompt(text)`` submit a prompt to the LLM
    * ``robot_state()`` the [ROBOT STATE] block
    * ``is_aletta_mode()`` whether Aletta (not Unitree GPT) is the active assistant
    * ``describe_ready()``, ``describe(question, request_id)`` -> future of the VLM answer
    * ``approach_server_ready()``, ``send_approach(request_id, target, question, dry_run)``
      -> future of the goal handle
    * ``skill(payload)`` publish a request to the skill server
    * ``log_info/log_warn/log_error/log_debug(message)``
    """


try:  # arm gestures (unitree_os ros2_ws); without it none is recognised either
    from g1_navigation_ai.skills.gestures import GESTURES, RELEASE
except ImportError:
    GESTURES, RELEASE = {}, ''


def gesture_phrase(name, language):
    """
    Return what Aletta says when an arm gesture starts.

    No end of it is a command: the microphone may catch it (see test_voice_actions).
    """
    _id, english, polish, _phrases = GESTURES.get(name, (0, 'a gesture', 'gest', ()))
    text = english if language == 'en' else polish
    text = text[0].upper() + text[1:]
    if name == RELEASE:
        return text + '.'
    return text + _say(language, ', here it comes.', ', już się robi.')


def mission_names(raw):
    """Return the names in a /g1/missions message (JSON text)."""
    try:
        return tuple(str(mission['name']) for mission in json.loads(raw)['missions'])
    except (ValueError, KeyError, TypeError):
        return ()


def mission_phrase(name, language):
    """Return what Aletta says while the skill server checks whether a mission can start."""
    if name == 'find_person':
        return _say(language, 'Looking for a person. One moment, please.',
                    'Szukam osoby. Chwileczkę.')
    # Not its name: "find chair" would be a command if the microphone caught it.
    return _say(language, 'One moment, please. I am checking the room for my mission.',
                'Chwileczkę. Sprawdzam miejsce na moją misję.')


def skill_phrase(skill, language):
    """Return what Aletta says when a walk / turn command is sent (before it is carried out)."""
    args = skill['args']
    if skill['skill'] == 'gesture':
        return gesture_phrase(args['name'], language)
    if skill['skill'] == 'plan':
        phrases = [skill_phrase(step, language).rstrip('.') for step in args['steps']]
        return _say(language, ', then ', ', potem ').join(
            phrases[:1] + [phrase[0].lower() + phrase[1:] for phrase in phrases[1:]]) + '.'
    if skill['skill'] == 'start_mission':
        return mission_phrase(args['name'], language)
    if skill['skill'] == 'find_object':
        return _say(language, 'Looking for: {}.'.format(args['name']),
                    'Szukam: {}.'.format(args['name']))
    if skill['skill'] == 'walk_back':
        dist = args['distance_m']
        return _say(language,
                    'Walking {:g} {} back.'.format(dist, 'meter' if dist == 1 else 'meters'),
                    'Cofam się {} m.'.format(('%g' % dist).replace('.', ',')))
    if skill['skill'] == 'walk_side':
        left, dist = args['left_m'] > 0, abs(args['left_m'])
        return _say(language,
                    'Stepping {:g} {} to the {}.'.format(
                        dist, 'meter' if dist == 1 else 'meters', 'left' if left else 'right'),
                    'Idę bokiem {} m w {}.'.format(
                        ('%g' % dist).replace('.', ','), 'lewo' if left else 'prawo'))
    if skill['skill'] == 'turn':
        deg = args['degrees']
        if abs(deg) >= 179:
            return 'Turning around.' if language == 'en' else 'Odwracam się.'
        side = 'left' if deg > 0 else 'right'
        if language == 'en':
            return 'Turning {} {:g} degrees.'.format(side, abs(deg))
        return 'Obracam się {} o {:g} stopni.'.format('w lewo' if deg > 0 else 'w prawo', abs(deg))
    fwd, left = args.get('forward_m', 0.0), args.get('left_m', 0.0)
    dist = max(abs(fwd), abs(left))
    if language == 'en':
        way = 'forward' if fwd else ('to the left' if left > 0 else 'to the right')
        return 'Walking {:g} {} {}.'.format(dist, 'meter' if dist == 1 else 'meters', way)
    way = 'do przodu' if fwd else ('w lewo' if left > 0 else 'w prawo')
    return 'Idę {} m {}.'.format(('%g' % dist).replace('.', ','), way)   # Polish decimal comma


def accepted_phrase(status, language, phrase):
    """
    Return `phrase`, or what the robot really walks if that is less than asked.

    The skill server cuts a way short and then sends args with asked_m.
    """
    args = status.get('args')
    if not isinstance(args, dict):
        return phrase
    steps = args.get('steps') if status.get('skill') == 'plan' else [{'args': args}]
    cut = [step['args'] for step in steps or [] if 'asked_m' in step['args']]
    if not cut:
        return phrase
    dist = cut[0].get('distance_m', abs(cut[0].get('left_m', 0.0)))
    return _say(language, 'I can go {:g} meters that way at a time. '.format(dist),
                'W tę stronę mogę iść po {} m. '.format(('%g' % dist).replace('.', ','))
                ) + skill_phrase({'skill': status.get('skill'), 'args': args}, language)


def unclear_movement_phrase(language):
    """
    Return what Aletta says to a movement she did not understand.

    It ends in "for example" on purpose: if the microphone caught the end of
    it, "step back" alone would be a command.
    """
    return _say(language,
                'I did not understand that movement. '
                'You can say turn left, or step back, for example.',
                'Nie zrozumiałam tego ruchu. '
                'Możesz powiedzieć: skręć w lewo, albo cofnij się, na przykład.')


def _say(language, english, polish):
    return english if language == 'en' else polish


class SkillDispatcher:
    """Walk / turn / stop requests to the skill server, announced once it accepts them."""

    def __init__(self, ports):
        self.ports = ports
        # request id -> (time sent, or None once accepted; language; phrase to say)
        self.pending = {}

    def request(self, skill, language, request_id):
        """Send a walk / turn request and remember what to say when it is accepted."""
        # Announced on acceptance, so a refused request is not promised first.
        phrase = skill_phrase(skill, language)
        self.pending[request_id] = (self.ports.now(), language, phrase)
        self.ports.skill({'id': request_id, 'skill': skill['skill'], 'args': skill['args']})
        self.ports.event(request_id, 'aletta_stt', 'skill_request', 'submitted',
                         json.dumps(skill))

    def stop(self, request_id):
        """Send an immediate stop; it needs no announcement of its own."""
        self.ports.skill({'id': request_id, 'skill': 'stop', 'args': {}})

    def on_status(self, raw):
        """Handle one /skills/status message (JSON text)."""
        try:
            status = json.loads(raw)
        except ValueError:
            return
        if not isinstance(status, dict):
            return
        request_id = status.get('id', '')
        pending = self.pending.get(request_id)
        if pending is None:
            return
        sent, language, phrase = pending
        if status.get('state') == 'accepted':
            if sent is not None:
                self.ports.reply(language, accepted_phrase(status, language, phrase))
                self.pending[request_id] = (None, language, phrase)
            return
        del self.pending[request_id]
        if status.get('state') in ('rejected', 'failed'):
            self.ports.log_warn('Skill %s %s: %s' % (
                status.get('skill'), status.get('state'), status.get('message')))
            self.ports.reply(language, refusal_phrase(status.get('message'), language))

    def check_replies(self):
        """Tell the user when the skill server never answered a request."""
        now = self.ports.now()
        for request_id, (sent, language, _phrase) in list(self.pending.items()):
            if sent is not None and now - sent > SKILL_REPLY_TIMEOUT_SEC:
                del self.pending[request_id]
                self.ports.reply(language, _say(
                    language, 'Movement is not available right now.',
                    'Ruch nie jest teraz dostępny.'))


def _mission_reason(reason, language):
    """Return why a mission waits or ended, without step numbers and advice for the log."""
    text = re.sub(r'^(round \d+, )?(step \d+ of \d+: )?(still blocked: )?', '', str(reason or ''))
    text = re.sub(r'^stopped after (round \d+|[\d.]+ of [\d.]+ m): ', '', text)
    return refusal_phrase(text.split(';')[0], language)


class MissionAnnouncer:
    """
    Says hello with the gesture for a person it found, asks for room, says why it ended.

    SkillDispatcher speaks only until a mission starts, and only if it was asked for
    aloud. Plans are spoken requests, and are left to it. No end of a
    sentence is a command (test_voice_actions checks this).
    """

    def __init__(self, ports, language):
        """``language()`` -> 'en' or 'pl'."""
        self.ports, self.language = ports, language
        self.running = ''        # id of the mission
        self.asked = None        # (text, time) of the last request for room
        self.greeted = False     # once in a mission

    def on_state(self, raw):
        """Handle one /g1/mission/state message (JSON text)."""
        try:
            state = json.loads(raw)
        except ValueError:
            return
        if not isinstance(state, dict) or state.get('mission') == 'plan' or not state.get('id'):
            return                              # no id: it is only being prepared
        if state.get('state') != 'IDLE':
            if state['id'] != self.running:
                self.running, self.asked, self.greeted = state['id'], None, False
            if (not self.greeted and state.get('skill') == 'gesture'
                    and 'person' in (state.get('sighted') or ())):
                self.greeted = True
                self.ports.reply(self.language(), _say(self.language(), 'Hello!', 'Cześć!'))
            if state.get('state') == 'WAITING':
                self._ask_for_room(state.get('reason'))
        elif state['id'] == self.running:       # not one that ended before this node started
            self.running = ''
            self._say_the_end(state)

    def _ask_for_room(self, reason):
        language, now = self.language(), self.ports.now()
        text = _mission_reason(reason, language) + _say(
            language, ' Could you give me some room, please?',
            ' Czy mogę prosić o trochę miejsca?')
        if self.asked and self.asked[0] == text and now - self.asked[1] < ASK_AGAIN_SEC:
            return
        self.asked = (text, now)
        self.ports.reply(language, text)

    def _say_the_end(self, state):
        language = self.language()
        if state.get('result') == 'succeeded':
            text = _say(language, 'My mission is complete.', 'Moja misja jest zakończona.')
        elif state.get('result') == 'canceled':
            text = _say(language, 'My mission was ended early.', 'Moja misja została przerwana.')
        else:
            text = _say(language, 'I had to end my mission. ', 'Moja misja musiała się skończyć. '
                        ) + _mission_reason(state.get('reason'), language)
        self.ports.reply(language, text)


_YES = frozenset((
    'yes', 'yeah', 'yep', 'yup', 'correct', 'exactly',
    'tak', 'zgadza', 'dokładnie', 'dokladnie', 'potwierdzam'))
_NO = frozenset(('no', 'nope', 'nah', 'nie'))
_ANSWER_FILLER = frozenset((
    'aletta', 'please', 'that', 'is', 'it', 'do', 'i', 'did', 'said', 'sure', 'ok', 'okay',
    'thanks', 'thank', 'you', 'proszę', 'prosze', 'się', 'sie', 'to', 'zrób', 'zrob'))


def yes_or_no(text):
    """Return True for a plain yes, False for a plain no, None for anything else."""
    words = set(re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text or '').lower()))
    yes, no = bool(words & _YES), bool(words & _NO)
    if yes == no or words - _YES - _NO - _ANSWER_FILLER:
        return None
    return yes


def confirm_phrase(text, language):
    """
    Return the question about a movement command that was heard badly.

    It does not end in the command: if the microphone caught the end of it, the
    robot would answer itself (test_voice_actions checks this).
    """
    said = re.sub(r'^\W*aletta\b', '', text, flags=re.IGNORECASE).strip(' .,;:!?')
    said = said[:1].lower() + said[1:]
    return _say(language, 'Did you say: {}? Please answer yes or no.'.format(said),
                'Czy to było: {}? Odpowiedz tak albo nie.'.format(said))


class UnsureSpeech:
    """
    Answers to speech Whisper was unsure of; it never moves the robot by itself.

    A movement command is asked back and done only after a clearly heard yes.
    A stop is done at once. For anything else she asks to hear it again.
    """

    def __init__(self, ports, parse, request, stop):
        """``parse(text)`` -> skill or None; ``request(skill, language, id)``; ``stop(...)``."""
        self.ports, self.parse, self.request, self.stop = ports, parse, request, stop
        self.asked = None        # (skill, language, time) waiting for a yes

    def on_unsure(self, text, language, request_id):
        """Handle a turn that Whisper was unsure of. It always gets a spoken answer."""
        if is_movement_stop(text):
            self.asked = None
            self.stop(language, request_id)
            return
        skill = self.parse(text)
        if skill is not None and skill['skill'] != 'stop':
            self.asked = (skill, language, self.ports.now())
            self.ports.event(request_id, 'aletta_stt', 'skill_request', 'asked', text)
            self.ports.reply(language, confirm_phrase(text, language))
            return
        # A badly heard yes is not a yes; the question stays open.
        self.ports.reply(language, _say(
            language, 'Please say that again.', 'Proszę powtórzyć.'))

    def on_transcript(self, text, request_id):
        """
        Return True if this clearly heard turn answers the question.

        Anything but a plain yes or no drops the question and is handled as usual.
        """
        asked, self.asked = self.asked, None
        if asked is None or self.ports.now() - asked[2] > CONFIRM_TIMEOUT_SEC:
            return False
        skill, language, _ = asked
        answer = yes_or_no(text)
        if answer is None:
            return False
        if answer:
            self.request(skill, language, request_id)
        else:
            self.ports.reply(language, _say(
                language, 'Okay, I will stay here.', 'Dobrze, zostaję tutaj.'))
        return True


class VisionOrchestrator:
    """Camera questions (VLM handoff, describe, LLM answer) and approach goals."""

    def __init__(self, ports, approach_dry_run=True, query_timeout=270.0):
        self.ports = ports
        self.approach_dry_run = bool(approach_dry_run)
        self.query_timeout = float(query_timeout)
        self.language = 'en'          # of the latest user turn, for results that arrive later
        # Camera question: idle -> handoff -> query -> releasing -> llm_answering -> idle
        # (or, after a spoken error, speaking -> releasing -> idle).
        self.vlm_phase = 'idle'
        self.vlm_paused = None
        self.vlm_handoff_status = ''
        self.vlm_tts_status = 'idle'
        self.vlm_llm_response_received = False
        self.vlm_llm_response_time = 0.0
        self.vlm_question = ''
        self.vlm_request_id = ''
        self.vlm_analysis = None
        self.vlm_language = 'en'
        self.vlm_started = 0.0
        self.vlm_description_future = None
        self.vlm_handoff_ready = False
        self.vlm_tts_started = False
        self.vlm_queued_request = None
        self.approach_goal_handle = None
        self.approach_request_id = ''
        self.approach_holding_vlm = False

    # ------------------------------------------------------------ approach
    def approach_active(self):
        """Return whether an approach goal is in flight, from sending it until its result."""
        return bool(self.approach_request_id) or self.approach_goal_handle is not None

    def start_approach(self, movement, language, request_id):
        """Send an approach goal unless the model lease or the action is unavailable."""
        target, question = movement
        detail = json.dumps({'target': target, 'question': question})
        # The approach and a camera question share one model lease.
        if self.approach_active():
            self.ports.event(request_id, 'aletta_stt', 'approach_request',
                             'rejected_busy', detail)
            self.ports.reply(language, _say(
                language, 'I am already approaching an object.', 'Już podchodzę do celu.'))
            return
        if self.vlm_phase != 'idle' or self.vlm_queued_request is not None:
            self.ports.event(request_id, 'aletta_stt', 'approach_request',
                             'rejected_busy', detail)
            self.ports.reply(language, _say(
                language, 'I am still checking the camera. Please ask again shortly.',
                'Wciąż sprawdzam obraz. Zapytaj ponownie za chwilę.'))
            return
        if not self.ports.approach_server_ready():
            self.ports.event(request_id, 'aletta_stt', 'approach_request',
                             'unavailable', detail)
            self.ports.reply(language, _say(
                language, 'The approach action is not available.',
                'Obsługa podejścia do celu nie jest dostępna.'))
            return
        self.approach_request_id = request_id
        self.ports.event(request_id, 'aletta_stt', 'approach_request', 'submitted', detail)
        self.approach_holding_vlm = True
        self.ports.handoff(True)
        future = self.ports.send_approach(
            request_id, target, question, self.approach_dry_run)
        future.add_done_callback(self.on_approach_goal)
        self.ports.log_info('Starting voice approach goal: %s' % (target or question))

    def stop_approach(self, language, request_id):
        """Cancel the approach goal, if any, and release the model lease."""
        self.ports.event(
            request_id, 'aletta_stt', 'approach_cancel_request',
            'submitted' if self.approach_goal_handle is not None else 'no_active_goal',
            self.approach_request_id)
        if self.approach_goal_handle is not None:
            cancel = self.approach_goal_handle.cancel_goal_async()
            cancel.add_done_callback(
                lambda _future: self.ports.log_info('Approach cancellation requested'))
        self._release_approach_lease()
        self.ports.reply(language, _say(language, 'Stopping.', 'Zatrzymuję się.'))

    def on_approach_goal(self, future):
        """Handle the goal being accepted or rejected."""
        try:
            handle = future.result()
        except Exception as exc:  # noqa: BLE001 - report action infrastructure failure
            self.ports.log_error('Approach goal request failed: %s' % exc)
            self.ports.event(self.approach_request_id, 'approach_action', 'approach_goal',
                             'failed', str(exc))
            self.approach_request_id = ''
            self._release_approach_lease()
            return
        if not handle.accepted:
            self.ports.log_warn('Approach goal was rejected')
            self.ports.event(self.approach_request_id, 'approach_action', 'approach_goal',
                             'rejected', '')
            self.approach_request_id = ''
            self.approach_goal_handle = None
            self._release_approach_lease()
            self.ports.reply(self.language, _say(
                self.language, 'I cannot start the approach.', 'Nie mogę rozpocząć podejścia.'))
            return
        self.approach_goal_handle = handle
        handle.get_result_async().add_done_callback(self.on_approach_result)

    def on_approach_result(self, future):
        """Report how the approach ended and release the model lease."""
        self.approach_goal_handle = None
        self._release_approach_lease()
        language = self.language
        try:
            result = future.result().result
        except Exception as exc:  # noqa: BLE001 - report action infrastructure failure
            self.ports.log_error('Approach result failed: %s' % exc)
            self.ports.event(self.approach_request_id, 'approach_action', 'approach_result',
                             'failed', str(exc))
            self.approach_request_id = ''
            self.ports.reply(language, _say(
                language, 'The approach could not be completed.',
                'Nie udało się ukończyć podejścia.'))
            return
        request_id = result.request_id or self.approach_request_id
        self.ports.event(request_id, 'approach_action', 'approach_result',
                         'success' if result.success else 'failed',
                         json.dumps({
                             'message': result.message,
                             'label': result.label,
                             'final_distance_m': result.final_distance_m,
                             'steps': result.steps,
                         }))
        self.approach_request_id = ''
        if result.success:
            text = _say(language, 'Reached %s.' % result.label, 'Dotarłem do: %s.' % result.label)
        else:
            self.ports.log_warn('Approach failed: %s' % result.message)
            text = refusal_phrase(result.message, language)
        self.ports.reply(language, text)

    def _release_approach_lease(self):
        if self.approach_holding_vlm:
            self.approach_holding_vlm = False
            self.ports.handoff(False)

    # --------------------------------------------------------- camera question
    def speak_scene_description(self):
        """Describe the camera scene on operator request (/g1/voice/speak_scene_description)."""
        language = self.language
        if not self.ports.is_aletta_mode():
            self.ports.reply(language, _say(
                language, 'Scene descriptions are available in Aletta mode.',
                'Opisy sceny są dostępne w trybie Aletta.'))
            return
        self.request_scene(
            _say(language, 'Describe the camera scene concisely for the robot operator.',
                 'Krótko opisz scenę z kamery operatorowi robota.'),
            language, uuid.uuid4().hex)

    def request_scene(self, question, language, request_id):
        """Start a camera question, queue it while the lease is being returned, or refuse."""
        request = (question, language, request_id)
        if self.approach_active():
            self.ports.event(request_id, 'aletta_stt', 'vlm_request', 'rejected_busy', question)
            self.ports.reply(language, _say(
                language, 'I am busy approaching an object. Please ask again when I arrive.',
                'Jestem w trakcie podchodzenia. Zapytaj, gdy dotrę.'))
            return
        if self.vlm_phase == 'releasing':
            if self.vlm_queued_request is None:
                self.vlm_queued_request = request
                self.ports.event(request_id, 'aletta_stt', 'vlm_request', 'queued', question)
            else:
                self.ports.reply(language, _say(
                    language, 'I am still switching modes. Please ask again in a moment.',
                    'Jeszcze przełączam tryb. Zapytaj ponownie za chwilę.'))
            return
        if self.vlm_phase != 'idle':
            self.ports.event(request_id, 'aletta_stt', 'vlm_request', 'rejected_busy', question)
            self.ports.reply(language, _say(
                language, 'I am still checking the camera. Please ask again shortly.',
                'Wciąż sprawdzam obraz. Zapytaj ponownie za chwilę.'))
            return
        self.vlm_question = question
        self.vlm_request_id = request_id
        self.vlm_analysis = None
        self.vlm_language = language
        self.vlm_description_future = None
        self.vlm_phase = 'handoff'
        self.vlm_started = self.ports.now()
        self.vlm_handoff_ready = False
        self.ports.event(request_id, 'aletta_stt', 'vlm_request', 'submitted', question)
        self.ports.handoff(True)
        self.ports.log_info('On-demand VLM scene question received in Aletta mode')

    def on_vlm_status(self, paused):
        """Record whether the VLM node is paused (its model is unloaded)."""
        self.vlm_paused = bool(paused)

    def on_handoff_status(self, status):
        """React to assistant_mode_node's handoff status (ready / released / failures)."""
        self.vlm_handoff_status = status
        if self.vlm_phase == 'handoff':
            if status == 'ready':
                self.vlm_handoff_ready = True
            elif status in ('unload_failed', 'rejected'):
                self.ports.log_error('VLM handoff failed: %s' % status)
                self.ports.event(self.vlm_request_id, 'ros_vlm', 'vlm_description',
                                 'handoff_failed', status)
                self._speak_error()
        elif self.vlm_phase == 'releasing' and status == 'released':
            if self.vlm_analysis:
                prompt = build_vlm_analysis_prompt(
                    self.vlm_question, self.vlm_analysis, self.vlm_language,
                    self.ports.robot_state())
                self.vlm_analysis = None
                self.vlm_phase = 'llm_answering'
                self.vlm_started = self.ports.now()
                self.vlm_tts_started = False
                self.vlm_llm_response_received = False
                self.vlm_llm_response_time = 0.0
                self.ports.prompt(prompt)
                self.ports.log_info('Submitted VLM camera analysis to the LLM')
            else:
                self.vlm_phase = 'idle'
                self._start_queued()

    def on_tts_status(self, status):
        """Follow the speaker: an answer is finished when speech goes speaking -> idle."""
        previous = self.vlm_tts_status
        self.vlm_tts_status = status
        if self.vlm_phase == 'llm_answering':
            if status == 'speaking':
                self.vlm_tts_started = True
            elif previous == 'speaking' and status == 'idle':
                self._finish_llm_answer()
        if self.vlm_phase == 'speaking':
            if status == 'speaking':
                self.vlm_tts_started = True
            elif previous == 'speaking' and status == 'idle':
                self._release_handoff()
            elif (status == 'idle' and not self.vlm_tts_started
                  and self.ports.now() - self.vlm_started > 3.0):
                # Muted TTS does not emit a speaking edge; don't hold the VLM lease.
                self._release_handoff()

    def on_llm_response(self):
        """Note that the LLM answered the camera question."""
        if self.vlm_phase == 'llm_answering':
            self.vlm_llm_response_received = True
            self.vlm_llm_response_time = self.ports.now()

    def tick(self):
        """Advance timeouts and start the describe call once the VLM is ready (10 Hz)."""
        if self.vlm_phase == 'idle':
            return
        now = self.ports.now()
        if (self.vlm_phase == 'llm_answering' and self.vlm_llm_response_received
                and not self.vlm_tts_started and self.vlm_tts_status == 'idle'
                and now - self.vlm_llm_response_time > 3.0):
            self._finish_llm_answer()
            return
        timeout = self.query_timeout if self.vlm_phase == 'query' else VLM_PHASE_TIMEOUT_SEC
        if now - self.vlm_started > timeout:
            self.ports.log_error('VLM voice request timed out in phase %s' % self.vlm_phase)
            self.ports.event(self.vlm_request_id, 'aletta_stt', 'voice_request_timeout',
                             'timed_out', self.vlm_phase)
            if self.vlm_phase == 'speaking':
                self._release_handoff()
            elif self.vlm_phase == 'releasing':
                self.vlm_phase = 'idle'
                self._start_queued()
            else:
                self._speak_error()
            return
        if (self.vlm_phase == 'handoff' and self.vlm_handoff_ready
                and self.vlm_paused is False and self.ports.describe_ready()):
            prefix = ('Odpowiedz po polsku. Pytanie użytkownika: %s' if self.vlm_language == 'pl'
                      else 'Answer in English. User question: %s')
            future = self.ports.describe(prefix % self.vlm_question, self.vlm_request_id)
            self.vlm_description_future = future
            self.vlm_phase = 'query'
            self.vlm_started = now
            future.add_done_callback(self.on_description)

    def on_description(self, future):
        """Handle the VLM's answer; a stale one (after a timeout) is ignored."""
        if self.vlm_phase != 'query' or future is not self.vlm_description_future:
            self.ports.log_debug('Ignoring stale VLM description response')
            return
        self.vlm_description_future = None
        try:
            response = future.result()
        except Exception as exc:  # noqa: BLE001 - reply to the user and release the model lease
            self.ports.log_error('VLM describe service failed: %s' % exc)
            self.ports.event(self.vlm_request_id, 'ros_vlm', 'vlm_description', 'failed',
                             str(exc))
            self._speak_error()
            return
        self.ports.event(
            response.request_id or self.vlm_request_id, 'ros_vlm', 'vlm_description',
            'success' if response.success else 'failed',
            response.description if response.success else response.message,
            response.image_header)
        if not response.success or not response.description.strip():
            self.ports.log_warn('VLM description unavailable: %s' % response.message)
            self._speak_error()
            return
        self.vlm_analysis = response.description.strip()
        self._release_handoff()

    def _finish_llm_answer(self):
        self.vlm_phase = 'idle'
        self.vlm_llm_response_received = False
        self._start_queued()

    def _start_queued(self):
        queued, self.vlm_queued_request = self.vlm_queued_request, None
        if queued and self.ports.is_aletta_mode():
            self.request_scene(*queued)

    def _speak_error(self):
        self.vlm_description_future = None
        self.ports.reply(self.vlm_language, _say(
            self.vlm_language, 'I cannot access the camera right now. Please try again later.',
            'Nie mogę teraz odczytać obrazu z kamery. Spróbuj ponownie później.'))
        self.vlm_phase = 'speaking'
        self.vlm_started = self.ports.now()
        self.vlm_tts_started = False

    def _release_handoff(self):
        self.ports.handoff(False)
        if self.vlm_handoff_ready:
            self.vlm_phase = 'releasing'
            self.vlm_started = self.ports.now()
        else:
            self.vlm_phase = 'idle'
            self._start_queued()
