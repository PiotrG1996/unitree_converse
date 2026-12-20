"""
Questions asked to Unitree's GPT: rebuild the recording, name the command in it.

ROS-free. A Unitree process sends each question to ``chat_go`` on
``/api/gpt/request`` (api 1018). Unitree does not document it; recorded on this
robot on 2026-12-20, every question comes twice within milliseconds, as MP3 (no
``dataType``) and as WAV, each cut into messages with this JSON parameter::

    {"uid": 1797780854376, "state": "continue" | "finish", "dataType": "wav",
     "md5": 0, "idx": 0, "length": 65536, "total": 2, "totalLength": 97000,
     "speech": "<base64 piece>"}

``idx`` counts from 0 to ``total`` - 1; the lengths are base64 characters. Both
copies can have the same ``uid``. Only the WAV copy is used.
"""

import base64
import binascii
import json
import re
import time
import unicodedata

from g1_voice.logic import asks_about_scene, is_movement_stop, parse_movement_command

MAX_AUDIO_CHARS = 4 * 1024 * 1024   # about 98 s of 16 kHz speech in base64
MAX_GAP_SEC = 10.0                  # pieces further apart are not one question


def describe_layout(data):
    """Return the field names, types and sizes of a message, without its values."""
    if not isinstance(data, dict):
        return type(data).__name__
    return {str(key)[:40]: ('str[{}]'.format(len(value)) if isinstance(value, str)
                            else type(value).__name__)
            for key, value in list(data.items())[:20]}


class SpeechAssembler:
    """Join the pieces of one recorded question (its WAV copy) at a time."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.uid = self.last = None
        self.pieces = {}

    def feed(self, parameter):
        """
        Take one request parameter (JSON text).

        Returns ``(audio, None)`` when a recording is complete, ``(None, problem)``
        when one ended unusable, else ``(None, None)``.
        """
        try:
            data = json.loads(parameter)
        except (TypeError, ValueError):
            return None, 'parameter is not JSON'
        if isinstance(data, dict) and 'speech' in data and data.get('dataType') != 'wav':
            return None, None   # the MP3 copy
        try:
            uid, state, speech = data['uid'], data['state'], data['speech']
            index, count, length = int(data['idx']), int(data['total']), int(data['totalLength'])
            if not isinstance(speech, str):
                raise TypeError
        except (KeyError, TypeError, ValueError):
            return None, 'unknown message layout: {}'.format(json.dumps(describe_layout(data)))

        now = self.clock()
        if uid != self.uid or now - self.last > MAX_GAP_SEC:
            self.uid, self.pieces = uid, {}
        self.last = now
        if length > MAX_AUDIO_CHARS or len(speech) > MAX_AUDIO_CHARS or not 0 <= index < count:
            self.pieces = {}
            return None, 'recording is too long or misnumbered'
        self.pieces[index] = speech
        if state != 'finish':
            return None, None

        text = ''.join(self.pieces[i] for i in sorted(self.pieces))
        received, self.uid, self.pieces = len(self.pieces), None, {}
        if received != count or len(text) != length:
            return None, 'incomplete: {} of {} pieces, {} of {} characters'.format(
                received, count, len(text), length)
        try:
            return base64.b64decode(text, validate=True), None
        except (binascii.Error, ValueError):
            return None, 'audio is not base64'


_WAKE_PHRASE = re.compile(
    r'^\s*(?:(?:hey|hi|hello|ok|okay|hej|cze[sś][cć])[\s,.!]+)?(?:robot|unitree)\b[\s,.!?]*',
    re.IGNORECASE)
_NEGATION = re.compile(
    r"\b(?:not|never|don['’]?t|dont|won['’]?t|shouldn['’]?t|can['’]?t|cannot|without"
    r'|nie|nigdy)\b', re.IGNORECASE)


def strip_wake_phrase(text):
    """Remove a leading "Hey, robot"."""
    return _WAKE_PHRASE.sub('', unicodedata.normalize('NFKC', text or ''), count=1).strip()


def interpret(text, parse_skill=None):
    """
    Return the command in ``text`` as ``{'intent', 'would_request', 'note'}``.

    The rules and their order are those of robot_state_node (Aletta), except
    that a sentence with a negation is never a movement. ``parse_skill`` is
    ``skill_logic.parse_spoken_command`` when g1_navigation_ai is available.
    """
    said = strip_wake_phrase(text)

    def result(intent, request=None, note=''):
        return {'intent': intent, 'would_request': request, 'note': note}

    if is_movement_stop(said):
        return result('stop', {'skill': 'stop', 'args': {}})
    skill = parse_skill(said) if parse_skill else None
    approach = parse_movement_command(said)
    if skill is not None or approach is not None:
        if _NEGATION.search(said):
            return result('none', note='movement words with a negation')
        if skill is not None:
            return result(skill['skill'], skill)
        target, question = approach
        return result('approach', {'action': 'approach_object',
                                   'target': target, 'question': question})
    if asks_about_scene(said):
        return result('describe_scene', {'service': '/vlm/describe', 'question': said})
    return result('none', note='not a known command')
