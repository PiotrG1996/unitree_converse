"""
The states of one spoken command, from "Aletta" to her answer.

No ROS and no audio here: stt_node reports what happens, and asks what is
allowed. Every change, with its reason, goes out on /g1/voice/state.

  ASLEEP --"Aletta"--> READY <------------------------------+
                         | turn starts (mic open)           |
                         v                                  |
                     LISTENING --nothing said------------->-+
                         | a voice                          |
                         v                                  |
                      HEARING --only her name, stopped---->-+
                         | 1.2 s of quiet                   |
                         v                                  |
                   UNDERSTANDING --no words in it-------->--+
                         | words                            |
                         v                                  |
                     ANSWERING --answered, or time is up-->-+

A closed session leads to ASLEEP instead of READY. A turn started with the pad
button begins in ASLEEP and ends there. The mic is never opened in ANSWERING:
the answer, or the time limit, always comes first.
"""

import threading
import time

ASLEEP, READY, LISTENING = 'ASLEEP', 'READY', 'LISTENING'
HEARING, UNDERSTANDING, ANSWERING = 'HEARING', 'UNDERSTANDING', 'ANSWERING'
TURN = (LISTENING, HEARING, UNDERSTANDING)

TRANSITIONS = {
    ASLEEP: {READY, LISTENING},
    READY: {ASLEEP, LISTENING},
    LISTENING: {HEARING, READY, ASLEEP},
    HEARING: {UNDERSTANDING, READY, ASLEEP},
    UNDERSTANDING: {ANSWERING, READY, ASLEEP},
    ANSWERING: {READY, ASLEEP, LISTENING},
}

# How a turn ends: outcome -> what is said about it
HEARD, UNSURE = 'heard', 'unsure'                  # she answers
NAME, SILENT, UNCLEAR = 'name', 'silent', 'unclear'     # she listens again
STOPPED, FAILED = 'stopped', 'failed'
REASONS = {
    HEARD: 'understood', UNSURE: 'not sure of the words: asks',
    NAME: 'only the name: go on', SILENT: 'nobody spoke',
    UNCLEAR: 'a voice, but no words', STOPPED: 'stopped', FAILED: 'an error, see the log'}


class IllegalTransition(Exception):
    """The caller did something the states do not allow."""


class VoiceFsm:
    """
    Thread-safe; ``on_change(state, reason)`` is called without the lock held.

    ``answer_timeout`` s after the words she stops waiting for an answer.
    """

    def __init__(self, on_change=None, answer_timeout=60.0, clock=time.monotonic):
        self._on_change = on_change or (lambda state, reason: None)
        self.answer_timeout = answer_timeout
        self._clock = clock
        self._lock = threading.RLock()
        self.state = ASLEEP
        self.reason = ''
        self.session_open = False
        self.outcome = None                 # of the last turn
        self._answer_by = 0.0

    def _to(self, state, reason):
        with self._lock:
            if state == self.state:
                return
            if state not in TRANSITIONS[self.state]:
                raise IllegalTransition('{} -> {}'.format(self.state, state))
            self.state, self.reason = state, reason
        self._on_change(state, reason)

    def _rest(self, reason):
        self._to(READY if self.session_open else ASLEEP, reason)

    # ------------------------------------------------------------- questions
    def in_turn(self):
        """Tell whether the mic is open or the words are being worked out."""
        return self.state in TURN

    def answering(self):
        """Tell whether an answer is on its way (never longer than the limit)."""
        with self._lock:
            if self.state != ANSWERING:
                return False
            if self._clock() < self._answer_by:
                return True
        self._rest('no answer came')
        return False

    # ---------------------------------------------------------------- events
    def open_session(self):
        """She was called: turns follow each other until the session closes."""
        self.session_open = True
        if self.state == ASLEEP:
            self._rest('called')

    def close_session(self):
        """Go to sleep; a running turn ends first."""
        self.session_open = False
        if not self.in_turn():
            self._rest('session closed')

    def listen(self):
        """Start a turn: the mic is open."""
        self._to(LISTENING, 'speak now')

    def voice(self, reason='a voice'):
        """Somebody started to speak."""
        self._to(HEARING, reason)

    def understand(self):
        """Take the voice as ended: its words are being worked out."""
        self._to(UNDERSTANDING, 'working out the words')

    def end_turn(self, outcome, answer_timeout=None):
        """End the turn, whatever state it is in."""
        with self._lock:
            self.outcome = outcome
            if outcome in (HEARD, UNSURE):
                self._answer_by = self._clock() + (answer_timeout or self.answer_timeout)
        if outcome in (HEARD, UNSURE):
            self._to(ANSWERING, REASONS[outcome])
        elif self.in_turn():
            self._rest(REASONS[outcome])

    def answered(self):
        """Note that the answer has come."""
        if self.state == ANSWERING:
            self._rest('answered')
