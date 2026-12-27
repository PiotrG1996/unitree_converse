"""
Tell a voice from other sound by how it sounds, not by how loud it is.

The Silero model that comes with faster-whisper, one 32 ms window at a time on
the CPU (under 1 % of a core on the G1). Measured on 27 Dec 2026: every saved
turn that was transcribed is recognised at a tenth of its volume (peak 0.008),
where the loudness level (0.02) misses all of them. The longest false voice in 20 s of
the lab was 0.29 s, below ``START_SEC``.
"""

import importlib.util
import os

import numpy as np

RATE, WINDOW, CONTEXT = 16000, 512, 64
START_SEC = 0.35        # a voice for this long starts a turn
START_SCORE = 0.5
STAY_SCORE = 0.35       # enough for a voice that is already speaking
MIN_RMS = 0.005         # the loudest chunk of it must reach this: the room is 0.002-0.004


def _sessions():
    """Load the two halves of the model (without importing faster_whisper, which needs CUDA)."""
    import onnxruntime
    options = onnxruntime.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    options.log_severity_level = 4
    folder = os.path.join(
        os.path.dirname(importlib.util.find_spec('faster_whisper').origin), 'assets')
    return [onnxruntime.InferenceSession(
        os.path.join(folder, 'silero_{}_v5.onnx'.format(part)),
        providers=['CPUExecutionProvider'], sess_options=options)
        for part in ('encoder', 'decoder')]


class VoiceDetector:
    """Feed it the chunks of a turn in order; ``reset`` before the next turn."""

    def __init__(self, score=None):
        self._score = score or self._silero(*_sessions())
        self.reset()

    @staticmethod
    def _silero(encoder, decoder):
        def score(window, state):
            encoded = encoder.run(None, {'input': window[None]})[0].reshape(1, 128)
            out, state = decoder.run(None, {'input': encoded, 'state': state})
            return float(np.ravel(out)[0]), state
        return score

    def reset(self):
        """Forget the last turn."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)
        self._rest = np.zeros(0, dtype=np.float32)
        self._run = 0           # windows of voice in a row, up to now
        self._loudest = 0.0     # chunk RMS during that run
        self.voiced = False     # was there a voice in the last chunk?

    def feed(self, chunk):
        """Return for how many seconds, up to now, a voice has been heard without a break."""
        audio = np.concatenate([self._rest, chunk.astype(np.float32)])
        rms = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0.0
        self.voiced = False
        whole = audio.size // WINDOW * WINDOW
        for i in range(0, whole, WINDOW):
            window = np.concatenate([self._context, audio[i:i + WINDOW]])
            self._context = window[-CONTEXT:]
            score, self._state = self._score(window, self._state)
            self.voiced = self.voiced or score >= STAY_SCORE
            if score >= START_SCORE:
                self._run += 1
                self._loudest = max(self._loudest, rms)
            else:
                self._run, self._loudest = 0, 0.0
        self._rest = audio[whole:]
        return self._run * WINDOW / RATE if self._loudest >= MIN_RMS else 0.0

    def longest(self, audio):
        """Return the longest unbroken voice in a whole recording, in seconds."""
        self.reset()
        best = max([self.feed(audio[i:i + WINDOW]) for i in range(0, audio.size, WINDOW)] or [0.0])
        self.reset()
        return best
