"""
Transcribe Unitree GPT question recordings in a helper process.

Whisper "small" takes ~1.3 GB here, and unloading the model returns almost none of
it (measured: CUDA keeps it). Ending the process does, so ``TranscriberProcess``
starts one for the first recording and the node ends it when no questions come.
"""

import io
import logging
import multiprocessing

from g1_voice.logic import choose_transcription, filter_segments, looks_like_noise

SAMPLE_RATE = 16000
REPLY_TIMEOUT_SEC = 60.0   # includes loading the model


def available_memory_mb(path='/proc/meminfo'):
    """Return MemAvailable in MB (GPU memory is the same RAM on a Jetson)."""
    with open(path) as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) // 1024
    return 0


class Transcriber:
    """Whisper, loaded with the first recording."""

    def __init__(self, model, device, compute_type, min_free_mb, language):
        self.model_name, self.device, self.compute_type = model, device, compute_type
        self.min_free_mb, self.language = min_free_mb, language
        self.model = None

    def load(self):
        """Load the model if needed (a few seconds)."""
        if self.model is not None:
            return
        free = available_memory_mb()
        if free < self.min_free_mb:
            raise MemoryError('only {} MB free, Whisper needs {} MB left for it'.format(
                free, self.min_free_mb))
        from g1_voice.stt_node import _preload_ctranslate2, release_freed_memory
        _preload_ctranslate2(logging.getLogger(__name__))
        from faster_whisper import WhisperModel
        self.model = WhisperModel(self.model_name, device=self.device,
                                  compute_type=self.compute_type)
        release_freed_memory()   # the model file's heap copy, see stt_node

    def __call__(self, recording, max_seconds):
        """Return ``(text, language, seconds)``; text is empty when nothing was understood."""
        from faster_whisper.audio import decode_audio
        audio = decode_audio(io.BytesIO(recording), sampling_rate=SAMPLE_RATE)
        seconds = len(audio) / float(SAMPLE_RATE)
        if seconds > max_seconds:
            raise ValueError('recording is {:.0f} s long (limit {:.0f} s)'.format(
                seconds, max_seconds))
        self.load()
        segments, language = choose_transcription(
            self._decode, self._detect, audio, self.language)
        kept, _ = filter_segments(segments, 0.85, -1.0, 0.5, -0.7)   # as stt_node
        text = ' '.join(kept).strip()
        return ('' if looks_like_noise(text) else text), language, seconds

    def _detect(self, audio):
        _, _, probabilities = self.model.detect_language(audio)
        return dict(probabilities)

    def _decode(self, audio, language):
        segments, info = self.model.transcribe(
            audio, language=language, beam_size=5, temperature=0.0,
            condition_on_previous_text=False, vad_filter=True, max_new_tokens=100)
        return list(segments), info


def serve(connection, options):
    """Run the helper process: recordings in, results out, until the pipe closes."""
    transcriber = Transcriber(**options)
    while True:
        try:
            recording, max_seconds = connection.recv()
        except (EOFError, KeyboardInterrupt):
            return
        try:
            reply = True, transcriber(recording, max_seconds)
        except Exception as exc:   # e.g. not MP3, no memory: the node reports it
            reply = False, '{}: {}'.format(type(exc).__name__, exc)
        connection.send(reply)


class TranscriberProcess:
    """Start, call and end the helper process. Used from one thread only."""

    def __init__(self, options, target=serve, timeout=REPLY_TIMEOUT_SEC):
        self.options, self.target, self.timeout = options, target, timeout
        self.process = self.connection = None

    def __call__(self, recording, max_seconds):
        """Return ``(text, language, seconds)`` or raise RuntimeError."""
        if self.process is None or not self.process.is_alive():
            self.close()
            # spawn: a forked copy of a process with ROS threads is not safe
            context = multiprocessing.get_context('spawn')
            self.connection, theirs = context.Pipe()
            self.process = context.Process(
                target=self.target, args=(theirs, self.options), daemon=True)
            self.process.start()
            theirs.close()
        try:
            self.connection.send((recording, max_seconds))
            if not self.connection.poll(self.timeout):
                raise RuntimeError('no answer within {:.0f} s'.format(self.timeout))
            ok, result = self.connection.recv()
        except (EOFError, OSError, RuntimeError) as exc:
            self.close()
            raise RuntimeError('transcription process failed: {!r}'.format(exc))
        if not ok:
            raise RuntimeError(result)
        return result

    def close(self):
        """End the process, which frees all its memory."""
        if self.process is not None:
            self.connection.close()
            self.process.terminate()
            self.process.join(5.0)
            if self.process.is_alive():
                self.process.kill()
            self.process = self.connection = None
