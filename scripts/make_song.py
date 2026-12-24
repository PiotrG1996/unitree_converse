#!/usr/bin/env python3
"""
Make a sung WAV for the robot from a score, with the robot's own Piper voice.

  python3 scripts/make_song.py src/g1_voice/g1_voice/songs/kotek.json   # writes kotek.wav

Run by hand when a song is added or changed; the robot only plays the WAV. Piper has no
notion of pitch, but its model works out how long each sound lasts in one place (the Ceil
node). The tool replaces those lengths with the score's: consonants keep their natural
length, vowels are held, and a vowel starts on its beat. The pitch is then set to the
score by resynthesis: each frame's spectral envelope is kept, its harmonics are redrawn at
the note, with short glides and a light vibrato.

Score: {"voice": "pl"|"en", "beat": seconds, "title": ...,
        "phrases": [[[sounds, note, beats], ...], ...]}
  sounds  one syllable in the voice's phonemes (piper --debug prints them)
  note    MIDI number, or a list of them for one syllable sung over several notes
  a phrase is sung in one breath; "rest" (beats) after each phrase defaults to 0.5
Needs numpy, scipy, librosa, onnx, onnxruntime, soundfile (not needed on the robot to play).
"""
import json
import os
import sys

import librosa
import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

PIPER = os.path.expanduser('~/.local/share/piper/')
VOICES = {'en': PIPER + 'en_US-lessac-medium.onnx',
          'pl': PIPER + 'pl_PL-gosia-medium/pl_PL-gosia-medium.onnx'}
RATE, HOP, OUT_RATE = 22050, 256, 16000     # Piper medium voices; the G1 speaker
VOWELS = set('aeiouyæøœɐɑɒɔɘəɚɛɜɞɤɨɪɯɵɶʉʊʌʏᵻ')
VOICELESS = set('ptkfshxçθɕʂʃʈχħqc')
LENGTHS = '/Ceil_output_0'


class Voice:
    """A Piper voice that tells, and takes, the length of every sound (in frames)."""

    def __init__(self, path):
        with open(path + '.json', encoding='utf-8') as f:
            self.ids = json.load(f)['phoneme_id_map']
        self.natural = self._session(path, take=False)
        self.sung = self._session(path, take=True)

    @staticmethod
    def _session(path, take):
        model = onnx.load(path)
        graph = model.graph
        value = onnx.helper.make_tensor_value_info(
            'lengths' if take else LENGTHS, onnx.TensorProto.FLOAT, [1, 1, None])
        if take:
            graph.input.append(value)
            for node in graph.node:
                for i, name in enumerate(node.input):
                    if name == LENGTHS:
                        node.input[i] = 'lengths'
        else:
            graph.output.append(value)
        return ort.InferenceSession(model.SerializeToString(),
                                    providers=['CPUExecutionProvider'])

    def run(self, sounds, lengths=None):
        ids = [self.ids['^'][0], 0]
        for s in sounds:
            ids += [self.ids[s][0], 0]
        ids += [self.ids['$'][0]]
        feed = {'input': np.array([ids], np.int64),
                'input_lengths': np.array([len(ids)], np.int64),
                'scales': np.array([0.333, 1.0, 0.0], np.float32)}
        if lengths is None:
            return self.natural.run([LENGTHS], feed)[0].reshape(-1)
        feed['lengths'] = np.asarray(lengths, np.float32).reshape(1, 1, -1)
        return self.sung.run(None, feed)[0].reshape(-1)


def place(voice, phrase, beat):
    """Lengths for every id of the phrase, the voiced mask and the note line, per frame."""
    sounds = [c for syllable, *_ in phrase for c in syllable]
    natural = voice.run(sounds)
    per = [natural[2 + 2 * i] + natural[3 + 2 * i] for i in range(len(sounds))]
    # The sounds before the first vowel are sung ahead of the beat.
    spans, i = [], 0
    for syllable, note, beats in phrase:
        core = max(k for k, c in enumerate(syllable) if c in VOWELS)
        first = min(k for k, c in enumerate(syllable) if c in VOWELS)
        spans.append((i, i + first, i + core + 1, i + len(syllable), note, beats))
        i += len(syllable)
    lead = sum(per[:spans[0][1]])
    want, clock, at = list(per), lead, []
    for n, (_, v0, v1, end, note, beats) in enumerate(spans):
        after = spans[n + 1][1] if n + 1 < len(spans) else end    # up to the next vowel
        target = lead + sum(s[5] for s in spans[:n + 1]) * beat * RATE / HOP
        rest = sum(per[v1:after])
        room = target - clock - rest
        if room < 5:                               # fast notes: squeeze the consonants
            squeeze = max(0.35, (target - clock - 5) / max(rest, 1e-6))
            for k in range(v1, after):
                want[k] = per[k] * squeeze
            room = max(5, target - clock - sum(want[v1:after]))
        for k in range(v0, v1):
            want[k] = room * per[k] / sum(per[v0:v1])
        at.append((clock, note, target))
        clock += room + sum(want[v1:after])
    lengths = np.zeros(len(natural))
    lengths[0:2], lengths[-1] = (2, 2), 4
    edges, total = [], 0.0
    for k, w in enumerate(want):                   # round without drifting off the beat
        lo = round(total)
        total += w
        size = max(2, round(total) - lo)
        lengths[2 + 2 * k], lengths[3 + 2 * k] = size - size // 2, size // 2
        edges.append(size)
    frames = int(lengths.sum())
    voiced, line = np.zeros(frames), np.zeros(frames)
    pos = 4
    for c, size in zip(sounds, edges):
        voiced[pos:pos + size] = c not in VOICELESS and c not in ' ,.!?'
        pos += size
    for start, note, stop in at:
        many = note if isinstance(note, list) else [note]
        cuts = np.linspace(start, stop, len(many) + 1) + 4
        for m, a, b in zip(many, cuts[:-1], cuts[1:]):
            line[int(a):int(b) + 1] = m
    line[:int(at[0][0]) + 4] = line[int(at[0][0]) + 5]
    last = np.flatnonzero(line)[-1]
    line[last:] = line[last]
    return lengths, voiced, line, lead


def resing(audio, voiced, line, seed=0):
    """Redraw the voice at the note line, keeping its spectral envelope and its consonants."""
    n_fft, hop = 1024, HOP // 2
    spec = librosa.stft(audio, n_fft=n_fft, hop_length=hop, win_length=640)
    mag, frames = np.abs(spec) + 1e-5, spec.shape[1]
    cep = np.fft.irfft(np.log(mag), axis=0)
    keep = RATE // 330                             # below one pitch period of the voice
    cep[keep:-keep] = 0
    env = np.exp(np.fft.rfft(cep, axis=0).real)
    size = len(audio)
    t = np.arange(size) / RATE
    at = np.minimum(np.arange(size) / HOP, len(line) - 1)
    v = gaussian_filter1d(voiced[at.astype(int)], 0.006 * RATE)
    note = gaussian_filter1d(line[at.astype(int)], 0.022 * RATE)
    held = gaussian_filter1d((np.abs(np.gradient(note)) < 1e-6).astype(float), 0.08 * RATE)
    f0 = librosa.midi_to_hz(note + 0.18 * held * np.sin(2 * np.pi * 5.4 * t))
    phase = 2 * np.pi * np.cumsum(f0) / RATE
    col = np.minimum(np.arange(size) / hop, frames - 1.001)
    c0, w = col.astype(int), col - col.astype(int)
    out = np.zeros(size)
    for k in range(1, int(8000 / f0.min()) + 1):
        f = k * f0
        b = np.minimum(f * n_fft / RATE, n_fft // 2 - 1.001)
        b0, u = b.astype(int), b - b.astype(int)
        e = ((env[b0, c0] * (1 - w) + env[b0, c0 + 1] * w) * (1 - u)
             + (env[b0 + 1, c0] * (1 - w) + env[b0 + 1, c0 + 1] * w) * u)
        out += np.where(f < 8000, e, 0) * np.cos(k * phase + 0.35 * k * k)

    def level(x):
        return np.sqrt(gaussian_filter1d(x * x, 0.012 * RATE) + 1e-9)

    out *= level(audio) / level(out)               # the voice's own loudness, sound by sound
    return out * v + audio * (1 - v)


def sing(score):
    voice = Voice(VOICES[score['voice']])
    beat, gap, parts = score['beat'], score.get('rest', 0.5), []
    for phrase in score['phrases']:
        lengths, voiced, line, _ = place(voice, phrase, beat)
        audio = voice.run([c for s, *_ in phrase for c in s], lengths).astype(np.float64)
        n = min(len(audio), len(line) * HOP)
        out = resing(audio[:n], voiced, line)
        fade = int(0.06 * RATE)
        out[-fade:] *= np.linspace(1, 0, fade)
        parts += [out, np.zeros(int(gap * beat * RATE))]
    y = resample_poly(np.concatenate(parts), 320, 441)
    return 0.85 * y / np.max(np.abs(y))


def main():
    for path in sys.argv[1:]:
        with open(path, encoding='utf-8') as f:
            score = json.load(f)
        audio = sing(score)
        out = os.path.splitext(path)[0] + '.wav'
        sf.write(out, audio, OUT_RATE, subtype='PCM_16')
        print('{}: {:.1f} s'.format(out, len(audio) / OUT_RATE))


if __name__ == '__main__':
    main()
