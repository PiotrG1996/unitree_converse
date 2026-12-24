#!/usr/bin/env python3
"""
Subprocess that plays PCM on the G1 speaker via the Unitree AudioHub API.

Kept out of the ROS process because unitree_sdk2py brings its own DDS
participant. Protocol (stdin/stdout, one JSON line each):

  -> {"ready": true, "native_audio": bool}          on start
  <- {"command": "play", "length": N} + N bytes of 16 kHz mono s16le PCM
  -> {"ok": true} | {"ok": false, "error": "..."}  once the audio is sent
  <- {"command": "end"}
  -> {"ok": true} | {"ok": false, "error": "..."}  once it has played out
  <- {"command": "stop"}
  -> {"ok": true} | {"ok": false, "error": "..."}  once playback was cut short

Consecutive "play" commands continue ONE AudioHub stream; "end" waits until
the buffered audio has played and then stops it. tts_node sends a whole
reply this way and ends it when the reply is done.

Earlier every sentence was its own stream, cut into 1 s PlayStream calls
paced exactly in real time, with PlayStop sent the moment our clock said the
sentence was over. Each call boundary was an audible break and the stop cut
the sentence endings: speech was not fluent. Now a sentence is one call, or
for a long one a few calls cut in pauses between words (MAX_CHUNK_BYTES),
audio is kept up to LEAD_SEC ahead of the speaker, and the stream is stopped
TAIL_SEC after the last audio should have finished.
"""

import json
import os
import sys
import time

APP_NAME = 'unitree_converse'
BYTES_PER_SECOND = 32000  # 16 kHz * 2 bytes
# Every PlayStream call boundary is an audible break on the G1 speaker (the
# old 1 s chunks made speech stutter once a second), so a sentence goes out in
# as few calls as possible. But the AudioHub does not answer very large calls:
# a 7.6 s sentence (243 KB) timed out (3104) where 4.9 s (157 KB) played. Up
# to MAX_CHUNK_BYTES is one call; a longer sentence is cut at its quietest
# 10 ms (a pause between words) in the last half of each piece, where the
# break is not heard. Unitree's own example uses 3 s chunks.
MAX_CHUNK_BYTES = 4 * BYTES_PER_SECOND
_FRAME_BYTES = 320          # 10 ms
LEAD_SEC = 1.5    # keep at most this much audio queued ahead of the speaker
TAIL_SEC = 0.5    # after the last audio is due to finish, before PlayStop


def split_at_pauses(pcm, max_bytes=MAX_CHUNK_BYTES):
    """
    Split s16le PCM into pieces of at most max_bytes, cutting at quiet frames.

    Each cut is placed at the 10 ms frame with the least energy in the second
    half of the allowed length, i.e. in a pause between words if there is one.
    """
    import numpy as np  # here: the worker's protocol tests need no numpy import

    pieces, start = [], 0
    while len(pcm) - start > max_bytes:
        low = start + max_bytes // 2
        high = start + max_bytes
        low -= (low - start) % _FRAME_BYTES
        window = np.frombuffer(pcm[low:high - (high - low) % _FRAME_BYTES], dtype='<i2')
        frames = window.reshape(-1, _FRAME_BYTES // 2).astype(np.int64)
        quietest = int(np.argmin((frames * frames).sum(axis=1)))
        cut = low + quietest * _FRAME_BYTES + _FRAME_BYTES // 2   # middle of that frame
        pieces.append(pcm[start:cut])
        start = cut
    pieces.append(pcm[start:])
    return pieces


class Streamer:
    """
    One AudioHub stream at a time, paced to stay LEAD_SEC ahead of playback.

    ``play_end`` is the monotonic time at which everything sent so far will
    have played. A piece is sent only while at most ``lead`` seconds are
    queued; after a gap (the next sentence came late) the speaker is idle and
    the next chunk starts a fresh schedule, still on the same stream.
    """

    def __init__(self, client, clock=time.monotonic, sleep=time.sleep,
                 lead=LEAD_SEC, tail=TAIL_SEC, chunk_bytes=MAX_CHUNK_BYTES):
        self.client = client
        self.clock = clock
        self.sleep = sleep
        self.lead = lead
        self.tail = tail
        self.chunk_bytes = chunk_bytes
        self.stream_id = None
        self.play_end = 0.0
        self._seq = 0

    def play(self, pcm):
        """Append PCM to the current stream (opening one if needed); return once sent."""
        if self.stream_id is None:
            self._seq += 1
            self.stream_id = '{}-{}'.format(time.time_ns(), self._seq)
            self.play_end = self.clock()
        for chunk in split_at_pauses(pcm, self.chunk_bytes):
            queued = self.play_end - self.clock()
            if queued > self.lead:
                self.sleep(queued - self.lead)
            code, _ = self.client.PlayStream(APP_NAME, self.stream_id, chunk)
            if code != 0:
                raise RuntimeError('PlayStream returned {}'.format(code))
            self.play_end = (max(self.play_end, self.clock())
                             + len(chunk) / float(BYTES_PER_SECOND))

    def end(self):
        """Wait for the queued audio to play out, then stop the stream."""
        if self.stream_id is None:
            return
        remaining = self.play_end - self.clock()
        if remaining > 0:
            self.sleep(remaining)
        self.sleep(self.tail)
        self.stop()

    def stop(self):
        """Stop at once (error path); safe to call with no stream open."""
        self.stream_id = None
        self.client.PlayStop(APP_NAME)


def serve(client, stdin, send):
    """Run the protocol until stdin closes or an unknown command arrives."""
    streamer = Streamer(client) if client is not None else None
    for line in stdin:
        command = json.loads(line).get('command')
        if command == 'play':
            pcm = stdin.read(int(json.loads(line)['length']))
            if streamer is None:
                send({'ok': True})
                continue
            try:
                streamer.play(pcm)
                send({'ok': True})
            except Exception as exc:  # noqa: BLE001
                _stop_quietly(streamer)
                send({'ok': False, 'error': str(exc)})
        elif command in ('end', 'stop'):
            if streamer is None:
                send({'ok': True})
                continue
            try:
                streamer.end() if command == 'end' else streamer.stop()
                send({'ok': True})
            except Exception as exc:  # noqa: BLE001
                _stop_quietly(streamer)
                send({'ok': False, 'error': str(exc)})
        else:
            break
    if streamer is not None:
        _stop_quietly(streamer)


def _stop_quietly(streamer):
    try:
        streamer.stop()
    except Exception:  # noqa: BLE001 - the worker is being reset anyway
        streamer.stream_id = None


def main():
    # unitree_sdk2py (and CycloneDDS) print diagnostics to stdout, which would
    # corrupt the JSON replies. Keep a private copy of stdout for the protocol
    # and point fd 1 (Python and C-level prints) at stderr.
    protocol = os.fdopen(os.dup(1), 'w')
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(message):
        protocol.write(json.dumps(message) + '\n')
        protocol.flush()

    interface = sys.argv[1] if len(sys.argv) > 1 else 'eth0'
    client = None
    try:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
    except ImportError:
        pass
    else:
        try:
            ChannelFactoryInitialize(0, interface)
            client = AudioClient()
            client.SetTimeout(10.0)
            client.Init()
        except Exception as exc:  # noqa: BLE001
            send({'ready': False, 'error': str(exc)})
            return 1
    send({'ready': True, 'native_audio': client is not None})
    serve(client, sys.stdin.buffer, send)
    return 0


if __name__ == '__main__':
    sys.exit(main())
