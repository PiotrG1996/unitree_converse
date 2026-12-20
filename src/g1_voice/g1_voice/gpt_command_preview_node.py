"""
Preview which command a question to Unitree's GPT contains. Never acts on it.

Listens to the recordings a Unitree process sends to ``chat_go``
(``/api/gpt/request``, api 1018), transcribes them with Whisper and publishes what
it understood on ``/g1/unitree_gpt/command_preview`` (String, JSON). That is this
node's only publisher and it has no service or action client, so it cannot move
the robot, speak or start a camera question.

Audio is kept in memory only until it is transcribed. Whisper runs in a helper
process on the GPU (the robot's CTranslate2 has no CPU backend), started with the
first question and ended after ``unload_after_sec`` without one.
"""

from datetime import datetime, timezone
import json
import os
import queue
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from unitree_api.msg import Request

from g1_voice.gpt_speech import interpret, SpeechAssembler
from g1_voice.gpt_transcriber import TranscriberProcess
from g1_voice.logic import whisper_device

try:  # walk / turn phrases (unitree_os ros2_ws); without it only the other intents
    from g1_navigation_ai.skills.skill_logic import parse_spoken_command
except ImportError:
    parse_spoken_command = None

GPT_SPEECH = 1018


class GptCommandPreviewNode(Node):

    def __init__(self, transcribe=None):
        super().__init__('gpt_command_preview_node')

        def p(name, default):
            return self.declare_parameter(name, default).value

        topic = p('preview_topic', '/g1/unitree_gpt/command_preview')
        self.max_seconds = float(p('max_recording_sec', 30.0))
        self.unload_after = float(p('unload_after_sec', 120.0))
        options = {'model': p('model_size', 'small'), 'device': whisper_device(
                       p('device', 'cuda'), os.environ.get('STT_DEVICE')),
                   'compute_type': p('compute_type', 'int8_float16'),
                   'min_free_mb': int(p('min_free_memory_mb', 2500)),
                   'language': p('language', 'auto')}
        self.transcribe = transcribe or TranscriberProcess(options)

        self.assembler = SpeechAssembler()
        self.sequence = 0
        self.recordings = queue.Queue(maxsize=2)
        self.preview_pub = self.create_publisher(String, topic, 10)
        # Reliable and deep: one question is many messages and all are needed.
        self.create_subscription(
            Request, '/api/gpt/request', self._on_request,
            QoSProfile(depth=500, reliability=ReliabilityPolicy.RELIABLE))
        threading.Thread(target=self._work, daemon=True).start()
        if parse_spoken_command is None:
            self.get_logger().warn('g1_navigation_ai not found: walk/turn phrases are not named')
        self.get_logger().info('Preview only: commands heard by Unitree GPT on ' + topic)

    def _on_request(self, msg):
        if msg.header.identity.api_id != GPT_SPEECH:
            return
        audio, problem = self.assembler.feed(msg.parameter)
        if problem:
            self._publish('unreadable', note=problem)
        elif audio:
            try:
                self.recordings.put_nowait((time.monotonic(), audio))
            except queue.Full:
                self._publish('skipped', note='still busy with earlier questions')

    def _work(self):
        while True:
            try:
                received, audio = self.recordings.get(timeout=self.unload_after)
            except queue.Empty:
                self.transcribe.close()
                continue
            try:
                text, language, seconds = self.transcribe(audio, self.max_seconds)
            except Exception as exc:   # report it and keep listening
                self._publish('unreadable', note=str(exc))
                continue
            finally:
                del audio
            timing = {'audio_sec': round(seconds, 2),
                      'delay_sec': round(time.monotonic() - received, 2)}
            if not text:
                self._publish('not_understood', **timing)
                continue
            self._publish('understood', heard=text, language=language,
                          **dict(interpret(text, parse_spoken_command), **timing))

    def _publish(self, status, **fields):
        self.sequence += 1
        event = {
            'timestamp': datetime.now(timezone.utc).isoformat(
                timespec='milliseconds').replace('+00:00', 'Z'),
            'sequence': self.sequence,
            'source': 'unitree_gpt_speech',
            'trust': 'untrusted_advisory',
            'executed': False,
            'status': status,
        }
        event.update(fields)
        self.preview_pub.publish(String(data=json.dumps(event, ensure_ascii=False)))


def main(args=None):
    rclpy.init(args=args)
    node = GptCommandPreviewNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.transcribe.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
