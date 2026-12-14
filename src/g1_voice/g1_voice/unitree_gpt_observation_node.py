"""Publish Unitree GPT text and native ASR as advisory ROS observations."""

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from std_msgs.msg import String

from g1_voice.unitree_gpt_observation import encode_observation, parse_audio_asr

try:  # optional: without it only the String observation topic is published
    from unitree_os_interfaces.msg import InteractionEvent
except ImportError:
    InteractionEvent = None


class UnitreeGPTObservationNode(Node):

    def __init__(self):
        super().__init__('unitree_gpt_observation_node')
        self.observation_topic = self.declare_parameter(
            'observation_topic', '/g1/unitree_gpt/observation').value
        self.assistant_mode = ''
        self.sequence = 0
        self.observation_pub = self.create_publisher(
            String, self.observation_topic, 10)
        self.interaction_pub = (
            self.create_publisher(InteractionEvent, '/g1/interaction/events', 10)
            if InteractionEvent else None)
        if InteractionEvent is None:
            self.get_logger().warn(
                'unitree_os_interfaces not found: no /g1/interaction/events')
        durable = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(
            String, '/g1/voice/assistant_mode', self._on_mode, durable)
        self.create_subscription(
            String, '/gpt_msg', self._on_gpt_message,
            QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(
            String, '/audio_msg', self._on_audio_message,
            QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.get_logger().info(
            'Publishing untrusted Unitree observations on %s; no actions are sent'
            % self.observation_topic)

    def _on_mode(self, msg):
        self.assistant_mode = msg.data.strip()

    def _on_gpt_message(self, msg):
        if self.assistant_mode == 'unitree':
            self._publish('unitree_gpt_message', msg.data)

    def _on_audio_message(self, msg):
        if self.assistant_mode != 'unitree':
            return
        transcript = parse_audio_asr(msg.data)
        if transcript:
            self._publish('unitree_audio_asr', transcript)

    def _publish(self, source, content):
        text = content.strip()
        if not text:
            return
        self.sequence += 1
        if self.interaction_pub is not None:
            event = InteractionEvent()
            event.header.stamp = self.get_clock().now().to_msg()
            event.request_id = ''
            event.source = source
            event.event_type = 'native_text'
            event.status = 'unverified'
            event.content = text
            self.interaction_pub.publish(event)
        self.observation_pub.publish(String(data=encode_observation(
            self.sequence, source, text)))


def main(args=None):
    import rclpy

    rclpy.init(args=args)
    node = UnitreeGPTObservationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
