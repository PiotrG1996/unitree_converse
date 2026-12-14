"""Store Unitree GPT and Aletta text events locally for bounded ROS context."""

from datetime import datetime, timezone
import json

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from g1_voice.conversation_history import ConversationHistory


class ConversationStoreNode(Node):

    def __init__(self, **node_kwargs):
        super().__init__('conversation_store_node', **node_kwargs)
        path = self.declare_parameter(
            'database_path',
            ('~/.local/share/unitree_os/conversation_store/'
             'history.json')).value
        max_records = int(self.declare_parameter('max_records', 500).value)
        retention_days = int(self.declare_parameter('retention_days', 7).value)
        max_content_chars = int(
            self.declare_parameter('max_content_chars', 4000).value)
        recent_limit = int(self.declare_parameter('recent_limit', 20).value)
        # DDS has no per-topic access control: any participant on the robot network
        # could read these topics, so they are off unless a consumer needs them.
        self.publish_topics = bool(
            self.declare_parameter('publish_topics', False).value)

        self.history = ConversationHistory(
            path, max_records, retention_days, max_content_chars)
        if self.history.recovered_from:
            self.get_logger().warn(
                'History file was unreadable; kept as %s and started a new one'
                % self.history.recovered_from)
        if recent_limit < 1:
            raise ValueError('recent_limit must be at least 1')
        self.recent_limit = recent_limit
        self.assistant_mode = 'unknown'

        gpt_text_qos = QoSProfile(
            depth=100, reliability=ReliabilityPolicy.RELIABLE)
        durable = QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE)
        self.event_pub = self.recent_pub = None
        if self.publish_topics:
            self.event_pub = self.create_publisher(
                String, '/g1/context/event', 10)
            self.recent_pub = self.create_publisher(
                String, '/g1/context/recent', durable)

        self.create_subscription(
            String, '/g1/voice/assistant_mode', self._on_mode, durable)
        self.create_subscription(
            String, '/gpt_msg',
            lambda msg: self._store('unitree_gpt', 'unknown', msg.data),
            gpt_text_qos)
        self.create_subscription(
            String, '/g1/stt/transcript',
            lambda msg: self._store('aletta_stt', 'user', msg.data), 10)
        self.create_subscription(
            String, '/llm_response',
            lambda msg: self._store('aletta_llm', 'assistant', msg.data), 10)

        if self.publish_topics:
            self._publish_recent()
            self.get_logger().warn(
                'publish_topics is on: conversation text is readable by every '
                'participant on this ROS domain')
        self.get_logger().info(
            'Conversation store ready (local TinyDB file, max %d records, '
            '%d-day retention, topics %s)' % (
                max_records, retention_days,
                'published' if self.publish_topics else 'off'))

    def _on_mode(self, msg):
        mode = msg.data.strip()
        if mode:
            self.assistant_mode = mode

    def _store(self, source, speaker, content):
        timestamp = datetime.now(timezone.utc).isoformat(
            timespec='milliseconds').replace('+00:00', 'Z')
        try:
            event = self.history.add(
                timestamp, source, speaker, self.assistant_mode, content)
            if event is None:
                return
            if self.publish_topics:
                self.event_pub.publish(String(data=json.dumps(
                    event, ensure_ascii=False, separators=(',', ':'))))
                self._publish_recent()
        except (OSError, ValueError) as exc:
            self.get_logger().error(
                'Failed to store conversation event: %s' % exc)

    def _publish_recent(self):
        self.recent_pub.publish(
            String(data=self.history.recent_json(self.recent_limit)))

    def destroy_node(self):
        self.history.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ConversationStoreNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
