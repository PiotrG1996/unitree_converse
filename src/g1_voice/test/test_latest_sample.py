"""LatestSamples: newest message per topic, taken from DDS when read."""

import time
import unittest

import rclpy
from rclpy.serialization import serialize_message
from std_msgs.msg import String

from g1_voice.latest_sample import LatestSamples


class LatestSamplesTest(unittest.TestCase):

    def setUp(self):
        self.context = rclpy.context.Context()
        # As a launch file starts a node: a global rename to 'owner'.
        rclpy.init(context=self.context,
                   args=['prog', '--ros-args', '-r', '__node:=owner'])
        self.samples = LatestSamples('latest_sample_test', context=self.context)

    def tearDown(self):
        self.samples.destroy()
        rclpy.shutdown(context=self.context)

    def test_keeps_its_own_name_under_a_launch_rename(self):
        self.assertEqual(self.samples._node.get_name(), 'latest_sample_test')
        owner = rclpy.create_node('robot_state_node', context=self.context)
        try:
            self.assertEqual(owner.get_name(), 'owner')
        finally:
            owner.destroy_node()

    def test_nothing_received_is_none(self):
        self.samples.add('text', String, '/latest_sample_test/none', 1)
        self.assertIsNone(self.samples.latest('text'))

    def test_latest_decodes_the_newest_and_reuses_the_decode(self):
        self.samples.add('text', String, '/latest_sample_test/unused', 1)
        self.samples.store('text', serialize_message(String(data='old')))
        self.samples.store('text', serialize_message(String(data='new')))
        first = self.samples.latest('text')
        self.assertEqual(first.data, 'new')
        self.assertIs(self.samples.latest('text'), first)
        self.samples.store('text', serialize_message(String(data='newer')))
        self.assertEqual(self.samples.latest('text').data, 'newer')

    def test_reads_the_newest_message_with_nothing_spinning(self):
        topic = '/latest_sample_test/live'
        self.samples.add('text', String, topic, 10)  # depth is forced to 1
        node = rclpy.create_node('latest_sample_pub', context=self.context)
        try:
            pub = node.create_publisher(String, topic, 10)
            deadline = time.monotonic() + 10.0
            while not pub.get_subscription_count() and time.monotonic() < deadline:
                time.sleep(0.05)  # discovery
            self.assertEqual(pub.get_subscription_count(), 1)
            msg = None
            while msg is None and time.monotonic() < deadline:
                pub.publish(String(data='first'))
                time.sleep(0.1)
                msg = self.samples.latest('text')
            self.assertIsNotNone(msg)
            # Several messages arrive between two reads: only the newest counts.
            for i in range(20):
                pub.publish(String(data='message %d' % i))
            time.sleep(0.3)
            self.assertEqual(self.samples.latest('text').data, 'message 19')
        finally:
            node.destroy_node()

    def test_the_sampler_offers_no_parameter_services(self):
        names = [n for n, _ in self.samples._node.get_service_names_and_types_by_node(
            'latest_sample_test', '/')]
        self.assertFalse([n for n in names if 'parameter' in n], names)


if __name__ == '__main__':
    unittest.main()
