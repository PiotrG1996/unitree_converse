"""LatestSamples: newest message per topic, received in its own thread."""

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

    def test_receives_in_its_own_thread(self):
        topic = '/latest_sample_test/live'
        self.samples.add('text', String, topic, 10)
        self.samples.start()
        node = rclpy.create_node('latest_sample_pub', context=self.context)
        try:
            pub = node.create_publisher(String, topic, 10)
            deadline = time.monotonic() + 10.0
            msg = None
            while msg is None and time.monotonic() < deadline:
                pub.publish(String(data='hello'))
                time.sleep(0.1)  # nobody spins this thread: the sampler must
                msg = self.samples.latest('text')
            self.assertIsNotNone(msg)
            self.assertEqual(msg.data, 'hello')
        finally:
            node.destroy_node()


if __name__ == '__main__':
    unittest.main()
