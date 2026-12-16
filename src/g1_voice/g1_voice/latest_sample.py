"""
Latest message of fast topics, collected only when read.

The robot state block needs only the newest battery and IMU state, and only
when a prompt is built, but the robot publishes them at 20 Hz and ~50 Hz.
Subscribed in a voice node, every one of those ~70 messages a second woke
its executor and was decoded in Python: ~20-28% of a CPU core for values
read a few times a minute. Moving the subscriptions to an executor of their
own in a daemon thread still cost ~9% (Foxy's executor rebuilds its wait set
on every wake-up), for 72 wake-ups a second nobody needs.

``LatestSamples`` subscribes with history depth 1 on a small node of its
own that nothing spins. DDS keeps the newest sample of each topic in the
reader's cache by itself; ``latest()`` takes what is there (a few spin_once
calls), keeps it raw, and decodes it. Between reads it costs nothing, and a
read is never staler than the last message the robot published.
"""

import threading

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile
from rclpy.serialization import deserialize_message


class LatestSamples:
    """Newest message per key, taken from DDS on demand and decoded."""

    def __init__(self, name, context=None):
        # use_global_arguments=False: a launch file's __node:= remap (meant
        # for the owning node) would otherwise rename this node too, giving
        # two nodes one name. No parameter services: nothing spins this node,
        # so they could never answer.
        self._node = rclpy.create_node(
            name, context=context, use_global_arguments=False,
            start_parameter_services=False)
        self._executor = SingleThreadedExecutor(context=context)
        self._executor.add_node(self._node)
        self._types = {}
        self._raw = {}
        self._decoded = {}  # key -> (raw bytes, message), the last decode
        self._lock = threading.Lock()

    def add(self, key, msg_type, topic, qos):
        """
        Keep the newest message of ``topic`` under ``key``.

        ``qos`` may be a QoSProfile (its depth is forced to 1) or anything
        else rclpy accepts, which becomes depth 1. Depth 1 is what makes
        the reader's cache hold only the newest sample.
        """
        if isinstance(qos, QoSProfile):
            qos = QoSProfile(
                depth=1, reliability=qos.reliability, durability=qos.durability)
        else:
            qos = 1
        self._types[key] = msg_type
        self._node.create_subscription(
            msg_type, topic, lambda data, k=key: self.store(k, data), qos, raw=True)

    def store(self, key, data):
        """Record serialized ``data`` as the newest message of ``key``."""
        self._raw[key] = data

    def _collect(self):
        # One spin_once handles at most one ready subscription; with nothing
        # ready it returns at once (timeout 0).
        for _ in range(len(self._types) + 1):
            self._executor.spin_once(timeout_sec=0)

    def latest(self, key):
        """Return the newest message of ``key``, decoded, or None if none yet."""
        with self._lock:
            self._collect()
            data = self._raw.get(key)
            if data is None:
                return None
            cached = self._decoded.get(key)
            if cached is not None and cached[0] is data:
                return cached[1]
            msg = deserialize_message(data, self._types[key])
            self._decoded[key] = (data, msg)
            return msg

    def start(self):
        """Nothing to start: messages are collected when read (kept for callers)."""

    def destroy(self):
        """Destroy the node and its executor."""
        self._executor.shutdown(timeout_sec=1.0)
        self._node.destroy_node()
