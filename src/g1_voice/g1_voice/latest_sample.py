"""
Latest message of fast topics, kept off the main executor.

The robot state block needs only the newest battery and IMU state, and only
when a prompt is built, but the robot publishes them at 20 Hz and ~50 Hz.
Subscribed in a voice node, every one of those ~70 messages a second woke
its executor (which also waits on the node's parameter clients, services,
actions and timers) and was decoded in Python: ~20-28% of a CPU core for
values read a few times a minute.

``LatestSamples`` subscribes on a small node of its own, spun by its own
executor in a daemon thread. It stores each message as received, raw, and
decodes it only when ``latest()`` is called.
"""

import threading

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.serialization import deserialize_message


class LatestSamples:
    """Keep the newest raw message per key; decode on demand."""

    def __init__(self, name, context=None):
        # Without use_global_arguments=False a launch file's __node:= remap
        # (meant for the owning node) renames this node too: two nodes with
        # one name, which breaks the parameter services of both.
        self._node = rclpy.create_node(name, context=context, use_global_arguments=False)
        self._executor = SingleThreadedExecutor(context=context)
        self._executor.add_node(self._node)
        self._types = {}
        self._raw = {}
        self._decoded = {}  # key -> (raw bytes, message), the last decode
        self._lock = threading.Lock()
        self._thread = None

    def add(self, key, msg_type, topic, qos):
        """Keep the newest message of ``topic`` under ``key``."""
        self._types[key] = msg_type
        self._node.create_subscription(
            msg_type, topic, lambda data, k=key: self.store(k, data), qos, raw=True)

    def store(self, key, data):
        """Record serialized ``data`` as the newest message of ``key``."""
        self._raw[key] = data  # one dict store: atomic under the GIL

    def latest(self, key):
        """Return the newest message of ``key``, decoded, or None if none yet."""
        data = self._raw.get(key)
        if data is None:
            return None
        with self._lock:
            cached = self._decoded.get(key)
            if cached is not None and cached[0] is data:
                return cached[1]
            msg = deserialize_message(data, self._types[key])
            self._decoded[key] = (data, msg)
            return msg

    def start(self):
        """Start receiving, in a daemon thread."""
        self._thread = threading.Thread(
            target=self._executor.spin, name=self._node.get_name(), daemon=True)
        self._thread.start()

    def destroy(self):
        """Stop receiving and destroy the node."""
        self._executor.shutdown(timeout_sec=1.0)
        self._node.destroy_node()
