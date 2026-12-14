"""assistant_mode_node completes VLM handoffs in order and drops stale ones."""

import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from g1_voice.assistant_mode_node import AssistantModeNode  # noqa: E402


class Published:
    def __init__(self):
        self.statuses = []

    def publish(self, msg):
        self.statuses.append(msg.data)


class HandoffNode:
    def __init__(self, generation):
        self._vlm_handoff_lock = threading.Lock()
        self._vlm_handoff_generation = generation
        self._mode = 'aletta'
        self._vlm_released = threading.Event()
        self.vlm_handoff_status_pub = Published()
        self.llm_calls = []
        self.get_logger = lambda: None

    def _set_llm_loaded(self, loaded):
        self.llm_calls.append(loaded)
        return True

    def _complete_vlm_handoff_locked(self, active, generation):
        AssistantModeNode._complete_vlm_handoff_locked(self, active, generation)


def test_current_handoff_unloads_the_llm_and_reports_ready():
    node = HandoffNode(generation=1)

    AssistantModeNode._complete_vlm_handoff(node, True, 1)

    assert node.llm_calls == [False]
    assert node.vlm_handoff_status_pub.statuses == ['ready']


def test_superseded_handoff_does_nothing():
    node = HandoffNode(generation=2)

    AssistantModeNode._complete_vlm_handoff(node, True, 1)

    assert node.llm_calls == []
    assert node.vlm_handoff_status_pub.statuses == []


def test_handoff_superseded_while_running_publishes_no_stale_status():
    node = HandoffNode(generation=1)
    original = node._set_llm_loaded

    def slow_unload(loaded):
        node._vlm_handoff_generation = 2     # a newer request arrives meanwhile
        return original(loaded)

    node._set_llm_loaded = slow_unload

    AssistantModeNode._complete_vlm_handoff(node, True, 1)

    assert node.vlm_handoff_status_pub.statuses == []
