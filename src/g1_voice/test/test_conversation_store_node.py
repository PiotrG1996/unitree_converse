"""conversation_store_node publishes conversation text only when asked to."""

import os
import sys
import tempfile

import pytest
import rclpy
from rclpy.parameter import Parameter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from g1_voice.conversation_store_node import ConversationStoreNode  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


def make_node(tmp, **overrides):
    params = [Parameter('database_path', value=os.path.join(tmp, 'h.json'))]
    params += [Parameter(k, value=v) for k, v in overrides.items()]
    return ConversationStoreNode(parameter_overrides=params)


def test_topics_are_off_by_default_but_history_is_still_stored():
    with tempfile.TemporaryDirectory() as tmp:
        node = make_node(tmp)
        try:
            assert node.event_pub is None and node.recent_pub is None
            node._store('aletta_stt', 'user', 'hello')
            assert node.history.recent()[0]['content'] == 'hello'
        finally:
            node.destroy_node()


def test_topics_are_published_when_enabled():
    with tempfile.TemporaryDirectory() as tmp:
        node = make_node(tmp, publish_topics=True)
        try:
            assert node.event_pub is not None and node.recent_pub is not None
            node._store('aletta_stt', 'user', 'hello')
        finally:
            node.destroy_node()
