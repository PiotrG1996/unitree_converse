import os
import sys
from types import SimpleNamespace

from builtin_interfaces.msg import Time
import pytest
from std_msgs.msg import Header

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from g1_voice.robot_state_node import HAVE_INTERFACES, RobotStateNode  # noqa: E402


class FakeClock:
    def now(self):
        return self

    def to_msg(self):
        return Time(sec=12, nanosec=34)


class FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class EventNode:
    def __init__(self):
        self.interaction_pub = FakePublisher()

    def get_clock(self):
        return FakeClock()


@pytest.mark.skipif(not HAVE_INTERFACES, reason='needs unitree_os_interfaces')
def test_interaction_event_correlates_request_and_image_timestamps():
    node = EventNode()
    image_header = Header()
    image_header.stamp = Time(sec=10, nanosec=20)
    image_header.frame_id = 'camera_color_optical_frame'

    RobotStateNode._publish_interaction_event(
        node, 'request-123', 'ros_vlm', 'vlm_description', 'success',
        'A chair is visible.', image_header)

    event = node.interaction_pub.messages[0]
    assert event.request_id == 'request-123'
    assert event.header.stamp == Time(sec=12, nanosec=34)
    assert event.image_header == image_header
    assert event.content == 'A chair is visible.'


def test_no_event_is_published_without_the_interfaces():
    node = EventNode()
    node.interaction_pub = None

    RobotStateNode._publish_interaction_event(node, 'r', 'src', 'type', 'status', 'text')


@pytest.mark.parametrize('missions, name, sent, told', [
    (('find_person',), 'person', {'skill': 'start_mission', 'args': {'name': 'find_person'}}, 0),
    (('find_person',), 'chair', None, 1),       # no such mission: approach_dry_run holds
    ((), 'person', None, 1)])
def test_find_a_person_starts_the_mission(missions, name, sent, told):
    pytest.importorskip('g1_navigation_ai.skills.skill_logic')
    requests, replies = [], []
    node = SimpleNamespace(
        mission_names=missions, vision=SimpleNamespace(approach_dry_run=True),
        skills=SimpleNamespace(request=lambda skill, *_: requests.append(skill)),
        _publish_vlm_reply=lambda *reply: replies.append(reply))

    RobotStateNode._request_skill(
        node, {'skill': 'find_object', 'args': {'name': name}}, 'en', 'r')

    assert requests == ([sent] if sent else []) and len(replies) == told
