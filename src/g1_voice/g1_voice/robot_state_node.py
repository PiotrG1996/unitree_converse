"""
Robot state node: adds live robot state to each STT transcript.

The enriched prompt goes to the LLM on ``llm_prompt``. The state block is
also published on /g1/robot_state every 30 s for diagnostics.

When the user asks about the software (nodes, topics, settings, ...; see
``logic.asks_about_system``) the block also summarizes the ROS graph, the
assistant mode, key settings, and every parameter of the voice nodes whose
name matches the question (``logic.match_parameters``): all parameters of
all pipeline nodes are listed and read via their ROS parameter services.
This is strictly read-only: the graph comes from local discovery, the
parameters from each node's ``list_parameters`` / ``get_parameters``
services (refreshed every 30 s in the background); nothing is ever set,
called with side effects, or published to another node's topics.
"""

import json
import threading
import time
import uuid

import rclpy
from rcl_interfaces.srv import GetParameters, ListParameters
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String

from g1_voice.latest_sample import LatestSamples
from g1_voice.logic import (
    ROBOT_IP, VOICE_NODES, asks_about_scene, asks_about_system,
    format_local_time, is_polish_text,
    match_parameters, format_parameters, interface_for_ip, interface_ip,
    is_movement_stop, parse_movement_command, parameter_value,
    sounds_like_movement, split_language, summarize_graph, tag_language,
)
from g1_voice.voice_actions import (
    mission_names, MissionAnnouncer, SkillDispatcher, unclear_movement_phrase, UnsureSpeech,
    VisionOrchestrator)

try:  # camera questions, approach actions and interaction events (unitree_os ros2_ws)
    from unitree_os_interfaces.action import ApproachObject
    from unitree_os_interfaces.msg import InteractionEvent, VLMStatus
    from unitree_os_interfaces.srv import VLMDescribe
    HAVE_INTERFACES = True
except ImportError:  # the rest of the voice pipeline must work without it
    HAVE_INTERFACES = False

try:  # walk / turn / stop phrases for the skill server (unitree_os ros2_ws, g1_navigation_ai)
    from g1_navigation_ai.skills.skill_logic import find_mission, parse_spoken_command
except ImportError:  # the voice pipeline must work without it
    find_mission = parse_spoken_command = None

MOTION_MODES = {0: 'idle', 1: 'balancing', 2: 'walking', 3: 'running'}
LANGUAGE_NAMES = {'en': 'English', 'pl': 'Polish'}


def uptime():
    with open('/proc/uptime') as f:
        seconds = int(float(f.read().split()[0]))
    return '{}h {}m'.format(seconds // 3600, seconds % 3600 // 60)


class RobotStateNode(Node):

    def __init__(self):
        super().__init__('robot_state_node')
        # Battery (20 Hz) and IMU (~50 Hz) arrive on a sampler node in its own
        # thread and are decoded only when read: see latest_sample.py.
        self._samples = LatestSamples(self.get_name() + '_sampler', context=self.context)
        try:
            from unitree_hg.msg import BmsState
            # BmsState lives in unitree_hg and is published RELIABLE.
            self._samples.add(
                'bms', BmsState, '/lf/bmsstate',
                QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        except ImportError as exc:
            self.get_logger().warn('No battery state: {}'.format(exc))
        try:
            from unitree_go.msg import SportModeState
            self._samples.add('sport', SportModeState, '/odommodestate', 1)
        except ImportError as exc:
            self.get_logger().warn('No IMU state: {}'.format(exc))
        self._samples.start()

        self.create_subscription(String, '/g1/stt/transcript', self._on_transcript, 10)
        self.prompt_pub = self.create_publisher(String, 'llm_prompt', 10)
        self.state_pub = self.create_publisher(String, '/g1/robot_state', 10)
        self.interaction_pub = (
            self.create_publisher(InteractionEvent, '/g1/interaction/events', 10)
            if HAVE_INTERFACES else None)
        if not HAVE_INTERFACES:
            self.get_logger().warn(
                'unitree_os_interfaces not found: camera questions, approach commands and '
                'interaction events are disabled (source the unitree_os ros2_ws to enable them)')
        self.create_timer(
            30.0, lambda: self.state_pub.publish(String(data=self.state_block())))

        # Read-only cache of ALL parameters of the voice nodes:
        # {(node, param): value}, refreshed every 30 s.
        self._params = {}
        self._param_clients = {}
        for node in VOICE_NODES:
            if node == self.get_name():
                continue  # our own parameters: nothing useful, and no self-calls
            self._param_clients[node] = (
                self.create_client(ListParameters, '/{}/list_parameters'.format(node)),
                self.create_client(GetParameters, '/{}/get_parameters'.format(node)))
        self.assistant_mode = None
        self.create_subscription(
            String, '/g1/voice/assistant_mode', self._on_assistant_mode,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.vlm_describe_client = (
            self.create_client(VLMDescribe, '/vlm/describe') if HAVE_INTERFACES else None)
        self.approach_client = (
            ActionClient(self, ApproachObject, '/approach_object') if HAVE_INTERFACES else None)
        self.vlm_handoff_pub = self.create_publisher(Bool, '/g1/voice/vlm_handoff', 10)
        self.vlm_reply_pub = self.create_publisher(String, '/g1/voice/vlm_reply', 10)
        self.skill_pub = self.create_publisher(String, '/skills/request', 10)
        # Camera questions and approach goals (they share the LLM/VLM model lease), and
        # plain walk / turn / stop commands for the skill server (g1_navigation_ai
        # skills.launch.py), which decides whether the robot may move. Both skip the LLM.
        ports = _RosPorts(self)
        self.vision = VisionOrchestrator(
            ports,
            approach_dry_run=self.declare_parameter('approach_dry_run', True).value,
            query_timeout=float(self.declare_parameter('vlm_query_timeout_s', 270.0).value))
        self.skills = SkillDispatcher(ports)
        self.movement_skills = bool(self.declare_parameter('movement_skills', True).value)
        self.unsure = UnsureSpeech(
            ports,
            lambda text: (parse_spoken_command(text)
                          if self.movement_skills and parse_spoken_command else None),
            self._request_skill, self._stop_movement)
        self.create_subscription(String, '/g1/stt/unsure', self._on_unsure, 10)
        self.create_subscription(
            String, '/skills/status', self._on_skill_status,
            QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(1.0, self.skills.check_replies)
        self.mission_names = ()  # that the skill server has; "find a person" starts find_person
        self.create_subscription(
            String, '/g1/missions', self._on_missions,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        if self.declare_parameter('mission_announcements', True).value:
            self.missions = MissionAnnouncer(ports, lambda: self.vision.language)
            self.create_subscription(
                String, '/g1/mission/state', lambda m: self.missions.on_state(m.data),
                QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL))
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        if HAVE_INTERFACES:
            self.create_subscription(VLMStatus, '/vlm/status', self._on_vlm_status, latched)
        self.create_subscription(String, '/g1/voice/vlm_handoff_status',
                                 self._on_vlm_handoff_status, latched)
        self.create_subscription(String, '/g1/tts/status', self._on_tts_status, 10)
        self.create_subscription(String, 'llm_response', self._on_llm_response, 10)
        self.create_subscription(
            Bool, '/g1/voice/speak_scene_description',
            self._on_speak_scene_description, 10)
        self.create_timer(0.1, self.vision.tick)
        self.create_timer(30.0, self._refresh_parameters)
        self.create_timer(3.0, self._first_refresh)

        # Load the LLM now: after a reboot Ollama loads the model on the first
        # question, which then took 5.4 s to its first token (later: 0.3-0.6 s).
        warmup_url = self.declare_parameter(
            'llm_warmup_url', 'http://localhost:11434/api/generate').value
        warmup_model = self.declare_parameter('llm_warmup_model', 'llama3.2').value
        if warmup_url:
            threading.Thread(target=self._warm_llm, args=(warmup_url, warmup_model),
                             daemon=True).start()

    def _warm_llm(self, url, model):
        """Ask Ollama to load ``model`` (empty prompt) so the first reply is fast."""
        import json
        import urllib.request
        time.sleep(2.0)  # let the latched assistant mode arrive first
        if self.assistant_mode == 'unitree':
            return  # Unitree's GPT answers; assistant_mode_node loads it when needed
        start = time.monotonic()
        body = json.dumps({'model': model, 'keep_alive': -1}).encode()
        for _ in range(10):  # Ollama may still be starting
            try:
                req = urllib.request.Request(url, body, {'Content-Type': 'application/json'})
                urllib.request.urlopen(req, timeout=60).read()
                self.get_logger().info('LLM {} loaded in {:.1f}s'.format(
                    model, time.monotonic() - start))
                return
            except Exception as exc:  # noqa: BLE001 - only a speed-up
                last = exc
                time.sleep(3.0)
        self.get_logger().warn('LLM warm-up failed: {}'.format(last))

    def _first_refresh(self):
        if not self._params:
            self._refresh_parameters()

    def _on_assistant_mode(self, msg):
        self.assistant_mode = msg.data.strip()
        self.unsure.asked = None        # a yes to someone else is not for us

    def _on_speak_scene_description(self, msg):
        if msg.data:
            self.vision.speak_scene_description()

    def _on_vlm_status(self, msg):
        self.vision.on_vlm_status(msg.paused)

    def _on_vlm_handoff_status(self, msg):
        self.vision.on_handoff_status(msg.data)

    def _on_tts_status(self, msg):
        self.vision.on_tts_status(msg.data)

    def _on_llm_response(self, _msg):
        self.vision.on_llm_response()

    def _on_skill_status(self, msg):
        self.skills.on_status(msg.data)

    def _on_missions(self, msg):
        self.mission_names = mission_names(msg.data)

    def _publish_vlm_reply(self, language, text):
        self.vlm_reply_pub.publish(String(data=tag_language(text, language)))

    def _refresh_parameters(self):
        """List, then read, every parameter of each voice node (async, never blocks)."""
        for node, (lister, getter) in self._param_clients.items():
            if not lister.service_is_ready() or not getter.service_is_ready():
                continue
            future = lister.call_async(ListParameters.Request())
            future.add_done_callback(
                lambda f, node=node, getter=getter: self._on_list(node, getter, f))

    def _on_list(self, node, getter, future):
        try:
            names = list(future.result().result.names)
        except Exception as exc:  # noqa: BLE001 - the summary just omits them
            self.get_logger().debug('list_parameters on {} failed: {}'.format(node, exc))
            return
        names = [n for n in names if n != 'use_sim_time']
        if names:
            done = getter.call_async(GetParameters.Request(names=names))
            done.add_done_callback(
                lambda f, node=node, names=names: self._on_parameters(node, names, f))

    def _on_parameters(self, node, names, future):
        try:
            values = future.result().values
        except Exception as exc:  # noqa: BLE001 - the summary just omits them
            self.get_logger().debug('get_parameters on {} failed: {}'.format(node, exc))
            return
        for name, value in zip(names, values):
            self._params[(node, name)] = parameter_value(value)

    def system_lines(self, text=''):
        """ROS graph, mode, settings and the parameters a question names (read-only)."""
        nodes = [name for name, _ in self.get_node_names_and_namespaces()]
        topics = [name for name, _ in self.get_topic_names_and_types()]
        lines = summarize_graph(nodes, topics)
        if self.assistant_mode:
            lines.append('Assistant mode: {} (Unitree GPT answers by default while the '
                         'robot is online; F1 on the remote or the cockpit switches '
                         'to Aletta)'.format(
                             self.assistant_mode))
        settings = format_parameters(self._params)
        if settings:
            lines.append(settings)
        matched = match_parameters(self._params, text)
        if matched:
            lines.append('Parameters named in the question (read-only): ' + '; '.join(matched))
        lines.append('Parameters readable: {} on {} nodes. They can be read, not changed, '
                     'by voice.'.format(len(self._params),
                                        len({n for n, _ in self._params})))
        return lines

    @property
    def battery(self):
        msg = self._samples.latest('bms')
        if msg is None:
            return None
        # Only what is useful in conversation: a 3B model otherwise volunteers
        # currents, temperatures and cycle counts nobody asked about.
        return 'Battery: {}%, {}, health {}%'.format(
            msg.soc, 'charging' if msg.current > 0 else 'not charging', msg.soh)

    @property
    def rpy(self):
        msg = self._samples.latest('sport')
        return None if msg is None else [round(v * 57.2958, 1) for v in msg.imu_state.rpy]

    @property
    def mode(self):
        msg = self._samples.latest('sport')
        return None if msg is None else msg.mode

    def state_block(self, system=False, text=''):
        lines = ['[ROBOT STATE]', self.battery or 'Battery: unknown']
        if self.rpy:
            lines.append('Orientation: roll={} deg pitch={} deg yaw={} deg'.format(*self.rpy))
        if self.mode is not None:
            lines.append('Motion mode: {}'.format(
                MOTION_MODES.get(self.mode, self.mode)))
        lines += [
            'Network: robot bus {} ({}), wifi {}'.format(
                ROBOT_IP, interface_for_ip() or 'DOWN',
                interface_ip('wlan0') or 'not connected'),
            'Local time: {}'.format(format_local_time()),
            'Uptime: {}'.format(uptime()),
            'Software: local LLM (Ollama), faster-whisper, Piper TTS (all on-robot)',
        ]
        if system:
            try:
                lines += self.system_lines(text)
            except Exception as exc:  # noqa: BLE001 - never lose the turn
                self.get_logger().warn('System summary failed: {}'.format(exc))
        lines.append('[/ROBOT STATE]')
        return '\n'.join(lines)

    def _stop_movement(self, language, request_id):
        if self.movement_skills:
            self.skills.stop(request_id)
        self.vision.stop_approach(language, request_id)

    def _request_skill(self, skill, language, request_id):
        mission = find_mission(skill, self.mission_names) if find_mission else ''
        if mission:
            # Not behind approach_dry_run: the skill server starts it only when it is READY.
            skill = {'skill': 'start_mission', 'args': {'name': mission}}
        steps = skill['args']['steps'] if skill['skill'] == 'plan' else [skill]
        if (any(step['skill'] == 'find_object' for step in steps)
                and self.vision.approach_dry_run):
            # Same gate as "go to the chair": no walking to objects by voice
            # until it is set false.
            self._publish_vlm_reply(language, (
                'Walking to objects by voice is switched off.' if language == 'en'
                else 'Podchodzenie do przedmiotów na głos jest wyłączone.'))
            return
        self.skills.request(skill, language, request_id)

    def _on_unsure(self, msg):
        """Answer a turn Whisper was unsure of (stt_node waits for the reply)."""
        language, text = split_language(msg.data)
        # No text: a voice without words. She asks to hear it again.
        if not language or self.assistant_mode != 'aletta':
            return
        self.unsure.on_unsure(text, language, uuid.uuid4().hex)

    def _on_transcript(self, msg):
        language, text = split_language(msg.data)
        if not text:
            return
        request_id = uuid.uuid4().hex
        self._publish_interaction_event(
            request_id, 'aletta_stt', 'user_request', 'received', text)
        if language in LANGUAGE_NAMES:
            self.vision.language = language
        if self.assistant_mode == 'aletta':
            if is_movement_stop(text):
                language = language or ('pl' if is_polish_text(text) else 'en')
                self.unsure.asked = None
                self._stop_movement(language, request_id)
                return
            if self.unsure.on_transcript(text, request_id):
                return
            skill = (parse_spoken_command(text)
                     if self.movement_skills and parse_spoken_command else None)
            if skill is not None:
                language = language or ('pl' if is_polish_text(text) else 'en')
                self._request_skill(skill, language, request_id)
                return
            movement = parse_movement_command(text) if HAVE_INTERFACES else None
            if movement is not None:
                language = language or ('pl' if is_polish_text(text) else 'en')
                self.vision.start_approach(movement, language, request_id)
                return
        if HAVE_INTERFACES and self.assistant_mode == 'aletta' and asks_about_scene(text):
            language = language or ('pl' if is_polish_text(text) else 'en')
            self.vision.request_scene(text, language, request_id)
            return
        if (self.assistant_mode == 'aletta' and self.movement_skills and parse_spoken_command
                and sounds_like_movement(text) and not asks_about_system(text)):
            # The LLM would invent a reason for not moving ("I'm in idle motion mode").
            language = language or ('pl' if is_polish_text(text) else 'en')
            self.get_logger().info('Movement not understood, nothing sent: "%s"' % text)
            self._publish_interaction_event(
                request_id, 'aletta_stt', 'skill_request', 'not_understood', text)
            self._publish_vlm_reply(language, unclear_movement_phrase(language))
            return
        parts = [self.state_block(system=asks_about_system(text), text=text)]
        if language in LANGUAGE_NAMES:
            name = LANGUAGE_NAMES[language]
            parts.append(
                'LATEST USER TURN LANGUAGE: {0} ({1}). Reply in {0} for this '
                'turn, unless the user explicitly asks for another '
                'language.'.format(name, language))
        parts.append('User: ' + text)
        self.prompt_pub.publish(String(data='\n\n'.join(parts)))

    def _publish_interaction_event(
            self, request_id, source, event_type, status, content, image_header=None):
        if self.interaction_pub is None:
            return
        event = InteractionEvent()
        event.header.stamp = self.get_clock().now().to_msg()
        if image_header is not None:
            event.image_header = image_header
        event.request_id = request_id
        event.source = source
        event.event_type = event_type
        event.status = status
        event.content = content
        self.interaction_pub.publish(event)


class _RosPorts:
    """The ROS side of voice_actions.Ports, for one RobotStateNode."""

    def __init__(self, node):
        self.node = node

    def now(self):
        return time.monotonic()

    def reply(self, language, text):
        self.node._publish_vlm_reply(language, text)

    def event(self, request_id, source, event_type, status, content, image_header=None):
        self.node._publish_interaction_event(
            request_id, source, event_type, status, content, image_header)

    def handoff(self, active):
        self.node.vlm_handoff_pub.publish(Bool(data=active))

    def prompt(self, text):
        self.node.prompt_pub.publish(String(data=text))

    def robot_state(self):
        return self.node.state_block()

    def is_aletta_mode(self):
        return self.node.assistant_mode == 'aletta'

    def describe_ready(self):
        return self.node.vlm_describe_client.service_is_ready()

    def describe(self, question, request_id):
        return self.node.vlm_describe_client.call_async(VLMDescribe.Request(
            question=question, with_objects=False, request_id=request_id))

    def approach_server_ready(self):
        return self.node.approach_client.wait_for_server(timeout_sec=2.0)

    def send_approach(self, request_id, target, question, dry_run):
        goal = ApproachObject.Goal(request_id=request_id, target=target, question=question)
        goal.dry_run = bool(dry_run)
        return self.node.approach_client.send_goal_async(goal)

    def skill(self, payload):
        self.node.skill_pub.publish(String(data=json.dumps(payload)))

    def log_info(self, message):
        self.node.get_logger().info(message)

    def log_warn(self, message):
        self.node.get_logger().warn(message)

    def log_error(self, message):
        self.node.get_logger().error(message)

    def log_debug(self, message):
        self.node.get_logger().debug(message)


def main(args=None):
    rclpy.init(args=args)
    node = RobotStateNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._samples.destroy()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
