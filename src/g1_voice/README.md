# g1_voice

ROS 2 package for spoken conversation on the **Unitree G1** humanoid, with and
without internet:

| Robot state | Who answers | Runs on |
|-------------|-------------|---------|
| **Online**, after **F1** (or the cockpit) chose it | The **official Unitree GPT** (`chat_go`): its ASR, cloud LLM, male English voice and gestures | The robot's own computer; the Jetson pipeline idles and its LLM is unloaded |
| **After every start**, online or offline (`online_default: aletta`) | **Aletta**: wake word, Whisper, Ollama llama3.2, Piper (English and Polish, female voices) | The Jetson Orin NX, fully offline |

`assistant_mode_node` decides between the two, `wake_word_node` -> `stt_node` ->
`robot_state_node` -> `llm_node` (from [bob_llm](../bob_llm)) -> `tts_node` form
Aletta's pipeline. Target: ROS 2 Foxy on the G1's Jetson (Ubuntu 20.04,
CycloneDDS); the simulation launch also runs on Humble.

The repository [README](../../README.md) explains the design, measurements and
operations. This file is the package reference.

## Launch

```bash
ros2 launch g1_voice voice_real.launch.py [log_level:=DEBUG]   # G1 (Jetson)
ros2 launch g1_voice voice_sim.launch.py  [log_level:=DEBUG]   # dev machine
```

| Launch file | Config | Nodes |
|-------------|--------|-------|
| `voice_real.launch.py` | `config/voice_params_real.yaml` | wake_word, stt, robot_state, llm (bob_llm), tts, button_trigger, assistant_mode, conversation_store, unitree_gpt_observation |
| `voice_sim.launch.py` | `config/voice_params.yaml` | wake_word, stt, robot_state, llm (bob_llm), tts, button_trigger, conversation_store (local mic, CPU Whisper, local playback; no Unitree GPT observer) |

On the robot, `unitree_converse.service` runs the real launch file.

## Nodes

### assistant_mode_node: Unitree GPT or Aletta
Switches the robot service `chat_go` with the robot_state service API
(`ServiceSwitch`, api 1001, sent as plain ROS messages) and publishes who
answers. F1 (online) toggles Unitree GPT / Aletta with spoken progress;
Ollama's model is unloaded while Unitree answers (frees 2.2 GB) and loaded
again for Aletta (~5 s). Decision logic: `logic.AssistantArbiter` (unit-tested).
A successful switch response is treated as the best available state if
`/gpt_state` is missing or stale. An acknowledgement of the desired ON/OFF
state suppresses all redundant retries, preventing sparse status messages
from causing repeated switch requests. A warning notes when ON was
acknowledged but `/gpt_state` is stale; that acknowledgement alone does not
confirm spoken GPT responses.

| | Topic | Type |
|---|---|---|
| pub | `/g1/voice/assistant_mode` (latched) | String: `unitree` / `aletta` |
| pub | `/g1/voice/assistant_online` (latched) | Bool: F1 switches (true) or is push-to-talk |
| pub | `/g1/voice/say_text`, `/g1/voice/session_request`, `/g1/voice/continuous_stop` | String, Bool, Bool |
| pub | `/api/robot_state/request` | unitree_api/Request |
| sub | `/public_network_status`, `/gpt_state` | String (robot) |
| sub | `/api/gpt/request` (logged: questions chat_go receives), `/api/robot_state/response` | unitree_api |
| sub | `/g1/voice/assistant_toggle`, `/g1/wake/session_state` | Bool, String |
| srv | `/g1/voice/use_aletta` (true = Aletta, false = Unitree GPT; the cockpit) | std_srvs/SetBool |

### unitree_gpt_observation_node: read-only advisory events

While `/g1/voice/assistant_mode` is `unitree`, republishes text from `/gpt_msg`
and text-bearing ASR events from `/audio_msg` as compact JSON on
`/g1/unitree_gpt/observation` (`std_msgs/String`). Audio-board playback-state
messages are ignored. Events carry a source, timestamp, sequence, and
`trust: untrusted_advisory`; speaker identity remains `unknown` because the
native message formats do not reliably distinguish user speech, GPT output,
or ASR of ambient/robot audio.
The same text is published as `InteractionEvent` on
`/g1/interaction/events`; its `request_id` is intentionally empty and its
timestamp is the only supported correlation for native GPT events.

This node is read-only: it does not persist observations, issue action goals,
or publish motion commands. Its text is not a structured camera detection and
contains no verified position. For navigation, use `/vlm/query` with aligned
depth and TF through the existing `ApproachObject` action. Consumers must not
interpret these advisory strings as commands or physical-world measurements.
The observation topic contains conversational text and should stay on the
trusted robot ROS domain.

Aletta VLM and approach requests receive a ROS-generated request ID. It is
propagated through the VLM service/action interfaces and published with the
spoken request, VLM result, approach observations, and final action result on
`/g1/interaction/events`. `image_header` identifies the image used for a VLM
result; the event header is its ROS publication time.

### conversation_store_node: bounded local history

Stores text events from Unitree GPT (`/gpt_msg`), Aletta speech recognition
(`/g1/stt/transcript`) and Aletta LLM replies (`/llm_response`) in a local
[TinyDB](https://tinydb.readthedocs.io) document database (one JSON file), regardless of the active assistant. Unitree messages retain
the raw stream and use `speaker: unknown`, since `/gpt_msg`'s role/turn format
is undocumented. No audio or ROS logs are persisted by this node.

The database defaults to
`~/.local/share/unitree_os/conversation_store/history.json`, with mode 0600
and a private 0700 parent directory. Every write goes to a temp file that is
fsynced and then renamed over the real one, so a power cut cannot leave a
half-written history; an unreadable file is kept as `history.json.corrupt-<time>`
and a new one is started (with a warning). The whole file is rewritten per event,
which is fine at the 500-record cap (it would not be for a large history). A
`history.sqlite3` from an earlier version is no longer read and can be deleted. It keeps at most 500 records, each capped
at 4000 characters, and prunes records older than 7 days. The recent 20 events
can be republished as JSON on `/g1/context/recent`, new events on
`/g1/context/event`, but only with `publish_topics: true` (default **false**).
DDS has no per-topic access control, so while on, every participant on the robot
network (including Unitree's own stack) can read the conversation; the node
warns at start-up. With the default, the text stays in the 0600 file.

This history is separate from rosbag2 and does not store the interaction
request IDs. Use `/g1/interaction/events` in an explicitly started test bag to
correlate ROS-owned VLM/action flows; native Unitree GPT remains timestamp-only.

### wake_word_node: "Aletta" and the conversation session
openWakeWord on every 80 ms frame of the G1 mic (UDP multicast), loudness
gate, echo guard (our TTS and the board's `play_state`), refractory period,
false-wake backoff; owns the session (`logic.Session`). Ignores the wake word
while Unitree GPT answers unless `takeover_from_unitree` is true.

| | Topic | Type |
|---|---|---|
| pub | `/g1/voice/trigger`, `/g1/voice/continuous_start`, `/g1/voice/continuous_stop`, `llm_reset` | Bool |
| pub | `/g1/wake/detected` | Float64 (wall time) |
| pub | `/g1/wake/session_state` (latched) | String: `open` / `closed` |
| sub | `/g1/stt/status`, `/g1/stt/transcript`, `llm_response`, `/g1/tts/status`, `/audio_msg` | String |
| sub | `/g1/voice/assistant_mode`, `/g1/voice/session_request`, `/g1/voice/continuous_stop` | String, Bool |

### stt_node: speech recognition
4 s ring buffer of the G1 mic; one worker thread, one turn per trigger.
Endpointing (`logic.Endpointer`), name cut at the pause after "Aletta",
faster-whisper `medium` (int8) with `small` for language ID, Polish/English
selection, no-speech/confidence/hallucination filters.

| | Topic | Type |
|---|---|---|
| pub | `/g1/stt/transcript` | String: `"[USER_LANGUAGE:en\|pl]\n<text>"` |
| pub | `/g1/stt/unsure` | String, as the transcript: what Whisper was unsure of, when a turn has nothing else; at most `max_unsure_replies` (3) in a row. Only to ask about, never to act on |
| pub | `/g1/voice/state` | String, latched JSON: see `voice_fsm.py` |
| pub | `/g1/stt/status` | String: `recording`, `transcribing`, `empty_turn`, `idle` |
| sub | `/g1/voice/trigger`, `/g1/voice/stop_recording`, `/g1/voice/continuous_start`, `/g1/voice/continuous_stop` | Bool |
| sub | `/g1/wake/detected`, `/g1/wake/session_state`, `/g1/voice/assistant_mode` | Float64, String |
| sub | `/g1/tts/status`, `llm_response`, `/audio_msg` | String |

### robot_state_node: prompt enrichment
Prepends a `[ROBOT STATE]` block (battery, orientation, motion mode, network,
local time in 24 h and 12 h form, uptime) and a reply-language instruction.
For questions about the software it adds the ROS graph, the assistant mode and
every parameter of the voice nodes whose name matches the question (all ~100
read via `list_parameters`/`get_parameters`, read-only). Loads the LLM at start.

| | Topic | Type |
|---|---|---|
| pub | `llm_prompt` | String; scene questions include the VLM camera analysis |
| pub | `/g1/robot_state` (every 30 s) | String |
| pub | `/g1/voice/vlm_handoff` | Bool: take (true) / give back (false) the model lease, see [below](#model-lease-handoff) |
| pub | `/g1/voice/vlm_reply` | String: spoken replies that are not LLM turns ("Stopping.", camera errors); read by tts_node |
| pub | `/skills/request` | String (JSON): walk / turn / stop for the skill server |
| pub | `/g1/interaction/events` | `unitree_os_interfaces/InteractionEvent` (optional, see below); carries user text |
| sub | `/g1/stt/transcript`, `/g1/stt/unsure`, `/g1/voice/assistant_mode`, `/g1/voice/vlm_handoff_status`, `/g1/tts/status`, `llm_response`, `/g1/voice/speak_scene_description`, `/skills/status`, `/g1/mission/state` (spoken unless `mission_announcements` is false) | String, Bool |
| sub | `/vlm/status` | `unitree_os_interfaces/VLMStatus` (optional) |
| client | `/vlm/describe` | `unitree_os_interfaces/VLMDescribe` (optional); scene questions are analyzed by the VLM before the LLM answers |
| action client | `/approach_object` | `unitree_os_interfaces/ApproachObject` (optional) |
| sub | `/lf/bmsstate`, `/odommodestate` | unitree_hg/BmsState, unitree_go/SportModeState |
| clients | `/<voice node>/list_parameters`, `/<voice node>/get_parameters` | rcl_interfaces |

The rows marked *optional* need `unitree_os_interfaces` (unitree_os `ros2_ws`).
Without it the node warns at start and runs without camera questions, approach
commands and interaction events; everything else works.

#### Spoken commands (Aletta mode only)

In Aletta mode some transcripts are handled here and never reach the LLM. They
are checked in this order; a match is spoken back and stops further routing.
Matching is deliberately strict because a match can move the robot.

| Transcript | Handled as | Notes |
|---|---|---|
| a bare stop ("stop", "please stop moving", "zatrzymaj się") | `stop` skill and cancel of any approach | Every word must be a stop word or filler; "why did you stop talking?" is ordinary chat. `movement_skills: false` skips the skill, the approach is still cancelled |
| walk / turn phrases ("walk forward two meters", "turn left", "step back", "walk left", "obróć się w lewo") | skill request on `/skills/request` | Parsed by `g1_navigation_ai` (skipped if it is not installed or `movement_skills` is false). Announced only once the skill server accepts; refusals (distance limit, safety) are spoken as one plain sentence ([`refusals.py`](g1_voice/refusals.py); the technical reason is in the log); a longer way back or sideways is cut to 0.5 m and announced as such; no reply in 3 s: "Movement is not available" |
| several of those in one sentence ("rotate 100 degrees to the right and move forward", "first step back, then turn around") | one `plan` skill request, up to 5 steps | All parts must be understood, otherwise nothing moves. Announced as a whole ("Turning right 100 degrees, then walking 1 meter forward."); if a step fails the rest is dropped and she says which step and why; "stop" ends all of it |
| "find a person / znajdź osobę", "start the mission find person" | `/skills/request` `start_mission` | Any "find X" for which the robot has a mission `find_X`. It starts by itself once READY, within 8 s, else she says what is missing. Needs Autonomous Mode. Not behind `approach_dry_run`; "find X" without a mission is |
| "go to / approach / podejdź do / idź do ..." plus an object | `/approach_object` goal | Needs a preposition for go/walk/move ("go ahead", "walk me through" are chat). `approach_dry_run` (default **true**) plans without moving. Needs the separate approach launch below |
| speech Whisper was unsure of (`/g1/stt/unsure`) | a question | A movement command: "Did you say: move forward? Please answer yes or no."; the robot moves only after a clearly heard yes within 30 s. An unsure stop stops at once. Anything else: "Please say that again." |
| scene questions ("what do you see", "co widzisz") | camera question: VLM describes, then the LLM answers from that description | Needs the VLM node; see the model lease below |
| any other short sentence that starts like a movement ("move across", "come back", "turn laughed") | spoken hint, no movement | "I did not understand that movement. You can say turn left, or step back, for example." Idioms ("go on", "turn the volume down") are chat. Needs `movement_skills` and `g1_navigation_ai` |

#### Model lease (handoff)

The Jetson cannot hold the LLM and the VLM at once. A camera question or an
approach goal therefore takes a *lease*: the LLM is unloaded, the VLM runs, and
the LLM is reloaded afterwards. `VisionOrchestrator` in
[`voice_actions.py`](g1_voice/voice_actions.py) allows **one holder at a time**:
a scene question during an approach (or the reverse) is refused with a spoken
"busy" reply and a `rejected_busy` interaction event. Protocol between the
nodes:

| Topic | Type | From -> to | Meaning |
|---|---|---|---|
| `/g1/voice/vlm_handoff` | Bool | robot_state -> assistant_mode | `true`: unload the LLM; `false`: reload it once the VLM has let go. Ignored outside Aletta mode |
| `/g1/voice/vlm_handoff_status` (latched) | String | assistant_mode -> robot_state | `idle` at start; then `ready` (LLM unloaded, VLM may load), `released` (LLM reloaded), or a failure: `unload_failed`, `load_failed`, `release_failed` (VLM did not unload within 90 s), `rejected` (not in Aletta mode) |
| `/g1/vlm/handoff_status` | String | VLM node -> assistant_mode | `released` once the VLM has unloaded its model; assistant_mode waits for it before reloading the LLM |
| `/vlm/status` | VLMStatus | VLM node -> robot_state | `paused` is false once the VLM model is loaded; the describe call waits for it |

Handoff requests are processed in order by `assistant_mode_node`; a request that
a newer one has replaced publishes no status. A camera question moves through
`idle -> handoff -> query -> releasing -> llm_answering -> idle` (after a spoken
error: `speaking -> releasing`), with a 120 s limit per phase and
`vlm_query_timeout_s` for `query`. The state machine is unit-tested without ROS
in [`test_voice_actions.py`](test/test_voice_actions.py).

Voice approach goals are sent to `/approach_object`, but `voice_real.launch.py`
does not start that action server. Start the separate
[`approach.launch.py`](../../../ros2_ws/src/g1_navigation_ai/launch/approach.launch.py)
launch after the VLM, depth, and base bringup are available. It defaults to
preview-only mode; the voice goal also defaults to `dry_run`.

### tts_node: speech output
Pending-turn FIFO, sentence streaming, persistent Piper process per voice
(`en_US-lessac-medium`, `pl_PL-gosia-medium`), playback through
`g1_audio_worker.py` (separate process for Unitree AudioHub `PlayStream`). A whole reply is one
AudioHub stream, each sentence one `PlayStream` call (call boundaries are audible
breaks; the old 1 s chunks made speech stutter), kept up to 1.5 s ahead of the speaker; it is stopped only after
the queued audio has played out (end of the reply, or nothing more arrived in
time), and only then is `/g1/tts/status` set to `idle`. Earlier each sentence
was its own stream, stopped the instant our clock said it was over, which cut
off sentence endings and made speech pause every few seconds.

| | Topic | Type |
|---|---|---|
| pub | `/g1/tts/status` | String: `speaking` / `idle` |
| pub | `/g1/voice/songs` | String (JSON, latched): the prepared songs and the one playing |
| sub | `/g1/voice/stop_song` | Bool |
| pub | `/g1/voice/trigger` (next turn in a session) | Bool |
| sub | `llm_stream`, `llm_response`, `/g1/stt/transcript`, `/g1/voice/say_text`, `/g1/voice/play_song`, `/g1/voice/vlm_reply` | String |
| sub | `/g1/voice/speak_enable`, `/g1/voice/continuous_start`, `/g1/voice/continuous_stop`, `/g1/wake/session_state` | Bool, String |

Songs are WAV files in `g1_voice/songs/`, sung by the same Piper voices and made
ahead of time from the score beside them: `python3 scripts/make_song.py <score>.json`
(needs onnx and librosa; the robot only plays the WAV). A recording of a person works
too: 16 kHz, mono, 16-bit. New songs appear after a restart of the service.

### button_trigger_node: wireless controller
| Button | Action |
|--------|--------|
| F1 | online: switch Unitree GPT <-> Aletta (`/g1/voice/assistant_toggle`); offline: hold to talk |
| F3 (labelled F2) | mute / unmute replies |
| START | end the conversation session |
| SELECT | speak `custom_say_text` |

Subscribes `/wirelesscontroller` (unitree_go) and `/g1/voice/assistant_online`.

## Parameters

Every parameter set on the robot is listed, with a comment, in
[`config/voice_params_real.yaml`](config/voice_params_real.yaml). Parameters
that run on their code defaults:

| Node | Parameter | Default | Meaning |
|------|-----------|---------|---------|
| stt_node | `initial_prompt_en` | robot/lab vocabulary | Whisper hint for English (words only) |
| stt_node | `initial_prompt_pl` | `""` | Whisper hint for Polish (off: did not help) |
| stt_node | `hotwords` | `""` | Whisper hotwords (off: hallucinated on silence) |
| stt_node | `reply_timeout_sec` | 60.0 | Give up waiting for a reply before re-listening |
| stt_node | `sample_rate` | 16000 | Mic sample rate (G1 mic) |
| stt_node | `vad_min_silence_ms` | 500 | Whisper VAD silence split |
| tts_node | `turn_timeout_sec` | 90.0 | Drop a pending turn that never got a reply |
| wake_word_node | `oww_melspec_model_path`, `oww_embedding_model_path` | `""` | openWakeWord feature models (`""` = bundled) |
| robot_state_node | `vlm_query_timeout_s` | 270.0 | Maximum wait for `/vlm/describe`; allows margin over VLM profiles with a 240 s HTTP timeout |
| robot_state_node | `movement_skills` | `true` | Send walk / turn / stop phrases to the skill server instead of the LLM (needs `g1_navigation_ai`) |
| robot_state_node | `approach_dry_run` | `true` | Voice approach goals only plan; set `false` to let the robot move (after testing `approach.launch.py`) |
| robot_state_node | `llm_warmup_url`, `llm_warmup_model` | Ollama `/api/generate`, `llama3.2` | LLM warm-up at start (`""` URL = off) |
| assistant_mode_node | `online_default` | `unitree` (robot config: `aletta`) | Who answers online until F1 or the cockpit chooses |
| assistant_mode_node | `gpt_service_name` | `chat_go` | Robot service of the Unitree GPT |
| assistant_mode_node | `check_interval_sec` | 2.0 | Decision tick |
| assistant_mode_node | `gpt_state_timeout_sec` | 12.0 | Treat `/gpt_state` as stale after this; successful acknowledgements suppress redundant retries |
| assistant_mode_node | `ollama_url`, `ollama_model` | Ollama `/api/generate`, `llama3.2` | Model loaded/unloaded with the mode |

`llm_node` parameters are documented in [bob_llm](../bob_llm/README.md); the
robot values (system prompt, model, `max_history_length: 1`) are in the same
YAML file.

## Tests

```bash
# From the outer unitree_os repository root, after both workspaces are built:
source scripts/environment/ros_distro.sh
source "$ROS_SETUP"
source ros2_ws/install/setup.bash
source unitree_conversional/install/setup.bash
cd unitree_conversional/src/g1_voice
python3 -m pytest -q --ignore=test/test_llm_pipeline.py   # unit tests + flake8 + pep257
python3 -m pytest -q test/test_llm_pipeline.py            # needs Ollama and Piper
```

Unit tests cover the ROS-free logic in `logic.py` (endpointing, name cut,
filters, language choice, echo guard, session, assistant arbiter, parameter
matching) and the STT ring buffer, TTS turn queue and wake-word wrapper with
ROS stubbed out, using timings and scores recorded on the robot.

## Dependencies

ROS: `rclpy`, `std_msgs`, `rcl_interfaces`, `bob_llm`, `unitree_go`,
`unitree_hg`, `unitree_api` (from unitree_ros2). Optional:
`unitree_os_interfaces` (unitree_os `ros2_ws`) enables camera questions, approach
commands and `/g1/interaction/events`; without it `robot_state_node` and
`unitree_gpt_observation_node` log a warning and run without those features
(walk/turn/stop skills, battery/IMU context and the LLM path are unaffected).
`g1_navigation_ai` is optional in the same way. Python: `faster-whisper`
(CTranslate2 built with CUDA on the Jetson), `openwakeword`, `numpy`, `scipy`, `tinydb` (4.x),
`sounddevice`; `unitree_sdk2py` in `g1_audio_worker.py`. External: Ollama with
`llama3.2`, the Piper binary and voices. `setup.sh` in the repository root
installs all of them.
