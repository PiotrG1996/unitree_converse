"""Relay Unitree GPT and audio-board text as advisory ROS observations."""

from datetime import datetime, timezone
import json


def parse_audio_asr(message):
    """Return a non-empty audio-board ASR transcript, ignoring playback state."""
    try:
        payload = json.loads(message)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or 'play_state' in payload:
        return None
    text = payload.get('text')
    return text.strip() if isinstance(text, str) and text.strip() else None


def encode_observation(sequence, source, content, timestamp=None):
    """Encode text as explicitly untrusted, non-actionable ROS event data."""
    event = {
        'timestamp': timestamp or datetime.now(timezone.utc).isoformat(
            timespec='milliseconds').replace('+00:00', 'Z'),
        'sequence': sequence,
        'source': source,
        'request_id': None,
        'correlation': 'timestamp_only',
        'speaker': 'unknown',
        'assistant_mode': 'unitree',
        'trust': 'untrusted_advisory',
        'content': content.strip(),
    }
    return json.dumps(event, ensure_ascii=False, separators=(',', ':'))
