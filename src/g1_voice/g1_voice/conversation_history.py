"""Private, bounded TinyDB (JSON document) storage for ROS conversation text events."""

from datetime import datetime, timedelta, timezone
import json
import os
import tempfile
import threading

from tinydb import TinyDB
from tinydb.storages import Storage


class AtomicJSONStorage(Storage):
    """
    TinyDB storage that never leaves a half-written file behind.

    TinyDB's own JSONStorage truncates and rewrites the file in place, so a
    power cut mid-write (the robot is power-cycled) would corrupt the whole
    history. Here every write goes to a private temp file in the same
    directory, is fsynced, then replaces the real file in one step. The file
    is created and kept at mode 0600.
    """

    def __init__(self, path):
        self.path = path
        if not os.path.exists(path):
            self.write({})
        os.chmod(path, 0o600)

    def read(self):
        with open(self.path, encoding='utf-8') as handle:
            text = handle.read()
        return json.loads(text) if text.strip() else None

    def write(self, data):
        directory = os.path.dirname(self.path)
        handle, temp_path = tempfile.mkstemp(dir=directory, prefix='.history-')  # 0600
        try:
            with os.fdopen(handle, 'w', encoding='utf-8') as out:
                json.dump(data, out, ensure_ascii=False, separators=(',', ':'))
                out.flush()
                os.fsync(out.fileno())
            os.replace(temp_path, self.path)
        except BaseException:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            raise

    def close(self):
        pass


def _parse_timestamp(value):
    """Return an aware datetime for an ISO-8601 'Z' timestamp, or None if it is not one."""
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(timezone.utc)
    except (AttributeError, ValueError):
        return None


class ConversationHistory:
    """Persist local events and return JSON-safe records."""

    def __init__(self, path, max_records=500, retention_days=7,
                 max_content_chars=4000):
        if max_records < 1:
            raise ValueError('max_records must be at least 1')
        if retention_days < 0:
            raise ValueError('retention_days cannot be negative')
        if max_content_chars < 1:
            raise ValueError('max_content_chars must be at least 1')

        self.path = os.path.abspath(os.path.expanduser(path))
        self.max_records = max_records
        self.retention_days = retention_days
        self.max_content_chars = max_content_chars
        self.recovered_from = None   # set to the backup path if the file was unreadable
        self._lock = threading.Lock()

        parent = os.path.dirname(self.path)
        os.makedirs(parent, mode=0o700, exist_ok=True)
        os.chmod(parent, 0o700)
        self._open()

    def _open(self):
        try:
            self._db = TinyDB(self.path, storage=AtomicJSONStorage)
            self._events = self._db.table('conversation_events')
            self._events.all()   # parse now, so a corrupt file fails here
        except ValueError:
            # Unreadable JSON: keep it for inspection and start a fresh history.
            backup = '%s.corrupt-%d' % (self.path, int(datetime.now().timestamp()))
            os.replace(self.path, backup)
            os.chmod(backup, 0o600)
            self.recovered_from = backup
            self._db = TinyDB(self.path, storage=AtomicJSONStorage)
            self._events = self._db.table('conversation_events')

    def add(self, timestamp, source, speaker, assistant_mode, content):
        """Store one text event, bounding size, age, and total record count."""
        text = (content or '').strip()
        if not text:
            return None
        if len(text) > self.max_content_chars:
            text = text[:self.max_content_chars] + ' [truncated]'

        with self._lock:
            event_id = self._events.insert({
                'timestamp': timestamp,
                'source': source,
                'speaker': speaker,
                'assistant_mode': assistant_mode,
                'content': text,
            })
            self._prune()
        return {
            'id': event_id,
            'timestamp': timestamp,
            'source': source,
            'speaker': speaker,
            'assistant_mode': assistant_mode,
            'content': text,
        }

    def _prune(self):
        """Drop records past the retention age or beyond the newest max_records (one write)."""
        documents = self._events.all()      # insertion order == id order
        doomed = {d.doc_id for d in documents[:-self.max_records]}
        if self.retention_days:
            cutoff = datetime.now(timezone.utc) - timedelta(days=self.retention_days)
            for document in documents:
                parsed = _parse_timestamp(document['timestamp'])
                if parsed is not None and parsed < cutoff:
                    doomed.add(document.doc_id)
        if doomed:
            self._events.remove(doc_ids=sorted(doomed))

    def recent(self, limit=20):
        """Return the newest records in chronological order."""
        if limit < 1:
            raise ValueError('limit must be at least 1')
        with self._lock:
            documents = self._events.all()[-limit:]
        return [
            {
                'id': document.doc_id,
                'timestamp': document['timestamp'],
                'source': document['source'],
                'speaker': document['speaker'],
                'assistant_mode': document['assistant_mode'],
                'content': document['content'],
            }
            for document in documents
        ]

    def recent_json(self, limit=20):
        """Return a compact JSON snapshot for a std_msgs/String topic."""
        return json.dumps(
            self.recent(limit), ensure_ascii=False, separators=(',', ':'))

    def close(self):
        with self._lock:
            self._db.close()
