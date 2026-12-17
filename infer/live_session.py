"""Local, bounded, asynchronous recording of the same packets sent to live inference."""
import json
import os
from pathlib import Path
from queue import Queue, Full
import sys
import threading
import time


class Session:
    def __init__(self, root):
        self.path = Path(root).expanduser() / time.strftime("%Y%m%d-%H%M%S-{}".format(os.getpid()))
        self.path.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.fp = (self.path / "session.jsonl").open("x", encoding="utf-8")
        if os.name == "posix":
            import fcntl
            fcntl.flock(self.fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tmp = self.path.parent / (".current-%s" % os.getpid())
        tmp.write_text(str(self.path.resolve()), encoding="utf8")
        tmp.replace(self.path.parent / "current.txt")
        self.queue = Queue(maxsize=2048)
        self.drops = 0
        self.closed = False
        self.failed = False
        self.thread = threading.Thread(target=self.write, daemon=True)
        self.thread.start()

    def add(self, event, fields, data=None):
        if self.closed or self.failed:
            return
        try:
            self.queue.put_nowait((event, fields, data))
        except Full:
            self.drops += 1

    def frame(self, frame):
        self.add("packet", dict(host_ms=time.monotonic_ns()//1000000,
                                unix_ms=time.time_ns()//1000000,
                                device_ms=int(frame.ts_ms), kind=int(frame.kind),
                                count=int(frame.count)), frame.data)

    def write(self):
        try:
            with self.fp as f:
                last = time.monotonic()
                while True:
                    item = self.queue.get()
                    if item is None:
                        break
                    event, fields, data = item
                    row = dict(fields, event=event)
                    if data is not None:
                        row["samples"] = data[:, :fields["count"]].T.astype("int16").tolist()
                    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                    if event in ("trial_started", "mode", "gesture", "stream") or time.monotonic()-last > 0.1:
                        f.flush()
                        last = time.monotonic()
                f.write(json.dumps(dict(event="end", dropped=self.drops))+"\n")
        except Exception as exc:
            self.failed = True
            print("Recording failed:", exc, file=sys.stderr, flush=True)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.queue.put(None, timeout=2)
        except Full:
            self.failed = True
        self.thread.join(timeout=5)
        if self.failed or self.thread.is_alive() or self.drops:
            print("Recording incomplete, dropped:", self.drops, file=sys.stderr)
