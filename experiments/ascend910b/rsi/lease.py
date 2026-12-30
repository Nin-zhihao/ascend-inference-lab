"""Single-host, fail-closed device lease with no automatic stale-lock reclaim."""

from __future__ import annotations

import json
import os
import pathlib
import uuid


class LeaseBusy(RuntimeError):
    pass


class DeviceLease:
    def __init__(self, path: str | pathlib.Path, owner: str):
        self.path = pathlib.Path(path)
        self.owner = owner
        self.token = str(uuid.uuid4())
        self.acquired = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise LeaseBusy(f"device lease already exists: {self.path}") from exc
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"owner": self.owner, "token": self.token, "pid": os.getpid()}, stream)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.acquired = True

    def release(self) -> None:
        if not self.acquired:
            return
        current = json.loads(self.path.read_text(encoding="utf-8"))
        if current.get("token") != self.token:
            raise RuntimeError("lease ownership changed; refusing to remove it")
        self.path.unlink()
        self.acquired = False

    def __enter__(self) -> "DeviceLease":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.release()
