"""Read-only inventory. This file also runs standalone over a trusted stdin channel."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil


def inventory(root: Path) -> dict:
    plugins = root / ".cannbot/plugins"
    workflows = {}
    if plugins.is_dir():
        for path in sorted(plugins.glob("*/workflows/*.md")):
            if path.is_file() and path.resolve().is_relative_to(plugins.resolve()):
                workflows[path.relative_to(plugins).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "schema_version": 1, "provider": "cannbot", "state": "unavailable",
        "cli_present": shutil.which("cannbot") is not None,
        "python_present": importlib.util.find_spec("cannbot") is not None,
        "endpoint_hint": any(os.environ.get(name) for name in ("CANNBOT_ENDPOINT", "CANNBOT_URL")),
        "workflows": workflows, "detail": "inventory only; no approved workflow executor bound",
    }


if __name__ == "__main__":
    print(json.dumps({"home": inventory(Path.home()), "cwd": inventory(Path.cwd())}, indent=2))
