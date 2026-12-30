"""Use an independent B4 process to capture actual C8 prefetch and fallback."""
import json
import pathlib
import subprocess
import time
import urllib.request

ROOT = pathlib.Path("/home/armuser/strata-910b-poc-20261116")
CONTAINER = "strata-910b-e0-20261116"
ATTEMPT = "15"
PHASE = "e3-candidate-" + ATTEMPT


def docker(*args):
    subprocess.run(["sudo", "-n", "docker", *args], check=True)


docker("stop", "-t", "30", CONTAINER)
docker("start", CONTAINER)
subprocess.run(["python3", str(ROOT / "launch_candidate_remote.py"), ATTEMPT,
                "candidate", "prefetch", "128", "profile"], check=True)
for _ in range(150):
    try:
        with urllib.request.urlopen("http://127.0.0.1:18081/health", timeout=4) as response:
            if response.status == 200:
                break
    except OSError:
        time.sleep(3)
else:
    raise RuntimeError("isolated candidate did not become healthy")
subprocess.run(["python3", str(ROOT / "profile_probe.py"), PHASE, "c8"], check=True)
docker("exec", CONTAINER, "python3", "/experiment/profile_summarize.py",
       "/experiment/evidence/" + PHASE + "-profile", "/experiment/evidence/e4-prefetch-profile-c8-summary.json")
docker("exec", CONTAINER, "chmod", "a+r", "/experiment/evidence/e4-prefetch-profile-c8-summary.json")
print(json.dumps({"phase": PHASE, "policy": "prefetch", "slots": 128, "client_concurrency": 8}))
