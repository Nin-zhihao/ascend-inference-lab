"""Stage approved UTF-8 source edits without touching the baseline or invoking Git."""

import difflib
import hashlib
from dataclasses import dataclass
from pathlib import Path
import re
import shutil

from .contracts import ContractError, canonical_digest, validate_candidate, validate_protected_hashes
from .evidence import EvidenceBundle


def snapshot(root: Path) -> dict[str, str]:
    root = root.resolve(strict=True)
    result = {}
    for path in root.rglob("*"):
        name = path.relative_to(root)
        if ".git" in name.parts:
            continue
        if path.is_symlink() or path.resolve() != path or not (path.is_dir() or path.is_file()):
            raise ContractError(f"unsupported source entry: {name}")
        if path.is_file():
            result[name.as_posix()] = EvidenceBundle.digest(path)
    return result


@dataclass(frozen=True)
class CandidateSpace:
    baseline: Path
    source: Path
    patch: Path
    baseline_sha: str
    source_sha: str
    patch_sha: str

    def verify(self) -> None:
        if (canonical_digest(snapshot(self.baseline)) != self.baseline_sha
                or canonical_digest(snapshot(self.source)) != self.source_sha
                or EvidenceBundle.digest(self.patch) != self.patch_sha):
            raise ContractError("baseline, candidate or patch drifted")

    def rollback(self) -> Path:
        if canonical_digest(snapshot(self.baseline)) != self.baseline_sha:
            raise ContractError("baseline changed; manual recovery required")
        return self.baseline


def stage_candidate(baseline: Path, scratch: Path, plan: dict, allowed: list[str],
                    replacements: dict[str, str], frozen: dict[str, str]) -> CandidateSpace:
    """Only existing regular files of a trusted, dedicated source tree are editable."""
    baseline = baseline.resolve(strict=True)
    scratch = scratch.resolve()
    validate_candidate(plan, allowed)
    if (scratch.is_relative_to(baseline) or len(plan["files"]) != len(replacements)
            or set(plan["files"]) != set(replacements) or not frozen):
        raise ContractError("invalid scratch layout or unregistered edits")
    validate_protected_hashes(frozen, snapshot(baseline))
    edits = {}
    diff = []
    for name, new in sorted(replacements.items()):
        if (name not in frozen or not re.fullmatch(r"[A-Za-z0-9_./+-]+", name)
                or not isinstance(new, str) or "\0" in new):
            raise ContractError("only registered text sources may be changed")
        old = (baseline / name).read_bytes().decode("utf-8")
        if old == new or "\0" in old:
            raise ContractError("empty or binary change")
        edits[name] = new.encode("utf-8")
        for line in difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"a/{name}", f"b/{name}"):
            diff.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    source, patch = scratch / "src", scratch / "patch.diff"
    scratch.mkdir(parents=True, exist_ok=False)
    shutil.copytree(baseline, source, symlinks=True, ignore=shutil.ignore_patterns(".git"))
    validate_protected_hashes(frozen, snapshot(source))
    expected = dict(frozen)
    for name, data in edits.items():
        (source / name).write_bytes(data)
        expected[name] = hashlib.sha256(data).hexdigest()
    with patch.open("xb") as stream:
        stream.write("".join(diff).encode("utf-8"))
    space = CandidateSpace(baseline, source, patch, canonical_digest(frozen), canonical_digest(expected),
                           EvidenceBundle.digest(patch))
    space.verify()
    return space
