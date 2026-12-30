"""Evidence-linked, conservative diagnostic hypotheses for Ascend profiling."""

from __future__ import annotations

import math
from typing import Any

from .contracts import ContractError


RULES = (
    ("graph-fallback", "graph_fallback_count", lambda value: value > 0,
     "检查不支持算子和动态 shape 是否触发 graph fallback。"),
    ("host-npu-sync", "host_wait_fraction", lambda value: value >= 0.15,
     "检查同步点、ACL 调用边界和 host launch 间隙。"),
    ("metadata-transfer", "metadata_transfer_bytes", lambda value: value > 0,
     "核对 metadata 搬运是否可合并或留在设备侧。"),
    ("moe-routing", "moe_route_imbalance", lambda value: value >= 1.5,
     "检查路由负载偏斜及专家 dispatch/合并路径。"),
    ("gemm-utilization", "cube_utilization", lambda value: value < 0.5,
     "确认 GEMM shape、tiling 与实际 Cube 利用率。"),
    ("attention-kv", "kv_bandwidth_utilization", lambda value: value < 0.5,
     "检查 KV 访问合并、布局、块大小和带宽瓶颈。"),
    ("mte-vector-cube", "pipeline_idle_fraction", lambda value: value >= 0.2,
     "检查 MTE、Vector、Cube 阶段间的流水空泡和同步依赖。"),
    ("memory-pressure", "memory_pressure_bytes", lambda value: value > 0,
     "核对峰值显存、临时 buffer 和可复用 workspace。"),
)


# Relative triage priors (1-3): potential impact, investigation cost, regression risk.
# These are not measurements or promotion thresholds.
TRIAGE = {
    "graph-fallback": (3, 1, 2), "host-npu-sync": (3, 1, 1), "metadata-transfer": (2, 1, 1),
    "moe-routing": (2, 3, 3), "gemm-utilization": (3, 3, 2), "attention-kv": (2, 3, 3),
    "mte-vector-cube": (2, 2, 2), "memory-pressure": (2, 2, 1),
}


def _valid(key: str, value: Any) -> bool:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return False
    if key.endswith(("_fraction", "_utilization")):
        return value <= 1
    if key.endswith(("_bytes", "_count")):
        return type(value) is int
    return True


def diagnose(observations: dict[str, Any], evidence_ref: str, *, run_id: str | None = None,
             phase: str | None = None, counter_refs: dict[str, str] | None = None) -> dict[str, Any]:
    if not evidence_ref.strip():
        raise ContractError("diagnosis requires an evidence reference")
    findings = []
    missing = []
    invalid = []
    linked = bool(run_id and phase)
    for topic, key, predicate, suggestion in RULES:
        if key not in observations or observations[key] is None:
            missing.append(key)
        elif not _valid(key, observations[key]):
            invalid.append(key)
        elif predicate(observations[key]):
            reference = (counter_refs or {}).get(key)
            impact, cost, risk = TRIAGE[topic]
            confidence = 2 if linked and reference else 1
            findings.append({
                "topic": topic,
                "run_id": run_id, "phase": phase, "counter": key, "value": observations[key],
                "hypothesis": f"观测 {key}={observations[key]} 可能限制推理性能。",
                "suggestion": suggestion,
                "evidence_refs": [evidence_ref, reference] if reference else [evidence_ref],
                "confidence": "phase-linked" if confidence == 2 else "needs-validation",
                "priority": dict(impact=impact, cost=cost, risk=risk, score=impact * confidence - cost - risk),
                "architecture_validation": "910B4 runtime evidence required",
            })
    findings.sort(key=lambda item: (-item["priority"]["score"], item["topic"]))
    incomplete = missing or invalid or not linked or any(row["confidence"] == "needs-validation" for row in findings)
    return {"findings": findings, "missing_observations": missing, "invalid_observations": invalid,
            "next_action": "collect-observations" if incomplete else "validate-hypotheses"}
