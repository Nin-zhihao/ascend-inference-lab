"""Generate an auditable fragment for fixed-depth target verify graph tests."""

import argparse
import json


def launch_plan(max_decode_batch, depth, max_batched_tokens, mode, draft_eager=False, cover_draft_decode=False):
    if max_decode_batch < 1 or depth < 0 or max_batched_tokens < 1:
        raise ValueError("positive batch/token limits and nonnegative MTP depth required")
    if mode not in {"NONE", "PIECEWISE", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE", "FULL"}:
        raise ValueError(f"invalid mode: {mode}")
    if not depth and draft_eager:
        raise ValueError("draft eager requires MTP")
    if cover_draft_decode and (not depth or draft_eager or mode == "NONE"):
        raise ValueError("draft decode coverage requires MTP with draft graph enabled")
    query_tokens = depth + 1
    largest = max_decode_batch * query_tokens
    if largest > max_batched_tokens:
        raise ValueError(f"target verify needs {largest} tokens; scheduler allows {max_batched_tokens}")
    coverage = [
        {"sequences": n, "query_tokens": query_tokens, "verify_tokens": n * query_tokens}
        for n in range(1, max_decode_batch + 1)
    ]
    compilation = {"cudagraph_mode": mode}
    draft_sizes = list(range(1, max_decode_batch + 1)) if cover_draft_decode else []
    if mode != "NONE":
        compilation.update(
            cudagraph_capture_sizes=sorted({row["verify_tokens"] for row in coverage}.union(draft_sizes)),
            max_cudagraph_capture_size=largest,
        )
    args = ["--max-num-seqs", str(max_decode_batch), "--max-num-batched-tokens", str(max_batched_tokens),
            "--compilation-config", json.dumps(compilation, separators=(",", ":"))]
    if mode == "NONE":
        args.append("--enforce-eager")
    else:
        args.append("--cudagraph-metrics")
    if depth:
        speculative = {"method": "mtp", "num_speculative_tokens": depth,
                       "disable_padded_drafter_batch": False, "enforce_eager": draft_eager or mode == "NONE"}
        args += ["--speculative-config", json.dumps(speculative, separators=(",", ":"))]
    return {"argv": args, "target_uniform_verify": coverage, "draft_decode_capture_targets": draft_sizes,
            "observed_capture_and_replay": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-decode-batch", type=int, required=True)
    parser.add_argument("--depth", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--max-batched-tokens", type=int, required=True)
    parser.add_argument("--mode", default="FULL_DECODE_ONLY")
    parser.add_argument("--draft-eager", action="store_true")
    parser.add_argument("--cover-draft-decode", action="store_true",
                        help="also request one-token draft decode buckets, without changing the target verify table")
    try:
        plan = launch_plan(**vars(parser.parse_args()))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
