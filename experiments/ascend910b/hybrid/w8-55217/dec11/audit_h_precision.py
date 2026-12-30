"""Compare independent image generations and every unforced logits record for calibrated H."""

import argparse, hashlib, json
from pathlib import Path


def audit(reference, candidate):
    complete = json.loads((candidate / "g1-result.json").read_bytes())
    assert (
        complete["cases"] == 300
        and complete["image_count"] == 100
        and complete["steps"] == 9600
    )
    dirs = sorted((candidate / "g1").iterdir())
    assert len(dirs) == 300
    comparable = top = bad = nonfinite = same_text = same_image = 0
    worst = 0.0
    first_difference = None

    def load(p):
        return json.loads(p.read_bytes())

    for case in dirs:
        ref = reference / "g1" / case.name
        rows = [json.loads(s) for s in (case / "steps.jsonl").read_bytes().splitlines()]
        bs = [json.loads(s) for s in (ref / "steps.jsonl").read_bytes().splitlines()]
        assert [s["step"] for s in rows] == [s["step"] for s in bs] == list(range(32))
        for r, b in zip(rows, bs):
            assert r["forced"] == b["top"] and r["vocab"] == b["vocab"]
            comparable += 1
            top += r["top"] == b["top"]
            bad += r["bad_values"]
            nonfinite += not r["finite"]
            worst = max(worst, r["max_abs"])
        if case.name.startswith("image-"):
            a, b = [
                load(p / "free.json")["response"]["choices"][0]["message"]["content"]
                for p in (ref, case)
            ]
            same_image += a == b
            if a != b and first_difference is None:
                first_difference = case.name
        else:
            same_text += (
                load(ref / "response.json")["output_ids"]
                == load(case / "response.json")["output_ids"]
            )
    return dict(
        cases=300,
        steps=comparable,
        raw_top1_matches=top,
        bad_values=bad,
        nonfinite_steps=nonfinite,
        max_abs=worst,
        forced_text_sequences_exact=same_text,
        free_image_strings_exact=same_image,
        first_free_image_difference=first_difference,
        image=json.loads((candidate / "container.json").read_bytes())[0]["Image"],
        source_manifest_sha=hashlib.sha256(
            (candidate / "g1-source.sha256").read_bytes()
        ).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    a = parser.parse_args()
    print(json.dumps(audit(a.reference, a.candidate), indent=2))
