# W8 #55217 implementation evidence

## Current run

2026-12-09 preflight found an idle NPU and no running service. The original SGLang image and W8 checkpoint are unchanged. All ten shard SHA-256 values and config/index hashes match `round2/baseline-manifest.json`; rehashed values are in `preflight/checkpoint.sha256`.

`audit_checkpoint.py` reads only safetensors headers and offset payloads. It validated 40 layers × 256 experts × 9 tensors and found all weight offsets zero. The original runtime hook omitted offset from its field allowlist; the pinned scheme creates and preserves it. New B0 observation includes offset and stride.

B0 image: `sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802`. Built from the pinned base with only the GDN statefix file via `Dockerfile.b0`. The exact imported patch hash was `2f97b9bdb094980024ed3acf3783a8a11168e87511e32d4e0939c46c6823c85a`. No candidate image exists yet.

`preflight/bounded-memory-probe.txt` records arch 2201 and a successful 64 MiB pinned allocation. Container memlock defaults differ from host limits; model runs explicitly set unlimited memlock. Admission requires 48 GiB available RAM; model containers are capped at 48 GiB RAM with no additional swap, reserving the remaining physical memory for host services. This only bounds B0; the paging store/allocator needs its own accounting before candidate startup. A 38 GiB checkpoint plus another whole-copy store is not approved by this probe.

`run_b0.sh` is an isolated derivative of the existing B0 runner. It checks idle NPU/port/free RAM, binds weights read-only, writes logs/response/physical field evidence under `/home/labuser/workspace/strata-w8-55217`, and stops its own container in an EXIT trap. Stock and B0 are run sequentially; outputs are not paging evidence. Candidate source is cloned independently from the image at the pinned checkout. Initial GitHub fetch timed out; the PR patch endpoint remains reachable, but no unverified moving ref is substituted.

2026-12-10: [W8 V2 实测与未过门禁](V2-STATUS.md)。复核 B0 使用 `python audit_b0.py`；精度探针和延迟微基准分别存档。
