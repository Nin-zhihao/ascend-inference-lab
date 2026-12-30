# Ordinary W4A8 preflight — 2026-11-18

Historical record before the user supplied `output-v3`. For the new
checkpoint and native/stock evidence, see `W4A8-V3.md`.

Task 2.1 remains open. The fixed vLLM-Ascend checkout references the ordinary
`Eco-Tech/Qwen3.6-35B-A3B-w4a8` checkpoint in its A3 CI file. The ModelScope
repo-file API for that exact model returned HTTP 404. Matching API requests
for `-w8a8` and `-w4a8-MXFP` both returned 200. MXFP is excluded for the
910B/arch22 experiment. The other publicly visible 35B `QQQ-W4A8` artifact
declares `quant_method=qqq`, `checkpoint_format=qqq` with GPTQModel 7.3.4;
it is not an ordinary native Ascend checkpoint. The public W8 metadata does not declare an upstream
commit, so compatibility by model name does not establish shared provenance.

The official BF16 ModelScope repo resolves to git commit
`25cd4a498764f5a7f9b6142cc033259cfaaef3fd` on 2026-11-18. Its public file
manifest contains 26 safetensors files totaling 66.97 GiB. This is a pinned
candidate BF16 input, not a claim that the installed W8 producer used that
commit. The host has ~361 GiB free on the filesystem, ~73 GiB idle available
RAM, no swap, and one 64 GiB card. A recipe that loads the full BF16 model on
device cannot fit. The file total alone also leaves little host headroom for
a CPU whole-model path, calibration activations and export. Start the
generation run only after validating a bounded loader and calibration recipe
for the 35B layout against the pinned ModelSlim revision; the 950 MXFP recipe
and the 397B ordinary recipe do not establish that bound.

No weight download, quantization or installed-model conversion was run.
Tasks 2.2, 2.3 and 3.4 are `NOT_RUN` pending a real ordinary checkpoint or a
bounded quantization recipe. This does not stop the W8 experiments.

Inputs: `bf16-modelscope-files.json`, `bf16-modelscope-revisions.json`,
`w8-modelscope-summary.json`, `host-preflight.json`. Upstream pointers and the
scheme/kernel review are in `../OPTIMIZATION-PLAN-20261117.md`.
