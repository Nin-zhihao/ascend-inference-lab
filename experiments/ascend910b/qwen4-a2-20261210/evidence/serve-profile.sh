#!/bin/bash
set -e
source /evidence/ascend-env.sh
export OMP_PROC_BIND=false OMP_NUM_THREADS=8 VLLM_USE_MODELSCOPE=false
export HCCL_OP_EXPANSION_MODE=AIV PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0 VLLM_ASCEND_ENABLE_FLASHCOMM1=0
export VLLM_ASCEND_ENABLE_FUSED_MC2=0 VLLM_ASCEND_APPLY_QUANT_FUSION=1
export VLLM_ASCEND_ENABLE_GBSA_NSHIFT_SAS_BASIC=1 VLLM_ASCEND_ENABLE_GBSA_CSA_SAS_BASIC=1
exec vllm serve /model --host 127.0.0.1 --port 18440 --tensor-parallel-size 1 \
 --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 8 --gpu-memory-utilization 0.94 \
 --served-model-name Qwen4-35B-A3B --trust-remote-code --async-scheduling --block-size 128 \
 --language-model-only --enable-expert-parallel --no-enable-prefix-caching --quantization ascend \
 --enforce-eager --engram-config.cpu_offload false \
 --profiler-config '{"profiler":"torch","torch_profiler_dir":"/evidence/profile","torch_profiler_with_stack":false,"ignore_frontend":true}' --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice --default-chat-template-kwargs '{"enable_thinking":false}'
