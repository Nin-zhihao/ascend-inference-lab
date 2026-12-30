#!/bin/bash
set -e
source /evidence/ascend-env.sh
export OMP_PROC_BIND=false OMP_NUM_THREADS=8 VLLM_USE_MODELSCOPE=false
export HCCL_OP_EXPANSION_MODE=AIV PYTORCH_NPU_ALLOC_CONF=${ALLOC_CONF:-expandable_segments:True,pin_memory_expandable_segments:True}
export ASCEND_RT_VISIBLE_DEVICES=0 VLLM_ASCEND_ENABLE_FLASHCOMM1=0
export VLLM_ASCEND_ENABLE_FUSED_MC2=0 VLLM_ASCEND_APPLY_QUANT_FUSION=1
export VLLM_ASCEND_ENABLE_GBSA_NSHIFT_SAS_BASIC=1 VLLM_ASCEND_ENABLE_GBSA_CSA_SAS_BASIC=1
max_seqs=${MAX_SEQS:-1}
request_sizes=$(seq -s, 1 "$max_seqs")
mode_args=(--compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[$request_sizes]}" --cudagraph-metrics
           --speculative-config '{"method":"mtp","num_speculative_tokens":3}')
exec vllm serve /model --host 127.0.0.1 --port 18440 --tensor-parallel-size 1 \
 --max-model-len "${MAX_LEN:-135168}" --max-num-batched-tokens 4096 --enable-chunked-prefill --max-num-seqs "$max_seqs" --gpu-memory-utilization 0.94 \
 --served-model-name Qwen4-35B-A3B --trust-remote-code --async-scheduling --block-size 128 \
 --language-model-only --enable-expert-parallel --no-enable-prefix-caching --quantization ascend \
 "${mode_args[@]}" --engram-config.cpu_offload false \
 --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice --default-chat-template-kwargs '{"enable_thinking":false}'
