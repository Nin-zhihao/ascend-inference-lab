#!/bin/bash
set -eo pipefail
source /evidence/ascend-env.sh
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cd /evidence
for concurrency in 1 4 8; do
  case $concurrency in
    1) prompts=16 ;;
    4) prompts=32 ;;
    8) prompts=64 ;;
  esac
  timeout 480 vllm bench serve --backend openai --base-url http://127.0.0.1:18440 \
    --endpoint /v1/completions --model Qwen4-35B-A3B --tokenizer /model --tokenizer-mode qwen4 --trust-remote-code \
    --dataset-name random --random-input-len 256 --random-output-len 128 --random-range-ratio 0 \
    --num-prompts "$prompts" --num-warmups 4 --max-concurrency "$concurrency" --request-rate inf \
    --seed 42 --ignore-eos --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --save-result --save-detailed --result-dir /evidence --result-filename "c${concurrency}.json" \
    2>&1 | tee "bench-c${concurrency}.log"
done
