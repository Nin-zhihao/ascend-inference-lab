ARG BASE_REUSE
ARG BASE_CPU
ARG BASE_HOT
FROM ${BASE_CPU} AS cpu
FROM ${BASE_HOT} AS hot
FROM ${BASE_REUSE} AS pr
ARG OVERLAY_SHA
LABEL org.strata.experiment=combined-w8 org.strata.overlay=${OVERLAY_SHA}
COPY w8_paged_layer.py combined_forward.py /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/
COPY fused_page_in_w8.py /sgl-workspace/sglang/python/sglang/kernels/ops/moe/
COPY model_runner.py /sgl-workspace/sglang/python/sglang/srt/model_executor/
ENV STRATA_W8_GATHER_SMALL_PREFILL=1
FROM pr AS h1
COPY --from=cpu /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/strata_cpu/ /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/strata_cpu/
COPY --from=cpu /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/w8_joint_routes.py /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/
COPY --from=hot /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/hot_projection_w8.py /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/
COPY combined_h1.py /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/
ENV STRATA_W8_COMBINED_H1=1
