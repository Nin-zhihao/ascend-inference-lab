ARG BASE_IMAGE
FROM ${BASE_IMAGE} AS builder
COPY python/sglang/srt/hardware_backend/npu/moe/strata_cpu/w8_kernel.cc /tmp/w8_kernel.cc
RUN g++ -O3 -std=c++17 -fno-tree-vectorize -shared -fPIC -Wall -Wextra -Werror /tmp/w8_kernel.cc -o /tmp/w8_kernel.so && nm -D /tmp/w8_kernel.so | grep -w w8_grouped
FROM ${BASE_IMAGE}
ARG SOURCE_SHA
LABEL org.strata.source=${SOURCE_SHA} org.strata.backend="cpu_vnni_static_hot"
COPY python/ /sgl-workspace/sglang/python/
COPY --from=builder /tmp/w8_kernel.so /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/strata_cpu/w8_kernel.so
