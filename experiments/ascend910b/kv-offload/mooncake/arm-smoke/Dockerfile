FROM quay.io/ascend/vllm-ascend:v0.30.0
COPY mooncake_transfer_engine_npu-0.3.14.post1-cp312-cp312-manylinux_2_35_aarch64.whl /tmp/
RUN cd /tmp && echo "ca215180db3174742d7737a5b75cafecf195671236f72a8f00049a89c3c9e15b  mooncake_transfer_engine_npu-0.3.14.post1-cp312-cp312-manylinux_2_35_aarch64.whl" | sha256sum -c - && python3 -m pip install --no-deps --no-index /tmp/mooncake_transfer_engine_npu-0.3.14.post1*.whl
COPY patches/19472.diff /tmp/
RUN cd /vllm-workspace/vllm-ascend && patch --fuzz=0 -p1 < /tmp/19472.diff && python3 -m py_compile vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py
