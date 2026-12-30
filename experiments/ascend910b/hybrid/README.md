# Strata hybrid expert 验证记录 · 2026-12-07

OpenSpec `validate-strata-hybrid-experts-ascend910b` 完成 1/15。任务 1.3 的 81 个单层用例覆盖单行、C4/C8/C16 decode、MTP2 的 3 到 48 行、混合批、4096 行 prefill，以及 112/120 个唯一冷专家。调参、筛选和验收用不同种子，按 slot owner、原始 Top‑8、路由权重、token 行序、position 和 BF16 输入的逐字段哈希冻结。`python freeze_inputs.py --output <dir>` 校验并复现，参照文件见 `single-layer-freeze.json`。原 vLLM 的 112 槽、8 GiB KV、eager、相同调度短档仅用来归因，正式基线要按图和 MTP 模式重新测。

目标机 `x86-lab` 为 `910B4-1`、驱动 `26.0.rc1`、i9‑14900KF。探测时可用 RAM 58 GiB，SSH shell memlock 8,202,888 KiB，并记录了 CPU 标志和容器清单。探测前后 NPU 无运行进程，也无运行容器。脚本仅启动本次探测容器，结束后清理进程。实际 W4 六个分片共 25,050,302,192 字节，六分片和 13 个元数据文件均匹配 `weights.json` 的冻结哈希。目标权重 `W4A8_DYNAMIC` 包含 packed INT4、FP32 scale、offset 和 scale bias。原 vLLM 第 0 层实测每专家六个后处理字段共 1,609,728 字节。SGLang 须重新量取六字段的实际存储。

官方 `main-cann9.0.0-910b` 提供 amd64，固定 digest `sha256:c2df37b3d5223d7e015b13e769d3271622cfd0516aa57fd96db1ec1de722a2b5`，镜像标签 revision `172b1b4825ac9865076b78ef2c0daa66c7cc39dd`。其源码注册 Qwen3.5 MoE 架构与 `W4A8_DYNAMIC`，镜像构建使用 Python 3.11 的 SGLang NPU 扩展。四条 PR 的实际 head 见 `dependencies.json`，均与设计记录匹配。官方镜像从南京大学镜像拉取，已有部分层完成，复核时最大层收到约 379 MB，manifest 层大小约 3.84 GiB，目标机无法 `docker image inspect`。在本地已验证镜像源码及其制品标签。用已有 vLLM 容器直接载入该版本源码的试验停在缺失 `orjson`，该容器亦无 SGLang 的自定义 NPU 包。通用 SGLang 1.0 wheel 声明 PyTorch 2.14.1，与现有栈不同。任务 1.1 尚需在正式 SGLang 容器中复核依赖与 KT 回调，任务 1.2 尚需运行 B0。`b0_smoke.sh` 已准备，先跑全驻留 eager 单请求，成功后补齐全 logits、KV/GDN 及内存峰值采集，再确定 P 路径所用的实际 W4 契约。图和 MTP2 保留任务 3.2 的独立覆盖。

本轮在已缓存的 vLLM CANN 9.2.1 容器中验证 KT 0.7.2、Torch 2.10、torch-npu 2.10.0.post7、Triton Ascend 3.6.0.post2。x86 wheel 的 AVX2 扩展和 NPU host callback 同进程可用。RAWINT4 group‑32 选择器返回 `AVXVNNI256RawInt4_MOE`。KT 原生 RAWINT4 加载器用实际 `output-v3` 第 0 层复现找不到 `weight_packed`，单独调用其格式检查亦拒绝 `torch.int8`。ModelSlim 的 `group_size=0` 为 per-channel，KT RAWINT4 加载器则按输入维和 scale 列数推断 K 轴分组。两者的权重行序、scale 精度、offset、scale bias 和动态 INT8 必须逐项对账，再判定是否可做等价变换。

实际 KT 前向使用原量化机的同源 BF16 revision `1a5ae24e867f8d82388070d3f61590158a01d15c`，按固定哈希校验两分片后提取冷专家 130、200、80、238。NPU 输入及路由经过 D2H，真实 ACL 回调执行 `AVX2BF16_MOE`，加权结果回到 NPU。`int64` 的 physical→logical 映射成功，首轮 `int32` 映射在原生加载期间崩溃。下表为四个冷专家对同一行的加权贡献，分母为同源 BF16 权重下 FP32 计算参考的 L2 范数。结果只覆盖一条调参样本。

| 执行 | 最大绝对误差 | 相对 L2 |
|---|---:|---:|
| KT AVX2BF16 回调 | 6.52e-05 | 0.330% |
| 已有 vLLM 35B 原生 W4 算子 | 2.38e-03 | 19.44% |

第二行包含量化与底层执行精度的综合差异。KT 的等算术 W4、取消与重试、延迟及 C8/C16 的性能和显存仍未验证。当前的证据支持把 K 保留为可继续测的单层路线。下一次先在已拉齐的镜像上跑原生 B0，再按任务表用同权重、同路由验证 P 和 K。

原始证据见 `image-manifest.json`、`pull.txt`、`final-target-state.txt`、`kt-format.log`、`kt-bf16.log` 和 `kt-w4-compare.log`。远端工作目录为 `/home/labuser/workspace/strata-hybrid-20261207`。

2026-12-08：镜像已到位，见 [910B 实测、基线质量问题与下一步](ARCH22-RESULTS.md)。
