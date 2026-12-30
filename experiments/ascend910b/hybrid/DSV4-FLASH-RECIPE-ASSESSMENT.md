# DeepSeek-V4-Flash 单卡 MoE offload：910B 复刻条件与 Qwen 可借鉴的机制

2026-12-08。调查对象是用户给出的 `guijianwei/cann-recipes-infer` **`70981151d27e0a2fc98aa8cf3430c3a113928248`**，下述数值按此版本；不是其他 fork 或后续模型的承诺。复核了 README、设计、使用指南、启动脚本、SGLang 流式补丁、llama.cpp 点积补丁和 Ascend C 转换实现。两台主机仅做只读 SSH 盘点，没有改镜像、下载权重、停服务或上板跑新实验。

## 这个案例证明了什么

作者报告：单卡 HBM 容不下 DeepSeek-V4-Flash 全部专家，但 64 GB NPU 配合大容量鲲鹏 DDR 可以服务整模。**A3 + 40 核鲲鹏**，32 CPU 线程，graph 开、MTP 关、单请求、预热，decode 指标为 token 间隔中位值折算：短 prompt 21.6–22.6 tok/s，8k/16k/32k 分别 19.8/19.3/19.2。**910B + K920** 报告的是可运行与 GPQA-Diamond（三轮均值 71.72%，thinking 关）。不能把 A3 的吞吐移到 910B，也不能据此认定 Qwen C4+ 比全驻留更快。启动器固定 `--max-running-requests 1`；设计提示增加并发会出现资源竞争和不稳定。27 tok/s 是模型推算上限，不是实测值。

## 按执行阶段看实现

| 环节 | 固定版本的实现 | 对我们的意义 |
|---|---|---|
| Decode 冷热分工 | 43 层，每层 256 个路由专家、每 token top-6、另有共享专家。NPU 做 attention、router、共享和默认 32 个常驻专家；其余 224 个的权重常驻主机 DDR，命中冷专家时 CPU 做 GEMV，回传激活贡献再合并。 | 解码缺失不要求 H2D 搬整份专家；对照的是搬激活及结果 + CPU 读 DDR 与计算，和当前搬权重后在 NPU 计算之间的成本差。 |
| CPU 算子 | llama.cpp/ggml 新增 MXFP4 × Q8_0 点积：每 32 个权重 16 字节码 + 1 字节指数 scale。权重从原生格式转 GGUF 需重排 nibble，逐元素可校验；激活在线量化。优化内核用 NEON 查表和 SDOT，另有标量回退，不能拿标量回退代表配方的鲲鹏性能。 | Qwen `output-v3` 是 ModelSlim W4A8，不是 MXFP4。现成 K 路的 AVX2 BF16 只能验证回调与调度，不能冒充 W4 等算术。 |
| 长 prefill | 默认流式门槛是本批/块 512 token。逐层把全部专家在 NPU 上计算，使用预分配的整层槽，不必把 43 层全驻留。`KT_MXFP4_GGUF_DEDUP=1` 与 CPU 复用同一组 mmap 文件页。`KT_MXFP4_DEPOOL=1` 省去主机完整 W8A8 专家池。 | 作者报告 4096 输入时约 137 s（原混合路径）→14 s（流式）；每请求扫描专家仍有约 15 s 固定开销，不宜套到短 prefill 或视为 decode 加速。 |
| 设备侧格式转换 | `mxfp4_fused_kernel.cpp` 解码 MXFP4，产生 INT8 与输出通道 scale；`mxfp4_fused_op.py` 再分块 `npu_format_cast(..., 29)` 获得 FRACTAL_NZ。指南以 `dav-c220` 构建 `libmxfp4fused.so`。源码没有用单个 MXFP4 原生矩阵乘取代 W8A8 专家。 | 910B 可处理该存储格式并转成整数专家；并不要求或证明其原生支持 MXFP4/MXFP8 矩阵乘。我们已有 W4 NZ 与原生 GMM，第一优先级不是移植此转换器。 |
| 热集合 | `sglang/0003` 在流式 prefill 的每层用 `bincount` 统计路由，选 top-32；depool 路径把刚转换的热行和 scale 拷入固定 resident 槽，同时更新逻辑 ID 映射及 CPU/NPU mask。可选只看 prompt 尾部。不是每 decode token 换入一组权重；跨层预测与 H2D 预取在该版属于后续方向。 | 先离线用 Qwen 实际路由估算按层命中率，再测收益。多个请求共用常驻槽时要解决快照、事件、取消/回滚及 mask 一致性，不能直接去掉 C1 限制。 |
| 图和异步 | KT 为 ACL host callback 配专用订阅/轮询线程。冷专家任务在侧流提交，与 NPU 常驻专家计算重叠，合并前等待。图开不等于 MTP 开。启动脚本的 profiling 开关可自动关闭图，须核对实际 replay。 | 分开测 CPU 专家执行耗时、可掩蔽时间、回调阻塞和同步后的整层墙钟。上游 A3 示例 `cpu_moe_wall≈18.3 ms/token`，估算 142 GB/s，相对带宽上限约 155 GB/s；不能假定本机内存带宽相同。 |

## 两台机器的条件

| 条件 | 案例 910B 路径 | 新机 `labuser@x86-lab.invalid` | 旧机 `armuser@arm-lab` |
|---|---|---|---|
| NPU | 1×910B，64 GB HBM | 910B4-1，65536 MiB，本次采样未见 NPU 进程 | 910B4-1，65536 MiB；现有 vLLM 服务在用，采样整卡占用 58455 MiB |
| CPU | aarch64、ARMv8.2-A、FP16/NEON dotprod；构建关闭 SVE/BF16/I8MM | i9-14900KF，x86_64、AVX2/AVX-VNNI，不能原样跑作者的 NEON 快路径 | K920、32 核、1 NUMA，实见 `asimdhp` 和 `asimddp`，满足 ISA；不能照搬作者 8 NUMA/128 线程设置 |
| 主存 | 至少 **160 GiB 可用**，推荐 ≥256 GiB；43 个 GGUF 约 138 GiB 需常驻页缓存 | 总量约 62.6 GiB，采样约 48–58 GiB 可用 | 总量约 126.2 GiB，约 67 GiB 可用；即使释放当前服务，总量也不够 |
| 磁盘 | 转换预留 ≥600 GiB；只部署预制产物仍约 415 GiB | 工作盘约 1.5 TiB 可用，满足容量 | 工作盘约 158 GiB 可用；本次挂载中未见满足容量的工作卷 |
| 软件及权重 | `lmsysorg/sglang:deepseek-v4-npu-910b` + CANN 8.5.0；kt `d7b5b49`、DSv4 SGLang `298193eb3`、llama.cpp `a94e6ff` 及三仓补丁。官方配对 W8A8（~275 GiB）和原生 MXFP4 源（~150 GiB）转换为 GGUF | 已缓存 amd64 SGLang `main-cann9.0.0-910b`，digest 前缀 `c2df37b3d522`，不是配方镜像 | 已知有 Qwen 量化目录；未核实存在配方镜像。两机在检索过的工作/模型目录中未发现完整 DSv4 配套权重 |

附带约束：指南指出 CPU/NPU 两份专家必须匹配官方 QuaRot 旋转基底，否则即使各自能加载也可能输出乱码。TTFT 随页缓存温度变化，应分冷/热报告。910B 8.5.0 配方和 A3 9.0.0 配方的 NSA compressor 分别使用 19 参数 split-state 和 18 参数 single-state；用现有 9.0/9.2 镜像代替时，需要独立验证 ABI 和算子包。README 中的静态 NPU 占用是案例自己的配置；其流式 slot 单项约 6.44 GB，不能把优化主机副本解释为等额节省 HBM。

## 复刻选择与下一步

1. **完整 DeepSeek：暂缓。** 寻找同机组合：一张独占 64 GB 910B、支持 dotprod 的鲲鹏、≥160 GiB 可用 DDR（优先 ≥256 GiB）及 ≥600 GiB 空盘；如外部完成权重转换，部署卷仍按 ≥415 GiB 加运行余量。先复核镜像 digest、三仓基点、转换 SHA256 与单层 bit-exact，再在 C1、graph 开、MTP 关的原条件复验。即使经网络挂载解决磁盘，也不能用远端页缓存替代本机 decode 所需的 DDR 带宽。
2. **缩小复刻：旧机可作为候选。** 现有服务保持运行；先用单层/若干专家的真实 GGUF 做 CPU-only 校验，同输入比去量化参考与 MXFP4×Q8_0，测热/冷页缓存、线程扫描和 GB/s。仅在另有 NPU 窗口时增加单层转换后与官方 W8A8 对账、host callback + graph。结果不报整模 tok/s。
3. **本项目：优先继续新机 Qwen 35B。** 复用 [现有 GDN 修复及单层证据](ARCH22-RESULTS.md) 和 [OpenSpec 任务 2.3–2.4](../../../openspec/changes/validate-strata-hybrid-experts-ascend910b/tasks.md)。同一批输入、同 Top-8、相同 112 槽，分别测全驻留 B0、缺失搬权重到 NPU 的 P、CPU 算冷专家的 K；固定热集合选择分别用静态/基于 prefill 的热度。分别报冷专家行和唯一数、实际 PCIe 字节与提交数、CPU DDR 读量、CPU/NPU 暴露等待、墙钟、净非 KV HBM、host/pinned 峰值。K 先过 W4 数值对账，BF16 只列为异算术诊断。准确性和单层交叉点成立后再按 C4/C8/C16、等 KV、ACL graph + MTP2 的既定规则评估提交 token 吞吐、P95 与整卡峰值。

## 一手材料（固定版本）

- [README](https://raw.gitcode.com/guijianwei/cann-recipes-infer/raw/70981151d27e0a2fc98aa8cf3430c3a113928248/integration/sglang/dsv4-flash-single-npu-moe-offload/README.md)、[技术设计](https://raw.gitcode.com/guijianwei/cann-recipes-infer/raw/70981151d27e0a2fc98aa8cf3430c3a113928248/docs/integration/sglang/dsv4-flash-single-npu-moe-offload/dsv4_flash_single_card_design.md)、[复现指南](https://raw.gitcode.com/guijianwei/cann-recipes-infer/raw/70981151d27e0a2fc98aa8cf3430c3a113928248/docs/integration/sglang/dsv4-flash-single-npu-moe-offload/dsv4_flash_single_card_inference_guide.md)。
- [长 prefill、热集合与 depool 补丁](https://raw.gitcode.com/guijianwei/cann-recipes-infer/raw/70981151d27e0a2fc98aa8cf3430c3a113928248/integration/sglang/dsv4-flash-single-npu-moe-offload/sglang/0003-sglang-streaming-prefill-depool.patch)、[CPU MXFP4](https://raw.gitcode.com/guijianwei/cann-recipes-infer/raw/70981151d27e0a2fc98aa8cf3430c3a113928248/integration/sglang/dsv4-flash-single-npu-moe-offload/llama_cpp/0002-add-ggml-type-mxfp4.patch)、[NPU kernel](https://raw.gitcode.com/guijianwei/cann-recipes-infer/raw/70981151d27e0a2fc98aa8cf3430c3a113928248/integration/sglang/dsv4-flash-single-npu-moe-offload/scripts/tools/ascendc_mxfp4/mxfp4_fused_kernel.cpp)、[NPU 包装与 NZ 转换](https://raw.gitcode.com/guijianwei/cann-recipes-infer/raw/70981151d27e0a2fc98aa8cf3430c3a113928248/integration/sglang/dsv4-flash-single-npu-moe-offload/scripts/tools/ascendc_mxfp4/mxfp4_fused_op.py)、[启动脚本](https://raw.gitcode.com/guijianwei/cann-recipes-infer/raw/70981151d27e0a2fc98aa8cf3430c3a113928248/integration/sglang/dsv4-flash-single-npu-moe-offload/scripts/tools/launch_ds4flash_npu.sh)。
- [CANN 主仓同路径 README（本次另行核对其吞吐及硬件口径）](https://raw.gitcode.com/cann/cann-recipes-infer/raw/master/integration/sglang/dsv4-flash-single-npu-moe-offload/README.md)、[DeepSeek 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)。
