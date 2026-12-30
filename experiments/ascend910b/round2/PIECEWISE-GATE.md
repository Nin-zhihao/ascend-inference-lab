# W4 112 槽：ACL 分段图验证

固定 vLLM-Ascend v0.30.0 镜像、910B arch22、Qwen3.6-35B-A3B W4A8 `output-v3`、TP1、MRV2、8 GiB KV，关闭 MTP 和预取。候选沿用第 242 次窗口冻结的 112 槽同步按需路径。PIECEWISE 请求 1–16 token 桶，动态图由 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 的 MRV2 wrapper 调度。仅在实验容器安装探针补丁，仓库中默认 eager/no-MTP guard 保留。

| 窗口 | 原版 PIECEWISE | 原版 eager | 卸载候选 PIECEWISE |
|---|---|---|---|
| 243 | 未运行 | 未运行 | 未运行：启动参数索引偏移，停生产前退出 |
| 245 | 16 个描述符捕捉成功，C1/C4/C8/C16 每档 7 次真实回放 | 相同 C1 输入生成 8 token，采集 320 条有序层路由 | 启动捕捉失败：`ValueError: invalid logical expert ID`，无真实请求或回放 |

245 原版的测试是每请求 1,024 输入 / 8 输出。C1/C4/C8/C16 的非图批分别为 1/2/3/5，来自长输入或混合批。原版记录约 0.30 GiB 图池，CANN 路径报告 causal conv 的 PyTorch 回退。分段图短探针与 5.1 的 FULL 原版短测执行模式和输出长度都不同，不能直接用于正式吞吐比较。

245 候选的报错链在启动 `capture_model`：`BreakableCUDAGraphCapture.add_eager` 第一次运行段间 callback，随后 `_apply_exact → _apply_resident → runtime.select → slots.stage` 识别到逻辑专家 ID 越界。此时 router 的设备操作只是被记录，不能假定它已产生有效路由。保留越界校验，不允许在实际推理时裁剪、替换或忽略专家 ID。复试只在捕捉上下文初始化固定地址的 MoE 输出缓冲，真实 replay 回调必须执行原有精确补载和原生计算。5.2 通过需要实际回放、路由、字节、输出与回退证据。

245 原始包为 `piecewise-245-raw.tar.gz`，独立审计 `piecewise-245-audit.json`。恢复核验 `production-restored-piecewise-245.json` 包含端点、固定 8-token 请求、模型和部署文件指纹。245 未解除 guard。

复试 246 沿用 245 的原版对照与冻结 checkpoint，完成所有 29 个候选请求。原版和候选每档都各有 7 次真实回放，回放描述符分布完全相同。原版与候选实际输入数组一致。

| 并发 | 回放桶（token 数 × 次数） | 与原版生成文本一致的请求 | 候选缺失专家加载 |
|---|---|---:|---:|
| C1 | 1×7 | 1/1 | 1,091 |
| C4 | 4×6，3×1 | 4/4 | 1,153 |
| C8 | 8×5，7×1，4×1 | 7/8 | 1,879 |
| C16 | 16×3，15×1，12×1，8×1，4×1 | 12/16 | 2,700 |

C1 与同权重原版 eager 对照的 320 条逐层有序逻辑 ID 和路由权重均一致。C8 的请求序号 7、C16 的 8/9/11/15 在同一并发短档中出现文本分歧；序号从零计。C16 序号 9 与 15 的第一个可见字符已不同，相同的 capture descriptor 分布不足以证明每步请求次序、token 位置或状态相同。现有记录只覆盖 C1 的有序路由基准，不能把高并发差异归因于图、换槽、算子精度或原版动态组批。档位执行未随意替换为 eager，实际回放已记录；没有用成功 HTTP 状态代表输出等价。

5.2 保持未完成。FULL、候选图 + MTP、候选逐档全覆盖与正式收益验收均未运行，不使用短档观测代替。下一次定位固定 C8/C16 的每步请求序、input/position ID、prefill 切分和提交前缀，建立原版/卸载 × eager/PIECEWISE 四路对照；保存第一处不同的 commit token、逐层 router（有序 ID、权重）、槽逻辑回译、MoE 输出、logits、KV 与 GDN 状态。先定位原版两种执行方式之间、再定位同卸载 candidate 两种方式之间的首个分歧。修复后才验证 padding、候选联合档和长样本。当前生产及仓库 guard 保留。

246 复算 `piecewise-246-audit.json` 判定 FAIL。四档均确实回放了 40 层，逐层补载账与每专家 1,609,728 物理字节一致；fallback 调用数为 40/80/120/200。原始记录 `piecewise-246-raw.tar.gz` 与恢复 `production-restored-piecewise-246.json` 独立存档，文件哈希见 `piecewise-window-sha256.txt`。第 246 次窗口已确认原生产容器在 18080 的 health/models、固定请求及部署和 checkpoint 指纹全部与窗口基线一致。
