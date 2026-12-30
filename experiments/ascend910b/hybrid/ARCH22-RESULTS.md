# 910B4-1 实测 · 2026-12-08

固定镜像 digest `c2df37b3d522…`。镜像标签指向 172b1b48，但容器内实际 checkout 为 `8993f790be4cb25a955d90c9cde6882d2dcddb99`，后续评估 PR 以此为基点。CANNBot `get_npu_arch.py --raw` 返回 2201；`check_env.sh` 确认 CANN 9.0.0 和两个 OPP vendor。环境和同进程 KT 回调证据见 `sglang-env.txt`、`sglang-kt-cancel.log`。

| 环节 | 本机选择与边界 |
|---|---|
| GDN prefill | 默认 FP32 initial_state 在 910B 触发仅限 950 的异常。原版启动参数增设 `SGLANG_MAMBA_SSM_DTYPE=bfloat16` 后，35B 完成 prefill 和 decode。B0/P/K 必须一致；此设置的状态显存变化不算卸载收益。图、verify 和 MTP2 仍未验证。 |
| 专家算术 | `ModelSlimW4A8Int8MoE`，packed INT4 NZ、动态 INT8、两次 grouped matmul 和 `NPUSwigluQuant`。镜像同时注册的 MXFP4/MXFP8 分支不进入 A2 实验。分支和 checkout 见 `sglang-native-source.txt`。 |
| 专家传输 | 112 槽，同步 aclrtMemcpy D2H/H2D，六字段按物理存储回读。运行时本卡实证优先于 A3 或 950 PR。尚未在 A2 验证 mapped-host gather 或异步预取。 |
| KT | CPython 3.11 的 KT 0.7.2 AVX2 变体；BF16 实际前向、对齐、取消后丢弃结果与逐位一致重试通过。回调同步后须注销本进程拥有的 report 订阅，否则此镜像曾在退出时 SIGSEGV。单行同源 BF16 KT vs FP32 相对 L2 0.00330；SGLang 普通 W4 vs 同一参考 0.1943。这是四冷专家的异算术诊断，不能作为等价 W4 候选。 |

B0 运行 `b0-eager.9kUD0U`：`b0-arch22/` 保存原始响应、启动清单、日志、采样与 logits 哈希；完整张量留在目标机同名目录。40 层六字段布局相同，每专家 1,609,728 B。32 个输出对应 33 个全词表张量的前 32 个，均有限且 argmax 与输出匹配。第 33 个不计入输出。KV 为 1,245,440 tokens，K/V 各 11.88 GB；GDN conv/SSM 为 0.02/0.50 GB（日志单位）。HBM 采样峰值 52,104 MiB，容器工作集采样峰值 11.59 GiB；插桩数据不能当吞吐验收。

正确性风险：同一 1024 个提示 ID，SGLang C1 与归档 vLLM C4 第一 token 同为 40，第二个分别为 220 和 4021。SGLang 的 32 token 中有 30 个空格。同步分页虽与 SGLang 全驻留单层逐元素一致，但双方可共享基线数值错误。不能把精度门禁标为通过或用这种输出评估业务收益。下一步先在相同 C1、greedy、强制前缀下对照，分开检查 prefill 首 logits、一步 decode 的 GDN 状态读写与实际 W4 六字段（尤其 scale_bias）装载；确定首次分歧后再决定是否需要修补原生引擎。

P 单层：`paged-w4.log` 记录全命中、重复、112/120 唯一专家、真实第二层失效和部分字段失败重试。`paged-w4-screen.log` 是调参集的单次、同步、未控制热身的算子回放，含主机排序、逐波拷贝、计算和返回，不含完整请求链。C8 34 个 miss / 204 次提交，约 45.0 vs 26.6 ms；C16 55 个 miss / 330 次，约 72.9 vs 21.6 ms。未满足 2.3 的独立三臂矩阵；未测正式 C8/C16、图、MTP 或净 HBM。机器已恢复无 NPU 服务进程。


## W8/W4 prefill-decode triage · 2026-12-08

在同一镜像 digest、同一 1024-token 输入、greedy 解码和 eager 模式下，W8 与 W4 都复现了上一轮的现象：第一个 token 为 `40`，后续 decode 产生重复/乱码 token；W8 的普通请求输出从第二 token 起为 `220`，W4 也为 `220`。短题同样异常，因此问题不能归因于 W4 权重格式。W8 采用 `ModelSlimW8A8Int8MoE`，专家权重为 INT8，`w13_weight`/`w2_weight` 的物理 format 为 29，scale 为 BF16；W8 每层专家 INT8 矩阵合计约 768 MiB（约 3 MiB/专家，另有 BF16 scale），W4 每专家六字段合计约 1.53 MiB。两次加载日志的 `available_gpu_mem` 均为 13.85 GB。两者复现相同输出异常，说明 W4 格式不是该异常的充分解释。

将第一个 prefill token `40` 拼回同一输入后，W8 和 W4 的一步 prefill 都得到归档 vLLM C4 的第二 token `4021`（` cannot`）。这把首次分歧定位在 **prefill 后的增量 decode 状态路径**，不是专家权重本身或首个 prefill logits。

进一步在 910B 上对照 `chunk_gated_delta_rule`（prefill）与镜像当前的 NPU `fused_sigmoid_gating_delta_rule_update_decode_npu`（decode）：直接传递状态时输出相对误差约 `1.366`，把状态最后两个轴转置后降到 `0.00391`，状态误差从 `0.383` 降到 `0.00302`。当前 SGLang 的 Ascend GDN backend 为 `temporal` 分配 `[layers, slots, HV, V, K]`，prefill chunk kernel按该布局写回；decode 优化 kernel 的地址计算按 `[HV, K, V]` 读取。现有 backend 直接把同一 state 传给 decode，未做轴变换。这是目前最强的底层根因证据。

本次证据不能直接证明生产修复应在每步原地 transpose。下一步应在单请求、W8/W4 各一组上做最小实验分支：在 decode 调用前将 state 视图/拷贝适配为 decode kernel 布局，并在 kernel 返回后转回存储布局；同时记录首 logits、第二 token、短题输出和单步延迟。若精度恢复，再用 4/8 并发和图捕获逐项验证性能；若不恢复，再检查 chunk kernel 的 state 写回轴及 BF16/FP32 转换。


## Ascend GDN state-layout 修复验证 · 2026-12-08

验证补丁位于 `fused_sigmoid_gating_recurrent_decode_optimized_patched.py`，对应 unified diff 为 `ascend-gdn-state-layout.patch`。补丁只改变 NPU decode kernel 对初始 SSM state 的线性寻址，将 prefill 写入的 `[HV, V, K]` 物理布局按 `[HV, K, V]` 的 decode tile 读取，未修改量化权重、路由、调度或输出投影。

| 运行 | 冻结输入前 8 token | 短题 | 33 个 logits | 1024 输入请求延迟 |
|---|---|---|---|---:|
| W8 stock | `40,220,220,220,220,220,220,220` | 乱码 | 未作为通过项 | 9.221 s |
| W8 statefix | `40,4021,19800,279,1622,310,6707,220` | `4` | 全有限且 argmax 全匹配 | 9.277 s |
| W4 stock | `40,220,220,220,220,220,220,220` | 乱码 | 未作为通过项 | 9.398 s |
| W4 statefix | `40,4021,19800,279,1622,310,6707,220` | `4` | 全有限且 argmax 全匹配 | 9.350 s |

W8 和 W4 的 statefix 一步强制前缀均输出 `4021`。statefix 在两个量化版本上均消除了本次测试的异常；同权重 stock/statefix 对照支持 Ascend GDN 增量 decode state 布局不匹配是此处首次分歧的原因。两份权重来源不同，不能把该结果当作纯量化位宽消融。单层算子探针中，修复前直接 state 的输出相对误差约 `1.366`，修复寻址后约 `0.00391`，这是相对同镜像 chunk GDN 的诊断误差；没有独立 FP32 golden，不等于通过 G0/G1。

本验证仍是 SGLang 原生全驻留 B0 的单请求 eager 修复。补丁尚未进入 P/K 专家卸载路径，也未完成 2.3/2.4 的单层 B0/P/K 矩阵、MTP2、ACL 图、并发吞吐、HBM 减少和 vLLM-Ascend 最佳对照，因此不能据此宣称 Strata 专家卸载收益。

本次使用严格 NPU 0 process-table 检查后，W8/W4 的 stock/statefix 各独立运行一遍，原始结果保存在 `b0-stock-w8/`、`b0-stock-w4/`、`b0-statefix-w8/`、`b0-statefix-w4/`；摘要与哈希见 `statefix-validation-20261208.json`。C4/C8/C16 启动命令被自动策略审核拦截（仅返回 blocked by policy），没有运行或产生并发证据。OpenSpec 仍为 5/15，3.1 不勾选。

本地回归 16 项通过、1 项失败。失败为旧 vLLM 配置字段集合断言与当前 `expert_scheme`/`fallback_mode` 不一致；本次未修改该模块，不作为 GDN 修复通过依据。
