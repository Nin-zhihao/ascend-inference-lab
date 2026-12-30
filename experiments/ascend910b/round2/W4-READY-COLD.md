# W4 ready/cold 分组试验

第 238 次窗口在 910B 上加载 `output-v3` 第 0 层的真实 packed W4A8 参数，
使用原生 AllGather dispatch、W4 GMM1/SwiGLU/量化/GMM2 和 token combine。
每次 dispatch 只做一次，按已驻留物理槽和仍需 H2D 的专家分成两组，
将结果按原展开行位置写回，最后统一 combine。

输入路由固定构造，覆盖重复路由、逻辑专家与物理槽顺序不同、空专家组、
全命中、全冷和 4,096 token prefill。每档一次热身、三次交替次序测量。
48 组计入计时的输出均与全驻留单层参考逐元素一致，最大绝对误差为 0。

| 输入 | 同步按需 | 分组 + 同步 | 分组 + pinned 串行 | 分组 + pinned 重叠 |
| --- | ---: | ---: | ---: | ---: |
| 64 token，32 已就绪 / 32 冷 | 11.03 ms | 11.91 ms | 30.17 ms | 30.19 ms |
| 4,096 token，96 已就绪 / 114 冷 | 20.53 ms | 19.80 ms | 59.90 ms | 59.24 ms |
| 64 token，全命中 | 11.00 ms | 7.03 ms | 6.86 ms | 6.85 ms |
| 64 token，全冷 | 10.96 ms | 11.33 ms | 47.81 ms | 46.97 ms |

长 prefill 中，拆组将 H2D 从 210 个专家降至 114 个，原生 ready 组的
准备与 GMM 设备区间约 2.5 ms，冷组 GMM 主机计时约 2.0 ms，
按展开行回写约 3.1 ms，统一 combine 约 0.37 ms。长 prefill
增量 allocator 峰值从 240.38 MiB 升到 425.03 MiB；pinned 变体另用
两块 4 MiB staging。两组 mixed 样本的三个重叠重复中，ready 完成事件均在
主机拷贝调用开始时未完成，返回时已完成。该检查提供主机拷贝区间与设备
计算的完成顺序，累计 DMA 与设备计算的交叠时间未单独采集。

当前分组重叠实现保留为诊断。其长 prefill 耗时约为同步按需的 2.9 倍，
分组同步的单层长 prefill 优势约 3.6%，短 mixed 略退化，且展开输出回写
增加约 185 MiB 增量峰值。后续槽数筛选保留已验证的同步按需补载路径。
这些数据来自真实权重和原生算子的单层隔离试验，正式整模 G0/G1、
运行期 HBM 峰值和吞吐门禁在第 6 组独立验证。

证据为 `w4-ready-cold-238.json`、`w4-ready-cold-238-raw.tar.gz`
及 `production-restored-w4-238.json`。探针源码为
`w4_ready_cold_probe.py`，槽和原行位置映射在 `ready_cold_plan.py`。
