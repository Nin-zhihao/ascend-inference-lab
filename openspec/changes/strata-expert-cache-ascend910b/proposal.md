# 在 Ascend 910B 上验证 Strata 式专家缓存

## Why

单张 64 GiB 910B 上，MoE 专家权重与 KV cache 竞争 HBM。将冷专家放在主机内存可能为更多并发或更长上下文腾出空间，也可能因同步与 PCIe 搬运拉高尾延迟；需要在同机、同模型、同引擎上量出这笔账。

## What Changes

- 在官方 vLLM-Ascend v0.30.0 A2 ARM64 栈上，以 Qwen3.6-35B-A3B 的现有 INT8 W8A8 Dynamic 权重验证单卡精确专家卸载，默认关闭。
- 复用原生路由、量化后处理及 MoE 计算；为 routed experts 增加主机存储、有限 HBM 槽、按需补载与精确回退。在同步机制通过后验证热专家缓存和有界预取。
- 用固定 KV 池衡量净 HBM 节省，用相同 HBM 预算衡量 C8/C16 性能和实际可承载并发；以旧数据选择压力档，在目标环境重测基线。
- 区分功能跑通、仅节省显存、吞吐达标、容量达标。更大模型的部署是后续目标；本次可用同模型更高并发或更长上下文证明容量收益。

## Capabilities

### New Capabilities

- `routed-expert-offload`：Ascend 910B 上精确的按路由专家卸载与缓存，并提供可复现的精度、显存和并发收益验收。

### Modified Capabilities

无。

## Impact

涉及 vLLM-Ascend 的专家加载、W8A8 MoE 执行边界、主机内存和测试工具。保持现有 27B 服务、权重和接口；上板使用隔离容器及实验端口，单卡实验需提前安排独占窗口。本次不要求生产切换、INT4/MXFP、ACL Graph、MTP、多卡 EP/EPLB、SSD 流式加载、自定义 device kernel 或独立插件打包。
