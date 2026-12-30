# Spec Delta

## Purpose

在 Ascend 910B 上以 ModelSlim W8A8 专家权重验证有界驻留分页执行，确保每条路由贡献正确，并以可复现的基线和隔离候选判断资源收益与服务性能。

## ADDED Requirements

### Requirement: W8A8 专家分页保持路由语义

分页执行 SHALL 对实际装载的 W8A8 专家字段保持字节和物理布局正确，并对每个有效 Top-K 路由恰好计算并合并一次贡献。

#### Scenario: 热专家、冷专家及重复路由同批出现
- **WHEN** 多个 token 在同一批中路由到驻留专家和缺失专家，且部分专家被重复选中
- **THEN** 执行结果 SHALL 与同权重全驻留路径在规定容差内一致，并记录逻辑 ID、槽位、miss 字节及各 token 加权合并对应关系。

#### Scenario: 路由需求超过槽容量或搬运失败
- **WHEN** 唯一专家需求超过槽容量，或字段搬运中止、失败或被取消
- **THEN** 系统 SHALL 分波精确执行、回退到已验证路径或明确失败；未完成或 generation 已过期的槽不得参与计算。

### Requirement: W8 权重格式与候选来源可审计

每次实验 SHALL 能唯一识别 W8 checkpoint、statefix、SGLang 基线和候选源码，并证明实际运行代码及搬运后端与清单一致。

#### Scenario: 候选容器启动
- **WHEN** 运行 W8 分页候选
- **THEN** 记录 SHALL 包含 checkpoint 分片与索引哈希、镜像 digest、实际 checkout/补丁哈希、导入文件路径与哈希、量化方法分派和实际 page-in backend。

#### Scenario: 原始基线复现或回滚
- **WHEN** 候选运行结束、失败或需重新取得 B0
- **THEN** 操作者 SHALL 能依据记录停止候选并重建原始镜像或 B0 statefix 环境，且通过冻结提示及服务状态检查确认恢复结果。

### Requirement: 图分页与实际服务收益分别验收

正式结论 SHALL 使用同一 W8 checkpoint 和 statefix 对照全驻留 B0 与分页候选，并区分 eager、graph-only 与未覆盖的 MTP 联合模式。

#### Scenario: graph-only 捕获或回退
- **WHEN** 图执行遇到专家换入、槽容量边界或不支持的批形状
- **THEN** SHALL 记录真实 capture/replay、eager fallback 及原因、专家映射与槽状态，并验证输出与 eager 对照一致。

#### Scenario: 汇报 HBM 和服务性能
- **WHEN** 候选声称减少内存或提高吞吐
- **THEN** SHALL 在同 KV/GDN 预算下核算实际净 HBM，在等总 HBM 与同执行模式下比较已提交 token/s、P95 TTFT/TPOT/E2E、请求成功率和主机内存峰值；单层、不同模式或不同量化的结果不得作为该结论。
