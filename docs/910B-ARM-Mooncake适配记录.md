# ARM 版 Mooncake 适配记录

日期：2026-12-14

## 环境

- 主机：arm-lab / arm-lab.invalid
- CPU：Kunpeng 920，32 核，aarch64
- NPU：Ascend 910B4-1，宿主机物理设备 3，容器逻辑设备 0
- CANN：9.2.1（镜像）
- vLLM-Ascend：0.30.0
- Python：3.12.16
- 模型：Qwen3.6-35B-A3B W8A8

## 已完成

1. 使用官方 ARM64 vLLM-Ascend 0.30.0 作为基础镜像。
2. 下载并校验 Mooncake `0.3.14.post1` ARM64 CP312 wheel，官方 SHA256：
   `ca215180db3174742d7737a5b75cafecf195671236f72a8f00049a89c3c9e15b`
3. 应用 AscendStore 预取适配补丁，构建镜像 `kv-moon:arm314`。
4. 修正设备映射、模型路径、ARM 工作区和 cgroup v1 资源监控。
5. 离线验证 GMS 启动脚本，实际启动服务并出现 ACL graph replay。

## ARM 实机排障与 KV 恢复结果

原记录把主动停服时的报错误判为推理期间崩溃。三组测试均完成 12 条首问和 12 条续问，每条输出 128 token，首问未泄露检索码，续问检索通过。首个 `ERROR` 都出现在收到停服信号之后。该结论仅覆盖本次小规模功能测试。

### 先核对环境

宿主机以 armuser 身份运行 CANNBot 检查，CANN 9.0.0 及 OPP 目录存在。`sudo` 下变量缺失不能证明工具包未安装。容器中架构探测返回 2201，OPP 指向 9.2.1。执行 NPU 张量加法并读取进程映射，确认 `libascendcl.so` 来自容器的 `cann-9.2.1/aarch64-linux/lib64`，`libascend_hal.so` 来自宿主机驱动。未见两套工具包混用。`batch_invariant` 库路径检查有警告，未观察到该库加载失败导致请求中断。没有改动宿主机。

### 再核对请求和代码

服务器目录：`/home/armuser/workspace/kv-mooncake-910b/arm-smoke/`。下表取各目录 `128/follow-end.txt` 与 `128/follow-0.txt` 中 `prompt_tokens_by_source_total` 的差值，扣除了预热和首问。每组续问输入为 12 × 8,576 = 102,912 token，显存直接命中均为零。

| 目录 | 配置 | 外部恢复 | 本地计算 | 停服起始行 → EngineDeadError 行 |
|---|---|---:|---:|---|
| GMS-kijepnv9 | 图 + MTP2 + 卸载 | 86,400 | 16,512 | 5353 → 5424 |
| GMS-2ehaan0l | 图 + 卸载 | 86,400 | 16,512 | 4530 → 4551 |
| GMS-x5h7zk4k | 图 + MTP2，无连接器 | 0 | 102,912 | 416 → 437 |

外部恢复占续问输入约 84%，计数包含主存与磁盘，不能直接归为物理 SSD 回读。关闭连接器时须同步关闭 `COLD_FILES`，否则客户端会因找不到落盘文件而失败（`GMS-6q5hvrqc`），该次不计入上表。

镜像内 `vllm/config/vllm.py` 默认 `shutdown_timeout=0`，`vllm/v1/engine/utils.py` 仅为 ROCm 提供额外等待，`vllm/v1/utils.py` 在等待预算用尽后强制结束剩余进程。旧日志依次记录 SIGTERM、abort、开始释放资源、强制结束 EngineCore、输出处理器报错。`async_llm.py` 先关闭引擎再取消输出处理器，`core_client.py` 的输出任务被取消时也可能向队列投递 `EngineDeadError`。因此强制结束与输出任务告警需要分别核对。

`vllm_ascend/patch/worker/patch_triton.py` 的 KDA 补丁导入 `causal_conv1d_update_npu` 失败；`vllm_ascend/ops/gdn.py` 直接从 `fla_npu.ops.ascendc` 导入 `causal_conv1d_update`。原联合组已观察到图重放。不能据此警告认定 GDN 路径失效或所有算子均已入图。

### 处理方案与联合复测

`experiments/ascend910b/kv-offload/mooncake/arm-smoke/run.py` 设置 `--shutdown-timeout 20`，Docker 外层等待 45 秒。脚本在停服前检查 24 条请求、输出长度、HTTP 健康状态和容器 OOM 标志，将结果写入 `before-stop.json`。使用 `NO_MTP=1` 或 `NO_KV=1` 可分别做排除测试；关闭 KV 时跳过 Master 和落盘检查。

联合复测 `GMS-cy5_8uly`：24/24 正确，健康检查通过，无 OOM，图重放启用，续问外部恢复 86,400 token。`server.log` 第 5129 行开始停服，进入 drain，约 1 秒后进程管理器停止，不再强杀。第 5140 行客户端清理完成，第 5148 行仍有 `EngineDeadError`，退出时还有一个信号量清理警告。容器已退出，设备 3 无残留进程。

后续以停服前检查和日志时序区分运行故障与退出告警，保留完整异常。若停服前出现同类错误、请求失败或健康检查失败，须按运行故障重新排查。若必须消除退出告警，建议在独立镜像中验证让输出处理任务先停止等待、再关闭引擎的改动，并测试有在途请求时的退出和真实异常传播，避免屏蔽运行期错误。本轮未修改 vLLM 源码。

排查依据：`./AGENTS.md` 及 `~/.codex/skills/` 下的 `ascendc-env-check/SKILL.md`、`npu-arch/SKILL.md`、`ascendc-runtime-debug/SKILL.md`。

## 约束

- 不使用旧机 x86 Mooncake wheel。
- 不修改宿主机驱动、大页或系统参数。
- 新机工作区剩余约 99 GiB，暂将 SSD 缓存上限控制在 8 GiB。
