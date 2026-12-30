# 910B4-1 实验机 CPU 异常与绑核约定

仅适用于 `labuser@x86-lab.invalid`（`x86-lab`，i9-14900KF）。在硬件问题排除前，**避开逻辑 CPU 8–11，统一使用 `0-7,12-31`**。保留 6 个性能核和 16 个能效核。其余核心未发现同类报错，不代表已通过稳定性验证。

## 下次实验从这里开始

1. 用 `hostname`、`lscpu -e=CPU,CORE,MAXMHZ` 和 `/sys/devices/system/cpu/cpu{8,10}/topology/thread_siblings_list` 核对机器及同核线程对。若更换硬件、调整 BIOS 后编号变化，重新映射再运行。记录本次启动 ID 和实验起止时间。
2. 推理服务、Mooncake Master 和其他独立实验容器都加 `docker run --cpuset-cpus=0-7,12-31 …`。宿主机调度、压测及独立辅助进程使用 `taskset -c 0-7,12-31 <命令>`。仅绑定 Docker 客户端不能代替容器设置。显式线程绑核也须排除 8–11。
3. 启动后核对 `docker inspect -f '{{.HostConfig.CpusetCpus}}' <容器>` 和 `grep Cpus_allowed_list /proc/<PID>/status`，必要时检查工作线程。允许使用集合内的子集。记录实际范围，基线和候选保持一致。`long-v2/run_experiment.py` 已对矩阵单元统一指定 `0-7,12-31`，宿主机队列仍须显式使用 `taskset`。此改动不覆盖其他项目的启动脚本。
4. 实验前后用 `sudo -n journalctl -k -b -o short-monotonic -g 'Machine check events|Hardware Error|segfault'` 比较新增事件。若出现异常，保留日志、运行编号和输出，受影响单元单列，排查后复测再用于发布。不要把历史告警重复计为新故障。

绑核只约束实验进程，不会下线宿主机核心，也不能排除共享硬件问题。当前约定不涉及更改 BIOS、频率或系统设置。

## 异常依据与判断边界

主板 ASUS TUF GAMING Z790-PRO WIFI，检查时 BIOS 1806，系统微码 `0x12F`，内存 2 × 32 GB，4800 MT/s。此前一次启动期间记录 5 条已纠正的机器检查事件（MCE），均为 Bank 0，低位错误码 `0x0005`（内部奇偶校验错误）。CPU 9 三次，CPU 8、11 各一次，集中于两个最高睿频 6.0 GHz 的性能核（8/9、10/11）。另有两次 vLLM 段错误分别落在 CPU 8、9。仅避开 8/9 后仍出现过图编译段错误。重启后首次复查未见新增同类日志。尚未证明是永久损坏、供电问题或特定软件缺陷。

原始记录：服务器 `/home/labuser/workspace/kv-mooncake-910b/long-v2/mce-3_hjxr9f`（5 × 128 字节）。服务器与工作区日期曾不一致，关联事件应优先使用同一次启动的单调时间。最近一条 MCE 出现在 64K 卸载组开始约 38 秒后，早于续问，时间重合不能证明因果。

## 历史结果如何使用

- 64K C8：基线 24/24 正确，卸载组仅 2/24 正确，14 条从首 token 起全为 ID 0。不能按强制续写尾部异常忽略，也不能报告加速。优先在统一绑核下重测两组。
- 6K C16：两组均仅使用 `16-31`，各 32/32 正确。保留为能效核对照，不与新范围直接比较绝对吞吐。见[四组原始统计](../experiments/ascend910b/kv-offload/mooncake/long-v2/reports/6K-C16_64K-C8.json)。
- 32K C4/C8 的初筛收益在发布前按新范围复核。16K C16 与八档长度矩阵沿用新范围。CPU 冷专家实验需重新核对线程数和核分配。

## 统一绑核复测：CPU 异常与 KV 读取失败要分开排查

启动 ID `redacted`。已核对 `x86-lab` 上的 8/9、10/11 线程对及实验亲和性。到 32K C4/C8、16K C16 和 64K C8 首轮对照结束，当前启动的内核日志未见机器检查或段错误，不能据此解除绑核约束。

- 32K C4、C8 各 24 条续问，16K C16 共 32 条续问，两组均通过检索检查。仅为单轮结果，未完成发布验证。
- 64K C8：`GM-5gtfi2_1` 全部正确；`GMS-r7oacf_9` 再次仅 2/24 正确，其中 15 条从首 token 起全为 ID 0。22 条错误逐条对应 `KV load failed for hybrid request`。Mooncake 记录了 22 次批量分配失败及 `BUFFER_OVERFLOW`，每次 56 个键；旧运行 `GMS-fxpm0vlu` 也有 22 次同类加载失败。调度器的计划加载量不能当作成功恢复量。
- 排查时同时核对 `evidence/<运行编号>/server.log`、`group-0/requests.jsonl` 和容器内存分类。先测试仅增加 SSD 读写缓冲，保持主存池和容器内存限制不变。不要将此前的机器检查事件直接归因为这个故障。详见[本轮结果](../experiments/ascend910b/kv-offload/mooncake/long-v2/safe-r1/reports/研发实测.md)和 [AscendStore 故障说明](../references/vllm-ascend-v030/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md#issue-4-mooncake_offload_local_buffer_size_bytes-too-small-buffer_overflow)。

## 128K C4 的 NPU 温度告警

同一次启动中，128K C4 基线 `GM-aou7lp5w` 在处理首问期间，`npu-smi info` 曾采到 102°C。随后 `npu-smi info -t health -i 0 -c 0` 返回 `Alarm`，错误码 `80E20207`，LPM 温度传感器越过非关键上限。不同采样时刻的读数不能用于反推厂家告警阈值。此事件来自 NPU，和宿主机 CPU 机器检查分开记录。

本次通过实验的 `finish` 标志退出容器，停止自动接续，保留 `evidence/GM-aou7lp5w`。该档未完成续问，不计入性能表。重新确认空卡，温度回落至 58°C、健康状态 `OK` 后才恢复较短档位。未调整系统风扇、功耗或频率。

重新尝试 128K 前，先检查板卡散热、风道及持续高负载下的温度变化。`long-v2/monitor.py` 复用 `npu-smi info` 采样，记录健康状态和温度；出现非 OK 或温度达 100°C 时保存 `health-stop.txt` 并结束当前实验。100°C 是该次实验的保护线，不是厂商额定值。接续任务必须在监控异常后停止，不能自动反复重试。

同次启动后续的 64K C8 复测 `GMS-qq81qoa9` 从 58°C 空卡状态开始，使用 2 GiB 缓冲，完成 12 条首问后在下一批采到 100°C、338.8 W、健康状态 `OK`。本次是实验侧保护主动停止，不是第二次设备告警。未完成续问，不可据此判定 C8 的修复效果。恢复较短档位可用 `matrix_followup.py --short-only`；在检查散热前不要直接恢复整套矩阵或长时间联合负载。相关[两次停止和回读故障证据](../experiments/ascend910b/kv-offload/mooncake/long-v2/safe-r1/温度与读取故障记录.json)已保存。
