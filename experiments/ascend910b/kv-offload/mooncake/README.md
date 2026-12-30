# 在 910B4-1 上复现 Mooncake 分级缓存实验

在 `x86-lab.invalid` 上复现前，先按 [CPU 异常与实验绑核](../../../../docs/910B-CPU异常与实验绑核.md) 检查容器和压测进程。历史命令不保证自动避开异常核。

实测结论见[实验报告](../../../../docs/910B-Mooncake分级卸载实验报告.md)。`configs` 保存五组实测启动参数，`evidence` 保留逐请求结果、实际 Docker 命令、日志和资源采样。`summary.json` 汇总计时与精度结果。原始权重、wheel 和缓存数据文件留在实验机。

## 准备

在 `labuser@x86-lab.invalid` 的 `/home/labuser/workspace/kv-mooncake-910b` 执行。使用 Python 3.12、Docker 和已有 `sudo -n` 权限。`run_experiment.py` 读取相邻目录中的 `strata-910b-migration-20261203/models/w8-canonical`，复用 `strata-w8-55217/check_npu_idle.py` 和 `service-qualification.WXjO1w/v2-board.lock`。板卡占用时程序会退出。已有联合实验恢复后，复测需另找空闲窗口。

将本目录代码和配置放在实验目录，把[固定输入](../kv.gCYJakCH/sessions.json)放到同级 `sessions.json`，SHA256 为 `c007ff9585d6da43fd3cd0013a2fea05c109d0686984581831838f7882146f44`。前 12 条用于计时，第 13 条用于预热。已有 `evidence/E1-o6ij9ss3/128/requests.jsonl` 保存所有方案共用的首问输出 token 和精度参考。使用新版原生结果时，以新目录名替换 `--ref`。

原生、主存和基础 SSD 使用本机镜像 `20c355f50b3b`。新版通过 [NPU 发行页](https://github.com/kvcache-ai/Mooncake/releases/tag/npu-v0.3.14.post1) 获取 `mooncake_transfer_engine_npu-0.3.14.post1-cp312-cp312-manylinux_2_35_x86_64.whl` 放在构建目录。Dockerfile 校验 SHA256，应用 [#19472](https://github.com/vllm-project/vllm-ascend/pull/19472) 的 `69b8a7a2899a004f9043fefc7073beffdff168ef` 后端改动，保留 0.30 的上下文。原始镜像不改动。预取参考 [Mooncake #4272](https://github.com/kvcache-ai/Mooncake/pull/4272)，运行的是发布包，Master 自报 `f19e6fdc`。

```bash
sudo -n docker build --pull=false -f Dockerfile.prefetch -t kv-moon:prefetch .
SSD_MIB=1024 python3 run_experiment.py ssd
```

先检查 `probe passed`、磁盘独占副本数和读回字节一致性。探针默认对接本机 loopback，Master 和客户端共享一个禁用外网的容器。每轮自动创建目录，容器内存及内存加交换区均限 48 GiB。单轮 SSD 上限最多 7 GiB，探针 1 GiB，按全部旧目录的实际占用递减，留 1 GiB 余量。若剩余预算容不下新工作集，先安排清理窗口。脚本不会移除既有实验数据。

## 按需复测

每行是一次独立的串行试验。`E1 self` 仅在需要重建原生参考时运行。`E2` 使用开发接口只在隔离容器内、计时后重置设备缓存，另有空池精度复测。`E3` 使用原版 SSD 和默认后台间隔，`P0/P1` 都用新版、1 秒后台间隔、5 秒预取冷却、独立传输引擎，仅预取开关不同。`COLD_FILES=1` 在两轮间隔内仅对本轮 `.bucket` 执行 fsync 和 `POSIX_FADV_DONTNEED`。它是逐文件建议，物理回读仍要查资源计数。无全机缓存清理操作。

```bash
python3 replay.py E1
python3 replay.py E2 --ref E1-o6ij9ss3
POOL_GIB=2 LOCAL_MIB=64 LEASE_MS=2000 CHECK_ONLY=1 FRESH_CHECK=1 python3 measure.py E2 E1-o6ij9ss3
python3 replay.py E3 --ref E1-o6ij9ss3
python3 replay.py P1 --ref E1-o6ij9ss3
python3 replay.py P0 --ref E1-o6ij9ss3
python3 replay.py E1 --ref E1-o6ij9ss3 --output 1024
python3 replay.py P0 --ref E1-o6ij9ss3 --output 1024
```

`CHECK_ONLY=1` 启用容器内本地缓存重置接口，只有同时提供 `FRESH_CHECK=1` 才跳过计时。`measure.py` 结束时通知监控程序并停止本次容器。异常中断时可在对应运行目录创建空文件 `finish`，核对 `after.txt`、`docker ps` 和板卡锁后再使用设备。原生服务端口仅在容器内监听。不要把某次运行的 `command.json` 原样重放到旧 SSD 目录。

## 重算

在此目录运行下列命令。`analyze.py` 使用标准库，第一项必须是保存了三条精度参考的原生组。跨主机复制要保留 `follow-*.txt` 的修改时间，按日志时间划分的回读调用依赖该信息。`plot.py` 需要 Matplotlib 和中文字体，图中仅展示短答主对照。

```bash
python3 analyze.py evidence/E1-o6ij9ss3 evidence/E2-kez2gpxc evidence/E2-38luqsv9 evidence/E3-mzz7qim3 evidence/P0-hl8k9qtm evidence/P1-8bujfal7 evidence/E2-etnqdzm9 evidence/E3-mhizccbt evidence/P0-95virf8m evidence/P1-yn4c25ps evidence/E1-5otww7in evidence/P0-afpd_yuk evidence/P1-mjjn9qox
python3 plot.py E1-o6ij9ss3 E2-kez2gpxc E3-mzz7qim3 P0-hl8k9qtm P1-8bujfal7
```

`tok_s` 含固定的 12 秒等待，`active_tok_s` 扣除两轮之间的间隔。`ram_gib` 是计时阶段采样的容器总内存，`peak_gib` 包括加载和精度检查。`follow_disk` 统计续问区间内结束的卸载读取调用和客户端已报告的累计预取完成数。`offload_rpc_ms_total` 包含精度探针，不能直接当作续问耗时。`accuracy` 中的缓存计数包含分歧后重新提交固定参考所产生的请求。

## 独立诊断

仅在剩余实验预算足够时执行。`trace_keys.py` 从派生镜像提取后端，在本次容器内只读挂载带查询计时的副本，额外读取对象的副本描述。跟踪仅用于定位预取时机，运行结束后自动停止容器。计时结果和诊断结果分开保存。诊断命令如下。

```bash
POOL_GIB=2 LOCAL_MIB=64 SSD_MIB=1024 COLD_FILES=1 LEASE_MS=2000 FAST_FLUSH=1 CHECK_ONLY=1 TRACE_KEYS=1 python3 measure.py P1 E1-o6ij9ss3
```

短答、长答和诊断目录名都由启动器生成。重算新数据时按实际目录名调整命令。服务器上的 SSD 旧目录已使用约 28.75 GiB。脚本对已有目录累计限额，现有余量不足以复刻完整 SSD 工作集。

## ACL Graph、MTP2 和分级卸载联合验证

结果见[联合实测报告](../../../../docs/910B-ACLGraph-MTP2-KV联合实测.md)。从本目录执行 `python3 joint_run.py GMS:128 GM:128 GS:128 G:128`。需要复查长答时，执行 `python3 joint_run.py GS:1024 GMS:1024`。各组串行、各自启动独立服务。`G` 表示仅启用 ACL Graph 和原生前缀缓存，`M` 表示增加每步预测两个 token 的 MTP，`S` 表示增加主存和 SSD 分级卸载，关闭 SSD 异步预取。冒号后为续问输出长度，支持 128 和 1024。统一使用派生镜像 `kv-moon:prefetch` 和 `E1-o6ij9ss3` 的固定历史。启动脚本默认给本轮各组分配 2,304 MiB 设备缓存，通过进程级 `KV_MIB` 可调整。单独调用 `measure.py` 时默认仍是历史实验的 1,280 MiB。

正式计时前跑一次即时续问和一批四路短提示。MTP 只在主模型的解码验证阶段使用 3、6、9、12 行图，草稿配置 `enforce_eager=true`。联合实验默认使用 6 GiB 主存池；用 `POOL_GIB=2 python3 joint_run.py GMS:128` 可复测小池配置。卸载组把临时数据写入本次容器的 `/kv`，上限 2,688 MiB，容器退出时回收。实验目录只保留日志和指标。服务器上的历史 SSD 数据不参与本轮命中。上次实验产物较多，启动前会核对剩余预算。

将本轮证据目录作为参数传给 `python3 joint_summary.py evidence/G*-*`，生成 `joint-summary.json`，不会改写旧的 `summary.json`。`full_steps_by_rows` 是整轮日志中未填充的 FULL 图次数（含预热），`acceptance` 是本阶段实际接受的预测 token 数除以总预测数，`tokens_per_step` 为 1 加上每次预测平均接受数。服务日志按间隔输出，图计数仅用于确认执行路径。需结合 `follow.source`、`follow_disk` 和 `read_mib` 判断外部缓存与磁盘是否实际参与。

## 长上下文矩阵（long-v2）

本轮比较仅图模式 G、图加 MTP2 的 GM，以及再开启主存和 SSD 分级卸载的 GMS。判断卸载增量时看 GM 与 GMS；判断整套优化时看 G 与 GMS。固定输出 1,024 token，S1 是首次长文，S2 是即时续问，S3 是多用户历史轮转。短答补测单独统计。

服务器工作目录为 `/home/labuser/workspace/kv-mooncake-910b/long-v2`。使用 `configs/matrix.json` 中的单元配置，每个单元单独启动服务。运行前需要已有的镜像、模型、板卡锁和文档材料。`matrix_data.py material references` 的 UTF-8 标准输出保存为服务器实验目录下的 `material.txt`，生成时同时读取宿主机技术手册。复现以原始 `data/*.jsonl` 和 `data/manifest.json` 为准。

```sh
taskset -c 0-7,12-31 python3 -B matrix.py prepare
taskset -c 0-7,12-31 python3 -Bu matrix.py run --stage E1
taskset -c 0-7,12-31 python3 -B matrix.py summarize
```

单独执行某一格可用 `run --cell E1-32k-n24-c4-S3-fixed-GM-r0`。`run --stage all` 会按配置顺序自动跳过成功单元，在指定条件成立时运行补测。请勿在已有队列运行时再次启动。需要在边界暂停时，在实验目录创建 `pause` 标记。不同输入版本和不同设备缓存预算使用独立目录。`matrix_queue.py <E1进程号>` 仅用于本机已经暂停原联合测试的窗口，它接续 E1，结束或异常后尝试恢复原队列，恢复状态以 `queue.log`、实际板卡锁和容器为准。

Windows 端执行 `python -X utf8 -B matrix_pull.py`，使用 SSH 拉取完成单元的汇总和分批记录，并用本地 openpyxl 和 matplotlib 生成 `long-v2/reports`。传入队列进程号时，跟随本次运行日志更新，队列退出后完成最后一次导出。逐请求记录保存在服务器 `evidence/<运行编号>/group-*/requests.jsonl`。异常单元保留在 evidence，不进入成功结果表。外部恢复包含主存命中和 SSD 回读，不能直接解释为物理读盘；服务运行峰值也不代表持续并发。

第一版 `long-v1` 的八路试跑跨越主机负载变化。随后 GM 四路正式基线在第 22 号会话返回 322200，预期 633037，24 条续问均为全量重算。该批不用于性能对比。第二版统一调整了原文登记卡和续问表述，保留同一批会话编号、检索码与前中后位置分布，所有组重新使用第二版输入。

## 统一绑核复测（safe-r1）

在这台机器上先按[CPU 异常与实验绑核](../../../../docs/910B-CPU异常与实验绑核.md)核对拓扑。`long-v2` 的矩阵容器指定 `0-7,12-31`，宿主机仍需 `taskset`。本轮以 `-safe-r1` 区分旧结果，先跑对应 GM，再用同一轮冻结的历史跑 GMS。32K C4 和 C8 使用相同的 24 条历史。8 会话的预检不能替代这两组对照。

64K C8 的 1 GiB 读写缓冲出现了 `BUFFER_OVERFLOW`。仅长上下文调整暂存空间，64K、128K 分别试用 2、3 GiB，保留 6 GiB 主存池、14 GiB 设备 KV 缓存和 48 GiB 容器上限。目前 64K C8 和 128K C4 因板卡温度暂停。`taskset -c 0-7,12-31 python3 -Bu matrix_followup.py --short-only` 仅接续 8K 和 16K C8 配对。散热问题处理后，去掉 `--short-only` 会先复用现有 64K C8 同轮 GM，单独复测 `-buf2` 候选。监控出现告警时停止队列，已启动时不要重复提交。

在 Windows 本目录执行 `python -X utf8 -B matrix_pull.py --safe`，更新 [本轮工作簿](long-v2/safe-r1/reports/KV矩阵.xlsx)。导出时对照冻结历史摘要、容器参数和读取失败日志。发生读失败的单元即使调度器报告命中，也不参与收益计算；请求明细、日志和失败计数保留。历史未绑核结果另存于原目录。
