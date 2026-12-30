# Tasks

## 1. 复现 #55217 的 C4 分页加速

- [x] 1.1 引用[社区结果](../../../专家卸载调研.md:436)，查看现有本机记录，指出 256→256 共同窗口下主机分页 B 和图内分页 D 哪些结果可直接使用。
- [x] 1.2 仅补缺失的一侧或两侧，默认各一轮。沿用已有镜像、资源保护和短答检查；确认实际并发 4、后端与 D 图重放、输出完整。已有有效配对无需启动服务；受阻时记录原因并停测。
- [x] 1.3 按[设计](design.md)给出本机两侧速度、倍率及与社区的差距；不可比则说明未能判定及原因。若动过服务，确认恢复原状态。到此结束。

## 2026-12-12 补测：C4 稳态吞吐达到主机同步分页的 6.59 倍

单卡 910B4-1、Qwen3.6-35B-A3B ModelSlim W8A8，256 输入、256 输出。两组使用同一个[镜像和槽表](../../../experiments/ascend910b/hybrid/w8-55217/evidence/v2-dec11-qualification/gather-freeze.json)，4 层全驻留、36 层分页，共 6,400 槽。用[实验脚本](../../../experiments/ascend910b/hybrid/w8-55217/run_community_c4.sh)分别预热一批，计时两批，每批 4 个相同来源的请求。两组按相同顺序使用相同输入，关闭 MTP、跨层预取和前缀缓存。

| 路径 | 第一批稳态 tok/s | 第二批稳态 tok/s | 合并稳态 tok/s | 含输入处理的整轮 tok/s |
|---|---:|---:|---:|---:|
| [B 主机同步分页](../../../experiments/ascend910b/hybrid/w8-55217/evidence/community-c4/B/requests.jsonl) | 21.06 | 18.63 | 19.77 | 11.55 |
| [D 设备分页和图内换入](../../../experiments/ascend910b/hybrid/w8-55217/evidence/community-c4/D/requests.jsonl) | 138.93 | 122.72 | 130.32 | 94.17 |

按 `community_replay.py requests.jsonl 4` 统计第 32 至 224 个输出的共同窗口，每批各计 765 个 token。按总 token 数除以总窗口时间，本机 D/B 为 **6.59 倍**。社区单 A3、Qwen3.5、每层 128 槽为 24.92 → 203.23 tok/s（8.16 倍）。本机 D 的绝对吞吐低 35.9%。卡型、模型和槽表均不同，无法单独归因。整轮倍率 8.15 不能拿来对照社区稳态倍率。本轮没有比较全驻留或验收净显存。

两侧短答均为 `4`，各 8 个计时请求都完整输出 256 个 token。B 的 36 层为 `acl_sync_mmap`，C4 解码日志 0/512 步重放；D 为 `acl_mapped_device`，开启 gather 和预填充页表交接，C4 解码日志 513/513 步重放。**8 对自由生成序列有 7 对 token 哈希不同**。现有记录不含逐步 logits，无法判断首处分歧的原因，也不能保证后续路由负载一致。数据仅代表这次服务吞吐观察，精度等价待确认。

远端同一工作目录下保留 `community-candidate.55y8Qz` 和 `community-graph-gather.i5ZWAR` 的日志。两容器已退出，无 OOM，退出后卡上均为 3,417 MiB，已清理临时权重副本，原队列已接手。获准中断的 C32 保留 34 条请求，未自动续跑，不能按完整容量实验统计。

## 2026-12-12 首次尝试：受阻停测，B/D 均未运行

**首次未能判定。** [社区 C4 参考](../../../专家卸载调研.md:436)为主机分页 24.92、图内 Triton 分页 203.23 tok/s（约 8.16 倍）。首次未测 B、D，获准暂停 C32 后重开 1.2 和 1.3。

在 `labuser@x86-lab.invalid:/home/labuser/workspace/strata-w8-55217/` 查到的 `screen-base.FwEkGB/cells/256-256-c4/summary.json` 是全驻留 eager，不能作分页基线。未找到可复用的 B 或 D 请求流。

唯一的 910B4-1 正在运行 `strata-hybrid-capacity-scan-candidate.hrwPq6` 的 8192→1024 C32 容量试验。服务日志显示 31 个请求解码、1 个排队；`service-qualification.WXjO1w/v2-board.lock` 非阻塞申请返回锁冲突。按 1.2 停测分支退出，未启动测试容器或变更原服务。
