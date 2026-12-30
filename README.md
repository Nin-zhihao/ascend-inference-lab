# Ascend Inference Lab

昇腾推理优化实验源码快照，整理于 2026-12-30。当前主线是 910B 上的 KV 分级卸载：比较原生重算、主存恢复和 SSD 回读，分别验证性能、输出精度及缓存来源。其他目录保存专家卸载、量化、图执行和多卡基线实验。

**公开脱敏版。** `arm-lab.invalid`、`x86-lab.invalid` 是示例 SSH 目标，`arm-lab`、`x86-lab`、`a2-lab` 是主机代称，`labuser`、`armuser` 为示例账号。实机运行前须按部署环境核对主机名校验、路径、镜像、卡号及权限。历史脚本不是通用安装程序。`native-swiglu.patch` 仅保留源码，未分发其依赖的 `w8_swiglu_910b.npz`。

## 从这里开始

| 方向 | 入口 | 用途 |
|---|---|---|
| KV 卸载 | [阶段复盘](docs/910B-KV卸载阶段复盘-2026-12-28.md)、[HiCache](experiments/ascend910b/kv-offload/README.md) | 技术选型和历史对照 |
| Mooncake | [实验说明](experiments/ascend910b/kv-offload/mooncake/README.md)、[矩阵入口](experiments/ascend910b/kv-offload/mooncake/matrix.py) | 分级缓存、预取、长上下文、性能对照 |
| ARM 适配 | [调度补丁](experiments/ascend910b/kv-offload/mooncake/patches/arm-gms-align.diff)、[回读验证](experiments/ascend910b/kv-offload/mooncake/arm-smoke/offload_verify.py) | MTP2、ACL Graph、外部恢复与物理读量 |
| 正式精度 | [RULER v2](experiments/ascend910b/kv-offload/mooncake/accuracy/README.md)、[首轮报告](experiments/ascend910b/kv-offload/mooncake/accuracy-results/ruler-v2-smoke01/report.md) | 当前精度入口，旧六位检索码仅供历史诊断 |
| 专家卸载 | [混合执行](experiments/ascend910b/hybrid/)、[W8 分页](experiments/ascend910b/hybrid/w8-55217/)、[第二轮优化](experiments/ascend910b/round2/) | CPU INT8、分页、驻留和调度；部分实验补丁保留在 evidence 下 |
| 联合优化 | [Qwen 与图执行](experiments/ascend910b/qwen4-a2-20261210/)、[RSI](experiments/ascend910b/rsi/)、[设计记录](openspec/changes/) | 保留历史方案、验证脚本和对照实验 |
| 950PR | [基线脚本](experiments/ascend950pr/scripts/)、[配置](experiments/ascend950pr/configs/) | 硬件采集、基线矩阵和统计 |

首轮 `smoke` 的四条样本在两条恢复路径上均得 100 分，8 次输出与对照的 token 完全一致。3 条输入用满生成预算，整体为 `WARN`。本次快照没有 `lite` 实机结果，不代表全量精度或并发验收通过。

## 恢复与验证

1. 在项目根目录使用 PowerShell 7 执行 `./verify.ps1`，核对原始文件清单。清单只覆盖导入文件，不含本页和归档工具。不要对清单内的文件自动转换换行符。
2. [绑核约定](docs/910B-CPU异常与实验绑核.md)适用于指定的 910B4-1 机器。确认目标主机、卡号、实验锁、Docker 镜像、驱动和模型后再运行。当前 ARM 启动器另有主机名及亲和性检查。
3. 在项目根目录的 `references/` 下独立准备 `RULER-db43f92ff634bbce1c33d1fb15858aec4bba509a/scripts/`、`english_words.json`、`hotpotqa-mirror.json`、`qwen36-arm-tokenizer.json`。版本和摘要见 [prepare.py](experiments/ascend910b/kv-offload/mooncake/accuracy/prepare.py) 与 [scoring.py](experiments/ascend910b/kv-offload/mooncake/accuracy/scoring.py)。即使已恢复冻结清单，评分仍需对应的官方评分脚本。
4. 未随仓库发布的本地数据包 `ascend-inference-lab-local-data` 包含 v2 清单、smoke golden、原始请求和日志。先运行 `./verify.ps1 -Root ../ascend-inference-lab-local-data`，仅在空白位置按原相对路径恢复其 `experiments/` 子树。不要覆盖已有基线。没有数据包时按精度说明重新准备清单和基线，不能视为原始记录。
5. 进入 `experiments/ascend910b/kv-offload/mooncake`，按精度说明安装锁定依赖，执行 `python -m unittest accuracy.test_accuracy`。`--dry-run` 不连接实机，整体 `INVALID` 为预期结果。历史性能回放另需原工作区证据目录。

## 保存范围

本项目为源码快照，不是完整部署镜像。未收录独立仓库历史、第三方源码树、权重、虚拟环境、构建上下文、历史大规模证据、原始数据集及报表附件。历史文档中的外部路径和部分附件链接仅在原工作区可用。校验清单对应公开版，不对应内部原始文件。

下表记录原工作区独立仓库的 HEAD，供追溯，不代表所有历史实验都使用这些版本。

| 目录 | HEAD |
|---|---|
| Strata | `13eedf552417a6a791a7d13c6597e24300ee3a09` |
| magnon | `0768e0d30066c1b0ed6fd4171b5044cbf788108b` |
| seppia | `021207f58a758623866f6794441338b2a6e55b82` |
| RSI-infer | `2df2f6258d03d2bd4fd8f59bd317dba4d675d4ba` |
| RSI-infer-sha256 | `27c336069ea9c51a7f7f36ce5b082d22d4026a8518c6a78698ccf0fada88bd89` |
