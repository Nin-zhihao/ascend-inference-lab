# 910B 推理优化 RSI 控制器

RSI（recursive self-improvement）控制器负责提出候选、验证和保存证据；模型或 CANNBot provider 不能直接控制设备或更改评测合同。当前实现包含本地 dry-run、fixture 验证和远端 SGLang worker，支持固定的 eager smoke 与 Graph C8 基线。候选评测循环仍未开放，worker 不接受 Agent 提供的命令、模型路径或参数。

## 操作手册

首次使用从下方离线演练开始。当前可信 worker 仅登记两种固定基线；候选构建、正确性和四格配对通过可信回调接入，测试使用模拟数据，没有开放远端候选命令。一次基线、一次模型正确性验收和一次正式竞速是三件不同的事。

### 本地运行

在 `experiments/ascend910b` 目录运行：

```powershell
python -m unittest discover -s rsi -t .
python -m unittest test_benchmark
python -m rsi.cli plan benchmark -- --requests 2
```

`plan` 输出登记脚本、脚本 SHA-256 和参数，但 `executed` 和 `remote_access` 始终为 `false`。重放时核对 `script_sha256`、`command` 和 `arguments`；脚本或参数不同就不是同一次计划。没有激活虚拟环境时，可将下列命令中的 `python` 替换为 `uv run --offline --isolated python`。

### 受限执行与停止演练

`AllowlistRunner` 由可信控制器在执行机上创建。操作者指定受信代码根、独立的本轮目录、登记命令和完整参数。只向 Agent 暴露命令名与参数匹配接口，不向其开放构造器、SSH 或进程环境。每个实例最多执行一次；`run_queue` 串行执行，一项失败即取消本批后续任务。不要把历史证据总目录作为本轮目录。

| 命令 | 允许参数与用途 |
| --- | --- |
| `profile-summary` | `<trace目录> <新摘要.json>`，读取本轮 trace。 |
| `audit` | `<基准目录> --inputs <输入.json>`，要求尚无 `audit.json`。 |
| `smoke` | 无参数，仅在已获授权的 Linux 目标机上运行固定 worker。 |
| `graph-c8` | 无参数，需单独授权。只运行一次 W8A8 Graph 基线，固定 8192 输入、1024 输出、并发 8、40 条请求。 |
| `benchmark` | 仅可预览固定输入、冻结文件、输出目录和请求规模。独立执行会绕开服务门禁，因此执行端拒绝该入口。 |

文件参数只能是本轮目录内的相对路径，不允许链接、上级目录或外部 URL。凭据由执行环境管理，`plan` 不会返回环境或进程输出。

在 `experiments/ascend910b` 下执行以下命令即可复现保护停止。它们使用临时目录和模拟设备，不连接服务器：

```powershell
python -m rsi.cli plan smoke
python -m unittest rsi.test_protection rsi.test_review -v
```

测试对同一冻结栈分别注入 `Alarm`、100°C、第二个服务进程亲和性漂移和设备错误。每次应仅启动首项，取消一项，重试零次。测试根据锁中的 `run_id` 回读 `launch.json`、`fingerprint.json` 和 `result.json`，核对停止原因及人工恢复标记，并验证再次启动被拒绝。模拟结果不是实卡证据。

## 数据与证据

`rsi.adapters` 只读取已有 JSON，不启动实验或重算统计量。输出均增加 `schema_version: 1` 和 `source_schema`。benchmark 和 audit 还需调用方提供 `framework`、`mode`，它们本身不能证明两次运行可配对。

| 入口与原始输入 | 输出字段与限制 |
| --- | --- |
| `load_benchmark_summary`：`benchmark.py` 的 `summary.json` | 保留 `attempted/valid/failed/passed`、`wall_s`、`output_tokens_s` 及 `metrics` 下 `ttft_s/tpot_ms/e2e_s` 的 `mean/p50/p95/p99`。零有效请求时保留 `null`，不补零。 |
| `load_audit_report`：`audit_run.py` 的 `audit.json` | 仅接受 `passed: true`，保留 `passed/rows/valid/wall_s/output_tokens_s/audit_sha256/input_sha256_verified`。审计通过只证明复算一致，不能覆盖基准失败。 |
| `load_freeze_manifest`：基准的 `freeze.json` | 提取正整数 `input_tokens`、64 位十六进制 `input_sha256` 和对象 `engine_launch`。 |
| `load_profile_summary`：`profile_summarize.py` 的输出 | `source_path` 指向原文件，`profile` 保留完整记录，要求 `trace_files` 非空并含 `cpu_stage_tags`、`observed_memcpy_gmm_kernel_tags`、`csv_headers_rows`。不作为正式跑分。 |

缺少必需字段时抛出 `ContractError`。`EvidenceBundle(root, task_id, run_id)` 在 `<root>/<task_id>/<run_id>/` 下独占新建 JSON。先用 `write_json` 写入经过筛选的原始结果、命令和身份字段，最后用 `seal` 生成 `index.json`，记录目标、候选、状态、原因和文件摘要。`candidate` 和 `rejected` 必须引用同任务、同目标的 `baseline`；`stopped` 可在基线产生前记录。`restore()` 校验关联基线与文件摘要，缺索引或摘要不符时不得恢复为有效结果。封存不提供外部防篡改签名。

禁止向归档传入完整环境、SSH 配置或未筛选的凭据。归档器额外遮蔽敏感键、认证头、带认证的 URL 和常见凭据参数；推理 token 数、吞吐和整数 ID 序列按数值保留。自由文本无法靠规则识别所有秘密，调用方须控制来源。

候选文件必须处于本轮允许目录，且不得触碰评测器、输入、冻结合同、RSI 控制器或 OpenSpec 变更。候选通过配对裁决后只标记为 `manual-review-only`，不自动 commit、merge 或部署。

### 候选演练与复核

按 [离线集成测试](test_review.py) 接线。`stage_candidate` 的输入是独立、可信且不含凭据的源码树、全树摘要、尚不存在的外部目录，以及获准文件的完整 UTF-8 文本。它只接受已有普通文件，保留 `src/` 和 `patch.diff`。源码副本不是执行沙箱，不能在控制器进程里直接执行候选代码。拒绝时调用 `rollback()` 核对并返回未改动的基线，不自行清理目录。

1. 冻结基线包中的 `contract.json`，记录基线源码、策略、正确性参考及 [fastpath 验收规范](../../../openspec/changes/native-fastpath-ascend910b4/specs/native-910b4-fastpath/spec.md) 的摘要。`candidate.json` 标识本次候选。预算按单次执行计，初筛与确认各四格，每格至少三对，完整一轮至少 48 次。这不是设备运行授权。
2. `gated_measurement` 接收可信的构建、验证和测量回调。先核对 `build.json`，再查 `correctness/reference.json`、`case-*.json` 与 `passed.json`。输出、token 和路由精确匹配，logits、状态按冻结绝对误差比较。首次失败停止，不得跳过缺项。
3. `run_pairs` 只接受登记的 SGLang Graph 正式记录。控制器需事先核实运行时指纹、模型、资源、采样、窗口和不相交输入集，将合同摘要与两侧产物摘要写入 `policy.json`。`screen`、`confirm` 各登记 `1024-128-c8`、`1024-128-c16`、`8192-1024-c8`、`8192-1024-c16` 的输入群摘要。不同摘要不能单独证明请求无交集。
4. 从 `runs/NNNN.json` 追踪原始运行引用。每格交替 AB、BA，计算提交吞吐配对比中位数。单侧符号检验统计超过 `1 + noise_fraction` 的配对数，平局计作未超出；显著性水平 `alpha` 与轮数必须预先登记。即使全胜，最小 p 值也只有 `2^-rounds`。测试参数仅用于演练。两个阶段须有至少两个相同格达到 1.15 倍且通过检验，各格不得低于 0.95 倍。
5. `finalize` 复算 `comparison.json`，核对基线和门禁后封存 `patch.json`、`decision.json` 和 `index.json`。只接受 `restore()` 校验通过的决策。`state.json` 用于恢复检查，`interrupted` 或 `protection-stop` 必须人工核对；不要重新提交旧批次。未封存的失败目录只作排障证据。

## CANNBot 工作流

`python rsi/probe_cannbot.py` 只读检查当前目录和用户目录下的 `.cannbot/plugins/*/workflows/*.md`、命令、Python 包和端点配置是否存在，不打印配置值。发现文件不代表服务可用。当前本地和目标机的探针均为 `unavailable`，没有调用真实 CANNBot。

可信控制器可用 `CANNBotProvider(root, workflow, revision, cann, invoke, timeout_s)` 绑定工作流。`workflow` 相对 `.cannbot/plugins`，`revision` 为操作者事先核对的文件 SHA-256。`invoke(request, timeout_s)` 由可信宿主实现，负责强制超时并抛出 `TimeoutError`。这是 RSI 内部版本 1 接口，不是对上游 HTTP 协议的假设。宿主应回传相同的 `schema_version/workflow/revision/architecture/cann` 和 `state`，只有 `supported` 允许请求计划。缺少宿主、身份漂移、超时或架构不支持均不执行候选。不得把模型输出当成命令。测试使用模拟宿主，不证明设备或上游支持。

向 `propose` 传入 `bundle` 时，控制器在请求前记录 `provider/context.json`，成功后写 `candidate.json`。两者通过工作流路径、版本和上下文摘要关联。`knowledge` 输入使用原始记录列表，验证过的经验须匹配架构、框架、模式、模型、栈及工作负载；910C 和 950 资料只能是 `reference-only`。诊断分数表示排查顺序，不表示增益；`collect-observations` 要求先补测。

## SGLang 指标口径

`load_sglang_cell(directory, mode)` 读取 `w8_service_cell.py` 保存的 `manifest.json` 和 `summary.json`。该客户端根据已提交的 token ID 计时，包括无可打印文本的 token。`committed_tok_s` 是整个窗口内成功提交的 ID 数除以墙钟时间，不是 `steady_decode.tok_s`。延迟只保存原有 P95，错误数为 `attempted - ok`。没有观测到要求的并发、图模式不符或关键计数缺失时拒绝比较。

`python -m unittest rsi.test_services -v` 使用[历史 Graph 快筛样本](../hybrid/w8-55217/evidence/v2-dec11-qualification/graph-primary-pair.tESz0V/)核对映射，并离线重放下方已封存的实机结果。历史 C8 实际达到八行，C16 只观测到十五行和五行，不能作为 C16 结果。

### Graph C8 单轮快筛

`python -m rsi.cli plan graph-c8` 只预览。获得本轮授权后，可信执行端将 `graph-c8` 映射到 `worker_remote.py --graph-c8`。它与 smoke 共用设备锁和保护逻辑，但使用独立的 `GRAPH_RUNTIME` 和历史镜像 ID `9bb457…`。启动前校验模型配置、索引、十个权重分片、输入与脚本摘要。服务健康并通过运行栈检查后，直接运行一次 `w8_service_cell.py`，不另发 smoke 请求。启动和客户端各限 600 秒。失败时先按下方恢复清单处理，不接续其他负载。

远端 `audit_service_stream.py` 从 `cell/requests.jsonl` 和 `cell/server-window.log` 复算指标、输出摘要及解码图步数。离线复核先用 `EvidenceBundle.restore(require_baseline=True)` 检查封存摘要，再用 `load_graph_baseline(bundle.path)` 核对身份、退出状态和审计值。`provenance.json` 记录远端原件位置和摘要，本地只保存筛选后的字段，未归档请求正文、完整日志和稳态分段统计。

[本轮实测](evidence/sglang-graph-c8/run-20261226T082616Z-f8602fd4/normalized.json)在 142.063 秒内完成 40/40 条请求，提交 40,960 个输出 token，吞吐 288.32 token/s。P95 首 token 延迟 8.049 秒、每个后续 token 耗时 26.048 毫秒、端到端延迟 32.232 秒。5,120 个解码步骤均为 C8 Graph，不代表预填充也使用图。93 次设备采样健康均为 OK，最高 68°C。逐条输出摘要与同输入的历史基线 40/40 一致。历史容器未配置相同的绑核限制；本轮 `scope=quick` 仅验证服务和指标链路，不证明候选正确性或性能提升。

### vLLM-Ascend 与性能诊断

`load_vllm_probe(directory, health_http=..., reference_sha=...)` 只读 `manifest.json`、`requests.jsonl`、`summary.json` 和 `audit.json`，要求 `vllm serve` 使用 `ascend` 量化，登记模式为 `--enforce-eager` 或 `FULL_AND_PIECEWISE`。配置不代表实际回放。提供同一服务的 `/health` 响应码，以及冻结的按请求顺序拼接各自 SSE 文本所得字符串列表的 `canonical_digest`。缺少任一项对应状态为 `None`，不得视作通过。`passed` 只代表基准请求成功，文本相同不能替代 token、路由或状态门禁。

`service_metric(record, "ttft_s", "p95")` 等读取原始统计。vLLM 的首末非空文本和 SGLang 的首末已提交 ID 不是同一计时口径。`require_service_identity` 检查框架、模式、模型、目标、合同和来源；历史 probe 未绑定正式目标，不能晋级。缺字段、无有效样本的延迟、不支持的分位数或非有限值会抛出 `ContractError`，上层应标记不可比较，检查版本和原始请求后再处理，不补零、不重跑。

`rsi.profiling.profile_phase(summary_path, trace, "decode")` 支持 `prefill` 和 `decode`。每个运行单独使用一个目录，目录名就是运行 ID。输入为 `phase_profile_w8.py` 摘要与匹配 SHA-256 的压缩时间线，或 `profile_summarize.py` 摘要与相对路径唯一匹配的原始时间线。只用同步区间并集除以阶段墙钟估计等待占比，不能累加嵌套时长。可传同目录的 `runtime=Path(...)`，需含 `run_id`、`phase`、`trace_sha` 和 `counters`，例如 `graph_replay_count`、`graph_fallback_count`、`acl_count`、`metadata_transfer_count`、`metadata_transfer_bytes`。缺少显式标注时不将通用 memcpy 折算成 metadata；冲突或错配时核对采集目录、阶段和摘要。`collect-observations` 表示需要补采，不是瓶颈结论。

## 910B4 设备边界

`worker_remote.py` 只运行已核对的 SGLang W8A8 模型和冻结输入。先读[绑核与异常处理](../../../docs/910B-CPU异常与实验绑核.md)，核对主机、启动 ID、线程对和实验前后的内核日志。SSH stdin 执行时调用方必须使用 `taskset -c 0-7,12-31 python3 -`；容器另设同一 cpuset。worker 先独占创建 `device-0.lease` 并确认空卡，再只读挂载模型。保护线 100°C 是本项目停止条件，不是厂商温度上限。

### 授权后单次 smoke

只在已批准的 Linux 目标机上执行。先完成绑核文档的主机、线程对、启动 ID 和内核检查，确认 `npu-smi info` 空卡、健康正常、温度低于保护线，`18082` 空闲，没有遗留锁。确认本轮已审核的脚本 SHA-256 与本地 `plan smoke` 一致，且目标机已部署该文件、固定模型、输入、镜像和非交互式 Docker 权限；不要自行安装或变更权限。从已审核的 `experiments/ascend910b` 目录执行一次：

```bash
taskset -c 0-7,12-31 python3 -I rsi/worker_remote.py
```

通过可信 stdin 传输时等价入口为 `taskset -c 0-7,12-31 python3 -I -`。不追加 Graph 参数，不在连接中断后重发。启动等待最多 600 秒，单个固定输入最多生成 4 个 token，请求超时 180 秒。记录输出 `evidence_dir`；在 `/home/labuser/workspace/strata-w8-55217/rsi-smoke/<run_id>/` 检查 `result.json` 的 `smoke_passed`、`retries=0`、`human_recovery_required=false`、`response.json` 非空输出、`container.json` 的 `exited`、锁已释放。复查空卡和同一启动内核日志。任一条件不满足转入人工复核，不能把单次连通性测试当作候选正确性验收。

### Graph C8 单次复验

在 `experiments/ascend910b` 下运行 `python -m unittest rsi.test_services.ServiceTests.test_real_smoke_replays_without_promotion_or_baseline_replacement` 可离线复核[本轮裁决](evidence/sglang-graph-c8/smoke-6.3-20261228T012746Z/decision.json)。[索引](evidence/sglang-graph-c8/smoke-6.3-20261228T012746Z/index.json)关联冻结基线，子目录按远端运行编号保存筛选后的请求、监控和命令；完整原始流和日志留在 `provenance.json` 指向的远端目录，离线回放不重新下载原始日志。

本轮在 `baseline-ready` 后进入 `smoke-running`，通过 `IterationState.dispatch` 在调用固定 `graph-c8` worker 前预留唯一一次预算。worker 审计请求流并校验冻结的输出集合摘要；不一致即停止，保留租约待人工复核。成功后由操作者收集证据，`rsi.smoke.seal_smoke` 逐条核对输出摘要及设备记录并封存，`replay_smoke` 从索引复核。`smoke-verified` 是终态，不能晋级或充当基线。该检查只覆盖固定负载的输出一致性，不替代候选构建、logits、路由、状态检查或配对性能验收。

### 停止后人工复核

1. 暂停调度。按 `device-0.lease` 的 `run_id` 找到本轮目录，核对 PID、`result.json` 的 `stop_reason`、`cleanup_error` 和 `human_recovery_required`。缺少结果文件按异常中断处理，不自动清锁。
2. 核对 `preflight.json`、`launch.json`、`fingerprint.json`，确认主机、启动 ID、镜像、源码、输入、设备及进程范围。按单调时间对照 `npu.jsonl`、`monitor.jsonl`、容器日志与本次启动的内核日志。若早期失败，后续阶段文件可能尚未生成。
3. 用 `docker inspect` 只读核对本轮容器已退出，核实锁的持有进程已结束。检查 `npu-smi info` 空卡、健康 `OK`、温度已回落，排除设备错误和新增硬件告警。温控触发后先排查风道和散热，不能只看单次降温。
4. 失败时保留锁与原始证据。由操作者确认原因已排除、授权处置遗留锁后，再批准使用新 run ID 的独立实验。不得自动重试、覆盖旧目录或操作无关容器。

已执行 smoke：run-20261226T071531Z-3bb0eeb2，服务健康检查通过，输出 4 token，容器与进程 affinity 均为 0-7,12-31，结束温度 46°C。远端证据目录为 /home/labuser/workspace/strata-w8-55217/rsi-smoke/run-20261226T071531Z-3bb0eeb2。该结果只证明服务可启动并返回非空输出，不构成正确性或性能结论。首次 worker 版本误解析空响应体的 HTTP 200 健康响应而停止，失败证据保留在独立 run 目录中，修复后重跑通过。

`worker_remote.py --probe-only <已知的 smoke 容器名>` 只读检查已有容器，不重启服务，也不产生基准结果。探针在 `x86-lab` 核对到 `910B4-1`、驱动 `26.0.rc1`、固件 `7.7.0.10.220`，宿主及容器的 CANN 和 OPP 分别为 `9.0.0`。固件需通过 `sudo -n npu-smi info -t board` 读取，`NA` 不可接受。镜像使用固定仓库摘要，源码身份对容器内 `python/sglang` 下的 Python、C++、头文件和共享库按相对路径及内容计算摘要，不是 Git 提交号。

新 smoke 在生成请求前校验 `FROZEN_RUNTIME` 并保存 `fingerprint.json`。任一字段不可读、缺失或漂移时禁止进入测量。不得用本次候选的探针结果自动刷新参考值。这只覆盖运行栈，正式比较还需要模型内容、启动配置、负载和正确性合同。历史 smoke 没有该门禁，不能追认。
