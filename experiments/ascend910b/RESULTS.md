# 2026-11-16 首次执行记录

续跑记录见 `E2-E3.md` 和 `E4.md`：依赖拆分已执行，同步候选G0/G1和固定KV一致性通过；E4短诊断已暴露选型问题，当前22／31。下文为首次窗口归档；当前状态以OpenSpec任务表和续跑记录为准。

对应变更：`strata-expert-cache-ascend910b`。状态：E0完成，E1原版模型/图对照与采集器完成，固定KV原版探针通过、候选一致性及后续阶段待验；不是Strata功能或收益验收报告。

## 已取得的证据

|任务|结果与入口|
|---|---|
|1.1 环境冻结|`evidence/environment.json`：ARM64、Ascend910B4-1、NpuArch2201；原版插件/vLLM SHA、镜像索引和arm64子manifest；35B全部10个分片SHA|
|1.2 PR审查|`evidence/source-review.md`：两个PR固定SHA已fetch，仅作参考；未合并A5/MXFP或旧0.25接口|
|1.3 窗口|`evidence/window-plan.md`：保留原容器ID，精确停止原容器；不运行会删除原容器的systemd stop分支|
|1.4 上板算子|`evidence/e0-smoke.json`：INT8 GMM真实NZ格式29与CPU结果完全一致；1MiB pinned双流event搬运逐字节一致|
|2.1 单卡原版整模|`evidence/e1-baseline.log`与`evidence/e1-smoke-run/`：35B原生W8A8、MRV2/eager、BF16、TP/DP1；2/2请求128输入+32输出，无MTP/prefix缓存|
|2.2 正式参数参考|`evidence/e1-formal-eager-*`和`evidence/e1-formal-graph-*`：64K、maxseq16、batch4096、0.90预算；同一冻结输入C8、16/16请求成功，均1024输入+32输出；graph捕获1–16并实际FULL回放8 tokens|
|2.3 采集器|`benchmark.py`、`test_benchmark.py`、`audit_run.py`：5项口径测试通过；2条/16条/16条真实逐请求数据独立复算一致；输入/配置/脚本SHA随轮保存|

单层最小算子通过不代表真实256专家层布局已通过。服务配置maxseq16与真实decode batch16也不是同一事实；本轮明确观察到8-token FULL执行，不据此宣称正式C16达标。

## 修正与兼容性结论

首次手工指定FP16导致原生W8A8 GMM2报161002：per-token A8W8的FP16 scale/output组合不支持。失败日志原样保存为 `evidence/e1-float16-failed-e1-baseline.log`，使用checkpoint原生BF16后解决；没有修改引擎源码或checkpoint。官方op-plugin文档A2/A3 scale类型与实测吻合，见 `evidence/official-npu-grouped-matmul.md`。

模型权重加载日志约35.5 GiB。该值仅为原版加载占用，不能当作净非KV运行峰值或可节省量。9.2.1镜像与26.0.rc1宿主组合通过了本轮算子/模型/graph实测，仍存在allocator的32-padding提示，不将这些测试写成官方全栈兼容认证。

Graph启动时关于KDA causal-conv fallback的通用警告仍存在，但本模型实际捕获/回放成功；不把警告误判成Qwen GDN不支持。日志里的“V1 engine”是上游引擎名称，runner实为MRV2，不据此误判选择器失效。

## 验收状态

|门禁|状态|
|---|---|
|G0 单层搬运/路由/精度|NOT_RUN；只有合成最小算子证据|
|G1 整模保真|NOT_RUN|
|G2 净显存|NOT_RUN|
|G3 吞吐收益|NOT_RUN|
|G4 容量收益|NOT_RUN|
|G5 稳态可靠性|NOT_RUN|
|G6 对照收益|NOT_RUN；原版正确图覆盖参考已建立，候选未运行|

本轮短探针可能包含首次编译开销，且不满足完整输出1024、冻结验证集、三轮配对等正式条件，因此不报告收益比。

## 下一步依赖

任务2.4要求同时验证B0和候选KV一致，而候选要到E2/E3才实现；“通过本阶段才进入下一阶段”与此构成依赖循环。已提供 `evidence/proposed-task-order.patch` 待确认：E1冻结并验证原版，E3接入后新增独立候选KV必过门禁。保留全部条件，G0–G6不变，未自行改动任务表。

原版固定8GiB KV已通过：`evidence/e1-fixed-kv-eager.log` 明确记录 `kv_cache_memory_bytes` 生效、跳过自动预算计算；397,585 token容量、64K请求的容量估计6.07倍；`evidence/e1-fixed-kv-eager-probe/` C8的16/16请求成功并独立复算。

日志记录10个attention层的view shape `(2,3276,128,2,256)`、30个Mamba层的逻辑/物理page均2,359,296字节和两个state view；KV分组block尺寸为 `[1152,65536,65536,65536]`、LCM589824。各view可能共享底层storage，不能直接累加逻辑numel宣称“实际常驻总量8GiB”；最终双方独立storage去重字节账仍须在候选接入后核验。

任务2.4保持未勾选，候选host store/slots/加载绑定/缓存/预取均未实现。

## 维护窗口已结束

原服务于本轮结束前恢复，见 `evidence/production-restored-verify.json`：health=200，models包含 `qwen3.8-27b-w8a8`，冻结的8-token功能请求返回200、非空文本和精确8个输出token；原启动器图文/文本预热均输出 `PREFILL_WARMUP_PASS`。

恢复前后对照容器ID、image ID、入口及完整启动参数、只读模型挂载、systemd unit和三个脚本SHA均一致；原27B全部10个权重分片及JSON配置SHA完全一致。此处“恢复前”快照在本次窗口、恢复操作前生成；生产权重未挂入实验容器，不将其描述成停机前已有的完整权重审计。原container始终保留。实验容器已停止，无其客户端或worker继续占用NPU。

本轮完成8/30项：1.1–1.4、2.1–2.3、7.2；OpenSpec严格校验通过。任务2.4因依赖循环待确认拆分，申请稿见 `evidence/proposed-task-order.patch`。没有修改G0–G6阈值，没有提前完成2.4，也未执行E2及之后的候选开发。7.2记录本窗口恢复事实；后续再开窗口仍须再次运行恢复核验。
