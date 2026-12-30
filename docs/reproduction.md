# 从复算到实机复现

## 离线核对

从仓库根目录在隔离环境中运行，使用 Python 3.13 和 Matplotlib 3.11.2。已有相同环境可直接运行首页命令。

~~~bash
uv run --no-project --python 3.13 --with matplotlib==3.11.2 python benchmarks/plots/render.py --check
uv run --no-project --python 3.13 python benchmarks/check.py
~~~

Windows 可另运行 ./verify.ps1 校验 [源文件清单](../SOURCE-SHA256.txt)。清单延续原有覆盖范围，不包括新专题和绘图产物。绘图校验比较字节，字体渲染库差异也可能引起变化。[统计说明](../benchmarks/README.md)列出投影来源。公开材料可复算汇总，不能重建请求日志或重新判定全部输出。

## ARM 高并发实验

对照[报告](910B-KV卸载阶段复盘-2026-12-28.md)、[启动器](../experiments/ascend910b/kv-offload/mooncake/arm-smoke/run.py)和[轮次选择器](../experiments/ascend910b/kv-offload/mooncake/arm-smoke/repeat.py)。以下为历史条件，不是可直接部署的镜像。

1. 鲲鹏 920，单卡 910B4-1，CANN 9.2.1、vLLM-Ascend 0.30.0、Mooncake 0.3.14.post1。两侧固定同一镜像、Qwen3.6-35B-A3B ModelSlim W8A8、TP1、BF16 KV、14 GiB 设备缓存。核对镜像摘要及补丁版本。原性能矩阵不含后续分块修正。
2. GM 开设备前缀缓存、图和 MTP2。GMS 另启用外部存储，主存池参数 6GB，容器限额 48 GiB，关闭预取。按输入长度配置 SSD 上限与进程缓冲，单位 GiB：1K 至 8K 为 8/1，16K 与 32K 为 24/1，64K 为 48/2，128K 为 48/4。
3. 每组以 C4 发首问，输入 L−256，生成 128，等待 12 秒。固定 GM 首答，再接 128 token 问题，使续问输入总长为 L，输出固定 1,024。保持两侧回访顺序一致。历史数、组数及交替顺序见[负载表述](kv-offloading/README.md)。
4. 核对实际并发、图重放、缓存来源、抢占、读盘和内存峰值。异常轮单列，不混入有效配对。性能与[严格精度](kv-offloading/accuracy.md)分别报告。

## 不能直接运行的部分

模型、定制镜像、ARM wheel、上游 19472.diff、冻结首答与完整日志需另备。选择器依赖运行目录 long-v2/configs/matrix.json，公开的[配置模板](../experiments/ascend910b/kv-offload/mooncake/configs/matrix.json)不代表已还原该目录。启动前逐项核对挂载、设备隔离和[绑核约束](910B-CPU异常与实验绑核.md)；对应故障主机的宿主及容器进程均须使用 0-7,12-31，并检查实际线程亲和性。

RULER 固定版本 db43f92ff634bbce1c33d1fb15858aec4bba509a。按[样本准备代码](../experiments/ascend910b/kv-offload/mooncake/accuracy/prepare.py)准备上游 scripts、english_words.json、hotpotqa-mirror.json 和 qwen36-arm-tokenizer.json，核实 LFS 文件实体及清单。它们不包含在离线绘图环境中。
