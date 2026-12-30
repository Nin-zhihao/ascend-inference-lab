# 910B 实验执行记录

对应变更：`openspec/changes/strata-expert-cache-ascend910b`。只有任务表勾选项完成；本目录不是整体通过声明。

## 已实现工具

- `freeze_remote.py`：环境、镜像/源码/原服务脚本和35B所有10个分片SHA冻结。
- `window_remote.py`：原容器ID/脚本校验、独占窗口、隔离容器及恢复。仅控制明确命名的容器，保留旧容器。
- `e0_smoke.py`：真实arch22 INT8/NZ GMM与pinned双流event搬运。
- `launch_baseline_remote.py` / `launch_phase_remote.py`：原版eager冒烟和正式参数eager/graph，启动配置单独留证。
- `freeze_smoke_inputs.py`：CPU tokenizer、关闭thinking、冻结128个精确token ID，保留assistant后缀。仅为冒烟，不是完整混合领域验证集。
- `benchmark.py`：固定token、零重试、SSE逐事件时间、逐请求usage和错误；输入SHA和启动配置随每轮保留，输出目录禁止覆盖。
- `test_benchmark.py`：5项口径测试，覆盖失败墙钟分母、usage错误、无DONE、metadata时间和分位数。
- `audit_run.py`：独立复算成功/失败数、吞吐、TTFT/E2E/TPOT分位数，不导入基准汇总代码。

## 使用约束

`ssh arm-lab.invalid`连接当前ARM机器。远端实验目录 `/home/armuser/strata-910b-poc-20261116`，容器 `strata-910b-e0-20261116`，端口127.0.0.1:18081。不得运行原systemd的stop分支（会删除原容器）。旧服务占用单卡，只有在已授权窗口内停止。

基准吞吐分母从最早实际HTTP发送到最后完成，含所有失败请求耗时；ThreadPool为闭环负载，线程队列等待不混入服务响应时间。保存SSE的原始JSON事件及接收时刻；多token块不作逐token ITL。TPOT是按usage token数计算的内容段平均，记录其客户端SSE分块局限。预热与首次编译不得混入正式数据。

E1已证明单卡原版35B W8A8可生成；初次FP16失败，使用checkpoint原生BF16解决，源码未修改。详情见 `evidence/e1-baseline.log` 和 `evidence/e1-smoke-run/`。冒烟2/2请求均为128输入+32输出，包含首次编译，不能作为性能值或缓存收益。

原27B服务已从第二次维护窗口恢复并经功能请求、配置及10个权重分片哈希复核。OpenSpec当前22／31：同步候选及G1记录在 `E2-E3.md`，缓存／预取上板和选型问题在 `E4.md`，第一次窗口保留在 `RESULTS.md`。当前配置还未通过正式收益验收。

本地官方GMM文档副本获取自 https://raw.githubusercontent.com/Ascend/op-plugin/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_grouped_matmul.md 。该文档A2/A3的scale支持FP32/BF16/INT64，不含FP16；实际9.2.1二进制的161002日志为直接证据。Master文档是辅助参考，不能替代当前版本实测。
