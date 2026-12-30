"""Generate a concise hardware collection report from hardware_raw.json."""
import argparse
import json
import re
from pathlib import Path


def command_text(raw, needle):
    for item in raw.get("commands", []):
        if needle in " ".join(item["command"]):
            return item.get("stdout", "")
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    folder = Path(args.run_dir)
    raw = json.loads((folder / "hardware_raw.json").read_text(encoding="utf-8"))
    tools = raw.get("tools", {})
    npu = command_text(raw, "npu-smi info")
    pcie = command_text(raw, "lspci -vv")
    report = [f"# Ascend 950 硬件专项采集报告 {folder.name}", "", "## 采集结论", "",
              "本报告只使用原始采集文件中的实测输出。工具缺失或无法读取的项目标记为 N/A，不使用利用率推导带宽。", "",
              "## 工具能力", ""]
    report.extend(f"- `{name}`: {'可用' if value else '不可用'}" for name, value in tools.items())
    report += ["", "## 指标状态", "", "| 指标 | 状态 | 证据 |", "|---|---|---|"]
    msprof = raw.get("msprof", {})
    report += [
        f"| HBM 显存/AI Core 访存指标 | 待在线 NPU profiling | CANN msprof 可用；必须附着真实 NPU 推理进程，不能用 sleep 探测 |",
        f"| DDR 内存带宽 | N/A | 未安装 STREAM；msprof 可采 host mem，但不是独立 DDR 峰值带宽基准 |",
        f"| SSD 顺序读写 | {raw.get('ssd_direct_io', {}).get('status', 'N/A')} | dd direct I/O 原始结果 |",
        f"| PCIe 链路拓扑 | {'已采集' if pcie else 'N/A'} | lspci -vv |",
        f"| PCIe/CCU/SIO/UB 计数器 | 待在线 NPU profiling | msprof `--sys-interconnection-profiling=on` |",
        f"| HCCL 通信 | 待在线多卡 profiling | msprof `--hccl=on` |",
    ]
    report += ["", "## SSD 结果", "", "```json", json.dumps(raw.get("ssd_direct_io", {}), ensure_ascii=False, indent=2), "```", "",
               "## msprof 采集约束", "", json.dumps(msprof, ensure_ascii=False, indent=2), "",
               "`msprof` 必须对真实 NPU 推理进程采集；非 NPU 程序会返回无 profiling data。`host-sys` 的 disk 采集依赖 iotop，现场不可用，因此磁盘指标继续使用宿主机 `/proc/diskstats` 与 direct I/O。", "",
               "## 原始文件", "", "- `hardware_raw.json`：完整命令输出和时间序列采样。", "- `commands`：环境探测命令、退出码和 stderr。"]
    (folder / "hardware-report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(folder / "hardware-report.md")


if __name__ == "__main__":
    main()
