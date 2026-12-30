"""通过已配置的 SSH 执行标准输入中的 Python，避免跨 shell 转义。"""
import argparse
import pathlib
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("script", type=pathlib.Path)
    parser.add_argument("--host", default="arm-lab.invalid")
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", args.host, "python3", "-"],
        input=args.script.read_bytes(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(result.stdout)
    sys.stdout.buffer.write(result.stdout)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
