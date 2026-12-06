#!/usr/bin/env bash
# 一键运行：单元测试 -> 三模式对照实验 -> 多进程崩溃恢复演示
set -euo pipefail
cd "$(dirname "$0")"

echo "########## 1/3 单元测试 ##########"
python3 -m unittest discover -s tests -v

echo
echo "########## 2/3 三模式对照 + 逐步核对 ##########"
python3 -m pipeline_cache.experiments

echo
echo "########## 3/3 进程丢失恢复演示（真实子进程） ##########"
python3 -m pipeline_cache.crash_demo
