# 用本地模型新建实验，不覆盖已有结果

以下命令在当前四卡容器中使用现有 `/models/Qwen2.5-7B-Instruct` 和已下载的Trace B，**没有模型下载步骤**。四卡应空闲，物理1/2/3/4对应逻辑0/1/2/3；若容器设备映射变化，先核对 `npu-smi info -m` 并更新 `configs/four_npu/experiment.json`。本例保留64请求窗口、三到达速率和三独立重复。

```bash
set -euo pipefail
cd /root/lmetric-repro
task_root=/root/lmetric-repro
run_root=$(mktemp -d "$task_root/results/local_qwen25_four_npu_rerun_XXXXXXXX")
mkdir "$run_root/bins" "$run_root/build_lib"
ln -s /usr/lib64/libssl.so.3 "$run_root/build_lib/libssl.so"
ln -s /usr/lib64/libcrypto.so.3 "$run_root/build_lib/libcrypto.so"

# 当前四卡基础计算、已有完整权重、实际模型tokenizer及匿名块转换。
.venv/bin/python scripts/four_npu/preflight.py "$run_root"
.venv/bin/python scripts/four_npu/verify_local_model.py "$run_root"
.venv/bin/python scripts/four_npu/prepare_trace.py "$run_root"

# 离线测试和release构建四策略，每个结果目录独立保存二进制。
.venv/bin/python scripts/four_npu/build.py "$run_root"

# 用Router相同版本的Rust tokenizer核对实际冻结文本和完整token IDs。
(
  cd blitz-router
  LIBRARY_PATH="$run_root/build_lib" cargo +1.88.0 run \
    -p request-sim --example four_npu_tokenizer_check \
    --locked --offline --jobs 2 -- \
    "$run_root/trace_b_64.jsonl" \
    /models/Qwen2.5-7B-Instruct/tokenizer.json \
    "$run_root/rust_tokenizer_gate.json"
)

# 单卡两请求 → 四卡16条真实轨迹 → 64条负载预跑 → 36组正式矩阵。
.venv/bin/python scripts/four_npu/pipeline.py "$run_root"

# 原始客户端时钟+后端实际token/hit/work的独立复核。
.venv/bin/python scripts/four_npu/audit_results.py "$run_root"

# 改善图表坐标，输出到新目录；根目录原报告不变。
.venv/bin/python scripts/four_npu/report.py "$run_root" \
  --output-dir "$run_root/report_final"
```

管线遇到任一门禁失败会停止后续阶段并保留失败目录。重复执行 `pipeline.py "$run_root"` 会复用已通过门禁；失败阶段使用新时间戳目录，已完成报告也会保留。`audit_results.py` 的输出为独占创建，已有审计不能直接覆盖。

每组保留最长1161-token输出并等待排空，完整矩阵需要较长时间；上一次36组正式矩阵约86分钟。所有操作默认只监听loopback，只清理本轮创建的进程组。

绘图库单独位于 `/tmp/lmetric_plot_packages`，不会加入推理进程的PYTHONPATH。该目录若被清理，可只恢复绘图包：

```bash
.venv/bin/python -m pip install --target /tmp/lmetric_plot_packages \
  -r configs/four_npu/plot_requirements.txt
```

扩大到其他连续轨迹窗口时须重新检查最大上下文、缓存证明边界及原始输入/输出长度；不能修改请求长度或重复拼接64请求窗口后仍称为原始真实轨迹。
