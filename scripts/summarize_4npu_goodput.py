#!/usr/bin/env python3
"""Reconcile task, request, router and backend logs into the four-NPU report."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import mean, median

from run_four_npu_goodput import MILESTONES, records, require
from run_six_node_4npu_goodput import NODES, STATUSES_ERROR

NAMES = {("lmetric", "none"): "LMetric", ("lmetric", "cancel"): "LMetric + M1-Cancel",
         ("lmetric-m2", "none"): "LMetric + M2", ("lmetric-m2", "cancel"): "LMetric + M1-Cancel + M2",
         ("swq", "none"): "SWQ", ("swq", "cancel"): "SWQ + M1-Cancel"}
ACTIONS = ("pack", "split", "fallback", "cold")
CPU_SOURCE = MILESTONES / "task-goodput-milestone-b5/six_node.json"
B5_LABELS = {("lmetric", "none"): "Baseline", ("lmetric", "cancel"): "+M1-Cancel",
             ("lmetric-m2", "none"): "+M2"}


@lru_cache
def read_log(path, prefix=""):
    return list(records(path, prefix))


def p95(values):
    values = sorted(v for v in values if v is not None)
    return values[math.ceil(0.95 * len(values)) - 1] if values else None


def measured_task_slo(rows, meta):
    return all(
        row["status"] == "completed"
        and row["first_token_at"] <= row["sent_at"] + meta["ttft_ms"] / 1000
        and (row["output_budget"] <= 1 or
             row["last_token_at"] <= row["first_token_at"] +
             (row["output_budget"] - 1) * (meta["average_tpot_ms"] / 1000))
        for row in rows
    )


def zombie_bounds(row, generated, admitted, prefill, dispatch_at, breach_at):
    """Bound work after a workflow's first violation using observed endpoints."""
    if breach_at is None:
        return 0, 0, 0, 0
    prefill_limit = admitted["input_length"] - prefill["hit_token_cnt"] if prefill else admitted["input_length"]
    starts_after_breach = dispatch_at >= breach_at
    prefill_low = prefill_limit if starts_after_breach and prefill else 0
    first = row.get("first_token_at")
    last = row.get("last_token_at")
    prefill_high = 0 if first is not None and first <= breach_at else prefill_limit
    if starts_after_breach:
        return prefill_low, prefill_high, generated, generated

    # Delivery proves prior generation. A token delivered after the breach
    # may already have been generated at that point.
    if last is not None and last <= breach_at:
        delivered_before_breach = row["received_tokens"]
    else:
        delivered_before_breach = int(first is not None and first <= breach_at)
    return prefill_low, prefill_high, 0, max(0, generated - delivered_before_breach)


def summarize(path, expect_tpot_ms=None):
    meta = json.loads((path / "run.json").read_text())
    if expect_tpot_ms is not None:
        require(meta["average_tpot_ms"] == expect_tpot_ms, f"{path}: TPOT SLO mismatch")
    tasks = read_log(path / "tasks.jsonl")
    requests = read_log(path / "requests.jsonl")
    by_task = defaultdict(dict)
    for row in requests:
        require(row["node"] not in by_task[row["task_id"]], f"Duplicate request node: {row['label']}")
        by_task[row["task_id"]][row["node"]] = row
    require(tasks and len(by_task) == len(tasks)
            and len({row["task_id"] for row in tasks}) == len(tasks)
            and all(set(by_task[t["task_id"]]) == set(NODES) for t in tasks),
            f"{path}: missing or duplicate workflow rows")
    router = read_log((path / "router.log").resolve())
    labels = {r["run_request"]: r["request_id"] for r in router if r.get("message") == "GOODPUT_REQUEST"}
    decisions = {r["request_id"]: r for r in router if r.get("message") == "DECISION"}
    m2 = {r["request_id"]: r for r in router if r.get("message") == "M2_DECISION"}
    candidate_rows = defaultdict(dict)
    for r in router:
        if r.get("message") == "CANDIDATE":
            candidate_rows[r["request_id"]][r["engine"]] = r
    ack = {r["request_id"] for r in router if r.get("message") == "GOODPUT_STOP_ACK"}
    disconnect = set()
    native_tokens = {}
    for i in range(4):
        log = path / f"engine_{i}.log"
        if not log.is_file():
            continue
        if meta["source"] == "mock":
            disconnect.update(r["request_id"] for r in read_log(log.resolve())
                              if r.get("event") == "disconnect")
        else:
            events = read_log(log.resolve(), "GOODPUT ")
            native = {r["internal_id"]: r["generated_tokens"] for r in events
                      if r["event"] == "native_stop"}
            native_tokens.update({r["request_id"]: native[r["internal_id"]] for r in events
                                  if r["event"] == "stop_ack" and r["internal_id"] in native})

    terminal = {r["request_id"]: r for r in router if r.get("message") in
                ("REQUEST_FINISH", "GOODPUT_STOP_ACK")}
    admission = {r["request_id"]: r for r in router if r.get("message") == "REQUEST_ADMIT"}
    prefill = {r["request_id"]: r for r in router if r.get("message") == "PREFILL_DONE"}
    dispatch = {r["request_id"]: r["t_ns"] / 1e9 for r in router if r.get("message") == "ROUTER_DISPATCH"}
    generated_tokens = 0
    token_rows = 0
    prefix_hit_rates, prefix_misses = [], []
    zombie_prefill_low = zombie_prefill_high = zombie_decode_low = zombie_decode_high = 0

    replica_tasks = Counter()
    all_one = 0
    all_ttft, all_tpot, healthy_ttft = [], [], []
    all_slo = joint_slo = 0
    statuses = Counter()
    violations = Counter()
    actions = Counter()
    observed = 0
    disconnects = 0
    stop_acks = 0
    hotspot_splits = 0
    latencies = []
    for task in tasks:
        replicas = set()
        rows = by_task[task["task_id"]].values()
        breach_at = task["first_violation"]["at"] if task["first_violation"] else None
        task_slo = measured_task_slo(rows, meta)
        require(task_slo == task["all_slo"], f"{path}: online/offline SLO mismatch for {task['task_id']}")
        all_slo += task_slo
        joint_slo += task_slo and task["end_at"] - task["start_at"] <= meta["e2e_ms"] / 1000
        for row in rows:
            status = row["status"]
            statuses[status] += 1
            ttft = row.get("ttft_ms")
            if ttft is not None:
                all_ttft.append(ttft)
            if row.get("tpot_ms") is not None:
                all_tpot.append(row["tpot_ms"])
            if task_slo:
                healthy_ttft.append(ttft)
            if row.get("violation"):
                violations[row["violation"]] += 1
            if row.get("violation") or status == "completed":
                observed += 1
            if "sent_at" not in row:
                require(row["label"] not in labels, f"Blocked node unexpectedly routed: {row['label']}")
                continue
            rid = labels.get(row["label"], row.get("request_id"))
            if status in STATUSES_ERROR and rid not in decisions:
                continue
            require(rid in decisions, f"Missing route: {row['label']} in {path}")
            engine = decisions[rid]["engine"]
            if rid in prefill and rid in admission:
                prompt = admission[rid]["input_length"]
                hits = prefill[rid]["hit_token_cnt"]
                require(0 <= hits <= prompt and prompt > 0, f"{path}: invalid prefix counters for {rid}")
                prefix_hit_rates.append(hits / prompt)
                prefix_misses.append(prompt - hits)
            if meta["source"] == "ascend" and rid in terminal and rid in admission:
                generated = native_tokens.get(rid, terminal[rid]["generated_tokens"])
                pre_low, pre_high, dec_low, dec_high = zombie_bounds(
                    row, generated, admission[rid], prefill.get(rid),
                    dispatch.get(rid, row["sent_at"]), breach_at,
                )
                token_rows += 1
                generated_tokens += generated
                zombie_prefill_low += pre_low
                zombie_prefill_high += pre_high
                zombie_decode_low += dec_low
                zombie_decode_high += dec_high
            replicas.add(engine)
            if status == "m1_cancelled":
                disconnects += rid in disconnect
                stop_acks += rid in ack
            if meta["policy"] == "lmetric-m2":
                route = m2.get(rid)
                require(route and route["engine"] == engine and route["decision"] in ACTIONS,
                        f"Missing or inconsistent M2 action: {row['label']}")
                action = route["decision"]
                actions[action] += 1
                candidates = candidate_rows[rid]
                if (action == "split" and engine != 0 and 0 in candidates and engine in candidates
                        and candidates[0]["hit_tokens"] > 0 and candidates[0]["bs"] > 0
                        and candidates[engine]["bs"] == 0):
                    hotspot_splits += 1
        replica_tasks.update(replicas)
        all_one += len(replicas) == 1
        if task.get("planned_at") is not None:
            latencies.append(max(0, task["start_at"] - task["planned_at"]) * 1000)

    elapsed = max(t["end_at"] for t in tasks) - min(t["start_at"] for t in tasks)
    completed = sum(t["completed"] for t in tasks)
    return dict(meta, tasks=len(tasks), all_slo=all_slo, joint_slo=joint_slo, completed=completed,
                elapsed_seconds=elapsed, completed_tasks_s=completed / elapsed,
                executed_output_tokens=generated_tokens, output_tokens_s=generated_tokens / elapsed,
                token_rows=token_rows, prefix_samples=len(prefix_hit_rates),
                mean_prefix_hit_rate=mean(prefix_hit_rates) if prefix_hit_rates else None,
                mean_uncached_tokens=mean(prefix_misses) if prefix_misses else None,
                zombie_prefill_tokens=[zombie_prefill_low, zombie_prefill_high],
                zombie_decode_tokens=[zombie_decode_low, zombie_decode_high],
                ttft_samples=len(all_ttft), tpot_samples=len(all_tpot),
                all_ttft_p50_ms=median(all_ttft) if all_ttft else None,
                all_tpot_p50_ms=median(all_tpot) if all_tpot else None, all_tpot_p95_ms=p95(all_tpot),
                errors=sum(statuses[s] for s in STATUSES_ERROR), ttft_breaches=violations["ttft"],
                tpot_breaches=violations["tpot"], observed=observed,
                healthy_ttft_p95_ms=p95(healthy_ttft), all_ttft_p95_ms=p95(all_ttft),
                one_replica=all_one, replica_tasks=dict(replica_tasks), actions=dict(actions),
                m1_blocked=statuses["m1_blocked"], m1_cancelled=statuses["m1_cancelled"],
                disconnects=disconnects, stop_acks=stop_acks, hotspot_splits=hotspot_splits,
                arrival_lateness_p95_ms=p95(latencies), group=path.name)


def frac(count, total):
    return f"{count}/{total} ({100 * count / total:.1f}%)" if total else "—"


def ms(value):
    return "—" if value is None else f"{value:.1f}"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows]]


def key(row):
    return row["policy"], row["m1_mode"]


def savings_bounds(baseline, cancel):
    low, high = baseline
    cancel_low, cancel_high = cancel
    return [1 - cancel_high / low, 1 - cancel_low / high] if low else None


def render(rows):
    lines = ["# 四卡六节点任务 Goodput", "",
             "任务指标以启动任务数为分母。单请求违约率以已完成或已确认违约的请求为分母。"
             "M1 因兄弟节点违约而提前取消、尚未验明自身 SLO 的请求不计入该分母。TTFT P95 只纳入收到首 token 的请求。"
             "健康集取六节点全达标任务。单卡占比统计该任务已发节点只落在同一 Replica 的比例。", ""]
    lines += table(
        ["来源", "负载", "策略", "tasks/s", "任务数", "六节点全达标", "25s 联合达标", "最终完成",
         "单请求违约率", "TTFT / TPOT 违约次数", "健康 / 全部 TTFT P95 ms", "单卡任务", "非预期错误"],
        [[r["source"], f"{r['load_pct']}%", NAMES[key(r)], f"{r['starts_per_second']:.4f}",
          r["tasks"], frac(r["all_slo"], r["tasks"]), frac(r["joint_slo"], r["tasks"]),
          frac(r["completed"], r["tasks"]), frac(r["ttft_breaches"] + r["tpot_breaches"], r["observed"]),
          f"{r['ttft_breaches']} / {r['tpot_breaches']}",
          f"{ms(r['healthy_ttft_p95_ms'])} / {ms(r['all_ttft_p95_ms'])}",
          frac(r["one_replica"], r["tasks"]), r["errors"]] for r in rows])
    lines += ["", "## Goodput、延迟、吞吐与前缀缓存", "",
              "延迟统计采用可观测样本。TPOT 采用收到完整 token 预算的请求，P95 使用最近秩。"
              "吞吐计量从首个任务启动到最后一个任务结束。前缀指标取已记录 PREFILL_DONE 的请求均值。", ""]
    lines += table(
        ["负载", "策略", "Goodput", "TTFT P50/P95 ms", "TPOT P50/P95 ms",
         "完成任务", "完成 tasks/s", "生成 tokens/s", "TTFT / TPOT SLO ms",
         "平均前缀命中率", "平均未命中 tokens", "前缀样本"],
        [[f"{r['load_pct']}%", NAMES[key(r)], frac(r["all_slo"], r["tasks"]),
          f"{ms(r['all_ttft_p50_ms'])} / {ms(r['all_ttft_p95_ms'])}",
          f"{ms(r['all_tpot_p50_ms'])} / {ms(r['all_tpot_p95_ms'])}",
          frac(r["completed"], r["tasks"]), f"{r['completed_tasks_s']:.4f}",
          f"{r['output_tokens_s']:.2f}" if r["token_rows"] else "—",
          f"{r['ttft_ms']:g} / {r['average_tpot_ms']:g}",
          f"{r['mean_prefix_hit_rate']:.2%}" if r["prefix_samples"] else "—",
          ms(r["mean_uncached_tokens"]),
          f"{r['prefix_samples']}/{r['token_rows']}" if r["token_rows"] else "—"] for r in rows])
    lines += ["", "## M1 与 M2 接线指标", "",
              "Replica 触达率以任务为分母，同一任务可触达多个副本。M2 动作占比以已路由请求为分母。", ""]
    lines += table(
        ["负载", "策略", "M1 拦截未发", "M1 取消在飞", "Mock TCP 断连", "路由 Stop ACK",
         "Pack", "Split", "Fallback", "Cold", "从忙且命中前缀的 Replica 0 分到空闲卡",
         "Replica 0 / 1 / 2 / 3 触达率", "到达迟滞 P95 ms"],
        [[f"{r['load_pct']}%", NAMES[key(r)], r["m1_blocked"], r["m1_cancelled"],
          r["disconnects"] if r["source"] == "mock" else "—", r["stop_acks"],
          *[frac(r["actions"].get(action, 0), sum(r["actions"].values())) for action in ACTIONS],
          r["hotspot_splits"] if r["policy"] == "lmetric-m2" else "—",
          " / ".join(f"{100 * r['replica_tasks'].get(i, 0) / r['tasks']:.1f}%" for i in range(4)),
          ms(r["arrival_lateness_p95_ms"])] for r in rows])
    if any(r["token_rows"] for r in rows):
        lines += ["", "## 僵尸 token", "",
                  "以任务首次违约为界。根据派发、交付和终止证据计算执行量上下界。"
                  "节省比例相对同路由、同负载的无取消组计算。", ""]
        token_rows = []
        for r in rows:
            if not r["token_rows"] or r["m1_mode"] != "cancel":
                continue
            control = next((b for b in rows if b["policy"] == r["policy"]
                            and b["load_pct"] == r["load_pct"] and b["m1_mode"] == "none"), None)
            if control is None:
                continue
            row = [f"{r['load_pct']}%", NAMES[key(r)]]
            for phase in ("prefill", "decode"):
                field = f"zombie_{phase}_tokens"
                savings = savings_bounds(control[field], r[field])
                row.extend((str(control[field]), str(r[field]),
                            " / ".join(f"{x:.2%}" for x in savings) if savings else "—"))
            token_rows.append(row)
        lines += table(["负载", "策略", "无取消 Prefill", "取消 Prefill", "Prefill 节省区间",
                        "无取消 Decode", "取消 Decode", "Decode 节省区间"], token_rows)
    b5 = {(r["load_pct"], r["label"]): r for r in json.loads(CPU_SOURCE.read_text())["runs"]
          if r["baseline"] == "Baseline-LB" and r["label"] in B5_LABELS.values()}
    lines += ["", "## B.5 Sim-to-Real 对账", "",
              "B.5 数值读取已有归档。B.5 使用 Baseline-LB 和 7B 校准的重放，真实实验使用 LMetric 和 14B。"
              "按档位和干预方式并列观察。B.5 组合使用 Demote，表中保留 Cancel + M2 的对应缺口。"]
    if all(r["source"] == "mock" for r in rows):
        lines += ["当前实测列来自 HTTP Mock 联调，14B 真机结果待填。"]
    lines.append("")
    sim_rows = []
    for r in rows:
        b = b5.get((r["load_pct"], B5_LABELS.get(key(r))))
        sim_values = ["—"] * 5 if b is None else [
            f"{b['starts_per_second']:.4f}", frac(b["goodput_count"], b["tasks"]),
            frac(b["joint_met_count"], b["tasks"]), frac(b["finished_count"], b["tasks"]),
            f"{ms(b['healthy_ttft_p95_ms'])} / {ms(b['all_observed_ttft_p95_ms'])}"]
        sim_rows.append([f"{r['load_pct']}%", NAMES[key(r)], *sim_values, f"{r['starts_per_second']:.4f}",
                         frac(r["all_slo"], r["tasks"]), frac(r["joint_slo"], r["tasks"]),
                         frac(r["completed"], r["tasks"]),
                         f"{ms(r['healthy_ttft_p95_ms'])} / {ms(r['all_ttft_p95_ms'])}"])
    lines += table(["负载", "干预", "B.5 tasks/s", "B.5 全达标", "B.5 联合达标", "B.5 完成",
                    "B.5 健康 / 全部 TTFT P95 ms", "实测 tasks/s", "实测全达标", "实测联合达标",
                    "实测完成", "实测健康 / 全部 TTFT P95 ms"], sim_rows)
    return "\n".join(lines) + "\n"


def check_mock(root, rows):
    arms = {key(row): row for row in rows}
    require(len(rows) == 4 and set(arms) == {k for k in NAMES if k[0] != "swq"} and all(
        row["tasks"] == 16 and row["errors"] == 0 and row["source"] == "mock" for row in rows),
        "Expected four mock arms with 16 workflows each and zero unexpected errors")
    for policy in ("lmetric", "lmetric-m2"):
        control, cancel = arms[policy, "none"], arms[policy, "cancel"]
        require(control["completed"] == 16 and cancel["m1_blocked"] > 0 and
                cancel["m1_cancelled"] == cancel["disconnects"] == cancel["stop_acks"] > 0,
                f"Mock M1 verification failed: {policy}")
    base, m2 = arms["lmetric", "none"], arms["lmetric-m2", "none"]
    require(m2["actions"].get("pack", 0) > 0 and m2["hotspot_splits"] > 0
            and m2["ttft_breaches"] * 2 <= base["ttft_breaches"], "Mock M2 hotspot verification failed")
    cleanup = json.loads((root / "mock_cleanup.json").read_text())
    require(cleanup["all_rebindable"], "Mock ports were not reclaimed")
    for log in root.glob("session-*/router.log"):
        require("panicked" not in log.read_text() and not any(r.get("level") == "ERROR"
                for r in read_log(log.resolve())), f"Router error in {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, help="Experiment root or a single replay group")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-mock", action="store_true")
    parser.add_argument("--expect-tpot-ms", type=float)
    parser.add_argument("--compare", type=Path, help="Include groups from an existing experiment directory")
    args = parser.parse_args()
    paths = [args.logs] if (args.logs / "run.json").exists() else sorted(
        file.parent for file in args.logs.glob("*/run.json"))
    if args.compare:
        compare_paths = sorted(file.parent for file in args.compare.glob("*/run.json"))
        require(bool(compare_paths), f"No groups found in {args.compare}")
        paths.extend(compare_paths)
    rows = [summarize(path, args.expect_tpot_ms) for path in paths
            if json.loads((path / "run.json").read_text())["calibration_seconds"] is None]
    require(bool(rows), f"No measured groups in {args.logs}")
    require(len({(r["load_pct"], key(r)) for r in rows}) == len(rows), "Duplicate experiment groups")
    rows.sort(key=lambda row: (row["load_pct"], tuple(NAMES).index(key(row))))
    out = args.out or args.logs / "four_npu_report.md"
    out.write_text(render(rows))
    out.with_name(out.stem + "_metrics.json").write_text(json.dumps(rows, indent=2) + "\n")
    if args.check_mock:
        check_mock(args.logs, rows)
        print("CPU Mock SSE checks passed")
    print(out)


if __name__ == "__main__":
    main()
