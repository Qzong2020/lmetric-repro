#!/usr/bin/env python3
"""Recompute task-motivation diagnostics from the archived six-node and Weka logs."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
DAG = Path("results/multi_agent_queue_20261029T092040Z")
WEKA = Path("data/weka/traces.jsonl")
AUDIT = Path("agent_regularity_audit.md")
BRIEF = Path("results/research_brief_20261125/README.txt")
POLICIES = {
    "join-shortest-weight-q": "SWQ",
    "lmetric-q": "LMetric",
    "preble-q": "Preble",
    "dynamo-q": "Dynamo",
}
ARCHIVED_SLO = (250, 80)
MATCHING_SLO = (2500, 65)
TARGET_FAILURES = (47, 28)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def jsonl(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def link(path, title=None):
    return f"[{title or path.name}]({path})"


def table(headers, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in (headers, ["---"] * len(headers), *rows)
    )


def ratio(value, total):
    return f"{value:,}/{total:,} ({value / total:.1%})" if total else "—"


def percentage(value):
    return f"{value:.1%}"


def percentiles(values, levels=(10, 50, 90, 99)):
    if not values:
        return "—"
    ordered = sorted(values)
    points = []
    for level in levels:
        index = (len(ordered) - 1) * level / 100
        left = math.floor(index)
        right = math.ceil(index)
        points.append(ordered[left] + (ordered[right] - ordered[left]) * (index - left))
    return "/".join(f"{point:,.3f}" for point in points)


@dataclass
class Node:
    workflow: int
    role: str
    request_id: int
    engine: int
    root: str
    prompt: str
    sent: int
    end: int
    first_token: int
    last_token: int
    ttft: float
    tpot: float
    prefill: int
    output: int
    steps: list[tuple[int, int, int, int]] = field(default_factory=list)

    def breaches(self, ttft, tpot):
        return self.ttft > ttft, self.output > 1 and self.tpot > tpot

    def detection(self, ttft, tpot):
        late_first, slow_output = self.breaches(ttft, tpot)
        times = []
        if late_first:
            times.append(self.sent + round(ttft * 1e6))
        if slow_output:
            times.append(self.first_token + round((self.output - 1) * tpot * 1e6))
        return min(times, default=None)


@dataclass
class Run:
    policy: str
    load: int
    source: Path
    flows: dict
    nodes: list
    e2e_ms: dict

    def failed(self, ttft, tpot):
        return {
            task: sorted(
                (node for node in nodes if node.detection(ttft, tpot) is not None),
                key=lambda node: node.detection(ttft, tpot),
            )
            for task, nodes in self.flows.items()
            if any(any(node.breaches(ttft, tpot)) for node in nodes)
        }


def load_runs():
    method = json.loads((ROOT / DAG / "method.json").read_bytes())
    runs = []
    for path in sorted((ROOT / DAG).glob("policy_*/load_*_reconciled.jsonl")):
        flows = defaultdict(list)
        nodes = []
        for row in jsonl(path):
            generated = row["generated_ids"]
            token_times = row["token_times_ns"]
            check(
                row["status"] == 200 and not row.get("error")
                and len(token_times) == len(generated) == method["outputs"][row["node"]]
                and row["prefill_work"] + row["actual_hits"] == len(row["input_tokens"])
                and row["sent_ns"] <= token_times[0] <= token_times[-1] <= row["end_ns"],
                row["label"],
            )
            node = Node(row["workflow_id"], row["node"], row["request_id"], row["engine"],
                        row["root_sha256"], row["prompt_sha256"], row["sent_ns"], row["end_ns"],
                        token_times[0], token_times[-1], row["ttft_ms"], row["tpot_ms"],
                        row["prefill_work"], len(generated))
            flows[node.workflow].append(node)
            nodes.append(node)
        stem, load, _ = path.stem.split("_")
        e2e_ms = {
            row["workflow_id"]: row["workflow_latency_ms"]
            for row in jsonl(path.with_name(f"{stem}_{load}_workflows.jsonl"))
            if row["passed"]
        }
        check(len(nodes) == 384 and len(flows) == 64 and flows.keys() == e2e_ms.keys()
              and all(len(rows) == len(method["outputs"])
                      and {node.role for node in rows} == method["outputs"].keys()
                      for rows in flows.values()), path)
        runs.append(Run(POLICIES[path.parent.name.split("_", 2)[2]], int(load),
                        path.relative_to(ROOT), flows, nodes, e2e_ms))
    check(len(runs) == 11, "Expected 11 archived formal run groups")
    return runs


QUEUE_TAG = b"AGENT_QUEUE "
TOKEN_TAG = b"VALIDATION_GATEWAY_SSE "


def read_engine(path, nodes):
    """Match synchronous output events to their post-step monotonic snapshots."""
    queue_times = {}
    completions = {}
    decoder = json.JSONDecoder()
    earliest = min(node.sent for node in nodes.values())
    latest = max(node.end for node in nodes.values())
    with path.open("rb") as stream:
        for line in stream:
            if QUEUE_TAG in line:
                row = decoder.raw_decode(line.split(QUEUE_TAG, 1)[1].decode())[0]
                if row["seq"] is not None:
                    queue_times.setdefault(row["seq"], row["monotonic_ns"])
            elif TOKEN_TAG in line:
                event = decoder.raw_decode(line.split(TOKEN_TAG, 1)[1].decode())[0]["event"]
                if event["event_kind"] != "completion":
                    continue
                chosen = [output for output in event["outputs"] if output["request_id"] in nodes]
                if not chosen:
                    continue
                step = event["step_id"]
                check(event["execution_mode"] == "sync" and step not in completions, (path, step))
                completions[step] = (event["prefill_tokens"], chosen)

    previous = None
    for step, end in sorted(queue_times.items()):
        if step in completions:
            batch_prefill, outputs = completions.pop(step)
            check(previous is not None and earliest <= end <= latest and previous <= end, (path, step))
            prefill_sum = 0
            for output in outputs:
                node = nodes[output["request_id"]]
                check(node.sent <= end <= node.end, (path, step, node.request_id))
                count = len(output["new_token_ids"])
                if not count:
                    continue
                prefill = 0
                if output["state"] == "PREFILL":
                    check(not node.steps, (path, "multiple prefill output steps", node.request_id))
                    prefill = node.prefill
                else:
                    check(output["state"] == "DECODE" and node.steps,
                          (path, step, node.request_id, output["state"]))
                prefill_sum += prefill
                node.steps.append((max(previous, node.sent), end, prefill, count))
            check(prefill_sum == batch_prefill, (path, step, prefill_sum, batch_prefill))
        previous = end
    check(not completions, (path, "missing queue step"))
    for node in nodes.values():
        check(
            sum(step[2] for step in node.steps) == node.prefill
            and sum(step[3] for step in node.steps) == node.output
            and node.steps[0][1] <= node.first_token and node.steps[-1][1] <= node.last_token,
            (path, node.request_id, "work did not reconcile"),
        )


def load_engine_steps(runs):
    paths = defaultdict(dict)
    for run in runs:
        for node in run.nodes:
            path = run.source.parent / f"engine_{node.engine}.log"
            check(node.request_id not in paths[path], (path, node.request_id, "duplicate"))
            paths[path][node.request_id] = node
    for path, nodes in sorted(paths.items()):
        read_engine(ROOT / path, nodes)


def zombie(run, ttft, tpot):
    failed = run.failed(ttft, tpot)
    stats = Counter(requests=len(run.nodes), tasks=len(run.flows), failed=len(failed))
    for task, nodes in run.flows.items():
        cut = failed[task][0].detection(ttft, tpot) if task in failed else None
        for node in nodes:
            stats["prefill"] += node.prefill
            stats["output"] += node.output
            if cut is None or node.end <= cut:
                continue
            stats["outstanding"] += 1
            triggered = node.detection(ttft, tpot) == cut
            stats["other_outstanding"] += not triggered
            first_possible, first_end, *_ = node.steps[0]
            stats["not_sent"] += node.sent >= cut
            stats["not_started"] += first_possible >= cut
            stats["no_first_step"] += first_end > cut
            for earliest, end, prefill, output in node.steps:
                if earliest >= cut:
                    stats["prefill_after"] += prefill
                    stats["output_after"] += output
                    if not triggered:
                        stats["other_prefill_after"] += prefill
                        stats["other_output_after"] += output
                if end > cut:
                    stats["prefill_possible"] += prefill
                    stats["output_possible"] += output
                    if not triggered:
                        stats["other_prefill_possible"] += prefill
                        stats["other_output_possible"] += output
    return stats


def threshold_bands(runs, attribute):
    values = sorted({0.0} | {getattr(node, attribute) for run in runs for node in run.nodes})
    for lower, upper in zip(values, values[1:] + [math.inf]):
        masks = []
        for run in runs:
            mask = 0
            for node in run.nodes:
                if getattr(node, attribute) > lower:
                    mask |= 1 << node.workflow
            masks.append(mask)
        yield lower, upper, masks


def matched_thresholds(runs):
    ttft_bands = list(threshold_bands(runs, "ttft"))
    tpot_bands = list(threshold_bands(runs, "tpot"))
    matches = [(left, right) for left in ttft_bands for right in tpot_bands
               if tuple((x | y).bit_count() for x, y in zip(left[2], right[2])) == TARGET_FAILURES]
    return len(ttft_bands) * len(tpot_bands), matches


def fate_report(runs, ttft, tpot, matched=False):
    lines = []
    if not matched:
        basis = ("下表采用历史简报记录的阈值。" if (ttft, tpot) == ARCHIVED_SLO
                 else "下表采用命令行提供的阈值。历史简报记录的阈值为 250 ms / 80 ms。")
        lines += [
            "## 1. 六节点 80% 档的故障集中", "", "【实测统计】", "",
            f"每策略各 1 次运行、64 个任务（每任务 6 个 DAG 节点）、384 个请求、4 个 Replica。"
            f"{basis}本次 TTFT 阈值为 {ttft:g} ms、TPOT 阈值为 {tpot:g} ms"
            "（恰等于阈值达标）。任务只要有一个节点违约即计为失败。历史简报的 E2E 阈值为 25 s，"
            "下表同时列出 E2E 与请求均达标的数。两组实际 HTTP 和执行失败均为 0/384。"
            f" {link(BRIEF, '历史 SLO 口径')}", "",
        ]
    else:
        tested, matches = matched_thresholds(runs)
        check(any(t[0] <= ttft < t[1] and p[0] <= tpot < p[1] for t, p in matches),
              "Representative thresholds must reproduce target counts")
        bounds_t = min(t[0] for t, _ in matches)
        bounds_p = min(p[0] for _, p in matches), max(p[1] for _, p in matches)
        bad_nodes = [
            [sum(any(node.breaches(t[0], p[0])) for node in run.nodes) for t, p in matches]
            for run in runs
        ]
        lines += [
            "### 题述 47 / 28 个失败任务的阈值敏感性", "", "【推算假设】", "",
            "题述计数的原判定阈值未见记录。对每个指标按两策略真实观测值分段，"
            "穷举共同客户端 TTFT / TPOT 阈值（每策略 n=384 请求、64 任务，阈值区间左闭右开）。"
            f"共 {tested:,} 种区间组合，其中 {len(matches)} 种重现题述失败数 SWQ 47/64、LMetric 28/64。"
            f"合并命中区间为 TTFT ≥{bounds_t:.6f} ms、TPOT 位于 [{bounds_p[0]:.9f}, {bounds_p[1]:.9f}) ms"
            "（显示值有舍入）。由于命中区间内的违约节点集合会变化，下表选用落在区间内的整值阈值"
            f" {ttft:g} ms / {tpot:g} ms。这个选择是按结果回溯的条件场景。", "",
            "【实测统计】", "",
            f"在上述条件下重算历史请求。命中区间内的违约节点数范围为 "
            f"SWQ {min(bad_nodes[0])}–{max(bad_nodes[0])}/384、"
            f"LMetric {min(bad_nodes[1])}–{max(bad_nodes[1])}/384。"
            "每任务实际跨卡数与前表一致。", "",
        ]
    spreads, misses, by_replica, hotspots, metrics, reasons = [], [], [], [], [], []
    failed_sets = []
    for run in runs:
        name = run.policy
        counts = Counter(len({node.engine for node in nodes}) for nodes in run.flows.values())
        failed = run.failed(ttft, tpot)
        failed_sets.append(set(failed))
        bad = [node for nodes in failed.values() for node in nodes]
        missed = Counter(node.engine for node in bad)
        assigned = Counter(node.engine for node in run.nodes)
        task_cards = {task: {node.engine for node in nodes} for task, nodes in failed.items()}
        first_cards = {
            task: {node.engine for node in nodes
                   if node.detection(ttft, tpot) == nodes[0].detection(ttft, tpot)}
            for task, nodes in failed.items()
        }
        failed_widths = Counter(map(len, task_cards.values()))
        e2e_ok = {task for task, ms in run.e2e_ms.items() if ms <= 25_000}
        histogram = Counter(len(failed.get(task, ())) for task in run.flows)
        spreads.append((name, len(run.flows), *(ratio(counts[card], len(run.flows)) for card in range(1, 5))))
        misses.append((name, ratio(len(bad), len(run.nodes)), ratio(len(failed), len(run.flows)),
                        len(run.flows) - len(failed), len(e2e_ok), len(e2e_ok - failed.keys()),
                        "/".join(str(histogram[count]) for count in range(7))))
        for card in sorted(assigned):
            by_replica.append((name, card, assigned[card], ratio(missed[card], len(bad)),
                               ratio(missed[card], assigned[card]),
                               ratio(sum(card in cards for cards in task_cards.values()), len(failed)),
                               ratio(sum(card in cards for cards in first_cards.values()), len(failed))))
        top = sorted(assigned, key=lambda card: (-missed[card], card))
        for width in (1, 2):
            cards = set(top[:width])
            hotspots.append((name, "、".join(map(str, top[:width])),
                             ratio(sum(assigned[card] for card in cards), len(run.nodes)),
                             ratio(sum(missed[card] for card in cards), len(bad)),
                             ratio(sum(bool(group & cards) for group in task_cards.values()), len(failed)),
                             ratio(sum(group <= cards for group in task_cards.values()), len(failed))))
        metrics.append((name, len(failed), *(failed_widths[width] for width in range(1, 5)),
                        len(bad) - len(failed)))
        reason = Counter(node.breaches(ttft, tpot) for node in bad)
        roles = Counter(node.role for node in bad)
        reasons.append((name, len(bad), reason[True, False], reason[False, True], reason[True, True],
                        "/".join(str(roles[role]) for role in
                                 ("planner", "worker_0", "worker_1", "worker_2", "summarizer", "reviewer"))))
    swq, lmetric = runs
    left, right = failed_sets
    paired = {(node.workflow, node.role): node for node in swq.nodes}
    check(all(paired[node.workflow, node.role].root == node.root for node in lmetric.nodes), "Unpaired root")
    different_prompts = sum(paired[node.workflow, node.role].prompt != node.prompt for node in lmetric.nodes)
    direction = len(left) - len(right)
    tpot_only_delta = reasons[1][3] - reasons[0][3]
    request_delta = reasons[1][1] - reasons[0][1]
    repeat_delta = metrics[1][-1] - metrics[0][-1]
    if direction < 0:
        outcome = f"LMetric 少保住 {-direction} 个六节点均达标的任务"
    else:
        outcome = f"LMetric 多保住 {direction} 个六节点均达标的任务"
    if not matched:
        lines += [
            table(("策略", "任务 n", "落在 1 个 Replica", "2 个", "3 个", "4 个"), spreads), "",
        ]
    lines += [
        table(("策略", "违约节点", "失败任务", "六节点均达标 / 64", "E2E 达标 / 64", "联合达标 / 64",
               "每任务违约节点为 0/1/2/3/4/5/6 的任务数（n=64）"), misses), "",
        "失败任务可以在多张卡上各计一次。若首次可确认违约并列，首次列保留所有并列卡。", "",
        table(("策略", "Replica", "全部节点 n", "违约节点分布", "卡内违约率", "有违约落在本卡",
               "首次可确认违约落在本卡"), by_replica), "",
        "热点按违约节点数排名，同数按 Replica 编号升序。全部节点占比提供流量参照。"
        "“全部违约在热点”要求该任务的每个违约节点都在所列卡上。", "",
        table(("策略", "热点 Replica", "全部节点占比", "违约节点占比", "至少一次违约在热点",
               "全部违约在热点"), hotspots), "",
        table(("策略", "失败任务 n", "违约分布于 1 卡", "2 卡", "3 卡", "4 卡",
               "任务首次以外的重复违约节点数"), metrics), "",
        table(("策略", "违约节点 n", "仅 TTFT", "仅 TPOT", "两项均超",
               "按 planner / worker_0 / worker_1 / worker_2 / summarizer / reviewer"), reasons), "",
        f"同根任务配对 n={len(swq.flows)}。"
        f"仅 SWQ 失败 {len(left - right)} 个，仅 LMetric 失败 {len(right - left)} 个，"
        f"两边都失败 {len(left & right)} 个，两边均达标 {len(set(swq.flows) - (left | right))} 个。"
        f"两组有 {ratio(different_prompts, len(lmetric.nodes))} 的同角色 prompt 哈希不同。"
        f" {link(swq.source, 'SWQ 请求')} · {link(lmetric.source, 'LMetric 请求')}", "",
        f"**归因结论。** 这个口径下，{outcome}（每策略 n={len(swq.flows)} 个任务）。"
        f"按“失败任务数 = 违约节点数 − 重复违约节点数”计数，LMetric 相对 SWQ 的违约节点差为 "
        f"{request_delta:+d}（仅 TPOT 项 {tpot_only_delta:+d}，每策略 n={len(swq.nodes)} 请求），"
        f"重复违约节点差为 {repeat_delta:+d}，所以失败任务净差为 {-direction:+d}。"
        "任务跨卡与违约聚集属于观测结果。单次配对运行未单独干预粘性，无法识别各机制的因果贡献。",
    ]
    if matched:
        lines += [
            "", "**对题述归因的回答。** 在这个条件场景中，LMetric 的违约节点更多，但同一任务内重复违约增加得更多。"
            "因此 19 个任务的净增益在计数上来自违约集中到更少任务。"
            "两策略的违约本身都集中于少数热点卡，且 LMetric 的整任务跨卡显著更少，符合路由粘性导致故障共担的解释。"
            "两组均只有一次运行，路由未做隔离干预，且生成反馈使下游输入有差异，粘性的独立因果贡献无法确认。"
            "历史阈值下任务收益方向相反。",
        ]
    else:
        lines += ["", "题述 SWQ 47 个、LMetric 28 个失败任务在历史阈值下无法复现。下节核对可重现该计数的条件。"]
    return "\n".join(lines)


def zombie_report(runs, ttft, tpot, matched=False):
    ordered = sorted(runs, key=lambda run: (run.load != 80, run.policy, run.load))
    measured = [(run, zombie(run, ttft, tpot)) for run in ordered]
    stats = [(f"{run.policy} {run.load}%", result) for run, result in measured]
    focal = [result for run, result in measured if run.load == 80 and run.policy in ("SWQ", "LMetric")]
    stats_with_totals = stats + [("SWQ + LMetric 80% 合计", sum(focal, Counter()))]
    if not matched:
        stats_with_totals.append(("11 组正式运行合计", sum((row for _, row in stats), Counter())))
    heading = ("### 题述计数对应的条件场景" if matched else "## 2. 首次违约后的请求与止损空间")
    return "\n".join((
        heading, "", "【实测统计】", "",
        f"本组采用客户端 TTFT {ttft:g} ms / TPOT {tpot:g} ms。",
        "首次确认点取同一任务内最早的已触发事件。TTFT 违约在发送后到达 TTFT 截止时且首 token 尚未收到时触发，"
        "固定输出预算下，TPOT 违约在首 token 到达加上（输出预算 − 1）× TPOT 阈值时仍未收到末 token 即触发。"
        "最终违约标签仍按日志全请求平均值对账。随后检查同任务中客户端尚未结束的各节点。"
        "下表列出包含触发节点与排除全部并列触发节点的两种计数。"
        "尚未发送按客户端发送时钟判断。引擎首步的下界取发送时间与前一步完成时间的较晚者，上界取首步完成时钟。"
        "首步确定未开始与首步尚未观察到完成构成上下界。所有比例以该行全部请求为分母。",
        "",
        table(("策略与负载", "任务 n", "失败任务", "客户端尚未结束", "排除触发节点后尚未结束", "尚未发送",
               "引擎首步确定未开始", "引擎首步尚未观察到完成"),
              ((name, z["tasks"], ratio(z["failed"], z["tasks"]),
                *(ratio(z[key], z["requests"]) for key in
                  ("outstanding", "other_outstanding", "not_sent", "not_started", "no_first_step")))
               for name, z in stats_with_totals)),
        "",
        "同步引擎事件按 Replica 和步序号对齐。每步核对实际未命中的 Prefill token 与批次计数，"
        "每请求核对所有生成 token。触发点落在步起始下界与完成时钟之间时，日志无法判定这一步有多少工作已经做完。"
        "分别统计完全在确认点之后的 token 和把横跨确认点的整步也计入的 token。"
        f" {link(DAG / 'delivery_source/launch.py', '原生步时钟口径')}", "",
        "【推算假设】", "",
        "假设该任务只追求六节点全部达标、违约确认后立刻停止发送并取消余下引擎工作，且继续使用原运行的需求作为分母。"
        "保守端只计确定在确认点之后的步，宽松端再计可能横跨确认点的步。"
        "这两个数给出该反事实下潜在可省的 token 工作范围。"
        "实际取消生效延迟、降级后的剩余成本、动态批次和可释放的卡秒均无法由这些日志直接量化。"
        "Prefill 与生成 token 分别使用各自的总量为分母。",
        "",
        table(("策略与负载", "请求 n", "未命中 Prefill token 保守端", "宽松端",
               "生成 token 保守端", "宽松端"),
              ((name, z["requests"], ratio(z["prefill_after"], z["prefill"]),
                ratio(z["prefill_possible"], z["prefill"]), ratio(z["output_after"], z["output"]),
                ratio(z["output_possible"], z["output"])) for name, z in stats_with_totals)),
        "",
        "若保留所有触发违约的节点，只止损同任务中其他未完成节点，则对应以下范围。", "",
        table(("策略与负载", "请求 n", "未命中 Prefill token 保守端", "宽松端",
               "生成 token 保守端", "宽松端"),
              ((name, z["requests"], ratio(z["other_prefill_after"], z["prefill"]),
                ratio(z["other_prefill_possible"], z["prefill"]), ratio(z["other_output_after"], z["output"]),
                ratio(z["other_output_possible"], z["output"]))
               for name, z in stats_with_totals if name in
               ("SWQ 80%", "LMetric 80%", "SWQ + LMetric 80% 合计", "11 组正式运行合计"))),
        "",
        "合计按实际请求或 token 加总。64 个根任务在各组重复使用，合计表示运行样本量。",
    ))


def calls(rows):
    for row in rows:
        if row["type"] == "subagent":
            yield from calls(row["requests"])
        else:
            yield row


def api_end(row):
    duration = row.get("api_time")
    if duration is not None and math.isfinite(duration) and duration > 0:
        return row["t"] + duration
    return None


def marker_groups(rows):
    """Use the top-level source order and preceding outer call from the audit."""
    groups = defaultdict(list)
    preceding = None
    for position, row in enumerate(rows):
        if row["type"] != "subagent":
            preceding = position
        elif preceding is not None:
            groups[preceding].append((position, row))
    return groups.items()


def valid_duration(duration):
    return duration is not None and math.isfinite(duration) and duration > 0


def interval_union(intervals, start, end):
    if end <= start:
        return 0.0
    spans = sorted((max(start, left), min(end, right))
                   for left, right in intervals if left < end and right > start)
    covered = 0.0
    active_end = start
    for left, right in spans:
        if right > active_end:
            covered += right - max(left, active_end)
            active_end = right
    return covered


def prefix_length(left, right, block):
    matched = 0
    for previous, current in zip(left["hash_ids"], right["hash_ids"]):
        if previous != current:
            break
        matched += 1
    return min(matched, left["in"] // block, right["in"] // block) * block


@dataclass
class Join:
    wait: float
    active: float
    straggler_duration: float
    straggler_api: float
    straggler_wait_api: float
    runner_gap: float
    branches: int

    @property
    def optimistic_gain(self):
        return min(self.straggler_api, self.runner_gap)

    @property
    def wait_only_gain(self):
        return min(self.straggler_wait_api, self.runner_gap)


@dataclass
class SiblingPair:
    prefix: int
    gap: float
    earlier_api_done: bool | None


@dataclass
class Weka:
    counts: Counter = field(default_factory=Counter)
    joins: list = field(default_factory=list)
    sibling_groups: list = field(default_factory=list)


def sibling_pairs(branch_calls, block, counts):
    first_calls = [min(rows, key=lambda row: row["t"]) for rows in branch_calls if rows]
    pairs = []
    for left, right in combinations(sorted(first_calls, key=lambda row: row["t"]), 2):
        counts["all_sibling_pairs"] += 1
        if left["model"] != right["model"]:
            continue
        end = api_end(left)
        pairs.append(SiblingPair(prefix_length(left, right, block), right["t"] - left["t"],
                                 end <= right["t"] if end is not None else None))
    return pairs


def branch_intervals(marker, end, rows, counts):
    intervals = []
    for row in rows:
        counts["join_calls"] += 1
        if (finish := api_end(row)) is None:
            counts["missing_api"] += 1
            continue
        start = row["t"]
        if start < marker["t"] - 1e-6 or finish > end + 1e-6:
            counts["outside_marker"] += 1
        start, finish = max(start, marker["t"]), min(finish, end)
        if start < finish:
            intervals.append((start, finish))
    return intervals


def measure_weka_session(session, weka):
    rows = session["requests"]
    block = session["block_size"]
    counts = weka.counts
    check(block == 64 and session["hash_id_scope"] == "local", session["id"])
    counts["sessions"] += 1
    counts["requests"] += sum(1 for _ in calls(rows))
    for position, group in marker_groups(rows):
        markers = [marker for _, marker in group]
        branch_calls = [list(calls(marker["requests"])) for marker in markers]
        if len(group) > 1:
            starts = [marker["t"] for marker in markers]
            counts["fork_within_100ms"] += max(starts) - min(starts) <= 0.1
            weka.sibling_groups.append(sibling_pairs(branch_calls, block, counts))

        if not all(valid_duration(marker.get("duration_ms")) for marker in markers):
            counts["missing_marker_duration"] += 1
            continue
        ends = [marker["t"] + marker["duration_ms"] / 1000 for marker in markers]
        latest_child = max(ends)
        following = next((row for row in rows[group[-1][0] + 1:]
                          if row["type"] != "subagent" and row["t"] + 1e-6 >= latest_child), None)
        if following is None:
            counts["missing_resume"] += 1
            continue
        parent_end = api_end(rows[position])
        if parent_end is None or parent_end > following["t"] + 1e-6:
            counts["invalid_parent"] += 1
            continue

        intervals = [branch_intervals(marker, end, inner, counts)
                     for marker, end, inner in zip(markers, ends, branch_calls)]
        counts["end_tie"] += ends.count(latest_child) > 1
        last = ends.index(latest_child)
        runner_end = max((end for index, end in enumerate(ends) if index != last), default=parent_end)
        wait = max(0.0, latest_child - parent_end)
        straggler_start = markers[last]["t"]
        weka.joins.append(Join(
            wait, interval_union((span for branch in intervals for span in branch), parent_end, latest_child),
            latest_child - straggler_start, interval_union(intervals[last], straggler_start, latest_child),
            interval_union(intervals[last], parent_end, latest_child),
            max(0.0, latest_child - max(parent_end, runner_end)), len(markers),
        ))


def load_weka():
    weka = Weka()
    for session in jsonl(ROOT / WEKA):
        measure_weka_session(session, weka)
    same_model = sum(map(len, weka.sibling_groups))
    check(
        (weka.counts["sessions"], weka.counts["requests"], len(weka.joins), len(weka.sibling_groups),
         weka.counts["all_sibling_pairs"], same_model) == (393, 98_827, 630, 321, 8_441, 8_382)
        and f"{median(join.wait for join in weka.joins):.3f}" == "230.345",
        "Weka anchors differ from agent_regularity_audit.md",
    )
    return weka


def coverage_row(label, window, active):
    total = sum(window)
    covered = sum(active)
    shares = [amount / duration for duration, amount in zip(window, active) if duration > 0]
    return (label, len(window), f"{total:,.3f}", f"{covered:,.3f} ({covered / total:.1%})",
            f"{total - covered:,.3f} ({1 - covered / total:.1%})", len(shares),
            f"{percentage(median(shares))} / {percentage(1 - median(shares))}")


def weka_join_report(weka):
    joins = weka.joins
    n = len(joins)
    counts = weka.counts
    waits = [join.wait for join in joins]
    total = sum(waits)
    active = [join.active for join in joins]
    gains = [join.optimistic_gain for join in joins]
    wait_only_total = sum(join.wait_only_gain for join in joins)
    new_waits = [join.wait - gain for join, gain in zip(joins, gains)]
    gain_shares = [gain / wait for gain, wait in zip(gains, waits) if wait > 0]
    n_multi = sum(join.branches > 1 for join in joins)
    multi_wait = sum(join.wait for join in joins if join.branches > 1)
    multi_gain = sum(join.optimistic_gain for join in joins if join.branches > 1)
    return "\n".join((
        "## 3. Weka 主流完成到最后子 Agent 结束", "", "【实测统计】", "",
        f"在 {counts['sessions']} 个原始会话、{counts['requests']:,} 次模型调用中，复用原审计的顶层标记分组。"
        "每组标记归到源顺序上紧邻的上一外层调用。要求标记时长为正，且其后存在到达时间不早于末分支结束的"
        "外层调用（容差 1 µs），前置外层调用的 API 完成时间也须有效且不晚于恢复。"
        f"未见标记时长的组 {counts['missing_marker_duration']}、缺后续外层调用的组 {counts['missing_resume']}、"
        f"前置完成无效的组 {counts['invalid_parent']}。保留 n={n} 个候选，其中 {n_multi}/{n} 是多分支。"
        f"等待窗为 max(0, 最后子 Agent 结束 − 主流上一轮 API 完成)，P50/P90/P99 为 "
        f"{percentiles(waits, (50, 90, 99))} s（n={n}）。"
        f" {link(AUDIT, '原审计 §3–4')} · {link(WEKA, 'Weka 原始轨迹')}", "",
        "日志缺失纯模型推理时长和工具执行起止字段，无法直接拆分。下面用子分支调用的 "
        "`[t, t + api_time]` 作为请求活动区间代理，先截到所属顶层标记的生命周期，再与目标时间窗求交并取并集。"
        "并发 API 区间只计一次。未覆盖时间可能包含工具、外部等待或轮间间隔，API 内部也可能含服务开销。"
        "`think_time` 记录客户端延迟，`tool_use_count` 记录次数，两者无法给出工具耗时。"
        f" n={counts['join_calls']:,} 条候选内调用，缺有效 API 时长 {counts['missing_api']} 条，"
        f"有效区间超所属标记边界 {counts['outside_marker']} 条（容差 1 µs）。", "",
        "Straggler 取每组标记结束最晚的分支，结束并列取源顺序首个。"
        f"结束并列 {counts['end_tie']}/{n} 组。Straggler 的完整观测跨度为标记启动到标记结束。"
        "最后一列为正长度窗口的逐组占比中位数，汇总占比使用各行秒数加权。", "",
        table(("窗口", "组 n", "窗口总秒数", "API 并集秒数 / 占比", "未覆盖秒数 / 占比",
               "正窗口 n", "逐组 API / 未覆盖占比 P50"),
              (coverage_row("全部子分支在主流等待窗内", waits, active),
               coverage_row("Straggler 完整生命周期", [join.straggler_duration for join in joins],
                            [join.straggler_api for join in joins]),
               coverage_row("只看 Straggler 对主流等待窗的覆盖", waits,
                            [join.straggler_wait_api for join in joins]))), "",
        "【推算假设】", "",
        "假设当前 Straggler 完整生命周期中的全部 API 覆盖都可消除、都能让该分支等量提前，"
        "且固定主流完成时刻、其余分支结束时刻、Straggler 的启动和非 API 工作量。"
        "每组乐观缩短量取该覆盖时长与完工领先幅度的较小值。领先幅度从主流完成与第二晚分支结束中较晚的时刻起算，"
        "单分支使用主流完成作为基准。",
        "",
        f"n={n} 组，乐观可缩短合计 {sum(gains):,.3f}/{total:,.3f} s（{sum(gains) / total:.1%}），"
        f"逐组缩短 P50/P90 为 {percentiles(gains, (50, 90))} s，"
        f"正等待窗（n={len(gain_shares)}）逐组缩短比例 P50 为 {median(gain_shares):.1%}。"
        f"同一批组的等待 P50 从 {median(waits):.3f} s 降至 {median(new_waits):.3f} s。"
        f"仅看多分支组（n={n_multi}），合计可缩短 {multi_gain:,.3f}/{multi_wait:,.3f} s"
        f"（{multi_gain / multi_wait:.1%}）。如果到主流完成才开始加速，只计等待窗内 API，"
        f"对应 n={n} 组累计上限 {wait_only_total:,.3f}/{total:,.3f} s（{wait_only_total / total:.1%}）。"
        "现有日志无法分辨其中能通过加速模型实际消除的部分。",
    ))


def weka_sibling_report(weka):
    all_pairs = [pair for group in weka.sibling_groups for pair in group]
    results = []
    for threshold in (1024, 30_000):
        pairs = [pair for pair in all_pairs if pair.prefix >= threshold]
        known = [pair for pair in pairs if pair.earlier_api_done is not None]
        n = len(pairs)
        results.append((f"≥{threshold:,}", n, percentiles([pair.gap for pair in pairs]),
                        ratio(sum(pair.gap <= 1 for pair in pairs), n),
                        ratio(sum(1 < pair.gap <= 10 for pair in pairs), n),
                        ratio(sum(pair.gap > 10 for pair in pairs), n),
                        ratio(sum(pair.earlier_api_done for pair in known), len(known)),
                        n - len(known)))
    pairs = [pair for pair in all_pairs if pair.prefix >= 30_000]
    groups = [[pair for pair in group if pair.prefix >= 30_000] for group in weka.sibling_groups]
    groups = [group for group in groups if group]
    n = len(pairs)
    fast = sum(pair.gap <= 1 for pair in pairs)
    staggered = n - fast
    overlap_stats = []
    for name, predicate in (("≤1 s", lambda gap: gap <= 1),
                            ("(1, 10] s", lambda gap: 1 < gap <= 10),
                            (">10 s", lambda gap: gap > 10)):
        subset = [pair for pair in pairs if predicate(pair.gap)]
        known = [pair for pair in subset if pair.earlier_api_done is not None]
        overlap_stats.append((name, len(subset), ratio(sum(pair.earlier_api_done for pair in known), len(known)),
                              len(subset) - len(known)))
    return "\n".join((
        "## 4. 共享约 30k 前缀的兄弟首调用到达", "", "【实测统计】", "",
        f"沿用 {len(weka.sibling_groups)} 个显式扇出组。每个子 Agent 取到达最早的模型调用，组内两两比较。"
        f"全部可比较对 n={weka.counts['all_sibling_pairs']:,}，其中同模型对 n={len(all_pairs):,}。"
        "共享长度为会话内相同的连续块哈希数 × 64 token，上限为两调用输入长度中较短者的完整块。"
        "本报告将“30k”定义为共享至少 30,000 token，同时列出原审计的 ≥1,024 token 门槛。差值取两个请求到达时间之差的绝对值。"
        "同组的多对样本可能共享调用，表中以请求对计数。",
        f"同模型对的共享长度 P50/P90 为 {percentiles([pair.prefix for pair in all_pairs], (50, 90))} token"
        f"（n={len(all_pairs):,} 对）。 {link(AUDIT, '原审计 §2、§4')}", "",
        table(("共享 token 门槛", "同模型对 n", "到达差 P10/P50/P90/P99（s）", "≤1 s",
               "(1, 10] s", ">10 s", "后者到达时前者 API 已结束", "前者结束缺失 n"), results), "",
        f"≥30k 样本来自 {len(groups)}/{len(weka.sibling_groups)} 个扇出组，其中至少有一对在 ≤1 s 到达的组为 "
        f"{ratio(sum(any(pair.gap <= 1 for pair in group) for group in groups), len(groups))}。"
        f"按请求对计，错峰（间隔超过 1 s）有 {ratio(staggered, n)}，≤1 s 有 {ratio(fast, n)}。"
        "下表以先到调用的 API 结束时刻为参照。", "",
        table(("≥30k 到达差", "请求对 n", "后者到达时前者 API 已结束", "前者结束缺失 n"), overlap_stats), "",
        "【推算假设】", "",
        "前者 API 已结束的请求对有时间上的顺序复用机会，兑现取决于同模型、同 Replica 及共享 KV 仍然驻留。"
        "前者 API 尚未结束时，Prefill 也可能已经完成。Weka 原始日志缺失逐 Replica 路由、Prefill 完成时点和 KV 驻留，"
        "无法从到达差确定实际复用量，也无法确认近同时到达是否触发了冷启动重复 Prefill。",
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "task_motivation_diagnostics.md")
    parser.add_argument("--ttft-ms", type=float, default=ARCHIVED_SLO[0])
    parser.add_argument("--tpot-ms", type=float, default=ARCHIVED_SLO[1])
    args = parser.parse_args()
    if not all(valid_duration(value) for value in (args.ttft_ms, args.tpot_ms)):
        parser.error("SLO thresholds must be finite and positive")
    print("读取六节点请求与同步引擎步日志", flush=True)
    runs = load_runs()
    load_engine_steps(runs)
    focal = [run for policy in ("SWQ", "LMetric") for run in runs if run.load == 80 and run.policy == policy]
    print("逐会话读取 Weka 原始轨迹", flush=True)
    weka = load_weka()
    report = "\n\n".join((
        "# 任务动机归因诊断",
        "离线复算命令为 `python3 scripts/diagnose_task_motivation.py`，仅使用 Python 标准库。"
        f"默认阈值来自现有简报，替换 `--ttft-ms` / `--tpot-ms` 可复算明确的其他客户端阈值。"
        f" {link(DAG, '六节点日志目录')} · {link(WEKA, 'Weka 轨迹')} · {link(AUDIT, '原审计')}",
        fate_report(focal, args.ttft_ms, args.tpot_ms),
        fate_report(focal, *MATCHING_SLO, matched=True),
        zombie_report(runs, args.ttft_ms, args.tpot_ms),
        zombie_report(focal, *MATCHING_SLO, matched=True),
        weka_join_report(weka),
        weka_sibling_report(weka),
    ))
    args.output.write_text(report + "\n", encoding="utf-8")
    print(f"已输出 {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
