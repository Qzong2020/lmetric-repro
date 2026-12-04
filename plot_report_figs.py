"""Recompute the DAG and Weka report figures from local experiment logs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median
import subprocess


ROOT = Path(__file__).resolve().parent
DAG = ROOT / "results/multi_agent_queue_20261029T092040Z"
WEKA = ROOT / "results/weka_sampled_20261109/weka_policy_1_lmetric-q_load_100"
POLICIES = (
    "policy_0_join-shortest-weight-q",
    "policy_1_lmetric-q",
    "policy_2_preble-q",
    "policy_3_dynamo-q",
)
PREFILL_MIN = 1024
TAIL_REQUEST = 133
PREFILL_REQUEST = 144
TAIL_EXAMPLE_REQUEST = 203
TIMING_TAG = b" POLICY_TIMING "
OUTPUT_TAG = b" VALIDATION_GATEWAY_SSE "
BLUE = "#3B7EA1"
ORANGE = "#D95F02"
GRAY = "#BDBDBD"
INK = "#202A34"
MUTED = "#52606B"
DEPTH_COLORS = ("#2C9C92", "#FCE4DD", "#F8C2B2", "#F39580",
                "#E86D57", "#C8453C", "#94252F")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jsonl(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


@dataclass
class DagCell:
    requests: int
    workflows: int
    violations: int
    passing: int
    seconds: float
    depths: tuple[int, ...]

    @property
    def rate(self):
        return 100 * self.violations / self.requests

    @property
    def goodput(self):
        return self.passing / self.seconds


def read_dag(root):
    cells = []
    for policy in POLICIES:
        path = root / policy
        nodes = list(jsonl(path / "load_80_reconciled.jsonl"))
        workflows = list(jsonl(path / "load_80_workflows.jsonl"))
        actual_bad = {}
        for node in nodes:
            times = node["token_times_ns"]
            ttft = (times[0] - node["sent_ns"]) / 1e6
            tpot = (times[-1] - times[0]) / (len(times) - 1) / 1e6
            require(node["status"] == 200 and not node.get("error")
                    and math.isclose(ttft, node["ttft_ms"])
                    and math.isclose(tpot, node["tpot_ms"]),
                    f"{policy}: invalid reconciled request {node['request_id']}")
            actual_bad[int(node["request_id"])] = ttft > 2500 or tpot > 65
        require(len(actual_bad) == len(nodes) == 384 and len(workflows) == 64,
                f"{policy}: expected 384 unique requests and 64 workflows")
        require(all(workflow["passed"] and workflow["requests"] == 6 for workflow in workflows),
                f"{policy}: incomplete workflow")
        if all("node_request_ids" in workflow for workflow in workflows):
            membership = [tuple(map(int, wf["node_request_ids"].values())) for wf in workflows]
        elif all("workflow_id" in node for node in nodes):
            by_workflow = defaultdict(list)
            for node in nodes:
                by_workflow[node["workflow_id"]].append(int(node["request_id"]))
            membership = [by_workflow[wf["workflow_id"]] for wf in workflows]
        else:
            raise ValueError(f"{policy}: request membership is needed to verify workflow goodput")
        require(all(len(group) == 6 for group in membership)
                and Counter(rid for group in membership for rid in group) == Counter(actual_bad.keys()),
                f"{policy}: workflow membership does not cover the 384 requests exactly once")
        depths = tuple(sorted(sum(actual_bad[rid] for rid in group) for group in membership))
        seconds = (max(n["end_ns"] for n in nodes) - min(n["sent_ns"] for n in nodes)) / 1e9
        cells.append(DagCell(len(nodes), len(workflows), sum(actual_bad.values()),
                             depths.count(0), seconds, depths))
    return cells


def engine_records(path, tags):
    """Read tagged JSON records from a zstd engine archive in log order."""
    with subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE) as process:
        for line in process.stdout:
            for tag in tags:
                _, found, payload = line.partition(tag)
                if found:
                    yield tag, json.loads(payload)
                    break
        if process.wait():
            raise RuntimeError(f"Failed to decompress {path} (zstd exit {process.returncode})")


def read_engine0(path):
    tokens = defaultdict(list)
    last_step = 0
    for _, record in engine_records(path, (OUTPUT_TAG,)):
        event = record["event"]
        require(event["step_id"] == last_step + 1, "Engine 0: unordered or missing events")
        last_step = event["step_id"]
        outputs = [out for out in event["outputs"] if out["new_token_ids"]]
        parallel = sum(out["state"] == "DECODE" for out in outputs)
        for out in outputs:
            series = tokens[out["request_id"]]
            require(len(out["new_token_ids"]) == 1 and out["state"] in ("PREFILL", "DECODE"),
                    f"Engine 0 step {event['step_id']}: unexpected output")
            series.append((out["state"], parallel, event["prefill_tokens"], out["is_finished"]))
    return tokens


def client_tokens(record):
    # Match the content-token extraction in scripts/analysis/weka_sampled_figures.py.
    times = []
    for chunk in record["chunks"]:
        choice = chunk["chunk"]["choices"][0]
        delta = choice["delta"]
        if (delta.get("role") is None and delta.get("content") is not None
                and choice.get("finish_reason") is None):
            times.append(chunk["received_ns"])
    return times


def read_pairs(root):
    native = read_engine0(root / "engine_0.log.zst")
    pairs = {}
    amortized = {}
    tpots = {}
    for record in jsonl(root / "requests.jsonl"):
        if not record["label"].startswith("load_100_"):
            continue
        rid = int(record["request_id"])
        if rid not in native:
            continue
        times = client_tokens(record)
        require(record["status"] == 200 and not record.get("error")
                and len(times) == len(native[rid]) == record["request"]["max_tokens"]
                and native[rid][0][0] == "PREFILL"
                and native[rid][-1][-1]
                and record["sent_ns"] <= times[0] <= times[-1] <= record["end_ns"],
                f"Engine 0 request {rid}: client and native token sequences differ")
        intervals = [(b - a) / 1e6 for a, b in zip(times, times[1:])]
        require(all(gap >= 0 for gap in intervals), f"Engine 0 request {rid}: non-monotonic times")
        pure, mixed = defaultdict(list), defaultdict(list)
        # In synchronous execution, the ending token identifies the engine step for each interval.
        for (state, parallel, prefill, _), gap in zip(native[rid][1:], intervals, strict=True):
            if state != "DECODE":
                continue
            if prefill == 0:
                pure[parallel].append(gap)
            elif prefill >= PREFILL_MIN:
                mixed[parallel].append(gap)
        matched_counts = pure.keys() & mixed.keys()
        extra = 0
        for parallel in sorted(matched_counts):
            baseline = median(pure[parallel])
            pairs[rid, parallel] = baseline, median(mixed[parallel])
            extra += sum(gap - baseline for gap in mixed[parallel])
        if matched_counts:
            # Spread the signed excess from matched mixed steps across the whole request.
            amortized[rid] = extra / len(intervals)
            tpots[rid] = sum(intervals) / len(intervals)
    return pairs, amortized, tpots


@dataclass
class TailStep:
    step: int
    milliseconds: float
    prefill: int
    new_request_hits: int | None
    finished: bool


def read_tail(root):
    timings, outputs = {}, {}
    window = range(10871, 10878)
    for tag, record in engine_records(root / "engine_2.log.zst", (TIMING_TAG, OUTPUT_TAG)):
        if tag == TIMING_TAG and record["step_id"] in window:
            timings[record["step_id"]] = record
        if tag == OUTPUT_TAG:
            event = record["event"]
            if event["step_id"] in window:
                outputs[event["step_id"]] = event
    require(set(timings) == set(outputs) == set(window), "Engine 2: incomplete step window")
    steps = []
    for step in window:
        event, timing = outputs[step], timings[step]
        old = next((out for out in event["outputs"] if out["request_id"] == TAIL_REQUEST
                    and out["state"] == "DECODE" and out["new_token_ids"]), None)
        if old is None:
            continue
        work = timing["requests"]
        new = next((value for key, value in work.items()
                    if key.startswith(f"cmpl-{PREFILL_REQUEST}-")), None)
        prefill = sum(value["prefill"] for value in work.values())
        require(prefill == event["prefill_tokens"]
                and (prefill == 0 or (new is not None and new["prefill"] == prefill)),
                f"Engine 2 step {step}: unexpected Prefill source")
        steps.append(TailStep(step, (timing["end_ns"] - timing["start_ns"]) / 1e6,
                              prefill, new["hits"] if new else None, old["is_finished"]))
    require(len(steps) == 6 and [s.finished for s in steps] == [False] * 5 + [True],
            "Engine 2: expected six steps ending with request 133 completion")
    return steps


@dataclass
class WekaSummary:
    groups: int
    slower: int
    requests: int
    pure_ms: float
    mixed_ms: float
    amortized_ms: float
    example_tpot: float
    baseline_step_ms: float
    wait_s: float
    slowdown: float


def summarize_weka(pairs, amortized, tpots, steps):
    pure_ms, mixed_ms = map(median, zip(*pairs.values()))
    pure_steps = [step.milliseconds for step in steps if step.prefill == 0]
    mixed_steps = [step.milliseconds for step in steps if step.prefill >= PREFILL_MIN]
    baseline = median(pure_steps)
    return WekaSummary(
        len(pairs), sum(mixed > pure for pure, mixed in pairs.values()), len(amortized),
        pure_ms, mixed_ms, median(amortized.values()), tpots[TAIL_EXAMPLE_REQUEST],
        baseline, len(mixed_steps) * baseline / 1000,
        (sum(mixed_steps) / len(mixed_steps)) / baseline,
    )


def print_checks(cells, summary, steps):
    rows = []

    def compare(metric, actual, expected):
        rows.append((metric, str(actual), str(expected), "OK" if actual == expected else "DIFF"))

    for name, cell, (rate, passing, goodput) in zip(
        ("Shortest weighted queue", "LMetric", "Preble", "Dynamo"), cells,
        (("21.1%", 17, "0.165"), ("24.5%", 36, "0.344"),
         ("20.1%", 36, "0.341"), ("6.5%", 48, "0.465")),
    ):
        compare(f"DAG {name} | requests / workflows", f"{cell.requests}/{cell.workflows}", "384/64")
        compare(f"DAG {name} | violation rate", f"{cell.rate:.1f}%", rate)
        compare(f"DAG {name} | passing workflows", f"{cell.passing}/{cell.workflows}", f"{passing}/64")
        compare(f"DAG {name} | goodput (wf/s)", f"{cell.goodput:.3f}", goodput)
        print(f"DAG {name}: {cell.violations} violations, drained over {cell.seconds:.6f} s; "
              f"workflow counts at depths 0–6 = {[cell.depths.count(n) for n in range(7)]}")
    short, lm = cells[:2]
    compare("DAG LMetric vs. shortest | violation change (pp)", f"{lm.rate - short.rate:+.1f}", "+3.4")
    compare("DAG LMetric vs. shortest | additional violations", lm.violations - short.violations, 13)
    compare("DAG LMetric vs. shortest | goodput ratio", f"{lm.goodput / short.goodput:.1f}×", "2.1×")
    compare("DAG LMetric vs. shortest | additional passing workflows", lm.passing - short.passing, 19)
    compare("Engine 0 | paired requests", summary.requests, 63)
    compare("Engine 0 | slower / comparable groups", f"{summary.slower}/{summary.groups}", "66/77")
    compare("Engine 0 | pure → mixed medians (ms)", f"{summary.pure_ms:.0f} → {summary.mixed_ms:.0f}", "67 → 220")
    compare("Engine 0 | ratio", f"{summary.mixed_ms / summary.pure_ms:.1f}×", "3.3×")
    compare("Engine 0 | median amortized difference (ms)", f"{summary.amortized_ms:+.2f}", "+1.38")
    compare("Engine 0 | request 203 client TPOT (ms)", f"{summary.example_tpot:.1f}", "188.9")
    compare("Engine 2 | request 133 Decode step IDs",
            ",".join(str(step.step) for step in steps), "10871,10872,10873,10874,10875,10876")
    compare("Engine 2 | Prefill token counts",
            ",".join(str(step.prefill) for step in steps), "0,0,0,0,2045,2045")
    compare("Engine 2 | mixed step durations (rounded ms)",
            ", ".join(f"{step.milliseconds:.0f}" for step in steps[-2:]), "321, 332")
    compare("Engine 2 | pure steps (rounded ms) in [62, 70]",
            all(62 <= round(step.milliseconds) <= 70 for step in steps[:4]), True)
    compare("Engine 2 | estimated wait (s)", f"{summary.wait_s:.2f}", "0.13")
    compare("Engine 2 | observed mixed / pure baseline (rounded ratio)", f"{summary.slowdown:.0f}×", "5×")
    print("\n" + f"{'Metric':<59} {'Actual':<41} {'Reference':<41} Check")
    print("-" * 151)
    for metric, actual, expected, status in rows:
        print(f"{metric:<59} {actual:<41} {expected:<41} {status}")
    print(f"Engine 0 medians (ms): {summary.pure_ms:.6f} → {summary.mixed_ms:.6f}; "
          f"amortized median {summary.amortized_ms:+.6f}; "
          f"request {TAIL_EXAMPLE_REQUEST} TPOT {summary.example_tpot:.6f}")
    for step in steps:
        print(f"Engine 2 step {step.step}: {step.milliseconds:.6f} ms, Prefill {step.prefill:,}, "
              f"request {PREFILL_REQUEST} cache hits {step.new_request_hits}")
    print(f"Engine 2 baseline: {summary.baseline_step_ms:.6f} ms; "
          f"estimated wait {summary.wait_s:.6f} s, observed slowdown {summary.slowdown:.3f}×")
    require(all(status == "OK" for *_, status in rows), "Reference check failed; see the comparison table")


# English fallback and Simplified Chinese labels use the same source measurements.
TEXT = {
    "shortest": ("Shortest\nweighted queue", "最短加权队列"),
    "dag_title": ("Request violations and workflow goodput rank policies differently",
                  "单请求违约与工作流 Goodput 排序反转"),
    "dag_context": ("Six-node synthetic DAG  ·  80% load  ·  384 requests across 64 workflows per policy",
                    "六节点合成 DAG  ·  80% 负载  ·  每个策略 384 个请求、64 个工作流"),
    "dag_foot": ("A request violates its SLO if TTFT > 2,500 ms or mean TPOT > 65 ms. Goodput is the rate of all-pass workflows from first send through drain.",
                 "请求违约条件为 TTFT > 2,500 ms 或平均 TPOT > 65 ms。Goodput 为从首发到排空每秒完成的全达标工作流数。"),
    "rate": ("(a) Request violations (↓)", "(a) 单请求违约率（↓）"),
    "rate_axis": ("Requests violating SLO (%)", "违约请求占比（%）"),
    "rate_change": ("{pp:+.1f} pp ({reqs:+d} reqs)", "{pp:+.1f} 个百分点（{reqs:+d} 个请求）"),
    "goodput": ("(b) Agent Goodput (↑)", "(b) Agent Goodput（↑）"),
    "goodput_axis": ("Passing workflows per second", "每秒达标工作流数"),
    "goodput_change": ("{ratio:.1f}× Goodput ({extra:+d} workflows)", "{ratio:.1f}× Goodput（{extra:+d} 个工作流）"),
    "depth": ("(c) Violations within each workflow", "(c) 工作流内违约聚集"),
    "pass": ("{n}/{total} pass", "{n}/{total} 达标"),
    "depth_axis": ("64 workflows sorted by violation count", "64 个工作流，按违约请求数排序"),
    "depth_key": ("Violating requests per workflow", "每个工作流的违约请求数"),
    "depth_zero": ("0 (pass)", "0（达标）"),
    "weka_title": ("Prefill slows ongoing Decode steps", "混合 Prefill 步拖慢进行中的 Decode"),
    "weka_context": ("Weka trace  ·  LMetric  ·  100% load", "Weka 轨迹  ·  LMetric  ·  100% 负载"),
    "pair": ("(a) Engine 0 · matched Decode groups", "(a) Engine 0 · 受控配对统计"),
    "pair_axis": ("Median client token interval (ms)", "客户端 token 间隔中位数（ms）"),
    "pure": ("Pure Decode", "纯 Decode"),
    "mixed": ("Decode + ≥1,024\nPrefill tokens", "Decode + ≥1,024\nPrefill tokens"),
    "medians": ("{pure:.0f} ms → {mixed:.0f} ms ({ratio:.1f}×)", "{pure:.0f} ms → {mixed:.0f} ms（{ratio:.1f}×）"),
    "slower": ("{slower}/{groups} groups slowed",
               "{slower}/{groups} 组变慢"),
    "amortized": ("Median amortized cost {delta:+.2f} ms",
                  "单请求摊薄中位 {delta:+.2f} ms"),
    "tail_tpot": ("Tail TPOT {ms:.1f} ms (request {rid})",
                  "重尾样本  ·  请求 {rid} 的 TPOT 为 {ms:.1f} ms"),
    "pair_foot": ("Matched within {requests} requests by concurrent Decode count.",
                  "在 {requests} 个请求内按并行 Decode 请求数配对。"),
    "case": ("(b) Engine 2 · request {rid}'s last six steps", "(b) Engine 2 · 请求 {rid} 的最后六步"),
    "step_axis": ("Engine step ID", "引擎步编号"),
    "step_ms": ("Engine step duration (ms)", "引擎步耗时（ms）"),
    "mixed_key": ("+{tokens:,} Prefill tokens per step", "每步加入 {tokens:,} 个 Prefill token"),
    "wait_title": ("Two Decode steps left", "旧流仅剩最后两步"),
    "wait_body": ("Waiting ~{wait:.2f} s before Prefill could\navoid a ~{ratio:.0f}× Decode slowdown\nif the on-card KV stays resident.",
                  "若原卡 KV 仍驻留，先等约 {wait:.2f} s\n再插入 Prefill，或可避开约 {ratio:.0f}× 的\nDecode 步时放大。"),
    "case_foot": ("Request {rid} reused {hits:,} cached tokens on Engine 2. Wait time is estimated.",
                  "请求 {rid} 在 Engine 2 复用 {hits:,} 个缓存 token。等待时间为估算值。"),
}


def configure_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, ft2font

    preferred = ("Noto Sans CJK SC", "Source Han Sans", "WenQuanYi Micro Hei", "SimHei")
    han = {ord(char) for _, chinese in TEXT.values() for char in chinese if "\u3400" <= char <= "\u9fff"}

    def priority(entry):
        return next((rank for rank, name in enumerate(preferred)
                     if entry.name.casefold().startswith(name.casefold())), len(preferred))

    chinese_font = None
    fonts = sorted(font_manager.fontManager.ttflist,
                   key=lambda entry: (priority(entry), entry.style != "normal", entry.name))
    for entry in fonts:
        if "last resort" in entry.name.casefold():
            continue
        try:
            mapping = ft2font.FT2Font(entry.fname).get_charmap()
        except (OSError, RuntimeError):
            continue
        if han <= mapping.keys() and len({mapping[codepoint] for codepoint in han}) == len(han):
            chinese_font = entry.name
            break

    family = [chinese_font, "DejaVu Sans"] if chinese_font else ["DejaVu Sans"]
    matplotlib.rcParams.update({
        "font.family": family, "font.size": 10.5, "text.color": INK,
        "axes.labelcolor": INK, "axes.titleweight": "bold", "axes.titlesize": 12.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#84909A", "axes.linewidth": 0.8, "axes.unicode_minus": True,
        "xtick.color": INK, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "pdf.use14corefonts": False,
    })
    print(f"Figure labels: {'Simplified Chinese (' + chinese_font + ')' if chinese_font else 'English (no matching CJK font)'}")

    def tr(key, **values):
        return TEXT[key][bool(chinese_font)].format(**values)

    return tr


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#BFC5CC", ls=(0, (3, 3)), lw=0.7, alpha=0.3)


def header(fig, title, detail, left):
    fig.text(left, 0.945, title, ha="left", va="top", fontsize=17, weight="bold")
    fig.text(left, 0.867, detail, ha="left", va="top", fontsize=10, color=MUTED)


def panel(ax, title, pad=12):
    ax.set_title(title, loc="left", pad=pad)


def note_box(tint="white"):
    return dict(boxstyle="round,pad=0.38", facecolor=tint, edgecolor="#D4DCE2", linewidth=0.7)


def save(fig, output, name):
    from matplotlib import pyplot as plt
    for suffix in ("png", "pdf"):
        path = output / f"{name}.{suffix}"
        fig.savefig(path, dpi=300)
        print(f"Saved {path}")
    plt.close(fig)


def plot_dag(cells, tr, output):
    from matplotlib import pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    colors = (BLUE, ORANGE, GRAY, GRAY)
    names = (tr("shortest"), "LMetric", "Preble", "Dynamo")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.3),
                                gridspec_kw={"width_ratios": [1, 1.08, 1.35]})
    fig.subplots_adjust(left=0.056, right=0.978, top=0.745, bottom=0.206, wspace=0.35)
    header(fig, tr("dag_title"), tr("dag_context"), 0.056)
    for ax, values, labels, title, ylabel in (
        (a, [cell.rate for cell in cells], [f"{cell.rate:.1f}%" for cell in cells],
         tr("rate"), tr("rate_axis")),
        (b, [cell.goodput for cell in cells],
         [f"{cell.goodput:.3f} ({cell.passing}/{cell.workflows})" for cell in cells],
         tr("goodput"), tr("goodput_axis")),
    ):
        bars = ax.bar(range(4), values, width=0.61, color=colors, zorder=2)
        ax.bar_label(bars, labels, padding=4, fontsize=8.1 if ax is b else 9, color=INK)
        ax.set_xticks(range(4), names, fontsize=9)
        ax.set_xlim(-0.57, 3.57)
        ax.set_ylabel(ylabel, labelpad=6)
        panel(ax, title)
        grid(ax)

    short, lm = cells[:2]
    a.set_ylim(0, 36)
    a.set_yticks(range(0, 31, 10))
    a.annotate("", xy=(1, lm.rate + 4.0), xytext=(0, short.rate + 4.0),
               arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.95, shrinkA=1, shrinkB=1))
    a.text(0.50, 33.0, tr("rate_change", pp=lm.rate - short.rate,
                         reqs=lm.violations - short.violations),
           ha="center", va="center", fontsize=9.25, bbox=note_box())

    b.set_ylim(0, 0.60)
    b.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    b.annotate(tr("goodput_change", ratio=lm.goodput / short.goodput, extra=lm.passing - short.passing),
               xy=(1, lm.goodput + 0.061), xytext=(1.0, 0.545), ha="center", va="center",
               fontsize=9.25, weight="bold", color="#A84809", bbox=note_box("#FFF8F2"),
               arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0, shrinkA=4, shrinkB=0))

    panel(c, tr("depth"))
    c.set_xlim(0, 64)
    c.set_ylim(-0.02, 1.30)
    c.spines[["left", "bottom"]].set_visible(False)
    c.set_xticks([])
    c.set_yticks([])
    cmap = ListedColormap(DEPTH_COLORS)
    norm = BoundaryNorm(range(8), cmap.N)
    for index, (cell, label, color) in enumerate(zip(cells[:2], names[:2], colors[:2])):
        y = 0.88 - 0.47 * index
        c.text(0, y + 0.20, label.replace("\n", " "), color=color, weight="bold", va="bottom", fontsize=10)
        c.text(64, y + 0.20, tr("pass", n=cell.passing, total=cell.workflows),
               ha="right", va="bottom", color=MUTED, fontsize=9.5)
        c.pcolormesh(range(65), [y - 0.02, y + 0.15], [cell.depths],
                     cmap=cmap, norm=norm, edgecolors="white", linewidth=0.35)
    c.text(32, 0.335, tr("depth_axis"), color=MUTED, ha="center", va="top", fontsize=9.1)
    c.legend(handles=[Patch(facecolor=color, label=tr("depth_zero") if n == 0 else str(n))
                      for n, color in enumerate(DEPTH_COLORS)],
             title=tr("depth_key"), loc="lower center", bbox_to_anchor=(0.5, -0.12),
             ncol=7, frameon=False, fontsize=8.3, title_fontsize=9,
             handlelength=1.1, handletextpad=0.36, columnspacing=0.69)
    fig.text(0.056, 0.059, tr("dag_foot"), color=MUTED, fontsize=9)
    save(fig, output, "fig1_dag_goodput_reversal")


def plot_weka(pairs, summary, steps, tr, output):
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Patch
    from matplotlib.ticker import MultipleLocator

    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.6),
                               gridspec_kw={"width_ratios": [1, 1.10]})
    fig.subplots_adjust(left=0.075, right=0.976, top=0.735, bottom=0.235, wspace=0.27)
    header(fig, tr("weka_title"), tr("weka_context"), 0.075)

    for slower, color, alpha in ((False, "#AEB6BF", 0.43), (True, "#E78B6C", 0.32)):
        segments = [[(0, pure), (1, mixed)] for pure, mixed in pairs.values()
                    if (mixed > pure) == slower]
        a.add_collection(LineCollection(segments, colors=color, linewidths=0.88, alpha=alpha, zorder=2))
    a.plot([0, 1], [summary.pure_ms, summary.mixed_ms], color=INK,
           lw=2.6, marker="o", markersize=7.6, markeredgecolor="white", markeredgewidth=0.8, zorder=4)
    a.set_xticks([0, 1], [tr("pure"), tr("mixed")])
    a.set_xlim(-0.31, 1.29)
    a.set_ylim(0, max(value for pair in pairs.values() for value in pair) * 1.08)
    a.yaxis.set_major_locator(MultipleLocator(100))
    a.set_ylabel(tr("pair_axis"), labelpad=6)
    panel(a, tr("pair"), pad=20)
    grid(a)
    a.text(0.06, 0.955, tr("medians", pure=summary.pure_ms, mixed=summary.mixed_ms,
                           ratio=summary.mixed_ms / summary.pure_ms),
           transform=a.transAxes, ha="left", va="top", fontsize=13, weight="bold")
    a.text(0.06, 0.837,
           "\n".join((tr("slower", slower=summary.slower, groups=summary.groups),
                      tr("amortized", delta=summary.amortized_ms),
                      tr("tail_tpot", rid=TAIL_EXAMPLE_REQUEST, ms=summary.example_tpot))),
           transform=a.transAxes, ha="left", va="top", fontsize=9, linespacing=1.35,
           bbox=note_box())

    durations = [step.milliseconds for step in steps]
    bars = b.bar(range(len(steps)), durations, color=[BLUE if not step.prefill else ORANGE for step in steps],
                 width=0.61, zorder=2)
    b.bar_label(bars, [f"{ms:.1f}" for ms in durations], padding=4, fontsize=9)
    b.set_xticks(range(len(steps)), [str(step.step) for step in steps])
    b.set_xlim(-0.57, len(steps) - 0.43)
    b.set_ylim(0, max(durations) * 1.27)
    b.yaxis.set_major_locator(MultipleLocator(100))
    b.set_ylabel(tr("step_ms"), labelpad=6)
    b.set_xlabel(tr("step_axis"), labelpad=6)
    panel(b, tr("case", rid=TAIL_REQUEST), pad=20)
    grid(b)
    first_mixed = next(index for index, step in enumerate(steps) if step.prefill)
    b.axvline(first_mixed - 0.5, color="#8B98A3", lw=1.0, ls=(0, (4, 3)), zorder=1)
    b.legend(handles=[Patch(facecolor=BLUE, label=tr("pure")),
                      Patch(facecolor=ORANGE, label=tr("mixed_key", tokens=steps[first_mixed].prefill))],
             loc="lower left", bbox_to_anchor=(0, 1.018), borderaxespad=0, borderpad=0,
             frameon=False, ncol=2, fontsize=9, handlelength=1.3, columnspacing=1.1)
    b.annotate(tr("wait_title") + "\n" + tr("wait_body", wait=summary.wait_s, ratio=summary.slowdown),
               xy=(first_mixed - 0.5, 190), xytext=(1.15, 258), ha="center", va="center",
               fontsize=9, linespacing=1.32, bbox=note_box("#F7FAFC"),
               arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9, shrinkA=5, shrinkB=2))
    fig.text(a.get_position().x0, 0.057, tr("pair_foot", requests=summary.requests), fontsize=8.7, color=MUTED)
    fig.text(b.get_position().x0, 0.057,
             tr("case_foot", rid=PREFILL_REQUEST, hits=steps[first_mixed].new_request_hits),
             fontsize=8.7, color=MUTED)
    save(fig, output, "fig2_prefill_decode_interference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dag-dir", type=Path, default=DAG)
    parser.add_argument("--weka-dir", type=Path, default=WEKA)
    parser.add_argument("--output-dir", type=Path, default=Path("report_figs"))
    args = parser.parse_args()

    print(f"Reading DAG logs: {args.dag_dir}", flush=True)
    cells = read_dag(args.dag_dir)
    print(f"Reading Weka engine and client logs: {args.weka_dir}", flush=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        tail = workers.submit(read_tail, args.weka_dir)
        pairs, amortized, tpots = read_pairs(args.weka_dir)
        steps = tail.result()
    summary = summarize_weka(pairs, amortized, tpots, steps)
    print_checks(cells, summary, steps)
    tr = configure_matplotlib()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_dag(cells, tr, args.output_dir)
    plot_weka(pairs, summary, steps, tr, args.output_dir)


if __name__ == "__main__":
    main()
