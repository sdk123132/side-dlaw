"""S-D1 旁路驱动：D 通道 2×2 分解 + 排序上界。

隔离承诺：
- 只读 import 主仓 `a_0916_d1_driver` / `a_0872_driver`（不写主仓任何文件，不领主线锁）；
- 产物只写本目录 `--out`；
- 测量口径与 `measure_holdout_c9` 完全一致，**唯一差异 = 逐任务多记 4 个字段**
  （sampled / chosen / passed / applied_pos），不改任何判据、常数或随机源。

用法：
  python3 -B sd1_driver.py --repo /path/to/repo --out results/sd1_run1.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

WORLD_SKELETON_A = (4, 3, 0)
ORACLE_BUMP = 16
EVNAME = "E3"
PROPOSER = "PEAKED-A"
SELFCHECK_BLOCK = (1816, 2056)
MAIN_BLOCK = (6816, 7616)
TASKS_SELFCHECK = 2140
TASKS_MAIN = 8420
D3_ARTIFACT = "results/0951_d3_formal_run1.json"


def build_arms(D, states):
    """六个臂的 (G, w) 定义；F 为逐任务 oracle，w 由任务支撑决定。"""
    g0, w0, _ = states["s0"]
    gt, wt, _ = states["sT"]
    we = tuple(ORACLE_BUMP if S == WORLD_SKELETON_A else 0 for S in D.W_KEYS)
    return {
        "A": ("s0", g0, w0),
        "B": ("sT", gt, wt),
        "C": ("sT", gt, w0),
        "D": ("s0", g0, wt),
        "E": ("sT", gt, we),
        "F": ("sT", gt, None),  # None = 逐任务 oracle
    }


def measure(D, graph, w, tasks, indices, k, abstain, per_task_w=False):
    """与 measure_holdout_c9 同口径；多记 sampled/chosen/passed/applied_pos。"""
    rows = []
    for idx in indices:
        task = tasks[idx]
        support = tuple(task["spec"]["support"])
        w_use = (tuple(ORACLE_BUMP if S == support else 0 for S in D.W_KEYS)
                 if per_task_w else w)
        seed = D.task_seed(PROPOSER, task["world"], EVNAME, task["id"])
        ev, _ = D.interaction_evidence(graph, task, EVNAME, "adaptive", seed)
        sampled = D.sample_skels(D.PROPOSERS[PROPOSER], seed)
        chosen = D.rank_candidates(sampled, w_use, k)
        before = D.behavior_hash(graph, w_use)
        trace, _built = D._call_loop(graph, ev, chosen, PROPOSER,
                                     rollback=True, abstain=abstain)
        if D.behavior_hash(graph, w_use) != before:
            raise RuntimeError("留出测量改变了状态：不反馈断言失败")
        applied = trace.applied_graph is not None
        desc = trace.applied_graph if applied else graph
        passed = [bool(rep.passed) for rep in trace.validations]
        pos = next((i for i, flag in enumerate(passed) if flag), None)
        rows.append({
            "idx": idx,
            "task": task["id"],
            "support": list(support),
            "sampled": [list(S) for S in sampled],
            "chosen": [list(S) for S in chosen],
            "passed": passed,
            "applied_pos": pos,
            "applied_skeleton": list(chosen[pos]) if pos is not None else None,
            "status": trace.status,
            "hit": int(D.quality_of(desc, task["truths"])),
            "via_apply": bool(applied),
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--selfcheck-only", action="store_true")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "src"))
    sys.path.insert(0, str(repo / "logs" / "automation"))
    import a_0916_d1_driver as D  # noqa: E402

    k = int(D.D1E_K)
    abstain = bool(D.D1E_ABSTAIN)

    started = time.time()
    artifact = json.loads((repo / D3_ARTIFACT).read_text(encoding="utf-8"))
    states = {name: D.restore(artifact["states"][name]) for name in ("s0", "sT")}

    long_tasks = D.gen_tasks("A", TASKS_MAIN, D.TASK_SEEDS["A"])
    short_tasks = D.gen_tasks("A", TASKS_SELFCHECK, D.TASK_SEEDS["A"])
    prefix_ok = all(long_tasks[i]["spec_hash"] == short_tasks[i]["spec_hash"]
                    for i in range(TASKS_SELFCHECK))
    if not prefix_ok:
        raise SystemExit("前缀断言失败：A 清单 8420 的前 2140 与 n=2140 不一致")

    arms = build_arms(D, states)
    out = {
        "schema": "side-sd1-run-v1",
        "unit": "S-D1",
        "state_source": D3_ARTIFACT,
        "config": {
            "K": k, "abstain": abstain, "cell": ["A", EVNAME, PROPOSER],
            "oracle_bump": ORACLE_BUMP,
            "selfcheck_block": list(SELFCHECK_BLOCK),
            "main_block": list(MAIN_BLOCK),
            "tasks_selfcheck": TASKS_SELFCHECK,
            "tasks_main": TASKS_MAIN,
        },
        "prefix_ok": prefix_ok,
        "state_hashes": {
            "s0": D.behavior_hash(states["s0"][0], states["s0"][1]),
            "sT": D.behavior_hash(states["sT"][0], states["sT"][1]),
            "wT": [int(x) for x in states["sT"][1]],
        },
        "selfcheck": {"indices": list(range(*SELFCHECK_BLOCK)), "arms": {}},
        "main": {"indices": list(range(*MAIN_BLOCK)), "arms": {}},
    }

    for name in ("A", "B"):
        src, graph, w = arms[name]
        out["selfcheck"]["arms"][name] = measure(
            D, graph, w, long_tasks, range(*SELFCHECK_BLOCK), k, abstain)
    print(f"[selfcheck] done {time.time() - started:.1f}s", flush=True)

    if not args.selfcheck_only:
        for name in ("A", "B", "C", "D", "E", "F"):
            src, graph, w = arms[name]
            out["main"]["arms"][name] = measure(
                D, graph, w, long_tasks, range(*MAIN_BLOCK), k, abstain,
                per_task_w=(name == "F"))
            print(f"[main] arm {name} done {time.time() - started:.1f}s", flush=True)

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(out, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    if path.exists():
        raise SystemExit(f"拒绝覆盖已存在产物：{path}")
    path.write_bytes(payload)
    print(f"[write] {path} {len(payload)} B sha256=", flush=True)
    import hashlib
    print(hashlib.sha256(payload).hexdigest(), flush=True)
    print(f"[total] {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
