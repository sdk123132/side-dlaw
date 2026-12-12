"""S-D2 驱动：三条件 × 四臂（2×2 因子）通道分解。全部只读 import 主仓，不写主仓任何文件。

状态取自 results/0967_d7_run1.json 的 states.s0 / states.sT；
采样政策直接复用 a_0967_d7_driver.sample_skels_tilted（λ=1，倾斜只依赖 w）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

EVNAME = "E3"
SAME_BLOCK = (6816, 7616)
CROSS_BLOCK = (800, 1600)
TASKS_A = 8420
TASKS_B = 1600
D7_ARTIFACT = "results/0967_d7_run1.json"
CONDITIONS = {
    "same": {"world": "A", "proposer": "PEAKED-A", "block": SAME_BLOCK},
    "switch": {"world": "A", "proposer": "UNIFORM", "block": SAME_BLOCK},
    "cross": {"world": "B", "proposer": "PEAKED-A", "block": CROSS_BLOCK},
}
ARMS = ("A", "B", "C", "D")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(D, D7, graph, w, tasks, indices, proposer, k, abstain):
    rows = []
    for idx in indices:
        task = tasks[idx]
        support = tuple(task["spec"]["support"])
        seed = D.task_seed(proposer, task["world"], EVNAME, task["id"])
        ev, _ = D.interaction_evidence(graph, task, EVNAME, "adaptive", seed)
        sampled = D7.sample_skels_tilted(D.PROPOSERS[proposer], w, seed, D7.LAMBDA)
        chosen = D.rank_candidates(sampled, w, k)
        before = D.behavior_hash(graph, w)
        trace, _built = D._call_loop(graph, ev, chosen, proposer,
                                     rollback=True, abstain=abstain)
        if D.behavior_hash(graph, w) != before:
            raise RuntimeError("留出测量改变了状态：不反馈断言失败")
        applied = trace.applied_graph is not None
        desc = trace.applied_graph if applied else graph
        passed = [bool(rep.passed) for rep in trace.validations]
        pos = next((i for i, flag in enumerate(passed) if flag), None)
        rows.append({
            "idx": idx, "task": task["id"], "world": task["world"],
            "support": list(support),
            "sampled": [list(s) for s in sampled],
            "chosen": [list(s) for s in chosen],
            "passed": passed,
            "applied_pos": pos,
            "applied_skeleton": list(chosen[pos]) if pos is not None else None,
            "status": trace.status,
            "hit": int(D.quality_of(desc, task["truths"])),
            "via_apply": bool(applied),
            "pool_has_truth": int(support in {tuple(s) for s in sampled}),
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "src"))
    sys.path.insert(0, str(repo / "logs" / "automation"))
    import a_0916_d1_driver as D  # noqa: E402
    import a_0967_d7_driver as D7  # noqa: E402

    k = int(D.D1E_K)
    abstain = bool(D.D1E_ABSTAIN)
    started = time.time()

    artifact = json.loads((repo / D7_ARTIFACT).read_text(encoding="utf-8"))
    states = {name: D.restore(artifact["states"][name]) for name in ("s0", "sT")}
    w0 = D.empty_w()
    wT = tuple(states["sT"][1])

    tasks_a = D.gen_tasks("A", TASKS_A, D.TASK_SEEDS["A"])
    tasks_b = D.gen_tasks("B", TASKS_B, D.TASK_SEEDS["B"])
    tasks_a_short = D.gen_tasks("A", TASKS_B, D.TASK_SEEDS["A"])
    prefix_ok = all(tasks_a[i]["spec_hash"] == tasks_a_short[i]["spec_hash"]
                    for i in range(TASKS_B))
    if not prefix_ok:
        raise SystemExit("前缀断言失败：A 清单 8420 的前 1600 与 n=1600 不一致")

    arm_state = {
        "A": (states["s0"][0], w0),
        "B": (states["sT"][0], wT),
        "C": (states["sT"][0], w0),
        "D": (states["s0"][0], wT),
    }

    out = {
        "schema": "side-sd2-run-v1",
        "unit": "S-D2",
        "state_source": D7_ARTIFACT,
        "policy": "a_0967_d7_driver.sample_skels_tilted, lambda=%d" % D7.LAMBDA,
        "sources_sha256": {
            "a_0916_d1_driver.py": sha256_file(repo / "logs/automation/a_0916_d1_driver.py"),
            "a_0872_driver.py": sha256_file(repo / "logs/automation/a_0872_driver.py"),
            "a_0967_d7_driver.py": sha256_file(repo / "logs/automation/a_0967_d7_driver.py"),
            D7_ARTIFACT: sha256_file(repo / D7_ARTIFACT),
        },
        "config": {
            "K": k, "abstain": abstain, "lambda": D7.LAMBDA,
            "conditions": {c: {**v, "block": list(v["block"])}
                           for c, v in CONDITIONS.items()},
            "tasks_a": TASKS_A, "tasks_b": TASKS_B,
        },
        "prefix_ok": prefix_ok,
        "state_hashes": {
            "s0": D.behavior_hash(states["s0"][0], states["s0"][1]),
            "sT": D.behavior_hash(states["sT"][0], states["sT"][1]),
            "wT": [int(x) for x in wT],
        },
        "conditions": {},
    }

    for cname, cfg in CONDITIONS.items():
        tasks = tasks_b if cfg["world"] == "B" else tasks_a
        block = range(*cfg["block"])
        out["conditions"][cname] = {"indices": list(block), "arms": {}}
        for name in ARMS:
            graph, w = arm_state[name]
            out["conditions"][cname]["arms"][name] = measure(
                D, D7, graph, w, tasks, block, cfg["proposer"], k, abstain)
            print(f"[{cname}] arm {name} done {time.time() - started:.1f}s", flush=True)

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(out, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    if path.exists():
        raise SystemExit(f"拒绝覆盖已存在产物：{path}")
    path.write_bytes(payload)
    print(f"[write] {path} {len(payload)} B sha256=", flush=True)
    print(hashlib.sha256(payload).hexdigest(), flush=True)
    print(f"[total] {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
