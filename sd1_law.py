"""S-D1 定律模拟器：给定 (采样三元组 T_i, 过门集合 P_i)，精确计算任意 w 的逐任务命中。

依据（已由自检块实测确认）：
1. 过门集合 P_i 与 w 无关（w 只改排序，不改四关结果）；
2. 命中只取决于「被 apply 的那个候选的 body 在 r∈{6,7} 上是否精确等于真值」，
   与当前图 G 无关（applied 图的 m 节点 body 就是候选 body）；
3. 无候选过门时命中来自当前图 G（自由命中），本单元实测为 0。

因此 hit_i(w) = hit_of_i[ 排序后第一个过门候选 ]，可对任意 w 精确求值，无需重跑装置。
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

EVNAME = "E3"
PROPOSER = "PEAKED-A"
WORLD_A = (4, 3, 0)


def load_drivers(repo):
    sys.path.insert(0, str(Path(repo) / "src"))
    sys.path.insert(0, str(Path(repo) / "logs" / "automation"))
    import a_0916_d1_driver as D  # noqa: E402
    from causal_rsi.ir.expr import expr_from_dict  # noqa: E402
    return D, expr_from_dict


class Law:
    def __init__(self, D, expr_from_dict, tasks, rows, k=3, proposer=PROPOSER):
        self.D = D
        self.k = k
        self.proposer = proposer
        self.rows = rows
        self.n = len(rows)
        self.triples, self.P, self.hit_of, self.support, self.n_pass = [], [], [], [], []
        for r in rows:
            task = tasks[r["idx"]]
            sup = tuple(r["support"])
            T = tuple(tuple(s) for s in r["sampled"])
            self.triples.append(T)
            self.support.append(sup)
            pmap = {tuple(s): bool(p) for s, p in zip(r["chosen"], r["passed"])}
            self.P.append(pmap)
            self.n_pass.append(sum(1 for v in pmap.values() if v))
            seed = D.task_seed(self.proposer, task["world"], EVNAME, task["id"])
            ev, _ = D.interaction_evidence(task["wrong"], task, EVNAME, "adaptive", seed)
            points = [(Fraction(e.observations["r"]), Fraction(e.expected["m"])) for e in ev]
            hits = {}
            for S in T:
                try:
                    coeffs = D.integer_coeffs(S, points)
                    expr = expr_from_dict(D.body(S, coeffs))
                    hits[S] = 1 if D._score(expr, task["truths"], 0) == 0 else 0
                except Exception:
                    hits[S] = 0
            self.hit_of.append(hits)

    def hits(self, w, per_task_w=None):
        out = []
        for i in range(self.n):
            wu = per_task_w(i) if per_task_w else w
            chosen = self.D.rank_candidates(self.triples[i], wu, self.k)
            applied = next((S for S in chosen if self.P[i].get(S)), None)
            out.append(self.hit_of[i][applied] if applied is not None else 0)
        return out

    def total(self, w, per_task_w=None):
        return sum(self.hits(w, per_task_w))

    def superset_covered(self, i):
        sup = set(self.support[i])
        return any(sup.issubset(set(S)) for S in self.triples[i])

    def covered(self, i):
        return self.support[i] in self.triples[i]

    def hitters(self, i):
        return [S for S, ok in self.P[i].items() if ok and self.hit_of[i].get(S, 0) == 1]

    def blockers(self, i):
        return [S for S, ok in self.P[i].items() if ok and self.hit_of[i].get(S, 0) == 0]

    def hill_climb(self, w0, max_levels=3, rounds=8):
        best = list(w0)
        best_total = self.total(tuple(best))
        for _ in range(rounds):
            improved = False
            for idx in range(len(best)):
                cur = best[idx]
                for lv in range(0, max_levels + 1):
                    if lv == cur:
                        continue
                    trial = list(best)
                    trial[idx] = lv
                    t = self.total(tuple(trial))
                    if t > best_total:
                        best, best_total, improved = trial, t, True
            if not improved:
                break
        return tuple(best), best_total


def pass_maps(arms, name):
    return [{tuple(s): bool(p) for s, p in zip(r["chosen"], r["passed"])}
            for r in arms[name]]


def main():
    repo, artifact = sys.argv[1], sys.argv[2]
    D, expr_from_dict = load_drivers(repo)
    art = json.loads(Path(artifact).read_text(encoding="utf-8"))
    which = "main" if art.get("main", {}).get("arms") else "selfcheck"
    arms = art[which]["arms"]
    n_tasks = (art["config"]["tasks_main"] if which == "main"
               else art["config"]["tasks_selfcheck"])
    tasks = D.gen_tasks("A", n_tasks, D.TASK_SEEDS["A"])
    law = Law(D, expr_from_dict, tasks, arms["A"], k=art["config"]["K"])

    print(f"块={which}  n={law.n}  臂={sorted(arms)}")
    print()

    print("=== 过门集合的臂间不变性（w 无关 / G 无关）===")
    ref = pass_maps(arms, "A")
    for name in sorted(arms):
        same = sum(1 for a, b in zip(ref, pass_maps(arms, name)) if a == b)
        print(f"  arm {name} vs A：过门集合逐任务相同 {same}/{law.n}")
    print()

    wT = tuple(art["state_hashes"]["wT"])
    wE = tuple(16 if S == WORLD_A else 0 for S in D.W_KEYS)
    w0 = D.empty_w()
    per_task = lambda i: tuple(  # noqa: E731
        16 if S == law.support[i] else 0 for S in D.W_KEYS)

    print("=== 模拟器保真校验（逐任务 vs 真实臂）===")
    arm_w = {"A": (w0, None), "B": (wT, None), "C": (w0, None),
             "D": (wT, None), "E": (wE, None), "F": (None, per_task)}
    for name in sorted(arms):
        if name not in arm_w:
            continue
        w, ptw = arm_w[name]
        real = [r["hit"] for r in arms[name]]
        sim = law.hits(w, ptw)
        mism = sum(1 for a, b in zip(real, sim) if a != b)
        flag = "OK" if mism == 0 else "MISMATCH"
        print(f"  arm {name}: 真实 {sum(real)} / 模拟 {sum(sim)} / 不一致 {mism}  [{flag}]")
    print()

    print("=== 结构性读数 ===")
    cov = sum(1 for i in range(law.n) if law.covered(i))
    sup_cov = sum(1 for i in range(law.n) if law.superset_covered(i))
    print(f"  严格覆盖（真骨架被采样）: {cov}/{law.n} = {cov / law.n:.4f}")
    print(f"  超集覆盖（存在采样到的超集骨架）: {sup_cov}/{law.n} = {sup_cov / law.n:.4f}")
    hist = {}
    for i in range(law.n):
        hist[law.n_pass[i]] = hist.get(law.n_pass[i], 0) + 1
    print(f"  过门候选数分布: {dict(sorted(hist.items()))}")
    order_sensitive = sum(1 for i in range(law.n)
                          if law.n_pass[i] >= 2 and law.hitters(i))
    print(f"  排序敏感任务（有命中候选且有竞争者）: {order_sensitive}")
    no_hitter = sum(1 for i in range(law.n) if not law.hitters(i))
    print(f"  无任何命中候选的任务（w 无能为力）: {no_hitter}")
    print()

    print("=== 修正后的 P5（超集覆盖上界）===")
    for name in sorted(arms):
        apphit = sum(1 for r in arms[name] if r["via_apply"] and r["hit"])
        print(f"  arm {name}: apply命中={apphit} <= 超集覆盖={sup_cov}? {apphit <= sup_cov}")
    print()

    print("=== 固定 w 的最优（局部爬山，层级 0..3）===")
    base = law.total(w0)
    best_w, best = law.hill_climb(w0)
    print(f"  w=0      命中 {base} ({base / law.n:.4f})")
    print(f"  爬山最优 命中 {best} ({best / law.n:.4f})  D_max={(best - base) / law.n:.4f}")
    print(f"  逐任务 oracle 命中 {law.total(None, per_task)} "
          f"({law.total(None, per_task) / law.n:.4f})")
    nz = [(list(D.W_KEYS[i]), best_w[i]) for i in range(len(best_w)) if best_w[i]]
    print(f"  最优 w 非零项: {nz}")
    print()

    out = {
        "block": which, "n": law.n,
        "strict_coverage": cov, "superset_coverage": sup_cov,
        "n_pass_hist": hist, "order_sensitive_tasks": order_sensitive,
        "no_hitter_tasks": no_hitter,
        "hits_w0": base, "hits_hillclimb": best,
        "hits_per_task_oracle": law.total(None, per_task),
        "best_w": [int(x) for x in best_w],
    }
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        print(f"[write] {sys.argv[3]}")


if __name__ == "__main__":
    main()
