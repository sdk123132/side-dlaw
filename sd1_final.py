"""S-D1 收尾核查：命中候选的结构性质 + 饱和度配对 CI（修正口径）。"""
from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sd1_law import Law, load_drivers  # noqa: E402


def main():
    repo, artifact = sys.argv[1], sys.argv[2]
    D, expr_from_dict = load_drivers(repo)
    art = json.loads(Path(artifact).read_text(encoding="utf-8"))
    arms = art["main"]["arms"]
    tasks = D.gen_tasks("A", art["config"]["tasks_main"], D.TASK_SEEDS["A"])
    law = Law(D, expr_from_dict, tasks, arms["A"], k=art["config"]["K"])
    n = law.n
    crit = dict(D.CRITERIA)
    crit["resample_bound_formal"] = n

    print("=== Q-1 命中候选是否必为真骨架的超集 ===")
    tot = sup = 0
    counter = []
    for i in range(n):
        s = set(law.support[i])
        for S, ok in law.hit_of[i].items():
            if ok:
                tot += 1
                if s.issubset(set(S)):
                    sup += 1
                elif len(counter) < 5:
                    counter.append((law.rows[i]["task"], list(S), list(law.support[i])))
    print(f"  (任务, 采样骨架) 命中对共 {tot}；其中骨架包含真骨架 {sup} ({sup / max(1, tot):.4f})")
    for c in counter:
        print(f"    反例 {c[0]}: hitter={c[1]} support={c[2]}")
    print()

    print("=== Q-2 饱和度（修正口径：固定 w 最优 vs 实际 w_T）===")
    wT = tuple(art["state_hashes"]["wT"])
    best_w, _ = law.hill_climb(D.empty_w())
    hit_t = law.hits(wT)
    hit_opt = law.hits(best_w)
    hit_w0 = law.hits(D.empty_w())
    ceiling = [1 if law.hitters(i) else 0 for i in range(n)]
    diff_opt = [a - b for a, b in zip(hit_t, hit_opt)]
    diff_ceil = [a - b for a, b in zip(hit_t, ceiling)]
    for name, vals, seed in (("w_T - 最优固定w", diff_opt, 930005),
                             ("w_T - 逐任务绝对上限", diff_ceil, 930006)):
        m = Fraction(sum(vals), n)
        lo, hi = D.bootstrap_ci([Fraction(v) for v in vals], seed, "formal", crit)
        print(f"  {name}: {float(m):+.4f} ({sum(vals)}/{n})  "
              f"CI [{float(lo):+.4f}, {float(hi):+.4f}]  含0={D.ci_contains_zero((lo, hi))}")
    print(f"  w=0 {sum(hit_w0)} / w_T {sum(hit_t)} / 最优固定w {sum(hit_opt)} / "
          f"绝对上限 {sum(ceiling)}")
    print(f"  D_actual={(sum(hit_t) - sum(hit_w0)) / n:.4f}  "
          f"D_max_fixed_w={(sum(hit_opt) - sum(hit_w0)) / n:.4f}  "
          f"D_ceiling={(sum(ceiling) - sum(hit_w0)) / n:.4f}")
    print()

    out = {
        "n": n,
        "hitter_pairs": tot, "hitter_superset": sup,
        "hits_w0": sum(hit_w0), "hits_wT": sum(hit_t),
        "hits_opt_fixed_w": sum(hit_opt), "hits_absolute_ceiling": sum(ceiling),
        "best_w": [int(x) for x in best_w],
    }
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        print(f"[write] {sys.argv[3]}")


if __name__ == "__main__":
    main()
