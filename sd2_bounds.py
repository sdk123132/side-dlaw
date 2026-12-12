"""S-D2 补强二：三种上界口径（固定 w 爬山 / 逐任务神谕 / 池内命中候选存在性）。

全部基于各条件**无倾斜池**（臂 A 记录的池），即 D3/D3b 的条件。
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sd1_law import Law, load_drivers  # noqa: E402

DELTA = Fraction(1, 20)


def main():
    repo, artifact = sys.argv[1], sys.argv[2]
    D, expr_from_dict = load_drivers(repo)
    art = json.loads(Path(artifact).read_text(encoding="utf-8"))
    tasks_a = D.gen_tasks("A", art["config"]["tasks_a"], D.TASK_SEEDS["A"])
    tasks_b = D.gen_tasks("B", art["config"]["tasks_b"], D.TASK_SEEDS["B"])
    out = {}

    print(f"{'条件':<8}{'n':>5}{'w=0':>7}{'含命中候选':>11}{'固定w最优':>11}"
          f"{'逐任务神谕':>11}{'D固定w':>9}{'D神谕':>9}{'δ':>7}")
    for cname, cdata in art["conditions"].items():
        arms = cdata["arms"]
        n = len(arms["A"])
        cfg = art["config"]["conditions"][cname]
        tasks = tasks_b if cfg["world"] == "B" else tasks_a
        law = Law(D, expr_from_dict, tasks, arms["A"],
                  k=art["config"]["K"], proposer=cfg["proposer"])
        hits0 = law.total(D.empty_w())
        with_hitter = sum(1 for i in range(law.n) if law.hitters(i))
        best_w, best = law.hill_climb(D.empty_w())
        d_fixed = Fraction(best - hits0, n)
        d_oracle = Fraction(with_hitter - hits0, n)
        print(f"{cname:<8}{n:>5}{hits0:>7}{with_hitter:>11}{best:>11}"
              f"{with_hitter:>11}{float(d_fixed):>9.4f}{float(d_oracle):>9.4f}"
              f"{'<' if d_oracle < DELTA else '>=':>7}")
        out[cname] = {
            "n": n, "hits_w0": hits0, "tasks_with_hitter": with_hitter,
            "hits_fixed_w_opt": best,
            "D_fixed_w_opt": float(d_fixed), "D_per_task_oracle": float(d_oracle),
            "oracle_below_delta": bool(d_oracle < DELTA),
        }
    print()
    print("=== 倾斜池（臂 B 实测）与无倾斜池神谕上界对照 ===")
    for cname, cdata in art["conditions"].items():
        arms = cdata["arms"]
        n = len(arms["A"])
        tilted = Fraction(sum(int(r["hit"]) for r in arms["B"]) -
                          sum(int(r["hit"]) for r in arms["A"]), n)
        orc = Fraction(out[cname]["D_per_task_oracle"]).limit_denominator(10 ** 6)
        print(f"  {cname}: 倾斜池实测 D={float(tilted):.4f}  "
              f"无倾斜池逐任务神谕上界={float(orc):.4f}  "
              f"实测/上界={float(tilted / orc):.2f}x")
        out[cname]["D_tilted_measured"] = float(tilted)
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        print(f"[write] {sys.argv[3]}")


if __name__ == "__main__":
    main()
