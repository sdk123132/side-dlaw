"""S-D2 补强：上界的随机重启搜索 ＋ 采样通道净贡献（倾斜池 vs 无倾斜池）。

上界口径：给定本条件**无倾斜池**（臂 A 记录的池），固定 `w` 能达到的最大命中。
爬山是坐标上升（层级 0..3），不是全局最优；这里用随机重启检验是否还有更高点。
"""
from __future__ import annotations

import json
import random
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sd1_law import Law, load_drivers  # noqa: E402

RESTARTS = 40
SEED = 940011


def main():
    repo, artifact = sys.argv[1], sys.argv[2]
    D, expr_from_dict = load_drivers(repo)
    art = json.loads(Path(artifact).read_text(encoding="utf-8"))
    tasks_a = D.gen_tasks("A", art["config"]["tasks_a"], D.TASK_SEEDS["A"])
    tasks_b = D.gen_tasks("B", art["config"]["tasks_b"], D.TASK_SEEDS["B"])
    out = {}

    print("=== 上界的随机重启检验（无倾斜池，固定 w）===")
    for cname, cdata in art["conditions"].items():
        arms = cdata["arms"]
        n = len(arms["A"])
        cfg = art["config"]["conditions"][cname]
        tasks = tasks_b if cfg["world"] == "B" else tasks_a
        law = Law(D, expr_from_dict, tasks, arms["A"],
                  k=art["config"]["K"], proposer=cfg["proposer"])
        base = law.total(D.empty_w())
        wT = tuple(art["state_hashes"]["wT"])
        hits_wT = law.total(wT)
        best_w, best = law.hill_climb(D.empty_w())
        rng = random.Random(SEED + sum(map(ord, cname)))
        improved = 0
        top = best
        for _ in range(RESTARTS):
            w0 = tuple(rng.randrange(0, 4) for _ in range(len(D.W_KEYS)))
            w1, t1 = law.hill_climb(w0, max_levels=3, rounds=4)
            if t1 > best:
                improved += 1
            top = max(top, t1)
        print(f"  {cname}: w=0 {base} / w_T {hits_wT} / 单起点爬山 {best} / "
              f"{RESTARTS} 次随机重启最优 {top}（更优点 {improved} 次）")
        out[cname] = {
            "n": n, "hits_w0_untilted": base, "hits_wT_untilted": hits_wT,
            "hits_hillclimb": best, "hits_restart_best": top,
            "restarts": RESTARTS, "restarts_improved": improved,
            "D_w_untilted": float(Fraction(hits_wT - base, n)),
            "D_max_untilted": float(Fraction(top - base, n)),
            "D_arm_tilted": float(Fraction(
                sum(int(r["hit"]) for r in arms["B"]) -
                sum(int(r["hit"]) for r in arms["A"]), n)),
        }
    print()

    print("=== 采样通道净贡献（同一 `w_T`、同一批任务，只有池不同）===")
    print(f"{'条件':<8}{'无倾斜池 D':>12}{'倾斜池 D':>12}{'采样净贡献':>12}{'无倾斜池上界':>14}")
    for cname, v in out.items():
        net = v["D_arm_tilted"] - v["D_w_untilted"]
        print(f"{cname:<8}{v['D_w_untilted']:>12.4f}{v['D_arm_tilted']:>12.4f}"
              f"{net:>12.4f}{v['D_max_untilted']:>14.4f}")
        v["sampling_net"] = net
    print()

    print("=== δ=1/20 对照 ===")
    for cname, v in out.items():
        print(f"  {cname}: 无倾斜池上界 D_max={v['D_max_untilted']:.4f} "
              f"{'<' if v['D_max_untilted'] < 0.05 else '>='} δ=0.05")
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        print(f"[write] {sys.argv[3]}")


if __name__ == "__main__":
    main()
