"""S-D2 分析：三条件通道分解（P1–P5 ＋ 判词树）＋ 池内排序上界。

读 results/sd2_run1.json。只用产物里的逐任务读数做配对统计。
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sd1_law import Law, load_drivers  # noqa: E402

D7_BASE = {"same": (81, 160), "switch": (73, 400), "cross": (157, 800)}
D7_ARM = {"same": (581, 800), "switch": (449, 800), "cross": (189, 800)}
SEEDS = {"same": (940001, 940002), "switch": (940003, 940004),
         "cross": (940005, 940006)}


def main():
    repo, artifact = sys.argv[1], sys.argv[2]
    D, expr_from_dict = load_drivers(repo)
    art = json.loads(Path(artifact).read_text(encoding="utf-8"))
    conds = art["conditions"]
    tasks_a = D.gen_tasks("A", art["config"]["tasks_a"], D.TASK_SEEDS["A"])
    tasks_b = D.gen_tasks("B", art["config"]["tasks_b"], D.TASK_SEEDS["B"])
    out = {}

    print(f"K={art['config']['K']}  λ={art['config']['lambda']}  "
          f"prefix_ok={art['prefix_ok']}")
    print(f"wT 非零项: {[(i, v) for i, v in enumerate(art['state_hashes']['wT']) if v]}")
    print()

    verdict_inputs = {}
    for cname, cdata in conds.items():
        arms = cdata["arms"]
        n = len(arms["A"])
        world = art["config"]["conditions"][cname]["world"]
        proposer = art["config"]["conditions"][cname]["proposer"]
        tasks = tasks_b if world == "B" else tasks_a
        crit = dict(D.CRITERIA)
        crit["resample_bound_formal"] = n
        hit = {k: [int(r["hit"]) for r in v] for k, v in arms.items()}
        idxs = [[r["idx"] for r in v] for v in arms.values()]
        assert all(x == idxs[0] for x in idxs), f"{cname}: 各臂任务顺序不一致"

        print(f"===== 条件 {cname}（world={world}, proposer={proposer}, n={n}）=====")
        print("--- P1 装置忠实（复现 D7 已发表读数）---")
        base_num, base_den = D7_BASE[cname]
        arm_num, arm_den = D7_ARM[cname]
        a_tot, b_tot = sum(hit["A"]), sum(hit["B"])
        base_ok = Fraction(a_tot, n) == Fraction(base_num, base_den)
        arm_ok = b_tot == arm_num and n == arm_den
        print(f"  A 臂 {a_tot}/{n} = {a_tot / n:.5f}  vs D7 base {base_num}/{base_den}"
              f" = {base_num / base_den:.5f}  一致={base_ok}")
        print(f"  B 臂 {b_tot}/{n}  vs D7 arm {arm_num}/{arm_den}  一致={arm_ok}")
        print("--- 各臂命中 ---")
        for k in sorted(arms):
            print(f"  arm {k}: {sum(hit[k])}/{n} = {sum(hit[k]) / n:.4f}")

        def ci(values, seed):
            return D.bootstrap_ci([Fraction(v) for v in values], seed, "formal", crit)

        d_total = [b - a for a, b in zip(hit["A"], hit["B"])]
        d_g = [c - a for a, c in zip(hit["A"], hit["C"])]
        d_w = [b - c for c, b in zip(hit["C"], hit["B"])]
        ident = all(t == g + w for t, g, w in zip(d_total, d_g, d_w))
        s_g, s_w = SEEDS[cname]
        print("--- P2/P3 通道分解 ---")
        for name, vals, seed in (("D_total(B-A)", d_total, s_g),
                                 ("D_G(C-A)", d_g, s_g),
                                 ("D_w(B-C)", d_w, s_w)):
            m = Fraction(sum(vals), n)
            lo, hi = ci(vals, seed)
            print(f"  {name:<12} = {float(m):+.4f} ({sum(vals)}/{n})  "
                  f"CI [{float(lo):+.4f}, {float(hi):+.4f}]  含0={D.ci_contains_zero((lo, hi))}")
        diff_ac = sum(1 for a, c in zip(hit["A"], hit["C"]) if a != c)
        diff_bd = sum(1 for b, d in zip(hit["B"], hit["D"]) if b != d)
        print(f"  P2 恒等式逐任务成立: {ident}")
        print(f"  P3 A vs C 逐任务差异数: {diff_ac}   B vs D 逐任务差异数: {diff_bd}")

        print("--- P5 覆盖必要性（每臂按**自身**的池计算）---")
        p5_strict = p5_super = True
        cov = {}
        for k in sorted(arms):
            rows = arms[k]
            strict_k = sum(1 for r in rows if tuple(r["support"]) in
                           {tuple(s) for s in r["sampled"]})
            super_k = sum(1 for r in rows
                          if set(r["support"]).issubset(
                              {i for s in r["sampled"] for i in s}))
            cov[k] = (strict_k, super_k)
            apphit = sum(1 for r in rows if r["via_apply"] and r["hit"])
            p5_strict &= apphit <= strict_k
            p5_super &= apphit <= super_k
            print(f"  arm {k}: apply命中={apphit}  严格覆盖={strict_k} "
                  f"({strict_k / n:.4f})  超集覆盖={super_k} ({super_k / n:.4f})  "
                  f"<=严格? {apphit <= strict_k}  <=超集? {apphit <= super_k}")
        strict, superset = cov["A"]

        law = Law(D, expr_from_dict, tasks, arms["A"],
                  k=art["config"]["K"], proposer=proposer)
        mism = sum(1 for a, b in zip(hit["A"], law.hits(D.empty_w())) if a != b)
        n_pass_hist = {}
        for i in range(law.n):
            n_pass_hist[law.n_pass[i]] = n_pass_hist.get(law.n_pass[i], 0) + 1
        order_sens = sum(1 for i in range(law.n)
                         if law.n_pass[i] >= 2 and law.hitters(i))
        no_hitter = sum(1 for i in range(law.n) if not law.hitters(i))
        wT = tuple(art["state_hashes"]["wT"])
        best_w, best = law.hill_climb(D.empty_w())
        base_hits = law.total(D.empty_w())
        wT_hits = law.total(wT)
        print("--- 池内结构与排序上界（给定本条件记录的池）---")
        print(f"  模拟器保真（arm A 逐任务不一致数）: {mism}")
        print(f"  过门候选数分布: {dict(sorted(n_pass_hist.items()))}")
        print(f"  排序敏感任务: {order_sens}   无命中候选任务: {no_hitter}")
        print(f"  w=0 命中 {base_hits} / w_T 命中 {wT_hits} / 池内固定 w 最优 {best}")
        print(f"  D_actual={(wT_hits - base_hits) / n:.4f}  "
              f"D_max_pool={(best - base_hits) / n:.4f}  "
              f"饱和度={(wT_hits - base_hits) / max(1, best - base_hits):.4f}")
        print()

        verdict_inputs[cname] = {
            "p1": base_ok and arm_ok, "p2": ident, "d_g_zero": diff_ac == 0,
            "p3": diff_ac == 0, "p5_strict": p5_strict, "p5_super": p5_super,
        }
        out[cname] = {
            "n": n, "hits": {k: sum(v) for k, v in hit.items()},
            "D_total": str(Fraction(sum(d_total), n)),
            "D_G": str(Fraction(sum(d_g), n)), "D_w": str(Fraction(sum(d_w), n)),
            "A_vs_C_diff_tasks": diff_ac, "B_vs_D_diff_tasks": diff_bd,
            "strict_coverage": strict, "superset_coverage": superset,
            "hits_w0": base_hits, "hits_wT": wT_hits, "hits_pool_opt": best,
            "sim_mismatch_arm_A": mism,
        }

    print("===== 判词树 =====")
    if not art["prefix_ok"] or not all(v["p1"] for v in verdict_inputs.values()):
        verdict = "S-D2_APPARATUS_FAIL"
    elif not all(v["p2"] for v in verdict_inputs.values()):
        verdict = "S-D2_APPARATUS_FAIL"
    else:
        nz = [c for c, v in verdict_inputs.items() if not v["d_g_zero"]]
        if not nz:
            verdict = "S-D2_全条件w单通道"
        elif nz == ["cross"]:
            verdict = "S-D2_跨世界存在G通道"
        elif nz == ["switch"]:
            verdict = "S-D2_换出题器存在G通道"
        elif "same" in nz:
            verdict = "S-D2_与S-D1冲突"
        else:
            verdict = "S-D2_混合"
    print(f"  D_G 非零的条件: "
          f"{[c for c, v in verdict_inputs.items() if not v['d_g_zero']] or '无'}")
    print(f"  P5 冻结口径全过: {all(v['p5_strict'] for v in verdict_inputs.values())}"
          f"   超集口径全过: {all(v['p5_super'] for v in verdict_inputs.values())}")
    print(f"  **判词: {verdict}**")
    out["verdict"] = verdict
    out["verdict_inputs"] = verdict_inputs
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        print(f"[write] {sys.argv[3]}")


if __name__ == "__main__":
    main()
