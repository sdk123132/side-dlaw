"""S-D1 通道分解与饱和度（P2/P3/P4/P5 + Q2/Q3/Q4）。

读 results/sd1_main_run1.json，只用产物里的逐任务读数做配对统计；
上界臂（E/F）只作装置判别力上界，不构成能力证据。
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

SEED_DG = 930001
SEED_DW = 930002
SEED_SAT = 930003
SEED_E = 930004


def main():
    repo, artifact = sys.argv[1], sys.argv[2]
    sys.path.insert(0, str(Path(repo) / "src"))
    sys.path.insert(0, str(Path(repo) / "logs" / "automation"))
    import a_0916_d1_driver as D  # noqa: E402

    art = json.loads(Path(artifact).read_text(encoding="utf-8"))
    arms = art["main"]["arms"]
    n = len(arms["A"])
    crit = dict(D.CRITERIA)
    crit["resample_bound_formal"] = n
    crit["percentile_idx"] = D.CRITERIA["percentile_idx"]

    hit = {k: [int(r["hit"]) for r in v] for k, v in arms.items()}
    idx = [[r["idx"] for r in v] for v in arms.values()]
    assert all(x == idx[0] for x in idx), "各臂任务顺序不一致"
    print(f"块=main  n={n}  臂={sorted(arms)}  K={art['config']['K']}")
    print()

    def ci(values, seed):
        return D.bootstrap_ci([Fraction(v) for v in values], seed, "formal", crit)

    def show(name, values, seed):
        m = Fraction(sum(values), n)
        lo, hi = ci(values, seed)
        z = D.ci_contains_zero((lo, hi))
        print(f"  {name:<14} = {float(m):+.4f}  ({m.numerator}/{n})"
              f"  CI [{float(lo):+.4f}, {float(hi):+.4f}]  含0={z}")
        return m, (lo, hi), z

    print("=== 各臂命中数 ===")
    for k in sorted(arms):
        print(f"  arm {k}: {sum(hit[k])}/{n} = {sum(hit[k]) / n:.4f}")
    print()

    print("=== 通道分解（P2 恒等式 / P3 主导 / Q2 / Q3）===")
    d_total = [b - a for a, b in zip(hit["A"], hit["B"])]
    d_g = [c - a for a, c in zip(hit["A"], hit["C"])]
    d_w = [b - c for c, b in zip(hit["C"], hit["B"])]
    ok_identity = all(t == g + w for t, g, w in zip(d_total, d_g, d_w))
    m_t, _, _ = show("D_total(B-A)", d_total, SEED_DG)
    m_g, ci_g, z_g = show("D_G(C-A)", d_g, SEED_DG)
    m_w, ci_w, z_w = show("D_w(B-C)", d_w, SEED_DW)
    print(f"  P2 恒等式 D_total = D_G + D_w 逐任务成立: {ok_identity}")
    print(f"  P3 D_w >= D_G: {m_w >= m_g}   Q2 D_G != 0: {m_g != 0}")
    print()

    print("=== 饱和度（P4 / Q4）===")
    d_wmax_f = [f - c for c, f in zip(hit["C"], hit["F"])]
    sat_f = [b - f for b, f in zip(hit["B"], hit["F"])]
    m_f, _, _ = show("D_wmax(F-C)", d_wmax_f, SEED_SAT)
    _, ci_sat, z_sat = show("D_w-D_wmax", sat_f, SEED_SAT)
    print(f"  P4（冻结口径 F-C）CI 含 0: {z_sat}")
    d_e = [e - c for c, e in zip(hit["C"], hit["E"])]
    show("E-C(世界骨架优先)", d_e, SEED_E)
    print()

    print("=== P5 覆盖必要性（冻结口径：真骨架被采样）===")
    strict = sum(1 for r in arms["A"] if tuple(r["support"]) in
                 {tuple(s) for s in r["sampled"]})
    superset = sum(1 for r in arms["A"]
                   if set(r["support"]).issubset({i for s in r["sampled"] for i in s}))
    for k in sorted(arms):
        apphit = sum(1 for r in arms[k] if r["via_apply"] and r["hit"])
        print(f"  arm {k}: apply命中={apphit}  <=严格覆盖={strict}? {apphit <= strict}"
              f"  <=超集覆盖={superset}? {apphit <= superset}")
    print(f"  严格覆盖={strict}/{n} ({strict / n:.4f})  "
          f"超集覆盖={superset}/{n} ({superset / n:.4f})")
    print()

    out = {
        "n": n,
        "hits": {k: sum(v) for k, v in hit.items()},
        "D_total": str(m_t), "D_G": str(m_g), "D_w": str(m_w),
        "CI_D_G": [str(x) for x in ci_g], "CI_D_w": [str(x) for x in ci_w],
        "P2_identity": ok_identity, "P3_w_ge_g": m_w >= m_g, "Q2_D_G_nonzero": m_g != 0,
        "D_wmax_F_minus_C": str(m_f), "P4_ci_contains_zero": z_sat,
        "strict_coverage": strict, "superset_coverage": superset,
    }
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        print(f"[write] {sys.argv[3]}")


if __name__ == "__main__":
    main()
