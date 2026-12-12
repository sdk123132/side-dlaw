"""S-D1 自检块机制探查：只读 results/sd1_selfcheck.json，回答「命中从哪里来」。"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

WORLD = [4, 3, 0]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def feats(row):
    sup = tuple(row["support"])
    sampled = [tuple(s) for s in row["sampled"]]
    return {
        "world": sup == tuple(WORLD),
        "covered": sup in sampled,
        "n_pass": sum(1 for p in row["passed"] if p),
        "applied_is_support": (tuple(row["applied_skeleton"]) == sup
                               if row["applied_skeleton"] is not None else False),
        "hit": row["hit"],
        "via_apply": row["via_apply"],
        "status": row["status"],
    }


def table(rows, label):
    print(f"--- {label} (n={len(rows)}) ---")
    c = Counter()
    for r in rows:
        f = feats(r)
        key = (("world" if f["world"] else "other"),
               ("cov" if f["covered"] else "uncov"),
               f"np{f['n_pass']}",
               f"hit{f['hit']}")
        c[key] += 1
    for k, v in sorted(c.items()):
        print(f"   {k[0]:5s} {k[1]:5s} {k[2]:4s} {k[3]:5s} : {v}")


def main():
    d = load(sys.argv[1])
    arms = d["selfcheck"]["arms"]
    A, B = arms["A"], arms["B"]
    n = len(A)
    print(f"n={n}  hitA={sum(r['hit'] for r in A)}  hitB={sum(r['hit'] for r in B)}")
    print(f"D = {(sum(r['hit'] for r in B) - sum(r['hit'] for r in A)) / n:.6f}")
    print()
    table(A, "arm A (G0, w=0)")
    print()
    table(B, "arm B (GT, wT)")
    print()

    # 逐任务配对：谁被翻转了
    gain, loss, same = [], [], []
    for a, b in zip(A, B):
        if a["hit"] == b["hit"]:
            same.append((a, b))
        elif b["hit"] > a["hit"]:
            gain.append((a, b))
        else:
            loss.append((a, b))
    print(f"翻转统计：gain={len(gain)} loss={len(loss)} same={len(same)}")
    print()
    print("=== gain 任务的特征（基线 A 为何没中）===")
    c = Counter()
    for a, b in gain:
        fa, fb = feats(a), feats(b)
        c[("world" if fa["world"] else "other",
           "cov" if fa["covered"] else "uncov",
           f"A_np{fa['n_pass']}", f"A_applied_is_sup{fa['applied_is_support']}",
           f"B_np{fb['n_pass']}", f"B_applied_is_sup{fb['applied_is_support']}")] += 1
    for k, v in sorted(c.items()):
        print("  ", k, ":", v)
    print()
    if loss:
        print("=== loss 任务 ===")
        c = Counter()
        for a, b in loss:
            fa, fb = feats(a), feats(b)
            c[("world" if fa["world"] else "other",
               "cov" if fa["covered"] else "uncov",
               f"A_np{fa['n_pass']}", f"B_np{fb['n_pass']}")] += 1
        for k, v in sorted(c.items()):
            print("  ", k, ":", v)
    print()
    print("=== 关键分解：按「真骨架是否被采样」分层 ===")
    for cov in (True, False):
        sub = [(a, b) for a, b in zip(A, B) if feats(a)["covered"] == cov]
        if not sub:
            continue
        ha = sum(a["hit"] for a, _ in sub)
        hb = sum(b["hit"] for _, b in sub)
        print(f"  covered={cov}: n={len(sub)} hitA={ha} hitB={hb} D_sub={(hb - ha) / len(sub):.4f}")
    print()
    print("=== 覆盖上界检查（P5）===")
    for name, rows in (("A", A), ("B", B)):
        cov = sum(1 for r in rows if feats(r)["covered"])
        apphit = sum(1 for r in rows if r["via_apply"] and r["hit"])
        freehit = sum(1 for r in rows if (not r["via_apply"]) and r["hit"])
        print(f"  arm {name}: covered={cov} apply_hit={apphit} free_hit={freehit} "
              f"apply_hit<=covered? {apphit <= cov}")


if __name__ == "__main__":
    main()
