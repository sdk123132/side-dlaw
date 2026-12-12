"""S-D1 探查二：过门集合是否随 G 变化；未采样却命中的来源。"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def pass_map(row):
    """{骨架: 是否过门}，抹掉排序差异。"""
    return {tuple(s): bool(p) for s, p in zip(row["chosen"], row["passed"])}


def main():
    d = load(sys.argv[1])
    arms = d["selfcheck"]["arms"]
    A, B = arms["A"], arms["B"]
    n = len(A)

    same_set = diff_set = 0
    diff_examples = []
    for a, b in zip(A, B):
        pa, pb = pass_map(a), pass_map(b)
        if pa == pb:
            same_set += 1
        else:
            diff_set += 1
            if len(diff_examples) < 5:
                diff_examples.append((a["task"], a["sampled"], pa, pb))
    print(f"过门集合（按骨架）A vs B：相同 {same_set} / 不同 {diff_set}  (n={n})")
    for ex in diff_examples:
        print("   差异例：", ex)
    print()

    # 采样三元组是否相同（应当相同：随机源不依赖状态）
    same_sampled = sum(1 for a, b in zip(A, B) if a["sampled"] == b["sampled"])
    print(f"采样三元组 A vs B 相同：{same_sampled}/{n}")
    print()

    # 未采样却命中：applied 骨架与 support 的关系
    print("=== 未采样却 hit=1 的任务（B 臂）===")
    kinds = Counter()
    examples = []
    for r in B:
        sup = tuple(r["support"])
        sampled = [tuple(s) for s in r["sampled"]]
        if sup in sampled:
            continue
        if r["hit"] != 1:
            continue
        ap = tuple(r["applied_skeleton"]) if r["applied_skeleton"] else None
        if ap is None:
            kinds["no_apply"] += 1
            continue
        if set(sup).issubset(set(ap)):
            kinds["superset(冗余表示)"] += 1
        elif set(ap).issubset(set(sup)):
            kinds["subset"] += 1
        else:
            kinds["不相交(巧合)"] += 1
        if len(examples) < 6:
            examples.append((r["task"], sup, ap, r["n_pass"] if "n_pass" in r else sum(r["passed"])))
    for k, v in sorted(kinds.items()):
        print(f"   {k}: {v}")
    print("   例（task, support, applied, n_pass）：")
    for e in examples:
        print("    ", e)
    print()

    print("=== 全样本：hit=1 且 applied != support 的构成（B 臂）===")
    c = Counter()
    for r in B:
        sup = tuple(r["support"])
        ap = tuple(r["applied_skeleton"]) if r["applied_skeleton"] else None
        if r["hit"] != 1 or ap == sup:
            continue
        covered = sup in [tuple(s) for s in r["sampled"]]
        if ap is None:
            c["no_apply"] += 1
        elif set(sup).issubset(set(ap)):
            c[f"superset_cov{covered}"] += 1
        else:
            c[f"other_cov{covered}"] += 1
    for k, v in sorted(c.items()):
        print(f"   {k}: {v}")
    print()

    print("=== 通道归因（自检块，配对）===")
    gain_world_order = gain_other = 0
    for a, b in zip(A, B):
        if b["hit"] <= a["hit"]:
            continue
        sup = tuple(a["support"])
        covered = sup in [tuple(s) for s in a["sampled"]]
        if sup == (4, 3, 0) and covered:
            gain_world_order += 1
        else:
            gain_other += 1
    print(f"   gain 中：世界骨架且已采样（排序解阻）= {gain_world_order}")
    print(f"   gain 中：其余（错误候选换人/未采样）= {gain_other}")


if __name__ == "__main__":
    main()
