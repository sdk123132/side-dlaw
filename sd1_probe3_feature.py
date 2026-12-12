"""S-D1 探查三：为什么特征载体（D6）会衰减？——类内字典序锁死检验。

D6 特征映射（a_0916_d1_driver._feat）：f(S) = (len(S), 1[0∈S], sum(S)%2)
排序键（rank_f）：(-wf[f(S)], S) —— 同类内只能按元组字典序。
本脚本回答：
  Q-a 在排序敏感任务里，命中候选与其过门竞争者是否落在同一特征类？
  Q-b 特征载体下，任意 wf 能达到的命中上限是多少（爬山）？与骨架载体对比。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sd1_law import Law, load_drivers  # noqa: E402

WORLD_A = (4, 3, 0)


def feat(S):
    return (len(S), 1 if 0 in S else 0, sum(S) % 2)


def rank_f(D, triples_i, wf, feats, k):
    def key(S):
        return (-wf[feats.index(feat(tuple(S)))], tuple(S))
    return tuple(sorted((tuple(S) for S in triples_i), key=key)[:k])


def hits_feature(law, wf, feats):
    out = []
    for i in range(law.n):
        chosen = rank_f(law.D, law.triples[i], wf, feats, law.k)
        applied = next((S for S in chosen if law.P[i].get(S)), None)
        out.append(law.hit_of[i][applied] if applied is not None else 0)
    return out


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

    feats = tuple(sorted({feat(S) for S in D.SK}))
    print(f"块={which} n={law.n}  特征类数={len(feats)}")
    print(f"  世界骨架 (4,3,0) 的特征类 = {feat(WORLD_A)}")
    same_class = [S for S in D.SK if feat(S) == feat(WORLD_A)]
    print(f"  与 (4,3,0) 同类的骨架共 {len(same_class)} 个: {[list(s) for s in same_class]}")
    print()

    print("=== Q-a 排序敏感任务里，命中候选与竞争者是否同类 ===")
    n_sens = 0
    same = 0
    diff = 0
    examples = []
    for i in range(law.n):
        if law.n_pass[i] < 2:
            continue
        hit = law.hitters(i)
        blk = law.blockers(i)
        if not hit or not blk:
            continue
        n_sens += 1
        h = hit[0]
        if any(feat(b) == feat(h) for b in blk):
            same += 1
            if len(examples) < 5:
                examples.append((law.rows[i]["task"], h, blk))
        else:
            diff += 1
    print(f"  排序敏感任务 {n_sens}：命中候选与某竞争者同类 {same} / 不同类 {diff}")
    for e in examples:
        print(f"    例 {e[0]}: hitter={list(e[1])} f={feat(e[1])} blockers={[list(b) for b in e[2]]}")
    print()

    print("=== Q-b 特征载体的命中上限（爬山 over wf）===")
    base_f = sum(hits_feature(law, tuple(0 for _ in feats), feats))
    best = list(0 for _ in feats)
    best_total = base_f
    for _ in range(8):
        improved = False
        for idx in range(len(best)):
            for lv in range(0, 4):
                if lv == best[idx]:
                    continue
                trial = list(best)
                trial[idx] = lv
                t = sum(hits_feature(law, tuple(trial), feats))
                if t > best_total:
                    best, best_total, improved = trial, t, True
        if not improved:
            break
    base_s = law.total(D.empty_w())
    best_w, best_s = law.hill_climb(D.empty_w())
    print(f"  骨架载体: w=0 命中 {base_s} ({base_s / law.n:.4f})  "
          f"最优 {best_s} ({best_s / law.n:.4f})  D_max={(best_s - base_s) / law.n:.4f}")
    print(f"  特征载体: wf=0 命中 {base_f} ({base_f / law.n:.4f})  "
          f"最优 {best_total} ({best_total / law.n:.4f})  D_max={(best_total - base_f) / law.n:.4f}")
    nz = [(list(feats[i]), best[i]) for i in range(len(best)) if best[i]]
    print(f"  最优 wf 非零项: {nz}")
    print()
    print(f"  特征载体最优 D_max / 骨架载体最优 D_max = "
          f"{(best_total - base_f) / max(1, (best_s - base_s)):.4f}")


if __name__ == "__main__":
    main()
