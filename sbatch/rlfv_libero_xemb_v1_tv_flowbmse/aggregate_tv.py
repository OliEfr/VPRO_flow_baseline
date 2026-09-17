#!/usr/bin/env python3
"""Aggregate run14-lib (FLOW = LAOF bounded-MSE flow teacher, sideview) against its one-lever
comparator SIDE (lam1o5_side, policy 45408565 = 53.52 / 58.06 / 35.38) and the SV/DV references
next to the SV/DV references (seed 1000 and 1001, ckpt 070000). Derived from aggregate_ms.py (2026-09-04).

Reads the 8 new groups (SV/DV x ckpt 060000/070000 x seed 1001/1002) plus the two existing seed-1000
ckpt070000 groups (SV: Oliver 2026-09-03; DV: Felix 2026-08-05, readable). Same success rule as Felix's
aggregators (success = sum_rewards > 0 per episode), HOLDOUT set verbatim.
Usage: python aggregate_ms.py [--partial]   (--partial tolerates incomplete arms and prints progress)
Writes ms_rollout_summary.csv / ms_rollout_detail.json next to this script.
"""
import csv, glob, json, os, re, statistics, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OL_EVAL = "/gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/eval_split"
FX_EVAL = "/gpfs/projects/ehpc637/felix_minzenmay2/runs_root/runs_lerobot/outputs/eval_split"
HOLDOUT = {("libero_object", 5), ("libero_object", 8),
           ("libero_spatial", 2), ("libero_spatial", 3),
           ("libero_goal", 7), ("libero_goal", 8),
           ("libero_10", 3), ("libero_10", 5)}
SUITES = ["libero_10", "libero_goal", "libero_object", "libero_spatial"]
PARTIAL = "--partial" in sys.argv

ARMS = []  # (arm_label, policy, ckpt, seed, group_glob)
# TV arms: every *_tv_rollout_sqsh_* group present on disk (label from POLICY_SHORT / ckpt / seed in the dir name)
for g in sorted(glob.glob(f"{OL_EVAL}/*_tv_rollout_sqsh_*")):
    m = re.search(r"_tv_rollout_sqsh_(\d+)_rlfvxemb_withvideo_(lam1o5_\w+?)_policy5_.*_ckpt(\d+)_seed(\d+)$", g)
    assert m, g
    pol, teacher, ck, seed = m.groups()
    tag = {"lam1o5_side": "SIDE", "lam1o5_dvnoaug": "DVNA",
           "lam1o5_flowbmse": "FLOW"}.get(teacher, teacher)
    ARMS.append((f"{tag} c{ck} s{seed}", pol, ck, seed, g))
for pol, tag in (("45351537", "SV"), ("44161096", "DV")):
    for ck in ("070000",):
        for seed in ("1001",):
            ARMS.append((f"{tag} c{ck} s{seed}", pol, ck, seed,
                         f"{OL_EVAL}/*_ms_rollout_sqsh_{pol}_rlfvxemb_*_ckpt{ck}_seed{seed}"))
ARMS.append(("SV c070000 s1000", "45351537", "070000", "1000",
             f"{OL_EVAL}/2026-09-03_rollout_sqsh_45351537_rlfvxemb_withvideo_lam1o5_sv_policy5_*_ckpt070000"))
ARMS.append(("DV c070000 s1000", "44161096", "070000", "1000",
             f"{FX_EVAL}/2026-08-05_rollout_sqsh_44161096_rlfvxemb_withvideo_lam1o5_lib90t71_policy5_*_ckpt070000"))

def load_group(pattern):
    groups = sorted(glob.glob(pattern))
    if not groups:
        return None, {}
    assert len(groups) == 1, groups
    per_task = {}
    for f in sorted(glob.glob(f"{groups[0]}/*/eval_info.json")):
        d = json.load(open(f))
        for t in d.get("per_task", []):
            g, tid = t["task_group"], int(t["task_id"])
            sr = t["metrics"]["sum_rewards"]
            if not sr:
                continue
            per_task[(g, tid)] = (100.0 * sum(1 for r in sr if r > 0) / len(sr), len(sr))
    return groups[0], per_task

mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
rows, detail, complete = [], {}, {}
for label, pol, ck, seed, pat in ARMS:
    group, pt = load_group(pat)
    n = len(pt)
    ok = n == 40 and {v[1] for v in pt.values()} == {100}
    complete[label] = ok
    if not ok and not PARTIAL:
        raise SystemExit(f"INCOMPLETE {label}: {n}/40 tasks (group={group})")
    if n == 0:
        rows.append({"arm": label, "policy": pol, "ckpt": ck, "seed": seed, "tasks": 0}); continue
    nh = [v[0] for k, v in pt.items() if k not in HOLDOUT]
    ho = [v[0] for k, v in pt.items() if k in HOLDOUT]
    suite = defaultdict(list)
    for (g, _), v in pt.items():
        suite[g].append(v[0])
    rows.append({"arm": label, "policy": pol, "ckpt": ck, "seed": seed, "tasks": n,
                 "total": mean([v[0] for v in pt.values()]), "non_holdout": mean(nh), "holdout": mean(ho),
                 **{s: mean(suite[s]) for s in SUITES}})
    detail[label] = {"group": group, "per_task": {f"{g}:t{t}": round(v[0], 1) for (g, t), v in sorted(pt.items())}}

fields = ["arm", "policy", "ckpt", "seed", "tasks", "total", "non_holdout", "holdout", *SUITES]
print(f"{'arm':20s} {'tasks':>5s} {'total':>7s} {'nonh':>7s} {'hold':>7s} {'10':>6s} {'goal':>6s} {'obj':>6s} {'spat':>6s}")
for r in rows:
    print(f"{r['arm']:20s} {r['tasks']:5d} " + " ".join(f"{(r.get(k) if r.get(k) is not None else float('nan')):7.2f}" if k in ("total","non_holdout","holdout") else f"{(r.get(k) if r.get(k) is not None else float('nan')):6.1f}" for k in ("total","non_holdout","holdout",*SUITES)))

# per policy x ckpt: mean +- sd over seeds (new seeds only, and all seeds incl. 1000 where present)
print("\nper policy x ckpt over seeds (total / non_holdout / holdout):")
agg = defaultdict(list)
for r in rows:
    if r.get("total") is not None:
        agg[(r["arm"].split()[0], r["ckpt"])].append(r)
summary_by = {}
for (tag, ck), rs in sorted(agg.items()):
    def ms(k):
        xs = [r[k] for r in rs]
        return f"{statistics.mean(xs):6.2f} ± {statistics.pstdev(xs) if len(xs) > 1 else 0:4.2f} (n={len(xs)})"
    print(f"  {tag} c{ck}: total {ms('total')} | nonh {ms('non_holdout')} | hold {ms('holdout')}  seeds={[r['seed'] for r in rs]}")
    summary_by[f"{tag} c{ck}"] = {k: [r[k] for r in rs] for k in ("total", "non_holdout", "holdout")}

# SV - DV paired by (ckpt, seed) on new seeds, per-task paired SE
print("\nTV arm - reference, paired per task (same ckpt/seed), with paired SE:")
byarm = {r["arm"]: r for r in rows}
pairs = [(a, b) for a in detail for b in detail if a.split()[0] in ("FLOW",) and b.split()[0] in ("SIDE", "SV", "DV") and a.split()[1:] == b.split()[1:]]
pairs += [("SV c070000 s1000", "DV c070000 s1000")]
for a, b in pairs:
    if True:
        if a in detail and b in detail:
            da, db = detail[a]["per_task"], detail[b]["per_task"]
            diffs = [da[k] - db[k] for k in da if k in db]
            if len(diffs) >= 2:
                se = statistics.stdev(diffs) / len(diffs) ** 0.5
                print(f"  {a} - {b}: Δtotal {statistics.mean(diffs):+6.2f} (paired SE {se:4.2f}, n={len(diffs)})"
                      f"  Δnonh {byarm[a]['non_holdout'] - byarm[b]['non_holdout']:+6.2f}  Δhold {byarm[a]['holdout'] - byarm[b]['holdout']:+6.2f}")

with open(f"{HERE}/tv_rollout_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
with open(f"{HERE}/tv_rollout_detail.json", "w") as f:
    json.dump({"summary": rows, "by_policy_ckpt": summary_by, "complete": complete, "detail": detail}, f, indent=2)
print("\nTV_AGG_OK" if all(complete.values()) else "\nTV_AGG_PARTIAL " + ",".join(k for k, v in complete.items() if not v))
