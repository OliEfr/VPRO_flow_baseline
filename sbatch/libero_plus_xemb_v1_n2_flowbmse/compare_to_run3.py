"""Compare a LIBERO-plus arm's sweep against run3 (ours, single-view) — paired and unpaired.

    python compare_to_run3.py <arm_results_dir> [--ref <run3 results dir>]

Both arms roll out the SAME 1,942 variants, so the episodes pair one-to-one and a paired test is
both available and correct. This reports two numbers on purpose:

  UNPAIRED two-proportion z   — what every earlier arm on this benchmark reported, so the new
                                number is directly comparable to run7's "-1.23 pp, z 0.79" and
                                run12's "+5.77 pp, z 3.77".
  PAIRED McNemar (exact)      — strictly more powerful here, because it conditions on the
                                episodes both arms agree on and tests only the discordant ones.
                                Reported second so it cannot be mistaken for the house metric,
                                but it is the better test of "did this arm change anything".

⚠ It REFUSES to compare incomplete sweeps. The 2026-09-06 first attempt at run13's 60k eval lost
16 of 20 shards to a CUDA OOM and still wrote a summary.json reading 66.41% over 393 episodes —
a number that looks like a result. Any missing shard, or any episode-key mismatch between the two
arms, is a hard failure here rather than a footnote.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

REF_DEFAULT = "/home/admin_07/project_repos/rlfv_libero_plus/results/lp_run3_single_44014455_060000_sweep"


def load(run_dir: Path) -> tuple[dict, dict]:
    """-> {(shard, task_id): bool}, {dim: [n, successes]}"""
    summary_p = run_dir / "summary.json"
    if summary_p.exists():
        s = json.loads(summary_p.read_text())
        miss = s.get("missing_shards", [])
        if miss:
            raise SystemExit(
                f"INCOMPLETE_FAIL {run_dir.name} is missing {len(miss)} shard(s): {miss}\n"
                f"  Its summary.json aggregates only the shards that finished, which is NOT the "
                f"protocol and is not comparable to another arm's full sweep. Re-run the missing "
                f"shards (the runner skips completed ones) before comparing.")
    ep: dict[tuple[str, int], bool] = {}
    per_dim: dict[str, list[int]] = {}
    for f in sorted(glob.glob(str(run_dir / "*" / "eval_info.json"))):
        shard = Path(f).parent.name
        dim = shard.split("__", 1)[1] if "__" in shard else "?"
        d = json.loads(Path(f).read_text())
        for t in d["per_task"]:
            succ = bool(t["metrics"]["successes"][0])
            key = (shard, int(t["task_id"]))
            assert key not in ep, f"DUPLICATE_KEY {key} in {shard}"
            ep[key] = succ
            slot = per_dim.setdefault(dim, [0, 0])
            slot[0] += 1
            slot[1] += int(succ)
    return ep, per_dim


def pct(n: int, k: int) -> float:
    return 100.0 * k / n if n else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("--ref", default=REF_DEFAULT)
    args = ap.parse_args()

    arm_dir, ref_dir = Path(args.arm), Path(args.ref)
    A, A_dim = load(arm_dir)
    R, R_dim = load(ref_dir)

    # The pairing is only valid if both arms rolled out exactly the same variants.
    if set(A) != set(R):
        only_a, only_r = len(set(A) - set(R)), len(set(R) - set(A))
        raise SystemExit(
            f"EPISODE_SET_FAIL the two runs do not cover the same variants "
            f"({only_a} only in {arm_dir.name}, {only_r} only in {ref_dir.name}). "
            f"A paired test is invalid and an unpaired one would be comparing different sets.")

    n = len(A)
    ka, kr = sum(A.values()), sum(R.values())
    pa, pr = ka / n, kr / n
    print(f"=== {arm_dir.name}  vs  {ref_dir.name} ===")
    print(f"episodes {n} (identical set, verified)")
    print(f"  arm  {pct(n, ka):6.2f}%  ({ka}/{n})")
    print(f"  ref  {pct(n, kr):6.2f}%  ({kr}/{n})")
    d = 100 * (pa - pr)

    # --- unpaired two-proportion z: the house metric on this benchmark --------------------
    se = math.sqrt(pa * (1 - pa) / n + pr * (1 - pr) / n) * 100
    z = d / se if se else float("nan")
    p_un = math.erfc(abs(z) / math.sqrt(2))
    print(f"\nUNPAIRED  delta {d:+.2f} pp   SE {se:.2f}   z {z:+.2f}   p {p_un:.4f}"
          f"   95% CI [{d - 1.96 * se:+.2f}, {d + 1.96 * se:+.2f}]")

    # --- paired McNemar (exact binomial on discordant pairs) ------------------------------
    b = sum(1 for k in A if A[k] and not R[k])   # arm wins
    c = sum(1 for k in A if R[k] and not A[k])   # ref wins
    nd = b + c
    if nd:
        lo = min(b, c)
        tail = sum(math.comb(nd, i) for i in range(lo + 1)) / (2 ** nd)
        p_pair = min(1.0, 2 * tail)
    else:
        p_pair = 1.0
    print(f"PAIRED    arm-only wins {b}, ref-only wins {c}, discordant {nd} "
          f"({100*nd/n:.1f}% of episodes)   McNemar exact p {p_pair:.4f}")
    print(f"          concordant: both succeed {sum(1 for k in A if A[k] and R[k])}, "
          f"both fail {sum(1 for k in A if not A[k] and not R[k])}")

    # --- per dimension ---------------------------------------------------------------------
    print(f"\n{'dim':12} {'arm':>8} {'ref':>8} {'delta':>8}   n")
    for dim in sorted(set(A_dim) | set(R_dim)):
        an, ak = A_dim.get(dim, [0, 0])
        rn, rk = R_dim.get(dim, [0, 0])
        print(f"{dim:12} {pct(an, ak):7.2f}% {pct(rn, rk):7.2f}% {pct(an, ak) - pct(rn, rk):+7.2f}   {an}")

    verdict = ("ARM HIGHER" if d > 0 else "ARM LOWER" if d < 0 else "TIE")
    sig = "significant" if p_pair < 0.05 else "NOT significant"
    print(f"\nVERDICT {verdict} by {abs(d):.2f} pp — {sig} (paired p {p_pair:.4f})")


if __name__ == "__main__":
    main()
