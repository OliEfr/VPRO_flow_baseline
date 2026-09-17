#!/usr/bin/env python3
"""Clone the reference arm's UNTOUCHED downstream into this arm, by asserted replacements.

    python3 derive_tv_downstream.py            # writes into this script's directory
    python3 derive_tv_downstream.py --check    # verify only; changes nothing

WHY CLONE INSTEAD OF ADDING A THIRD TEACHER TO rlfv_libero_xemb_v1_tv. The teacher name is
whitelisted in nine places there, and rlfv_libero_xemb_v1_tv is a COMPLETED arm: LAM 45408556 ->
export 45408559 -> probe 45408561 -> policy 45408565 -> 40 rollouts -> 53.52 / 58.06 / 35.38.
Editing scripts a finished run executed is exactly what the project's reproducibility rule
forbids. Cloning leaves that arm byte-identical to what it ran.

WHAT THIS GUARANTEES, and it is the whole point: every file below is byte-identical to the
reference arm's except (a) the teacher-name whitelist and (b) constants naming this directory
instead of that one. Nothing about the probe gate, the policy recipe, the rollout protocol or
the success rule moves. That is what makes "replace only the teacher and the export" true rather
than merely intended -- and the per-file replacement counts below are what make it checkable.
Run with --check after any edit to prove no third change crept in.

FILENAMES ARE DELIBERATELY UNCHANGED (probe_tv.sh, train_policy_tv.sh, ...). Only the directory
differs, so `diff -r` against the reference arm shows precisely the intended delta and nothing
else. rollout_worker_tv.sh is copied with ZERO replacements and asserted byte-identical.

⚠ aggregate_tv.py auto-discovers every *_tv_rollout_sqsh_* group in the SHARED eval_split dir,
so the clone in this directory sees BOTH this arm and the reference arm and prints the paired
delta between them. That is intended: the comparison is the deliverable.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

REF = Path("/gpfs/projects/ehpc637/oliver_hausdoerfer/sbatch/rlfv_libero_xemb_v1_tv")
HERE = Path(__file__).resolve().parent
REF_DIR_STR = str(REF)
NEW_DIR_STR = str(HERE)
TEACHER = "lam1o5_flowbmse"

HDR = ("# name by derive_tv_scripts.py. TEACHER in {lam1o5_side, lam1o5_dvnoaug}. "
       "Recipe unchanged. ===")
HDR_NEW = (f"# name by derive_tv_scripts.py, then cloned verbatim into "
           f"rlfv_libero_xemb_v1_tv_flowbmse by\n# derive_tv_downstream.py (run14-lib). "
           f"TEACHER = {TEACHER}. Recipe unchanged. ===")


class R:
    """Replacement with an asserted occurrence count -- a silent no-op is impossible."""

    def __init__(self, text: str, name: str):
        self.t, self.name, self.n = text, name, 0

    def rep(self, old: str, new: str, n: int = 1) -> None:
        got = self.t.count(old)
        assert got == n, f"{self.name}: expected {n} occurrence(s) of {old[:90]!r}, found {got}"
        self.t = self.t.replace(old, new)
        self.n += n


# file -> list of (old, new, count). An empty list means "copy verbatim, assert byte-identical".
PLAN: dict[str, list[tuple[str, str, int]]] = {
    # Teacher-agnostic already: it takes STEM + OUTNAME and no teacher name appears in its body.
    "probe_tv.sh": [(HDR, HDR_NEW, 1)],

    "train_policy_tv.sh": [
        (HDR, HDR_NEW, 1),
        (f"SCRIPT_DIR={REF_DIR_STR}", f"SCRIPT_DIR={NEW_DIR_STR}", 1),
        ("Set LAM to lam1o5_side or lam1o5_dvnoaug", f"Set LAM to {TEACHER}", 1),
        ("lam1o5_side|lam1o5_dvnoaug)", f"{TEACHER})", 1),
    ],

    "make_tv_mixes.py": [
        (f'TV = "{REF_DIR_STR}"', f'TV = "{NEW_DIR_STR}"', 1),
        ('assert teacher in ("lam1o5_side", "lam1o5_dvnoaug"), teacher',
         f'assert teacher == "{TEACHER}", teacher', 1),
        ("TEACHER-VARIANT copy 2026-09-04 (lam1o5_side / lam1o5_dvnoaug).",
         f"FLOW-BASELINE copy 2026-09-05 ({TEACHER}, run14-lib). The mix is view- and\n"
         f"teacher-independent: it only repoints the 4 sources at whichever labeled export it is\n"
         f"given, which is why the flow arm needs no mix change of its own.", 1),
    ],

    "register_tv_policy.py": [
        (f'TV = "{REF_DIR_STR}"', f'TV = "{NEW_DIR_STR}"', 1),
        ('assert teacher in ("lam1o5_side", "lam1o5_dvnoaug"), teacher',
         f'assert teacher == "{TEACHER}", teacher', 1),
    ],

    "submit_rollout_tv.sh": [
        (f"SCRIPT_DIR={REF_DIR_STR}", f"SCRIPT_DIR={NEW_DIR_STR}", 1),
        ("TEACHER=lam1o5_side POLICY_ID=", f"TEACHER={TEACHER} POLICY_ID=", 1),
    ],

    # ZERO replacements. The registry entries it already carries (45408565 SIDE, 45351537 SV,
    # 44161096 DV) are absolute paths and stay valid; register_tv_policy.py appends this arm's
    # policy above the marker. Byte-identity is asserted below.
    "rollout_worker_tv.sh": [],

    "aggregate_tv.py": [
        ('tag = {"lam1o5_side": "SIDE", "lam1o5_dvnoaug": "DVNA"}.get(teacher, teacher)',
         'tag = {"lam1o5_side": "SIDE", "lam1o5_dvnoaug": "DVNA",\n'
         f'           "{TEACHER}": "FLOW"}}.get(teacher, teacher)', 1),
        # The reference arm pairs its teacher variants against the SV/DV references. This arm's
        # question is what the FLOW head did against the SIDEVIEW cell it is a one-lever
        # variation of, so FLOW is the left-hand side and SIDE is the primary comparator (SV/DV
        # are kept for context).
        ('pairs = [(a, b) for a in detail for b in detail if a.split()[0] in ("SIDE", "DVNA") '
         'and b.split()[0] in ("SV", "DV") and a.split()[1:] == b.split()[1:]]',
         'pairs = [(a, b) for a in detail for b in detail if a.split()[0] in ("FLOW",) '
         'and b.split()[0] in ("SIDE", "SV", "DV") and a.split()[1:] == b.split()[1:]]', 1),
        ('"""Aggregate the TEACHER-VARIANT rollouts (SIDE = sideview-only teacher, '
         'DVNA = dual-view no-aug seed-1003 teacher)',
         '"""Aggregate run14-lib (FLOW = LAOF bounded-MSE flow teacher, sideview) against its '
         'one-lever\ncomparator SIDE (lam1o5_side, policy 45408565 = 53.52 / 58.06 / 35.38) '
         'and the SV/DV references', 1),
    ],

    "auto_after_policy_tv.sh": [
        (f"SB={REF_DIR_STR};", f"SB={NEW_DIR_STR};", 1),
    ],

    "watch_chain_tv.sh": [
        ("/outputs/train/*/*lam1o5_side*/checkpoints "
         "/gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/train/*/*lam1o5_dvnoaug*/checkpoints",
         f"/outputs/train/*/*{TEACHER}*/checkpoints", 1),
    ],
}

# Carried verbatim, md5-asserted.
VERBATIM = ["latent_smolvla_rlfv_xemb_v1_policy_config_v052.json"]


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify only; write nothing")
    args = ap.parse_args()

    assert REF.is_dir(), f"REF_MISSING {REF}"
    assert HERE != REF, "REFUSING to overwrite the reference arm"
    bad = 0

    for name, patches in PLAN.items():
        src = REF / name
        assert src.is_file(), f"MISSING {src}"
        r = R(src.read_text(), name)
        for old, new, n in patches:
            r.rep(old, new, n)
        # Nothing may still point at the reference DIRECTORY. ⚠ The new dir name has the
        # reference's as a proper prefix (..._tv vs ..._tv_flowbmse), so a plain substring test
        # reports a false positive on every path this script just rewrote correctly. Match the
        # reference path only where it is NOT followed by the suffix.
        stray = re.findall(re.escape(REF_DIR_STR) + r"(?!_flowbmse)", r.t)
        # rollout_worker_tv.sh is verbatim (its registry legitimately names the reference arm's
        # run dirs); aggregate_tv.py legitimately reads the reference arm's eval groups.
        assert not stray or name in ("rollout_worker_tv.sh", "aggregate_tv.py"), \
            f"{name}: {len(stray)} reference-arm path(s) survived the rewrite"
        dst = HERE / name
        if args.check:
            if not dst.is_file():
                print(f"  MISSING  {name}"); bad += 1
            elif name == "rollout_worker_tv.sh":
                # Checked by the dedicated block below, which knows that register_tv_policy.py
                # legitimately appends registry entries after a policy completes. An exact-text
                # compare here would double-report every registered arm as drift.
                pass
            elif dst.read_text() != r.t:
                print(f"  DRIFTED  {name}  (regenerate: python3 derive_tv_downstream.py)"); bad += 1
            else:
                print(f"  OK       {name}  ({r.n} replacement(s))")
        else:
            dst.write_text(r.t)
            dst.chmod(src.stat().st_mode)
            print(f"  wrote    {name}  ({r.n} replacement(s), {len(r.t)} B)")

    for name in VERBATIM:
        src, dst = REF / name, HERE / name
        assert src.is_file(), f"MISSING {src}"
        if args.check:
            if not dst.is_file() or md5(dst) != md5(src):
                print(f"  DRIFTED  {name} (verbatim)"); bad += 1
            else:
                print(f"  OK       {name}  verbatim md5={md5(dst)}")
        else:
            shutil.copy2(src, dst)
            assert md5(dst) == md5(src), f"COPY_FAIL {name}"
            print(f"  copied   {name}  verbatim md5={md5(dst)}")

    # rollout_worker_tv.sh is generated with ZERO replacements, so at DERIVE time it is
    # byte-identical. It legitimately diverges LATER: register_tv_policy.py appends this arm's
    # POLICY_ID registry block above the marker when the policy finishes. A --check that called
    # that "drift" would cry wolf on every completed arm, so the comparison is byte-identity
    # BEFORE registration and "reference + whole registry blocks" after it.
    w = HERE / "rollout_worker_tv.sh"
    if w.is_file():
        ref_lines = (REF / "rollout_worker_tv.sh").read_text().splitlines(keepends=True)
        got_lines = w.read_text().splitlines(keepends=True)
        import difflib
        extra, removed = [], []
        for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, ref_lines, got_lines).get_opcodes():
            if tag == "insert":
                extra += got_lines[j1:j2]
            elif tag in ("replace", "delete"):
                removed.append(tag)
        # A legal insert is N complete registry blocks and nothing else. Classify by line KIND,
        # not by position: difflib is free to align the insert rotated by one (it happily reuses
        # the preceding block's ";;" as the anchor), so a fixed 4-line-offset check reports a
        # false DRIFT on a perfectly ordinary registration. Counting kinds is alignment-proof.
        kinds = {"id": 0, "short": 0, "rundir": 0, "end": 0, "other": 0}
        ids = []
        for line in extra:
            s = line.strip()
            if re.fullmatch(r"\d+\)", s):
                kinds["id"] += 1
                ids.append(s.rstrip(")"))
            elif s.startswith("POLICY_SHORT="):
                kinds["short"] += 1
            elif s.startswith("RUN_DIR="):
                kinds["rundir"] += 1
            elif s == ";;":
                kinds["end"] += 1
            else:
                kinds["other"] += 1
        n_blocks = kinds["id"]
        block_ok = (
            not removed
            and kinds["other"] == 0
            and n_blocks > 0
            and kinds["short"] == n_blocks
            and kinds["rundir"] == n_blocks
            and kinds["end"] == n_blocks
        )
        if not extra and not removed:
            print("  OK       rollout_worker_tv.sh byte-identical to the reference")
        elif block_ok:
            print(f"  OK       rollout_worker_tv.sh = reference + {n_blocks} registry block(s) "
                  f"{ids} inserted by register_tv_policy.py (expected after a policy completes)")
        else:
            print(f"  DRIFTED  rollout_worker_tv.sh differs beyond registry blocks "
                  f"(removed={removed}, line kinds={kinds})")
            bad += 1

    if args.check:
        print("DOWNSTREAM_CHECK_OK" if bad == 0 else f"DOWNSTREAM_CHECK_FAIL {bad} file(s)")
        sys.exit(1 if bad else 0)
    print(f"DERIVE_DOWNSTREAM_OK {len(PLAN)} derived + {len(VERBATIM)} verbatim -> {HERE}")


if __name__ == "__main__":
    main()
