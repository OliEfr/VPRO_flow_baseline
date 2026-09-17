#!/usr/bin/env python3
"""Assert a smoke run's FLOW_DIAG line proves the flow objective reached the shared latent.

Called by 05_train_lam_flowbmse_tv.sh under SMOKE=1. Lives in its own file so the smoke branch
does not need a nested heredoc inside an sbatch script -- a shape that has bitten this project
before and that `bash -n` does not reliably catch.

The one thing worth asserting here is g_flow > 0. Both decoders read a DETACHED first-frame
context, so the flow loss can only touch the encoder through the difference latent; if
|dL_flow/dz| were zero the head would be training in a cul-de-sac and the whole arm would be a
no-op that no downstream artifact could distinguish from a null result.

flow_loss vs flow_loss_zero is PRINTED but NOT asserted: at 60 steps the head is still nearly
random, so it is expected to sit at or above the predict-no-motion floor. Beating that floor is
what the real 70k run must do (the siblings reached -94.5% and -95.6%), and asserting it here
would be a gate that fails for the right reason at the wrong time.
"""
import re
import sys

line = sys.argv[1]
fields = dict(re.findall(r"(\w+)=(-?[\d.eE+-]+|nan)", line))
missing = [k for k in ("g_recon", "g_flow", "flow_loss") if k not in fields]
assert not missing, f"SMOKE_FLOW_FAIL FLOW_DIAG line is missing {missing}: {line!r}"

g_flow = float(fields["g_flow"])
g_recon = float(fields["g_recon"])
flow_loss = float(fields["flow_loss"])
flow_zero = float(fields.get("flow_loss_zero", "nan"))
g_cos = fields.get("g_cos", "n/a")

assert g_flow == g_flow, f"SMOKE_FLOW_FAIL g_flow is NaN: {line!r}"
assert g_flow > 0, (
    f"SMOKE_FLOW_FAIL g_flow={g_flow} -- the flow objective produces NO gradient at the shared "
    f"latent, so the head is training in a cul-de-sac and the arm would be a silent no-op.")

ratio = g_recon / g_flow if g_flow else float("inf")
print(f"SMOKE_FLOW_OK g_flow={g_flow:.4e} reaches the latent (g_recon={g_recon:.4e}, "
      f"lambda_balanced~{ratio:.4e}); flow_loss={flow_loss:.4e} vs predict-no-motion floor "
      f"{flow_zero:.4e}; g_cos={g_cos}")
print("SMOKE_FLOW_NOTE at 60 steps the head is still ~random, so flow_loss is EXPECTED at or "
      "above the floor. Beating it is the 70k run's job (siblings: -94.5% and -95.6%).")
