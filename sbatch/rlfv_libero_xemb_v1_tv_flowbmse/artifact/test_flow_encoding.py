"""Prove assemble_flow_pool_lib.py's flow encoder is byte-equal to lerobot's own writer.

The MimicGen flow twin (mimicgen_allemb_frontside_flowraft32) was written by the pinned fork's
`modify_features` and has trained a real teacher, so its parquet column is the ground truth for
"what a correct flow column looks like". This test takes a real row group out of it, decodes the
column to numpy, re-encodes it with OUR encoder, and requires arrow-level equality.

That is the check that cannot be talked around: if `nested_flow_array` got the nesting order,
the child field names, the dtype or the row grouping wrong, `.equals()` fails here rather than
90 GPU-hours later on a teacher whose flow head was trained against transposed targets.

    python test_flow_encoding.py           # uses the cluster paths below
    python test_flow_encoding.py --pool <flow-twin-root>
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_TWIN = Path(
    "/gpfs/scratch/ehpc637/oliver_hausdorfer/cache/huggingface/lerobot/mimicgen_allemb_frontside_flowraft32"
)
FLOW_KEY = "flow_labels.raft_dt5"
VALID_KEY = "flow_labels.raft_dt5_is_valid"


def load_encoder():
    p = Path(__file__).with_name("assemble_flow_pool_lib.py")
    spec = importlib.util.spec_from_file_location("asm", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=DEFAULT_TWIN)
    ap.add_argument("--rows", type=int, default=4096, help="rows of the reference to re-encode")
    args = ap.parse_args()

    asm = load_encoder()
    f = sorted((args.pool / "data").rglob("*.parquet"))[0]
    ref = pq.ParquetFile(f).read_row_group(0, columns=[FLOW_KEY, VALID_KEY])
    n = min(args.rows, ref.num_rows)
    ref = ref.slice(0, n)
    ref_flow = ref.column(FLOW_KEY).combine_chunks()
    print(f"reference: {f.name} rows={n} type={ref_flow.type}")

    # 1. type identity
    assert str(ref_flow.type) == asm.EXPECT_FLOW_TYPE_STR, (
        f"TYPE_FAIL reference is {ref_flow.type}, our EXPECT_FLOW_TYPE_STR is "
        f"{asm.EXPECT_FLOW_TYPE_STR} -- the constant the assembler asserts is wrong"
    )
    assert ref_flow.type.equals(asm.FLOW_TYPE), "TYPE_FAIL constructed FLOW_TYPE differs from reference"
    print("TYPE_OK", asm.EXPECT_FLOW_TYPE_STR)

    # 2. decode to numpy the plain way (nested python lists), then re-encode with our encoder
    dec = np.asarray(ref_flow.to_pylist(), dtype=np.float16)
    assert dec.shape == (n, 32, 32, 2), f"DECODE_FAIL {dec.shape}"
    enc = asm.nested_flow_array(dec)
    assert enc.type.equals(ref_flow.type), f"ROUNDTRIP_TYPE_FAIL {enc.type}"
    assert enc.equals(ref_flow), "ROUNDTRIP_FAIL our re-encoding is not arrow-equal to lerobot's"
    print(f"ROUNDTRIP_OK {n} rows re-encoded arrow-equal to the lerobot-written column")

    # 3. the nesting is [H][W][channel], not a transpose that would still round-trip
    #    (a transpose survives .equals() only if H == W AND the values are symmetric; this
    #    catches the case that they are not, which is the realistic one)
    a = dec[0]
    assert a.shape == (32, 32, 2)
    if not np.allclose(a, a.transpose(1, 0, 2), atol=1e-3):
        t = asm.nested_flow_array(np.ascontiguousarray(dec.transpose(0, 2, 1, 3)))
        assert not t.equals(ref_flow), "ORIENTATION_FAIL a transposed grid also compares equal"
        print("ORIENTATION_OK a [W][H] transpose is detectably different")
    else:
        print("ORIENTATION_SKIP this row group's first frame is symmetric; try --rows larger")

    # 4. is_valid is a SCALAR int8 column, not a length-1 list
    assert ref.column(VALID_KEY).type.equals(pa.int8()), f"VALID_TYPE_FAIL {ref.column(VALID_KEY).type}"
    v = np.asarray(ref.column(VALID_KEY).to_pylist(), dtype=np.int8)
    assert pa.array(v, type=pa.int8()).equals(ref.column(VALID_KEY).combine_chunks()), "VALID_ROUNDTRIP_FAIL"
    print("VALID_OK scalar int8 round-trips equal")

    print("ENCODING_TEST_OK")


if __name__ == "__main__":
    sys.exit(main())
