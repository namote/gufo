#!/usr/bin/env python3
"""Convert an R-A / R-B reference dump (tools/inkling2/reference.py, .npz) into
the inputs of inkling2_oracle and compare_dumps.py.

usage: npz_to_dump.py REF.npz OUT_PREFIX
writes OUT_PREFIX.ids.bin   int32 token ids (the prompt, then the generated
                            tokens that have a row): inkling2_oracle --ids
       OUT_PREFIX.ref.bin   I2OR dump of the reference (lse, top-64 ids and
                            logits; the "at reference" logits are its own):
                            inkling2_oracle --ref, compare_dumps.py's first
                            argument

Row r of the reference is the prediction after token r of input_ids +
generated (reference.py's meta "rows"), as the oracle's row r. Needs numpy
(the reference venv, ~/.local/share/inkling2-ref/venv).
"""
import struct
import sys

import numpy as np


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    z = np.load(sys.argv[1], allow_pickle=False)
    ids = np.concatenate([z["input_ids"], z["generated"]]).astype(np.int64)
    lse = np.asarray(z["logsumexp"], dtype=np.float64)
    top_ids = np.asarray(z["topk_ids"], dtype=np.int32)
    top_lg = np.asarray(z["topk_logits"], dtype=np.float32)
    rows, top = top_ids.shape
    if lse.shape != (rows,) or top_lg.shape != (rows, top):
        print("inconsistent reference arrays", file=sys.stderr)
        return 1
    if rows > len(ids):
        print(f"{rows} rows but only {len(ids)} tokens", file=sys.stderr)
        return 1
    if top != 64:
        print(f"top-{top}: the oracle writes top-64", file=sys.stderr)
        return 1
    if ids.min() < 0 or ids.max() >= 2**31:
        print("token id out of range", file=sys.stderr)
        return 1
    ids[:rows].astype("<i4").tofile(sys.argv[2] + ".ids.bin")
    with open(sys.argv[2] + ".ref.bin", "wb") as f:
        f.write(b"I2OR" + struct.pack("<III", 1, rows, top))
        for r in range(rows):
            f.write(struct.pack("<f", float(lse[r])))
            f.write(top_ids[r].astype("<i4").tobytes())
            f.write(top_lg[r].astype("<f4").tobytes())
            f.write(top_lg[r].astype("<f4").tobytes())
    print(f"{sys.argv[1]}: {rows} rows, {len(ids)} tokens "
          f"({len(z['input_ids'])} prompt) -> {sys.argv[2]}.{{ids,ref}}.bin")
    return 0


if __name__ == "__main__":
    sys.exit(main())
