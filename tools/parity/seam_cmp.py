"""Compare an oracle seam against the engine's own dump, per stage.

The method (see skill `c11-reference-porting`): every stage is judged by cos and rel_L2, never by an absolute
max_abs, because absolute error means nothing across tensors of different scale -- the same unit in another port
produced max_abs 0.31 and 5.5e-04 while every stage was green.

    cos      >= 0.999999     and     rel_L2 <= 1e-6      -> PASS
    anything else                                      -> FAIL (and the threshold is not to be touched)

The oracle exports float32 (`ref/inkling2.py:183` casts with `.float()` even though the forward runs in float64), so
a rel_L2 in the neighbourhood of 1e-7 is the export's own rounding, not a defect -- note it, do not "fix" it by
loosening anything. If a real divergence is present it is orders of magnitude larger (the recorded position-5
logit gap was 0.960 against 0.159), so the separation is unambiguous.

Usage:
    python3 tools/parity/seam_cmp.py ORACLE.npy ENGINE.bin [--dtype float32] [--shape 6,2304]
    python3 tools/parity/seam_cmp.py ORACLE.npy ENGINE_1.bin ENGINE_2.bin ...    # stacked per-token files

Engine dumps are raw little-endian float32 with no header (wubu_inkling2_fullseq.c:81 writes
`fwrite(state, sizeof(float), n_tok*3*d, f)`); pass --shape when the oracle is a tensor and the engine file is flat.
"""
import argparse
import pathlib
import sys

import numpy as np


def load_oracle(path):
    return np.load(path)


def load_engine(paths, shape=None, dtype="float32"):
    parts = []
    for p in paths:
        raw = pathlib.Path(p).read_bytes()
        parts.append(np.frombuffer(raw, dtype=np.dtype(dtype)))
    arr = parts[0] if len(parts) == 1 else np.concatenate(parts)
    if shape:
        want = int(np.prod(shape))
        if arr.size != want:
            sys.exit(f"REFUSING: {paths[0]} holds {arr.size} values, shape {shape} needs {want}")
        arr = arr.reshape(shape)
    return arr


def compare(name, oracle, engine, cos_min=0.999999, rel_max=1e-6):
    if oracle.shape != engine.shape:
        print(f"  {name:24s} SHAPE MISMATCH  oracle {oracle.shape} vs engine {engine.shape}")
        return False
    a = oracle.astype(np.float64).ravel()
    b = engine.astype(np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        # A zero vector makes cos meaningless; say so instead of printing 1.0.
        print(f"  {name:24s} DEGENERATE (a zero vector) -- this seam cannot be gated")
        return False
    cos = float(a @ b / (na * nb))
    rel = float(np.linalg.norm(a - b) / na)
    mx = float(np.max(np.abs(a - b)))
    ok = cos >= cos_min and rel <= rel_max
    print(f"  {name:24s} cos {cos:.9f}  rel_L2 {rel:.3e}  max_abs {mx:.3e}  {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oracle")
    ap.add_argument("engine", nargs="+")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--shape", default="")
    a = ap.parse_args()

    shape = tuple(int(x) for x in a.shape.split(",")) if a.shape else None
    o = load_oracle(a.oracle)
    e = load_engine(a.engine, shape=shape, dtype=a.dtype)

    name = pathlib.Path(a.oracle).stem
    if not compare(name, o.astype(np.float64), e.astype(np.float64)):
        print("PARITY FAIL")
        return 1
    print("PARITY OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
