"""The logit gate: engine vs the float64 oracle, aligned by index, per position.

This is the gate that `tools/oracle_gate.sh` cannot be. That one compares the engine to a captured golden of the
engine, so it stays 15/15 while the engine disagrees with a real reference. This one compares to
`opt/project-maya`'s float64 teacher-forced forward.

WHY THE ALIGNMENT IS EXPLICIT
The oracle is teacher-forced: it is fed N tokens and returns a row per fed position, so oracle row i predicts token
i+1. The engine is a generator: its first row is the prediction after the whole prompt. With a 3-token prompt and
the oracle fed 6 tokens, engine row i is oracle row i+2. Getting this wrong by two positions produces a comparison
that looks like a catastrophic mismatch everywhere (measured: rel_L2 0.15-0.33 at every row) and says nothing about
the model.

WHY THE VOCABULARY IS SLICED
The file stores vocab_size 201024 (padded) and vocab_size_unpadded 200058; the tokenizer has 200058 tokens and the
oracle scores only those. The engine computes all 201024. Comparing without the slice compares different domains and
also gives a different log-softmax normaliser.

Gate: cos >= 0.999999 and rel_L2 <= 1e-6 per position. A tolerance is never loosened; if a position fails, the next
step is to walk the per-visit seams (embd, blk.N.q/k/v/r/out/ffn_out/attn_out/picks in the oracle's .npy dump)
outward from the embedding and find the first one that fails.

    # produce both sides
    PYTHONPATH=/home/wubu/opt/llama.cpp/gguf-py /home/wubu/opt/h3d/bin/python \
        tools/parity/inkling2_ref_published.py MODEL.gguf --tokens 371,151451,149879,220,41876,30911 \
        --dump-dir /tmp/refseams
    IN2_DUMP_LOGITS=/tmp/eng_logits.bin ./gen_fast 6 371 151451 149879

    python3 tools/parity/logit_gate.py /tmp/refseams/logprobs.npy /tmp/eng_logits.bin --offset 2
"""
import argparse
import sys

import numpy as np

VOCAB_PADDED = 201024      # from inkling2_loop.vocab_size
VOCAB_REAL = 200058        # from inkling2_loop.vocab_size_unpadded == len(tokenizer.ggml.tokens)


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    z = x - m
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oracle_npy", help="logprobs.npy from the oracle")
    ap.add_argument("engine_bin", help="raw float32 logits, vocab per row (IN2_DUMP_LOGITS)")
    ap.add_argument("--offset", type=int, default=2,
                    help="oracle row = engine row + offset (prompt length)")
    ap.add_argument("--vocab", type=int, default=VOCAB_REAL)
    ap.add_argument("--padded", type=int, default=VOCAB_PADDED)
    ap.add_argument("--cos-min", type=float, default=0.999999)
    ap.add_argument("--rel-max", type=float, default=1e-6)
    a = ap.parse_args()

    eng = np.fromfile(a.engine_bin, dtype=np.float32)
    if eng.size % a.padded:
        sys.exit(f"REFUSING: {eng.size} floats is not a multiple of the padded vocab {a.padded}")
    eng = eng.reshape(-1, a.padded)[:, :a.vocab]
    orc = np.load(a.oracle_npy).astype(np.float64)
    if orc.shape[1] != a.vocab:
        sys.exit(f"REFUSING: oracle holds vocab {orc.shape[1]}, expected {a.vocab}")

    E, O = log_softmax(eng), orc
    print(f"engine rows {len(E)}, oracle rows {len(O)}, offset {a.offset}, vocab {a.vocab}")
    worst_rel = 0.0
    fails = 0
    compared = 0
    for i in range(len(E)):
        j = i + a.offset
        if j >= len(O):
            break
        compared += 1
        x, y = E[i], O[j]
        cos = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
        rel = float(np.linalg.norm(x - y) / np.linalg.norm(x))
        mx = float(np.abs(x - y).max())
        worst_rel = max(worst_rel, rel)
        ok = cos >= a.cos_min and rel <= a.rel_max
        fails += not ok
        print(f"  engine[{i}] vs oracle[{j}]  eng {int(x.argmax()):>7}  orc {int(y.argmax()):>7}  "
              f"cos {cos:.9f}  rel_L2 {rel:.3e}  max|d| {mx:.3e}  {'PASS' if ok else 'FAIL'}")
    print(f"compared {compared} positions, {fails} over tolerance, worst rel_L2 {worst_rel:.3e}")
    if fails:
        print("PARITY FAIL")
        return 1
    print("PARITY OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
