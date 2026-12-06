# Oracle parity fixtures

`oracle_inkling2_3tok_f64.bin` -- float64 log-probabilities, shape (3, 200058), C order, no header.

Produced by project-maya's `ref/inkling2.py` (the reference forward, float64) on
`/home/wubu/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf` with tokens `371,151451,149879`.

Reproduce with:

    PYTHONPATH=<gguf package dir> <python-with-torch-and-numpy> - <<'PY'
    import sys, numpy as np
    sys.path.insert(0, '/home/wubu/opt/project-maya')
    from ref.ref_loop import Ref
    r = Ref('/home/wubu/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf', None)
    lp = r.forward([371, 151451, 149879])
    lp = lp.detach().cpu().numpy().astype(np.float64)
    np.save('/tmp/ref_lp.npy', lp)
    PY

`ref/ref_loop.py` is a copy of `ref/inkling2.py` with ONE change: the metadata key prefix is selected from the file
(`inkling2.` or `inkling2_loop.`), because this GGUF declares `general.architecture = inkling2_loop`. No number and no
formula in the reference is altered.

The fixture exists so `tools/oracle_diff.c` can check parity in C, without torch or numpy: a gate that needs a
specific interpreter is a gate that silently stops running.

Engine side: `IN2_NOFAST=1 IN2_DUMP_LOGITS=eng.f32 ./in2_logits MODEL 3 371,151451,149879` writes raw float32 logits,
n_pos x padded-vocab (201024). `oracle_diff` compares the first 200058 columns after log-softmax.


## Status 2026-12-06: exact/shipping parity tiers are RED (pre-existing)

`make test_own_model` fails 3 checks, identically at 69e1333c (leaf 6),
326d161c, 3bad8d31 and HEAD -- i.e. the drift predates the Dec-6 split /
hardcoding work entirely and none of it changed the numbers:
exact tier max|d| 6.08e-02 (set1) / 1.18e-01 (set2) vs the 1e-4 gate,
shipping set2 KL 4.90e-03 vs 1e-3. Argmax agrees everywhere (rank 0).
Regenerating the oracle with today's project-maya ref gives corr 0.94
against these fixtures, so the reference itself also moved since Dec 1;
engine-to-fixture (mean 1.4e-02) is far closer than ref-now-to-fixture
(mean 1.23). Next step when someone takes this on: bisect c9a020ed..69e1333c
with the manual in2_logits probe (the lane did not link on Linux before
the CUDA quarantine, so the script cannot bisect below it), or regenerate
fixtures from the current ref and re-baseline the tiers with the drift
attributed. Do not "fix" by widening tolerances without that attribution.
