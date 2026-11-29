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
