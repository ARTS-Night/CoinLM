"""Generate CoinLM tied-weight variants from the original GGUF generator."""
import argparse
from pathlib import Path
import generate as g

def build(path, half=False, compact=False):
    import verify
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        baseline = Path(tmp) / 'baseline.gguf'
        g.generate(baseline)
        kv, tensors = verify.load(baseline)
    kv['general.name'] = 'CoinLM-Tied-F16' if half else 'CoinLM-Tied-F32'
    kv['general.file_type'] = int(half)
    if compact:
        # Optional descriptive fields only; preserve tokenizer, alignment and architecture.
        for key in ('general.name', 'general.type'):
            kv.pop(key, None)
    e = tensors['token_embd.weight']
    e[:, 0] = 1
    e[[3, 4], 0] = -2
    e[2, 0] = 2
    tensors['output_norm.weight'][:] = [-80, 1]
    del tensors['output.weight']
    h = b'GGUF' + g.pack('IQQ', 3, len(tensors), len(kv))
    for key, value in kv.items():
        if isinstance(value, list):
            subtype = {'tokenizer.ggml.tokens': g.STR, 'tokenizer.ggml.scores': g.F32, 'tokenizer.ggml.token_type': g.I32}[key]
            typ, value = g.ARR, (subtype, value)
        else:
            typ = {str:g.STR, bool:g.BOOL, int:g.U32, float:g.F32}[type(value)]
        h += g.string(key) + g.pack('I', typ) + g.val(typ, value)
    data = b''
    for name, array in tensors.items():
        is_half = half and array.ndim > 1
        blob = array.astype('<f2' if is_half else '<f4').tobytes()
        dims = array.shape[::-1]
        h += g.string(name) + g.pack('I', len(dims)) + g.pack('Q'*len(dims), *dims) + g.pack('IQ', int(is_half), len(data))
        data += blob + b'\0'*g.pad(len(blob))
    path.write_bytes(h + b'\0'*g.pad(len(h)) + data)
    print(f'{path}: {path.stat().st_size} bytes; {sum(a.size for a in tensors.values())} parameters')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output', type=Path)
    p.add_argument('--half', action='store_true')
    p.add_argument('--compact', action='store_true', help='omit optional descriptive metadata')
    a = p.parse_args()
    build(a.output, a.half, a.compact)
