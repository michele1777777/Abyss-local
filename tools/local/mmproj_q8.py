#!/usr/bin/env python3
"""(local fork) An mmproj GGUF with its 2-D linear weights as Q8_0 (the rest as stored): the vision encoder in ~1.7 GB
less GPU memory, so a 16 GB card's expert pool can lend it the room (AMD: NemoChonk-Nano's pixtral tower).
usage: mmproj_q8.py <in.gguf> <out.gguf>"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party" / "llama.cpp" / "gguf-py"))
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as Q  # noqa: E402

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
r = gguf.GGUFReader(src)
arch = r.fields["general.architecture"].contents()
w = gguf.GGUFWriter(dst, arch)
for f in r.fields.values():
    if f.name == "general.architecture" or f.name.startswith("GGUF."):
        continue
    vt = f.types[0]
    if vt == gguf.GGUFValueType.ARRAY:
        w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1])
    else:
        w.add_key_value(f.name, f.contents(), vt)
w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
nq = 0
for t in r.tensors:
    shape = [int(x) for x in reversed(t.shape.tolist())]   # numpy order (rows, cols)
    data = np.asarray(t.data)
    if t.tensor_type == Q.BF16:
        f32 = (data.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    elif t.tensor_type in (Q.F16, Q.F32):
        f32 = data.astype(np.float32).reshape(shape)
    else:
        f32 = None
    if f32 is not None and len(shape) == 2 and t.name.endswith(".weight") and shape[-1] % 32 == 0 \
            and "patch_embd" not in t.name and "position" not in t.name and "norm" not in t.name:
        q = gguf.quants.quantize(f32, Q.Q8_0)
        w.add_tensor(t.name, q, raw_dtype=Q.Q8_0)
        nq += 1
    elif t.tensor_type == Q.BF16:   # the rest as F16 would change them: kept as stored
        w.add_tensor(t.name, data.view(np.uint16).reshape(shape), raw_shape=shape, raw_dtype=Q.BF16)
    else:
        w.add_tensor(t.name, data, raw_shape=shape if t.tensor_type not in (Q.F16, Q.F32) else None,
                     raw_dtype=t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file(progress=False)
w.close()
print(f"{nq} tensors as Q8_0 -> {dst} ({dst.stat().st_size / 1e9:.2f} GB)")
