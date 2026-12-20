"""Print named tensors of a safetensors folder as base64 lines (stdlib, read-only).
usage: python3 -I - DIR NAME... < tensor_get.py   (index lookup via model.safetensors.index.json)"""
import base64, json, os, struct, sys
d = sys.argv[1]
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
for name in sys.argv[2:]:
    with open(os.path.join(d, idx[name]), "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        v = json.loads(fh.read(n))[name]
        a, b = v["data_offsets"]
        fh.seek(8 + n + a)
        print(name, v["dtype"], ",".join(map(str, v["shape"])), base64.b64encode(fh.read(b - a)).decode())
