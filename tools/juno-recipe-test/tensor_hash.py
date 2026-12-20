"""Per-tensor sha256 of safetensors files (stdlib, read-only). usage: python3 -I - DIR FILE... < tensor_hash.py
Prints: file<TAB>tensor<TAB>sha256 of its bytes."""
import hashlib, json, os, struct, sys
d = sys.argv[1]
for f in sys.argv[2:]:
    with open(os.path.join(d, f), "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
        base = 8 + n
        for k, v in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0] if kv[0] != "__metadata__" else -1):
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            fh.seek(base + a)
            print(f"{f}\t{k}\t{hashlib.sha256(fh.read(b - a)).hexdigest()}")
