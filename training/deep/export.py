"""Write a net from the C++ trainer as the game's model file.

    python3 -m training.deep.export runs/deep/v1/net.ydn public/model/yaniv-net-deep.json
"""
import base64
import json
import struct
import sys
from pathlib import Path

import numpy as np


def read(path: Path):
    raw = path.read_bytes()
    assert raw[:4] == b"YDN1", path
    n = struct.unpack_from("<i", raw, 4)[0]
    dims = list(struct.unpack_from(f"<{n}i", raw, 8))
    at, layers = 8 + 4 * n, []
    for a, b in zip(dims, dims[1:]):
        w = np.frombuffer(raw, "<f4", a * b, at)
        bias = np.frombuffer(raw, "<f4", b, at + 4 * a * b)
        at += 4 * (a * b + b)
        layers.append((a, b, w, bias))
    assert at == len(raw), path
    return dims, layers


def main() -> None:
    dims, layers = read(Path(sys.argv[1]))
    out = {"kind": "deep", "dims": dims, "layers": [], "meta": {"rules": "5 cards each, Yaniv at 7 or less", "source": "training/deep"}}
    for a, b, w, bias in layers:
        scale = float(np.abs(w).max()) / 32767
        out["layers"].append({"in": a, "out": b, "scale": scale,
                              "w": base64.b64encode(np.round(w / scale).astype("<i2").tobytes()).decode(),
                              "b": base64.b64encode(bias.astype("<f4").tobytes()).decode()})
    Path(sys.argv[2]).write_text(json.dumps(out, separators=(",", ":")))
    print(sys.argv[2], dims, f"{Path(sys.argv[2]).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
