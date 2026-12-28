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


def win_table(path: Path) -> np.ndarray:
    """The chance of winning the match at [(my score * 100 + theirs) * 2 + do I lead next], as WinTable in win.hpp."""
    _, layers = read(path)
    a, b, lead = (v.ravel() for v in np.meshgrid(range(100), range(100), range(2), indexing="ij"))
    x = np.zeros((a.size, layers[0][0]), np.float32)
    row = np.arange(a.size)
    x[row, a] = x[row, 101 + b] = 1
    for i in range(20):
        x[:, 202 + i], x[:, 222 + i] = a > i * 5, b > i * 5
    x[:, 242] = lead
    for k, (n, m, w, bias) in enumerate(layers):
        x = x @ w.reshape(n, m) + bias
        if k + 1 < len(layers):
            x = np.maximum(x, 0)
    raw = x.reshape(100, 100, 2)
    return np.clip(0.5 * (raw + 1 - raw.transpose(1, 0, 2)[:, :, ::-1]), 0, 1).ravel()


def main() -> None:
    dims, layers = read(Path(sys.argv[1]))
    out = {"kind": "deep", "dims": dims, "layers": [], "meta": {"rules": "5 cards each, Yaniv at 7 or less", "source": "training/deep"}}
    for a, b, w, bias in layers:
        scale = float(np.abs(w).max()) / 32767
        out["layers"].append({"in": a, "out": b, "scale": scale,
                              "w": base64.b64encode(np.round(w / scale).astype("<i2").tobytes()).decode(),
                              "b": base64.b64encode(bias.astype("<f4").tobytes()).decode()})
    win = Path(sys.argv[1]).with_name("win.ydn")
    if win.exists():  # for looking ahead (src/lib/ai/look-ahead.ts)
        out["win"] = base64.b64encode(np.round(win_table(win) * 65535).astype("<u2").tobytes()).decode()
    Path(sys.argv[2]).write_text(json.dumps(out, separators=(",", ":")))
    print(sys.argv[2], dims, f"{Path(sys.argv[2]).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
