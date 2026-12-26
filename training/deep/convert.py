"""Turn the nets in public/model into files the C++ tools read (training/deep/build/old/<name>.0, .1, ...)."""
import base64
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NETS = {"fable": "-contest-fable", "opus": "-contest-opus", "hm5": "-5cards-handmade", "trained": ""}


def write(path: Path, spec: dict) -> None:
    dims = spec["dims"]
    with open(path, "wb") as f:
        f.write(b"YDN1" + struct.pack(f"<i{len(dims)}i", len(dims), *dims))
        for layer in spec["layers"]:
            f.write(base64.b64decode(layer["w"]) + base64.b64decode(layer["b"]))


if __name__ == "__main__":
    out = Path(__file__).parent / "build" / "old"
    out.mkdir(parents=True, exist_ok=True)
    for name, suffix in NETS.items():
        data = json.loads((ROOT / f"public/model/yaniv-net{suffix}.json").read_text())
        parts = [data["gate"], *data["experts"]] if data.get("kind") == "moe" else [data]
        for i, part in enumerate(parts):
            write(out / f"{name}.{i}", part)
        print(name, [p["dims"] for p in parts])
