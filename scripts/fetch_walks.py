"""Fetch the three optional walkthroughs with Python 3 and curl. No DCC tools required."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SAMPLES = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea"
ARCHIVE = "https://casual-effects.com/g3d/data10/research/model"
ZIPS = {
    "sibenik": "b7980306d30d4cc93deb3596082cfa63831b3902e51892e386f5e3721ed06e5c",
    "breakfast_room": "e56ff9b4c89b680cfd5c4c00390533ae28fff7a122d6fc8c92c273a9066c0ca8",
}


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(temp), url], check=True)
        temp.replace(path)
    return path


def sponza():
    folder = MODELS / "Sponza"
    base = SAMPLES + "/Models/Sponza"
    files = [
        fetch(base + "/README.md", folder / "README.md"),
        fetch(SAMPLES + "/LICENSES/LicenseRef-CRYENGINE-Agreement.txt", folder / "LICENSE.txt"),
        fetch(base + "/glTF/Sponza.gltf", folder / "Sponza.gltf"),
    ]
    doc = json.loads(files[-1].read_bytes())

    def dependency(item):
        name = item["uri"]
        if not re.fullmatch(r"[A-Za-z0-9]+\.(jpg|png|bin)", name):
            raise ValueError(name)
        return fetch(base + "/glTF/" + name, folder / name)

    with ThreadPoolExecutor(max_workers=6) as pool:
        files.extend(pool.map(dependency, doc["buffers"] + doc["images"]))
    hashes = [hashlib.sha256(f.read_bytes()).digest() for f in sorted(files, key=lambda x: x.name)]
    if hashlib.sha256(b"".join(hashes)).hexdigest() != "aa9cea4f79a8f8fada9b7eef4045508736fb3c04a3a6a16db493872d95102088":
        raise ValueError("Check existing Sponza files against the pinned Khronos revision")
    print("Sponza ready")


def prepare(name, filename, data):
    if name == "breakfast_room":
        if filename.endswith(".mtl"):
            # This export uses black diffuse coefficients on its textured surfaces.
            data = re.sub(rb"Kd 0.00 0.00 0.00(?=(?:\r?\n(?:Ka|Tf) [^\r\n]*)*\r?\nmap_Kd)", b"Kd 1.00 1.00 1.00", data)
        if filename.endswith(".obj"):
            data = data.replace(b"usemtl Material_005.001", b"usemtl breakfast_room:Material_005")
    if name == "sibenik" and filename.endswith(".mtl"):
        # The exporter duplicated the dissolve value as inverse transparency.
        data = re.sub(rb"(?m)^[ \t]*Tr [\d.]+[ \t]*\r?\n", b"", data)
    return data


def archive(name, expected):
    folder = MODELS / name
    base = f"{ARCHIVE}/{name}/"
    fetch(base + "info.js", folder / "credits.txt")
    path = fetch(base + name + ".zip", ROOT / "build" / (name + ".zip"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected archive checksum for {name}")
    with zipfile.ZipFile(path) as source:
        for filename in source.namelist():
            if not re.fullmatch(r"[\w.-]+\.(obj|mtl|txt|jpg|png)", filename):
                raise ValueError(filename)
            output = folder / filename
            raw = source.read(filename)
            if not output.exists() or output.read_bytes() == raw:
                prepared = prepare(name, filename, raw)
                if prepared != raw or not output.exists():
                    output.write_bytes(prepared)
    print(name, "ready")


if __name__ == "__main__":
    sponza()
    for model, checksum in ZIPS.items():
        archive(model, checksum)
