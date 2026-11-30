"""Downloads the ONNX models into models/ and verifies each one before keeping it.

YuNet (face detection) is always needed. GPEN and CodeFormer are only used by the legacy face
modes, so they are fetched with --face-models.
"""

import argparse
import enum
import hashlib
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
FACEFUSION_ASSETS = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0"


class HashKind(enum.Enum):
    SHA256 = "sha256"
    CRC32 = "crc32"


@dataclass(frozen=True)
class Model:
    folder: str
    file: str
    url: str
    hash_kind: HashKind
    expected: str
    face_model: bool


MODELS = [
    Model(
        "yunet",
        "face_detection_yunet_2023mar.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        HashKind.SHA256,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        False,
    ),
    Model("gpen_bfr_512", "gpen_bfr_512.onnx", f"{FACEFUSION_ASSETS}/gpen_bfr_512.onnx", HashKind.CRC32, "30505711", True),
    Model("gpen_bfr_256", "gpen_bfr_256.onnx", f"{FACEFUSION_ASSETS}/gpen_bfr_256.onnx", HashKind.CRC32, "2189ffb5", True),
    Model("codeformer", "codeformer.onnx", f"{FACEFUSION_ASSETS}/codeformer.onnx", HashKind.CRC32, "1456f3ab", True),
]


def digest(path: Path, hash_kind: HashKind) -> str:
    data = path.read_bytes()
    if hash_kind is HashKind.SHA256:
        return hashlib.sha256(data).hexdigest()
    return format(zlib.crc32(data), "08x")


def fetch(model: Model) -> None:
    target = ROOT / "models" / model.folder / model.file
    if target.exists() and digest(target, model.hash_kind) == model.expected:
        print(f"ok        {model.file}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"baixando  {model.file}")
    urllib.request.urlretrieve(model.url, target)
    actual = digest(target, model.hash_kind)
    if actual != model.expected:
        target.unlink()
        raise SystemExit(f"{model.file}: {model.hash_kind.value} {actual} difere de {model.expected}")
    print(f"ok        {model.file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Baixa e confere os modelos ONNX.")
    parser.add_argument("--face-models", action="store_true", help="inclui GPEN e CodeFormer (modos legados)")
    args = parser.parse_args()
    for model in MODELS:
        if args.face_models or not model.face_model:
            fetch(model)


if __name__ == "__main__":
    main()
