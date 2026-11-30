"""Builds the README before/after images in docs/images with the DLSS 5 path.

Sources are public-domain or CC0 sample photos from scikit-image (the NASA portrait of
Eileen Collins, plus the coffee cup), so no real camera frames are involved.
"""

import argparse
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "app" / "tools")]

import dlss5cam  # noqa: E402
import make_test_frame  # noqa: E402

SAMPLE_DATA = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data"
SOURCES = ROOT / "test" / "src"
OUTPUT = ROOT / "docs" / "images"
FEATURED_INTENSITY = 2.0
INTENSITY_STEPS = (1.0, 2.0, 3.0)


def sample(name: str) -> np.ndarray:
    path = SOURCES / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{SAMPLE_DATA}/{name}", path)
    return cv2.imread(str(path))


def webcam_frame() -> np.ndarray:
    target = ROOT / "test" / "webcam_astronaut.png"
    sample("astronaut.png")
    make_test_frame.main(str(SOURCES / "astronaut.png"), str(target))
    return cv2.imread(str(target))


def badge(image: np.ndarray, text: str, color: tuple[int, int, int]) -> np.ndarray:
    labeled = image.copy()
    dlss5cam.draw_badge(labeled, text, max(8, image.shape[1] // 80), color)
    return labeled


def pair(before: np.ndarray, after: np.ndarray, intensity: float) -> np.ndarray:
    return np.hstack([
        badge(before, "ORIGINAL", dlss5cam.BADGE_GRAY),
        badge(after, f"DLSS 5 ({intensity:.1f})", dlss5cam.NVIDIA_GREEN),
    ])


def crop_around(image: np.ndarray, center: tuple[float, float], width: int, height: int) -> np.ndarray:
    x = int(min(max(center[0] - width / 2, 0), image.shape[1] - width))
    y = int(min(max(center[1] - height * 0.42, 0), image.shape[0] - height))
    return image[y : y + height, x : x + width]


def save(name: str, image: np.ndarray) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT / name), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{name} {image.shape[1]}x{image.shape[0]}")


def main() -> None:
    args = argparse.Namespace(cpu=False, fidelity=0.7, temporal=0.3, max_faces=2, nr_quality=False)
    pipeline = dlss5cam.Pipeline(args, asynchronous=False)

    def render(frame: np.ndarray, intensity: float) -> np.ndarray:
        return pipeline.process(frame, dlss5cam.State(intensity=intensity))[0]

    try:
        frame = webcam_frame()
        featured = render(frame, FEATURED_INTENSITY)
        save("astronaut-dlss5.jpg", pair(frame, featured, FEATURED_INTENSITY))

        face_x, face_y = dlss5cam.FaceDetector().detect(frame)[0].center
        shift = np.float32([[1, 0, frame.shape[1] / 2 - face_x], [0, 1, 0]])
        centered = cv2.warpAffine(frame, shift, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REFLECT)
        split_state = dlss5cam.State(intensity=FEATURED_INTENSITY, split=True)
        save("astronaut-split.jpg", dlss5cam.compose(centered, render(centered, FEATURED_INTENSITY), split_state))

        zoom = lambda image: cv2.resize(crop_around(image, (face_x, face_y), 640, 360), (1280, 720), interpolation=cv2.INTER_CUBIC)
        save("astronaut-zoom.jpg", pair(zoom(frame), zoom(featured), FEATURED_INTENSITY))

        tiles = [badge(crop_around(frame, (face_x, face_y), 360, 360), "ORIGINAL", dlss5cam.BADGE_GRAY)]
        for intensity in INTENSITY_STEPS:
            tile = crop_around(render(frame, intensity), (face_x, face_y), 360, 360)
            tiles.append(badge(tile, f"DLSS 5 ({intensity:.1f})", dlss5cam.NVIDIA_GREEN))
        save("intensity.jpg", np.hstack(tiles))

        coffee = sample("coffee.png")
        save("coffee-dlss5.jpg", pair(coffee, render(coffee, FEATURED_INTENSITY), FEATURED_INTENSITY))
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
