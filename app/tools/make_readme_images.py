"""Builds the README before/after images in docs/images.

Frames from Tears of Steel ((CC) Blender Foundation | mango.blender.org, CC BY 3.0) are degraded into
a cheap 360p webcam frame first, then run through the app pipeline: RTX denoise, DLSS 5 and RTX Video
Super Resolution to 1080p. Needs the optional extras (requirements-vfx.txt).
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "app" / "tools")]

import dlss5cam  # noqa: E402
import make_demo_video  # noqa: E402

OUTPUT = ROOT / "docs" / "images"
OUTPUT_SIZE = (1920, 1080)
WEBCAM_SIZE = (640, 360)
INTENSITY = 1.0
INTENSITY_STEPS = (1.0, 2.0, 3.0)
SCENES = {"trio": 244, "closeup": 428, "workshop": 449}


def movie_frame(seconds: float) -> np.ndarray:
    capture = cv2.VideoCapture(str(make_demo_video.movie()))
    capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    _, frame = capture.read()
    capture.release()
    height, width = frame.shape[:2]
    crop_width = round(height * 16 / 9)
    left = (width - crop_width) // 2
    return frame[:, left : left + crop_width]


def webcam(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, WEBCAM_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    noisy = np.clip(small + np.random.default_rng(7).normal(0, 6, small.shape), 0, 255).astype(np.uint8)
    _, jpeg = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 35])
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)


def plain_upscale(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, OUTPUT_SIZE, interpolation=cv2.INTER_CUBIC)


def badge(image: np.ndarray, text: str, color: tuple[int, int, int]) -> np.ndarray:
    labeled = image.copy()
    dlss5cam.draw_badge(labeled, text, max(8, image.shape[1] // 80), color)
    return labeled


def panel(image: np.ndarray, size: tuple[int, int], text: str, color: tuple[int, int, int]) -> np.ndarray:
    return badge(cv2.resize(image, size, interpolation=cv2.INTER_AREA), text, color)


def face_center(image: np.ndarray) -> tuple[float, float]:
    faces = dlss5cam.FaceDetector().detect(image)
    if not faces:
        return image.shape[1] / 2, image.shape[0] / 2
    return tuple(faces[0].center)


def crop_around(image: np.ndarray, center: tuple[float, float], width: int, height: int) -> np.ndarray:
    x = int(min(max(center[0] - width / 2, 0), image.shape[1] - width))
    y = int(min(max(center[1] - height * 0.45, 0), image.shape[0] - height))
    return image[y : y + height, x : x + width]


def save(name: str, image: np.ndarray) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT / name), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{name} {image.shape[1]}x{image.shape[0]}")


def main() -> None:
    args = argparse.Namespace(cpu=False, fidelity=0.7, temporal=0.3, max_faces=2, nr_quality=False,
                              output=OUTPUT_SIZE, vsr_quality="ULTRA")
    pipeline = dlss5cam.Pipeline(args, asynchronous=False)

    def enhance(frame: np.ndarray, look: bool = True, intensity: float = INTENSITY) -> np.ndarray:
        state = dlss5cam.State(intensity=intensity, look=look, cleanup=dlss5cam.Cleanup.DENOISE, upscale=True)
        return pipeline.process(frame, state)[0]

    try:
        frames = {name: webcam(movie_frame(seconds)) for name, seconds in SCENES.items()}
        half_hd = (960, 540)
        trio = frames["trio"]
        save("stages.jpg", np.hstack([
            panel(plain_upscale(trio), half_hd, "ORIGINAL 360P", dlss5cam.BADGE_GRAY),
            panel(enhance(trio, look=False), half_hd, "RTX VSR 1080P", dlss5cam.NVIDIA_GREEN),
            panel(enhance(trio), half_hd, "VSR 1080P + DLSS 5", dlss5cam.NVIDIA_GREEN),
        ]))

        closeup = frames["closeup"]
        enhanced_closeup = enhance(closeup)
        split_state = dlss5cam.State(split=True, cleanup=dlss5cam.Cleanup.DENOISE, upscale=True)
        split = dlss5cam.compose(closeup, enhanced_closeup, split_state)
        save("closeup-split.jpg", cv2.resize(split, (1280, 720), interpolation=cv2.INTER_AREA))

        center = face_center(enhanced_closeup)
        zoom = lambda image: cv2.resize(crop_around(image, center, 960, 540), (1280, 720), interpolation=cv2.INTER_CUBIC)
        save("zoom.jpg", np.hstack([
            badge(zoom(plain_upscale(closeup)), "ORIGINAL 360P", dlss5cam.BADGE_GRAY),
            badge(zoom(enhanced_closeup), "VSR 1080P + DLSS 5", dlss5cam.NVIDIA_GREEN),
        ]))

        workshop = frames["workshop"]
        center = face_center(enhance(workshop))
        tiles = [badge(crop_around(plain_upscale(workshop), center, 420, 420), "ORIGINAL", dlss5cam.BADGE_GRAY)]
        for intensity in INTENSITY_STEPS:
            tile = crop_around(enhance(workshop, intensity=intensity), center, 420, 420)
            tiles.append(badge(tile, f"DLSS 5 ({intensity:.1f})", dlss5cam.NVIDIA_GREEN))
        save("intensity.jpg", np.hstack(tiles))
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
