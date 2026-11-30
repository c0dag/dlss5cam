"""Builds docs/demo.mp4 and docs/images/demo-preview.webp for the README.

A 30 fps clip goes through DLSS 5 frame by frame, then NVIDIA Video Frame Generation (the official
nvidia-vfx package) doubles it to 60 fps. The result is a split view against the untouched 30 fps
original. Extra dependencies, not needed by the app itself:
    pip install nvidia-vfx "cupy-cuda13x[ctk]" imageio-ffmpeg
The default source is a NASA interview with astronaut Robert Behnken (public domain).
"""

import argparse
import subprocess
import sys
from pathlib import Path

import cupy as cp
import cv2
import imageio_ffmpeg
import numpy as np
from nvvfx import VideoFrameGeneration

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "app"))

import dlss5cam  # noqa: E402

NASA_VIDEO = (
    "http://images-assets.nasa.gov/video/iss063m261222124_NASA_SpaceX_Demo2_Robert_Behnken_Interviews/"
    "iss063m261222124_NASA_SpaceX_Demo2_Robert_Behnken_Interviews~large.mp4"
)
CLIP_START_SECONDS = 600
CLIP_SECONDS = 10
DEFAULT_CLIP = ROOT / "test" / "src" / "nasa" / "behnken_600s_30fps.mp4"
INTENSITY = 2.0
OUTPUT_FPS = 60000 / 1001
PREVIEW_SECONDS = 5
VIDEO = ROOT / "docs" / "demo.mp4"
PREVIEW = ROOT / "docs" / "images" / "demo-preview.webp"


def ffmpeg(*arguments: str) -> None:
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", *arguments, "-y"], check=True)


def nasa_clip() -> Path:
    if not DEFAULT_CLIP.exists():
        DEFAULT_CLIP.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg("-ss", str(CLIP_START_SECONDS), "-i", NASA_VIDEO, "-t", str(CLIP_SECONDS), "-an",
               "-vf", "fps=30000/1001", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(DEFAULT_CLIP))
    return DEFAULT_CLIP


def read_frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    ok, frame = capture.read()
    while ok:
        frames.append(frame)
        ok, frame = capture.read()
    capture.release()
    return frames


def center_on_face(frames: list[np.ndarray]) -> list[np.ndarray]:
    height, width = frames[0].shape[:2]
    face_x, _ = dlss5cam.FaceDetector().detect(frames[0])[0].center
    shift = np.float32([[1, 0, width / 2 - face_x], [0, 1, 0]])
    return [cv2.warpAffine(frame, shift, (width, height), borderMode=cv2.BORDER_REPLICATE) for frame in frames]


def to_gpu(frame: np.ndarray) -> cp.ndarray:
    rgb = cp.asarray(np.ascontiguousarray(frame[:, :, ::-1]))
    return cp.ascontiguousarray(rgb.transpose(2, 0, 1).astype(cp.float32) / 255.0)


def to_cpu(tensor: cp.ndarray) -> np.ndarray:
    image = cp.clip(tensor, 0.0, 1.0).transpose(1, 2, 0)[:, :, ::-1] * 255.0 + 0.5
    return cp.asnumpy(image.astype(cp.uint8))


def split_frame(original: np.ndarray, enhanced: np.ndarray) -> np.ndarray:
    output = enhanced.copy()
    half = output.shape[1] // 2
    margin = max(8, output.shape[1] // 80)
    output[:, :half] = original[:, :half]
    cv2.line(output, (half, 0), (half, output.shape[0]), (255, 255, 255), 2, cv2.LINE_AA)
    dlss5cam.draw_badge(output, "ORIGINAL 30 FPS", margin, dlss5cam.BADGE_GRAY)
    dlss5cam.draw_badge(output, "DLSS 5 + FG 60 FPS", half + margin, dlss5cam.NVIDIA_GREEN)
    return output


def enhance(frames: list[np.ndarray]) -> list[np.ndarray]:
    args = argparse.Namespace(cpu=False, fidelity=0.7, temporal=0.3, max_faces=2, nr_quality=False)
    pipeline = dlss5cam.Pipeline(args, asynchronous=False)
    state = dlss5cam.State(intensity=INTENSITY)
    try:
        return [pipeline.process(frame, state)[0] for frame in frames]
    finally:
        pipeline.close()


def write_video(originals: list[np.ndarray], enhanced: list[np.ndarray]) -> None:
    height, width = originals[0].shape[:2]
    VIDEO.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(VIDEO), (width, height), fps=OUTPUT_FPS, codec="libx264", pix_fmt_in="bgr24", macro_block_size=1,
        output_params=["-crf", "22", "-preset", "slow", "-movflags", "+faststart"],
    )
    writer.send(None)
    with VideoFrameGeneration(VideoFrameGeneration.Mode.MEDIUM) as generator:
        generator.input_width = width
        generator.input_height = height
        generator.load()
        previous = to_gpu(enhanced[0])
        for index, original in enumerate(originals):
            writer.send(split_frame(original, enhanced[index]).tobytes())
            if index + 1 == len(originals):
                break
            current = to_gpu(enhanced[index + 1])
            middle = to_cpu(cp.from_dlpack(generator.run(previous, current).image))
            writer.send(split_frame(original, middle).tobytes())
            previous = current
    writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera o video de demonstracao do README.")
    parser.add_argument("--source", type=Path, help="clipe a 30 fps (padrao: entrevista da NASA, dominio publico)")
    args = parser.parse_args()
    originals = center_on_face(read_frames(args.source or nasa_clip()))
    write_video(originals, enhance(originals))
    ffmpeg("-i", str(VIDEO), "-t", str(PREVIEW_SECONDS), "-vf", "fps=30,scale=640:-2",
           "-c:v", "libwebp_anim", "-q:v", "70", "-loop", "0", str(PREVIEW))
    for path in (VIDEO, PREVIEW):
        print(f"{path.relative_to(ROOT)} {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
