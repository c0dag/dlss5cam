"""Builds docs/demo.mp4 and docs/images/demo-preview.webp for the README.

A cinematic clip is first degraded into a cheap webcam stream (360p, noisy, heavily compressed,
24 fps). The app pipeline then runs on it frame by frame: RTX denoise, DLSS 5, RTX Video Super
Resolution to 1080p and RTX Video Frame Generation to 48 fps. The result is a split view against
the degraded input. Needs the optional extras (requirements-vfx.txt) plus imageio-ffmpeg.
Footage: Tears of Steel, (CC) Blender Foundation | mango.blender.org, CC BY 3.0.
"""

import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "app"))

import dlss5cam  # noqa: E402

TEARS_OF_STEEL = "https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov"
SOURCES = ROOT / "test" / "src" / "tos"
MOVIE = SOURCES / "tears_of_steel_720p.mov"
CLIP_START_SECONDS = 239
CLIP_SECONDS = 9
WEBCAM_FILTER = "crop=950:534,scale=640:360:flags=area,noise=alls=10:allf=t"
OUTPUT_SIZE = (1920, 1080)
INTENSITY = 1.0
PREVIEW_SECONDS = 5
VIDEO = ROOT / "docs" / "demo.mp4"
PREVIEW = ROOT / "docs" / "images" / "demo-preview.webp"


def ffmpeg(*arguments: str) -> None:
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", *arguments, "-y"], check=True)


def movie() -> Path:
    if not MOVIE.exists():
        MOVIE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TEARS_OF_STEEL, MOVIE)
    return MOVIE


def webcam_clip(start: float) -> Path:
    clip = SOURCES / f"webcam_{int(start)}s.mp4"
    if not clip.exists():
        ffmpeg("-ss", str(start), "-i", str(movie()), "-t", str(CLIP_SECONDS), "-an", "-vf", WEBCAM_FILTER,
               "-c:v", "libx264", "-crf", "30", "-preset", "fast", "-pix_fmt", "yuv420p", str(clip))
    return clip


def read_frames(path: Path) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = []
    ok, frame = capture.read()
    while ok:
        frames.append(frame)
        ok, frame = capture.read()
    capture.release()
    return frames, fps


def split_frame(original: np.ndarray, enhanced: np.ndarray, left: str, right: str) -> np.ndarray:
    output = enhanced.copy()
    half = output.shape[1] // 2
    margin = max(8, output.shape[1] // 80)
    output[:, :half] = cv2.resize(original, OUTPUT_SIZE, interpolation=cv2.INTER_CUBIC)[:, :half]
    cv2.line(output, (half, 0), (half, output.shape[0]), (255, 255, 255), 2, cv2.LINE_AA)
    dlss5cam.draw_badge(output, left, margin, dlss5cam.BADGE_GRAY)
    dlss5cam.draw_badge(output, right, half + margin, dlss5cam.NVIDIA_GREEN)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera o video de demonstracao do README.")
    parser.add_argument("--source", type=Path, help="clipe de entrada (padrao: Tears of Steel degradado)")
    args = parser.parse_args()
    frames, fps = read_frames(args.source or webcam_clip(CLIP_START_SECONDS))
    height = frames[0].shape[0]
    left = f"ORIGINAL {height}P {fps:.0f} FPS"
    right = f"VSR {OUTPUT_SIZE[1]}P + DLSS 5 + FG {2 * fps:.0f} FPS"

    pipeline_args = argparse.Namespace(cpu=False, fidelity=0.7, temporal=0.3, max_faces=2, nr_quality=False,
                                       output=OUTPUT_SIZE, vsr_quality="ULTRA")
    pipeline = dlss5cam.Pipeline(pipeline_args, asynchronous=False)
    state = dlss5cam.State(intensity=INTENSITY, cleanup=dlss5cam.Cleanup.DENOISE, upscale=True, frame_generation=True)
    VIDEO.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(VIDEO), OUTPUT_SIZE, fps=2 * fps, codec="libx264", pix_fmt_in="bgr24", macro_block_size=1,
        output_params=["-crf", "20", "-preset", "slow", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        previous = frames[0]
        for frame in frames:
            processed, _ = pipeline.process(frame, state)
            middle = pipeline.interpolate(processed, state)
            if middle is not None:
                writer.send(split_frame(previous, middle, left, right).tobytes())
            writer.send(split_frame(frame, processed, left, right).tobytes())
            previous = frame
    finally:
        writer.close()
        pipeline.close()

    ffmpeg("-i", str(VIDEO), "-t", str(PREVIEW_SECONDS), "-vf", "fps=24,scale=720:-2",
           "-c:v", "libwebp_anim", "-q:v", "70", "-loop", "0", str(PREVIEW))
    for path in (VIDEO, PREVIEW):
        print(f"{path.relative_to(ROOT)} {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
