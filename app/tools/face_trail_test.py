"""Runs the face mode at real-time pace on a talking clip and shows the old paste next to the residual transfer.

The face model runs asynchronously exactly as in the live app. Run A pastes the model's output as it is
(v1 behaviour: a face from a few frames ago, so it trails behind expressions). Run B adds only the model's
residual to the live crop. The output is a three-panel video cropped around the face.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "app" / "tools")]

import dlss5cam  # noqa: E402
import make_demo_video  # noqa: E402

CLIP = ROOT / "test" / "src" / "nasa" / "behnken_600s_30fps.mp4"
OUTPUT = ROOT / "shots" / "face-trails.mp4"
PANEL = (560, 630)


def stale_paste(current: np.ndarray, source: np.ndarray, residual: np.ndarray) -> np.ndarray:
    return np.clip(source.astype(np.float32) + residual, 0, 255).astype(np.uint8)


def run_live(frames: list[np.ndarray], fps: float, enhancer: dlss5cam.Enhancer) -> list[np.ndarray]:
    args = argparse.Namespace(cpu=False, fidelity=0.7, temporal=0.3, max_faces=1, nr_quality=False,
                              output=None, vsr_quality="ULTRA")
    pipeline = dlss5cam.Pipeline(args, asynchronous=True)
    state = dlss5cam.State(enhancer=enhancer)
    pipeline.enhancer(enhancer)
    outputs = []
    started = time.perf_counter()
    try:
        for index, frame in enumerate(frames):
            wait = started + index / fps - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            outputs.append(pipeline.process(frame, state)[0])
    finally:
        pipeline.close()
    return outputs


def panel(frame: np.ndarray, center: np.ndarray, text: str, color: tuple[int, int, int]) -> np.ndarray:
    x = int(np.clip(center[0] - PANEL[0] / 2, 0, frame.shape[1] - PANEL[0]))
    y = int(np.clip(center[1] - PANEL[1] * 0.45, 0, frame.shape[0] - PANEL[1]))
    tile = frame[y : y + PANEL[1], x : x + PANEL[0]].copy()
    dlss5cam.draw_badge(tile, text, 10, color)
    return tile


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara o rosto colado (v1) com a transferencia de detalhe.")
    parser.add_argument("--source", type=Path, default=CLIP)
    parser.add_argument("--enhancer", choices=["gpen", "gpen256", "codeformer"], default="gpen")
    args = parser.parse_args()
    frames, fps = make_demo_video.read_frames(args.source)
    enhancer = dlss5cam.Enhancer(args.enhancer)
    live_detail = dlss5cam.apply_detail
    dlss5cam.apply_detail = stale_paste
    pasted = run_live(frames, fps, enhancer)
    dlss5cam.apply_detail = live_detail
    detailed = run_live(frames, fps, enhancer)

    center = dlss5cam.FaceDetector().detect(frames[0])[0].center
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    size = (PANEL[0] * 3, PANEL[1])
    writer = imageio_ffmpeg.write_frames(str(OUTPUT), size, fps=fps, codec="libx264", pix_fmt_in="bgr24",
                                         macro_block_size=1, output_params=["-crf", "18"])
    writer.send(None)
    for index, (original, old, new) in enumerate(zip(frames, pasted, detailed)):
        row = np.hstack([
            panel(original, center, "ORIGINAL", dlss5cam.BADGE_GRAY),
            panel(old, center, "ANTES: ROSTO COLADO", (40, 40, 200)),
            panel(new, center, "AGORA: SO O DETALHE", dlss5cam.NVIDIA_GREEN),
        ])
        writer.send(row.tobytes())
        if index == len(frames) // 2:
            cv2.imwrite(str(OUTPUT.with_suffix(".png")), row)
    writer.close()
    print(f"{OUTPUT} ({len(frames)} quadros a {fps:.2f} fps)")


if __name__ == "__main__":
    main()
