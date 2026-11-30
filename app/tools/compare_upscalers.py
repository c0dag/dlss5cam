"""Renders the same degraded 360p clip through several real-time upscalers and builds comparison grids.

Techniques: plain bicubic, libplacebo EWA Lanczos, AMD FSR 1, NVIDIA NIS and FSRCNNX shaders
(mpv/Magpie style, through the FFmpeg libplacebo filter), the SPAN LiveAction 2x model, Real-ESRGAN
x4plus as an offline quality reference, and this project's RTX VSR / DLSS 5 chains.
Downloaded inputs (hash-checked) live in test/compare; the grids go to docs/compare. Needs the optional
RTX extras, imageio-ffmpeg, and an FFmpeg on PATH built with libplacebo and Vulkan (e.g. the gyan.dev
full build).
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "app" / "tools")]

import dlss5cam  # noqa: E402
import make_demo_video  # noqa: E402

COMPARE = ROOT / "test" / "compare"
SOURCE = make_demo_video.SOURCES / f"webcam_{make_demo_video.CLIP_START_SECONDS}s.mp4"
RENDERS = COMPARE / "out"
SHOTS = ROOT / "docs" / "compare"
REALESRGAN_ZIP = Path("realesrgan/realesrgan-ncnn-vulkan-20220424-windows.zip")
ASSETS = [
    (Path("shaders/FSR.glsl"),
     "https://gist.githubusercontent.com/agyild/82219c545228d70c5604f865ce0b0ce5/raw/FSR.glsl",
     "56d8597fc6b7bf6d13f8c3b2bdf1cdc43b06175d51746aab44cf1dca16929b9e"),
    (Path("shaders/NVScaler.glsl"),
     "https://gist.githubusercontent.com/agyild/7e8951915b2bf24526a9343d951db214/raw/NVScaler.glsl",
     "cd897c1f1cce62dbb62a145a8398f781f94cc2421306cbb0005b075e9c385c78"),
    (Path("shaders/FSRCNNX_x2_8-0-4-1.glsl"),
     "https://github.com/igv/FSRCNN-TensorFlow/releases/download/1.1/FSRCNNX_x2_8-0-4-1.glsl",
     "e800dbc5c1c95185cc82216c597724533ff5f2880179f256eef600f03e8dc2ae"),
    (Path("span/2xLiveActionV1_SPAN.onnx"),
     "https://github.com/jcj83429/upscaling/raw/f73a3a02874360ec6ced18f8bdd8e43b5d7bba57/2xLiveActionV1_SPAN/2xLiveActionV1_SPAN_490000.onnx",
     "bfa72f3c6347076aed140d0836cee30c27ea434c047beeaf9466469483836ecc"),
    (REALESRGAN_ZIP,
     "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip",
     "abc02804e17982a3be33675e4d471e91ea374e65b70167abc09e31acb412802d"),
]
OUTPUT_SIZE = (1920, 1080)
TILE = (480, 360)
GRID_COLUMNS = 4
OURS_COLOR = (0, 150, 96)
OTHERS_COLOR = (60, 60, 60)
SHADERS = {"fsr": "FSR.glsl", "nis": "NVScaler.glsl", "fsrcnnx": "FSRCNNX_x2_8-0-4-1.glsl"}


def fetch_assets() -> None:
    for relative, url, expected in ASSETS:
        target = COMPARE / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, target)
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            target.unlink()
            raise SystemExit(f"{relative}: sha256 {actual} difere de {expected}")
    app = COMPARE / "realesrgan" / "app"
    if not app.exists():
        with zipfile.ZipFile(COMPARE / REALESRGAN_ZIP) as archive:
            archive.extractall(app)


def check_placebo() -> None:
    ffmpeg = shutil.which("ffmpeg")
    filters = subprocess.run([ffmpeg, "-hide_banner", "-filters"], capture_output=True, text=True).stdout if ffmpeg else ""
    if "libplacebo" not in filters:
        raise SystemExit("Precisa de um FFmpeg no PATH com libplacebo e Vulkan (por exemplo, o full build do gyan.dev)")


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


def write_video(path: Path, frames, fps: float, size: tuple[int, int] = OUTPUT_SIZE) -> None:
    writer = imageio_ffmpeg.write_frames(str(path), size, fps=fps, codec="libx264", pix_fmt_in="bgr24",
                                         macro_block_size=1, output_params=["-crf", "12", "-preset", "veryfast"])
    writer.send(None)
    for frame in frames:
        writer.send(np.ascontiguousarray(frame).tobytes())
    writer.close()


def timed(frames: list[np.ndarray], step) -> tuple[list[np.ndarray], float]:
    outputs, samples = [], []
    for frame in frames:
        started = time.perf_counter()
        outputs.append(step(frame))
        samples.append((time.perf_counter() - started) * 1000)
    return outputs, float(np.median(samples[3:]))


def placebo(output: Path, upscaler: str, shader: str | None) -> float:
    ffmpeg = shutil.which("ffmpeg")
    options = f"w={OUTPUT_SIZE[0]}:h={OUTPUT_SIZE[1]}:upscaler={upscaler}"
    if shader:
        options += f":custom_shader_path={shader}"
    started = time.perf_counter()
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-init_hw_device", "vulkan=vk", "-filter_hw_device", "vk",
                    "-i", str(SOURCE), "-vf", f"hwupload,libplacebo={options},hwdownload,format=yuv420p",
                    "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-y", str(output)],
                   check=True, cwd=COMPARE / "shaders")
    return time.perf_counter() - started


def span_upscale(frames: list[np.ndarray]) -> tuple[list[np.ndarray], float]:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(str(COMPARE / "span" / "2xLiveActionV1_SPAN.onnx"), options,
                                   providers=["DmlExecutionProvider", "CPUExecutionProvider"])
    name = session.get_inputs()[0].name

    def step(frame: np.ndarray) -> np.ndarray:
        tensor = np.ascontiguousarray(frame[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        output = session.run(None, {name: tensor})[0][0]
        image = (np.clip(output.transpose(1, 2, 0), 0, 1)[:, :, ::-1] * 255.0 + 0.5).astype(np.uint8)
        return cv2.resize(image, OUTPUT_SIZE, interpolation=cv2.INTER_LANCZOS4)

    return timed(frames, step)


def realesrgan(frames: list[np.ndarray]) -> tuple[list[np.ndarray], float]:
    work = COMPARE / "realesrgan" / "frames"
    source, target = work / "in", work / "out"
    for folder in (source, target):
        folder.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        cv2.imwrite(str(source / f"{index:04d}.png"), frame)
    app = COMPARE / "realesrgan" / "app"
    started = time.perf_counter()
    subprocess.run([str(app / "realesrgan-ncnn-vulkan.exe"), "-i", str(source), "-o", str(target),
                    "-n", "realesrgan-x4plus", "-s", "4", "-m", str(app / "models"), "-f", "png"],
                   check=True, capture_output=True)
    per_frame = (time.perf_counter() - started) * 1000 / len(frames)
    outputs = [cv2.resize(cv2.imread(str(target / f"{index:04d}.png")), OUTPUT_SIZE, interpolation=cv2.INTER_AREA)
               for index in range(len(frames))]
    return outputs, per_frame


def our_chains(frames: list[np.ndarray]) -> dict[str, tuple[list[np.ndarray], float]]:
    args = argparse.Namespace(cpu=False, fidelity=0.7, temporal=0.3, max_faces=2, nr_quality=False,
                              output=OUTPUT_SIZE, vsr_quality="ULTRA")
    pipeline = dlss5cam.Pipeline(args, asynchronous=False)
    effects = pipeline.video_effects()
    look = dlss5cam.State(intensity=1.0)
    denoise = dlss5cam.Cleanup.DENOISE

    def neural(frame: np.ndarray) -> np.ndarray:
        return pipeline.render_neural(frame, look)[0]

    chains = {
        "vsr": lambda frame: effects.upscale(frame, OUTPUT_SIZE),
        "vsr_denoise": lambda frame: effects.upscale(effects.cleanup(frame, denoise), OUTPUT_SIZE),
        "dlss_vsr": lambda frame: effects.upscale(neural(frame), OUTPUT_SIZE),
        "vsr_dlss": lambda frame: neural(effects.upscale(frame, OUTPUT_SIZE)),
        "denoise_vsr_dlss": lambda frame: neural(effects.upscale(effects.cleanup(frame, denoise), OUTPUT_SIZE)),
    }
    try:
        return {key: timed(frames, step) for key, step in chains.items()}
    finally:
        pipeline.close()


TECHNIQUES = [
    ("original", "ORIGINAL 360P (BICUBIC)", False),
    ("ewa", "EWA LANCZOS (MPV)", False),
    ("fsr", "AMD FSR 1", False),
    ("nis", "NVIDIA NIS", False),
    ("fsrcnnx", "FSRCNNX", False),
    ("span", "SPAN LIVEACTION 2X", False),
    ("realesrgan", "REAL-ESRGAN X4PLUS", False),
    ("vsr", "RTX VSR", True),
    ("vsr_denoise", "DENOISE + RTX VSR", True),
    ("dlss_vsr", "DLSS 5 > VSR (OLD ORDER)", True),
    ("vsr_dlss", "VSR > DLSS 5", True),
    ("denoise_vsr_dlss", "DENOISE > VSR > DLSS 5", True),
]


def render_all(frames: list[np.ndarray], fps: float) -> dict[str, str]:
    RENDERS.mkdir(parents=True, exist_ok=True)
    costs: dict[str, str] = {}
    outputs, cost = timed(frames, lambda frame: cv2.resize(frame, OUTPUT_SIZE, interpolation=cv2.INTER_CUBIC))
    write_video(RENDERS / "original.mp4", outputs, fps)
    costs["original"] = f"{cost:.1f} ms"

    baseline = placebo(RENDERS / "baseline.mp4", "bilinear", None)
    for key, shader in [("ewa", None), *SHADERS.items()]:
        elapsed = placebo(RENDERS / f"{key}.mp4", "ewa_lanczos" if shader else "ewa_lanczossharp", shader)
        costs[key] = f"~{max(elapsed - baseline, 0) * 1000 / len(frames):.1f} ms (shader)"

    for key, (outputs, cost) in {"span": span_upscale(frames), **our_chains(frames)}.items():
        write_video(RENDERS / f"{key}.mp4", outputs, fps)
        costs[key] = f"{cost:.1f} ms"
    outputs, cost = realesrgan(frames)
    write_video(RENDERS / "realesrgan.mp4", outputs, fps)
    costs["realesrgan"] = f"{cost:.0f} ms (offline)"
    (RENDERS / "costs.json").write_text(json.dumps(costs, indent=2))
    return costs


def label(tile: np.ndarray, title: str, cost: str, ours: bool) -> np.ndarray:
    labeled = tile.copy()
    bar_height = 44
    overlay = labeled.copy()
    cv2.rectangle(overlay, (0, tile.shape[0] - bar_height), (tile.shape[1], tile.shape[0]),
                  OURS_COLOR if ours else OTHERS_COLOR, cv2.FILLED)
    cv2.addWeighted(overlay, 0.85, labeled, 0.15, 0, labeled)
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(labeled, title, (8, tile.shape[0] - 25), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(labeled, cost, (8, tile.shape[0] - 8), font, 0.45, (225, 225, 225), 1, cv2.LINE_AA)
    return labeled


def build_grids(costs: dict[str, str], fps: float) -> None:
    SHOTS.mkdir(parents=True, exist_ok=True)
    captures = {key: cv2.VideoCapture(str(RENDERS / f"{key}.mp4")) for key, _, _ in TECHNIQUES}
    first = captures["vsr"].read()[1]
    captures["vsr"].set(cv2.CAP_PROP_POS_FRAMES, 0)
    faces = dlss5cam.FaceDetector().detect(first)
    center = faces[0].center if faces else np.array(OUTPUT_SIZE) / 2
    x = int(np.clip(center[0] - TILE[0] / 2, 0, OUTPUT_SIZE[0] - TILE[0]))
    y = int(np.clip(center[1] - TILE[1] * 0.5, 0, OUTPUT_SIZE[1] - TILE[1]))
    rows = len(TECHNIQUES) // GRID_COLUMNS
    crop_size = (TILE[0] * GRID_COLUMNS, TILE[1] * rows)
    full_tile = (TILE[0], TILE[0] * 9 // 16)
    full_size = (full_tile[0] * GRID_COLUMNS, full_tile[1] * rows)
    crop_writer = imageio_ffmpeg.write_frames(str(SHOTS / "grid-crop.mp4"), crop_size, fps=fps, codec="libx264",
                                              pix_fmt_in="bgr24", macro_block_size=1, output_params=["-crf", "20", "-preset", "slow", "-movflags", "+faststart"])
    full_writer = imageio_ffmpeg.write_frames(str(SHOTS / "grid-full.mp4"), full_size, fps=fps, codec="libx264",
                                              pix_fmt_in="bgr24", macro_block_size=1, output_params=["-crf", "20", "-preset", "slow", "-movflags", "+faststart"])
    crop_writer.send(None)
    full_writer.send(None)
    index = 0
    while True:
        frames = {key: capture.read()[1] for key, capture in captures.items()}
        if any(frame is None for frame in frames.values()):
            break
        crops, fulls = [], []
        for key, title, ours in TECHNIQUES:
            frame = frames[key]
            crops.append(label(frame[y : y + TILE[1], x : x + TILE[0]], title, costs[key], ours))
            fulls.append(label(cv2.resize(frame, full_tile, interpolation=cv2.INTER_AREA), title, costs[key], ours))
        crop_grid = np.vstack([np.hstack(crops[row * GRID_COLUMNS : (row + 1) * GRID_COLUMNS]) for row in range(rows)])
        full_grid = np.vstack([np.hstack(fulls[row * GRID_COLUMNS : (row + 1) * GRID_COLUMNS]) for row in range(rows)])
        crop_writer.send(crop_grid.tobytes())
        full_writer.send(full_grid.tobytes())
        if index == 96:
            cv2.imwrite(str(SHOTS / "grid-crop.jpg"), crop_grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(str(SHOTS / "grid-full.jpg"), full_grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
        index += 1
    crop_writer.close()
    full_writer.close()
    for capture in captures.values():
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara upscalers em tempo real no mesmo clipe.")
    parser.add_argument("--grids-only", action="store_true", help="reaproveita os renders de test/compare/out")
    args = parser.parse_args()
    make_demo_video.webcam_clip(make_demo_video.CLIP_START_SECONDS)
    frames, fps = read_frames(SOURCE)
    if args.grids_only:
        costs = json.loads((RENDERS / "costs.json").read_text())
    else:
        fetch_assets()
        check_placebo()
        costs = render_all(frames, fps)
    for key, title, _ in TECHNIQUES:
        print(f"{title:28s} {costs[key]}")
    build_grids(costs, fps)
    print(f"grids in {SHOTS}")


if __name__ == "__main__":
    main()
