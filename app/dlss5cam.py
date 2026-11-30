"""DLSS 5 style webcam filter.

Default mode: webcam -> DLSS 5 neural rendering on the whole frame, through the slim Veyra fork in
native/ -> OBS Virtual Camera. Legacy modes: YuNet face detection -> GPEN-BFR-512 or
CodeFormer face enhancement (ONNX on DirectML) -> "neural light" grade.
"""

import argparse
import ctypes
import enum
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
SHOTS_DIR = ROOT / "shots"
YUNET_MODEL = MODELS_DIR / "yunet" / "face_detection_yunet_2023mar.onnx"
CROP_SIZE = 512
FFHQ_TEMPLATE = CROP_SIZE * np.array(
    [
        [0.37691676, 0.46864664],
        [0.62285697, 0.46912813],
        [0.50123859, 0.61331904],
        [0.39308822, 0.72541100],
        [0.61150205, 0.72490465],
    ],
    dtype=np.float32,
)
NATIVE_DIR = ROOT / "native"
NR_LIBRARY = NATIVE_DIR / "build" / "veyra_cam_nr.dll"
NR_RUNTIME_DIR = NATIVE_DIR / "runtime" / "experimental"
NR_PROJECT_ID = b"3f6d2c1e-8b4a-4f7e-9c2d-5a1b7e9f0c43"
NR_STYLES = 3
EXCLUDED_CAMERAS = ("obs virtual camera", "snap camera")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
WINDOW_TITLE = "DLSS 5 Cam"
NVIDIA_GREEN = (0, 185, 118)
BADGE_GRAY = (70, 70, 70)


class Enhancer(enum.Enum):
    DLSS5 = "dlss5"
    GPEN = "gpen"
    CODEFORMER = "codeformer"


ENHANCER_LABELS: dict[Enhancer, str] = {
    Enhancer.DLSS5: "DLSS 5",
    Enhancer.GPEN: "GPEN",
    Enhancer.CODEFORMER: "CODEFORMER",
}


ENHANCER_MODELS = {
    Enhancer.GPEN: MODELS_DIR / "gpen_bfr_512" / "gpen_bfr_512.onnx",
    Enhancer.CODEFORMER: MODELS_DIR / "codeformer" / "codeformer.onnx",
}


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.015, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.value: np.ndarray | None = None
        self.speed: np.ndarray | None = None
        self.time = 0.0

    @staticmethod
    def _alpha(dt: float, cutoff):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, value: np.ndarray, now: float) -> np.ndarray:
        if self.value is None:
            self.value, self.speed, self.time = value, np.zeros_like(value), now
            return value
        dt = max(now - self.time, 1e-3)
        speed_alpha = self._alpha(dt, self.d_cutoff)
        self.speed = speed_alpha * (value - self.value) / dt + (1.0 - speed_alpha) * self.speed
        alpha = self._alpha(dt, self.min_cutoff + self.beta * np.abs(self.speed))
        self.value = alpha * value + (1.0 - alpha) * self.value
        self.time = now
        return self.value


@dataclass
class Track:
    smoother: OneEuroFilter
    center: np.ndarray
    last_seen: float
    enhanced: np.ndarray | None = None


@dataclass
class Face:
    box: np.ndarray
    landmarks: np.ndarray
    track: Track | None = None

    @property
    def center(self) -> np.ndarray:
        return self.box[:2] + self.box[2:4] / 2

    @property
    def width(self) -> float:
        return float(self.box[2])


@dataclass
class State:
    enabled: bool = True
    split: bool = False
    label: bool = False
    hud: bool = True
    strength: float = 0.8
    intensity: float = 1.0
    style: int = 0
    enhancer: Enhancer = Enhancer.DLSS5


def ffhq_order(points: np.ndarray) -> np.ndarray:
    eyes = points[:2][np.argsort(points[:2, 0])]
    mouth = points[3:5][np.argsort(points[3:5, 0])]
    return np.vstack([eyes, points[2:3], mouth]).astype(np.float32)


class FaceDetector:
    def __init__(self, max_width: int = 480):
        self.max_width = max_width
        self.detector = cv2.FaceDetectorYN.create(str(YUNET_MODEL), "", (320, 320), 0.6, 0.3, 20)
        self.input_size = (0, 0)

    def detect(self, frame: np.ndarray) -> list[Face]:
        height, width = frame.shape[:2]
        scale = min(1.0, self.max_width / width)
        small = frame if scale == 1.0 else cv2.resize(
            frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
        )
        size = (small.shape[1], small.shape[0])
        if size != self.input_size:
            self.detector.setInputSize(size)
            self.input_size = size
        _, rows = self.detector.detect(small)
        if rows is None:
            return []
        faces = [Face(row[:4] / scale, ffhq_order(row[4:14].reshape(5, 2) / scale)) for row in rows]
        return sorted(faces, key=lambda face: face.width, reverse=True)


class FaceTracker:
    def __init__(self, forget_after: float = 0.5):
        self.forget_after = forget_after
        self.tracks: list[Track] = []

    def update(self, faces: list[Face], now: float) -> list[Face]:
        available = list(self.tracks)
        matched = []
        for face in faces:
            track = self._closest(available, face)
            if track is None:
                track = Track(OneEuroFilter(), face.center, now)
            else:
                available.remove(track)
            face.landmarks = track.smoother(face.landmarks, now).astype(np.float32)
            track.center, track.last_seen = face.center, now
            face.track = track
            matched.append(track)
        self.tracks = matched + [track for track in available if now - track.last_seen < self.forget_after]
        return faces

    @staticmethod
    def _closest(tracks: list[Track], face: Face) -> Track | None:
        if not tracks:
            return None
        distances = [float(np.linalg.norm(track.center - face.center)) for track in tracks]
        best = int(np.argmin(distances))
        return tracks[best] if distances[best] < 0.6 * face.width else None


class FaceEnhancer:
    def __init__(self, kind: Enhancer, providers: list[str], fidelity: float):
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(ENHANCER_MODELS[kind]), options, providers=providers)
        self.extra_inputs = {"weight": np.array(fidelity, dtype=np.float64)} if kind is Enhancer.CODEFORMER else {}

    @property
    def provider(self) -> str:
        return self.session.get_providers()[0]

    def run(self, crop: np.ndarray) -> np.ndarray:
        tensor = np.ascontiguousarray((crop[:, :, ::-1].astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None])
        output = self.session.run(["output"], {"input": tensor, **self.extra_inputs})[0][0]
        output = (np.clip(output, -1.0, 1.0).transpose(1, 2, 0) + 1.0) * 127.5
        return (output[:, :, ::-1] + 0.5).astype(np.uint8)


def box_mask(size: int, blur: float) -> np.ndarray:
    blur_amount = int(size * 0.5 * blur)
    border = max(blur_amount // 2, 1)
    mask = np.ones((size, size), np.float32)
    mask[:border, :] = 0
    mask[-border:, :] = 0
    mask[:, :border] = 0
    mask[:, -border:] = 0
    return cv2.GaussianBlur(mask, (0, 0), blur_amount * 0.25)


def paste_back(frame: np.ndarray, crop: np.ndarray, mask: np.ndarray, matrix: np.ndarray, amount: float) -> None:
    inverse = cv2.invertAffineTransform(matrix)
    corners = np.array([[[0, 0], [CROP_SIZE, 0], [CROP_SIZE, CROP_SIZE], [0, CROP_SIZE]]], np.float32)
    corners = cv2.transform(corners, inverse)[0]
    height, width = frame.shape[:2]
    x0, y0 = np.maximum(np.floor(corners.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(corners.max(axis=0)).astype(int), [width, height])
    if x1 <= x0 or y1 <= y0:
        return
    inverse[:, 2] -= (x0, y0)
    size = (int(x1 - x0), int(y1 - y0))
    alpha = (cv2.warpAffine(mask, inverse, size) * amount)[:, :, None]
    patch = cv2.warpAffine(crop, inverse, size, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    region = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (patch * alpha + region * (1.0 - alpha) + 0.5).astype(np.uint8)


class NeuralLight:
    def __init__(self):
        self.key: np.ndarray | None = None
        self.grid: tuple[np.ndarray, np.ndarray] | None = None
        self.luts: dict[float, np.ndarray] = {}

    def apply(self, frame: np.ndarray, faces: list[Face], strength: float) -> np.ndarray:
        height, width = frame.shape[:2]
        full_size = (width, height)
        low_size = (max(width // 4, 1), max(height // 4, 1))
        target = self._key_target(faces, width, height)
        self.key = target if self.key is None else 0.85 * self.key + 0.15 * target

        small = cv2.resize(frame, low_size, interpolation=cv2.INTER_AREA)
        base = cv2.resize(cv2.GaussianBlur(small, (0, 0), 4), full_size, interpolation=cv2.INTER_LINEAR)
        clarity = 0.6 * strength
        image = cv2.addWeighted(frame, 1.0 + clarity, base, -clarity, 0)

        light = self._light_map(low_size, full_size, strength)
        light3 = cv2.merge([light, light, light])
        gain = cv2.resize(cv2.convertScaleAbs(light3, alpha=128.0), full_size, interpolation=cv2.INTER_LINEAR)
        image = cv2.multiply(image, gain, scale=1.0 / 128.0)

        lit = small.astype(np.float32) * (light3 * (1.0 / 255.0))
        glow = cv2.GaussianBlur(cv2.threshold(lit - 0.72, 0, 0, cv2.THRESH_TOZERO)[1], (0, 0), 6)
        glow = cv2.convertScaleAbs(glow, alpha=255.0 * 0.7 * strength)
        image = cv2.add(image, cv2.resize(glow, full_size, interpolation=cv2.INTER_LINEAR))

        graded = cv2.LUT(image, self._lut(strength))
        gray = cv2.cvtColor(cv2.cvtColor(graded, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        saturation = 1.0 + 0.2 * strength
        return cv2.addWeighted(graded, saturation, gray, 1.0 - saturation, 0)

    @staticmethod
    def _key_target(faces: list[Face], width: int, height: int) -> np.ndarray:
        if not faces:
            return np.array([width / 2, height * 0.42, height * 0.3], np.float32)
        center_x, center_y = faces[0].center
        return np.array([center_x, center_y, faces[0].width], np.float32)

    def _light_map(self, low_size: tuple[int, int], full_size: tuple[int, int], strength: float) -> np.ndarray:
        grid_width, grid_height = low_size
        if self.grid is None or self.grid[0].shape != (grid_height, grid_width):
            ys, xs = np.mgrid[0:grid_height, 0:grid_width].astype(np.float32)
            self.grid = (xs * (full_size[0] / grid_width), ys * (full_size[1] / grid_height))
        xs, ys = self.grid
        center_x, center_y, size = self.key
        light_x, light_y = center_x - 0.25 * size, center_y - 0.35 * size
        sigma = 1.4 * size
        key = np.exp(-((xs - light_x) ** 2 + (ys - light_y) ** 2) / (2.0 * sigma * sigma))
        return ((1.0 - 0.28 * strength) + (0.40 * strength) * key).astype(np.float32)

    def _lut(self, strength: float) -> np.ndarray:
        key = round(strength, 2)
        if key not in self.luts:
            x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
            contrast = x + (x * x * (3.0 - 2.0 * x) - x) * (0.5 * strength)
            shadows = 4.0 * x * (1.0 - x) ** 2
            highlights = 4.0 * x * x * (1.0 - x)
            blue = contrast + strength * (0.05 * shadows - 0.04 * highlights)
            green = contrast + strength * 0.01 * shadows
            red = contrast + strength * (0.05 * highlights - 0.03 * shadows)
            lut = np.stack([blue, green, red], axis=-1).reshape(256, 1, 3)
            self.luts[key] = np.clip(lut * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return self.luts[key]


class NrParams(ctypes.Structure):
    _fields_ = [
        ("style", ctypes.c_int32),
        ("intensity", ctypes.c_float),
        ("tone", ctypes.c_float),
        ("structure", ctypes.c_float),
        ("skin", ctypes.c_float),
        ("auto_mask", ctypes.c_int32),
    ]


class NeuralRendering:
    """Whole-frame DLSS 5 neural rendering through the slim Veyra fork in native/."""

    def __init__(self, width: int, height: int, quality_model: bool):
        if not NR_LIBRARY.exists():
            raise RuntimeError(f"Compile o modulo nativo antes: {NATIVE_DIR / 'build.cmd'}")
        if not (NR_RUNTIME_DIR / "nr-ampere" / "nvngx_dlssnr.dll").exists():
            raise RuntimeError(f"Falta o runtime do DLSS 5 em {NR_RUNTIME_DIR / 'nr-ampere'} (veja o README)")
        self.size = (width, height)
        self.library = ctypes.CDLL(str(NR_LIBRARY))
        self.library.vcn_create.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_char_p, ctypes.c_int,
        ]
        self.library.vcn_process.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(NrParams), ctypes.c_int]
        self.library.vcn_last_error.restype = ctypes.c_char_p
        if not self.library.vcn_create(width, height, str(NR_RUNTIME_DIR), NR_PROJECT_ID, 0 if quality_model else 1):
            raise RuntimeError(f"DLSS 5 nao iniciou: {self.library.vcn_last_error().decode()}")
        self.output = np.empty((height, width, 4), np.uint8)

    def run(self, frame: np.ndarray, intensity: float, style: int) -> np.ndarray:
        rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
        params = NrParams(style, intensity, 1.0, 1.0, -1.0, 0)
        if not self.library.vcn_process(rgba.ctypes.data, self.output.ctypes.data, ctypes.byref(params), 1):
            raise RuntimeError(f"DLSS 5 falhou: {self.library.vcn_last_error().decode()}")
        return cv2.cvtColor(self.output, cv2.COLOR_RGBA2BGR)

    def close(self) -> None:
        self.library.vcn_destroy()


class EnhanceWorker(threading.Thread):
    """Runs the face model off the video thread; the newest crop per face wins, older ones are dropped."""

    def __init__(self, pipeline: "Pipeline"):
        super().__init__(daemon=True)
        self.pipeline = pipeline
        self.condition = threading.Condition()
        self.pending: dict[int, tuple[Track, np.ndarray, Enhancer]] = {}
        self.running = True
        self.last_ms = 0.0
        self.runs = 0

    def submit(self, track: Track, crop: np.ndarray, kind: Enhancer) -> None:
        with self.condition:
            self.pending[id(track)] = (track, crop, kind)
            self.condition.notify()

    def run(self) -> None:
        while self.running:
            with self.condition:
                self.condition.wait_for(lambda: self.pending or not self.running, timeout=0.5)
                jobs = list(self.pending.values())
                self.pending.clear()
            for track, crop, kind in jobs:
                started = time.perf_counter()
                track.enhanced = self.pipeline.enhance(track, crop, kind)
                self.last_ms = (time.perf_counter() - started) * 1000
                self.runs += 1

    def stop(self) -> None:
        with self.condition:
            self.running = False
            self.condition.notify()
        self.join(timeout=2.0)


class Pipeline:
    def __init__(self, args: argparse.Namespace, asynchronous: bool):
        self.providers = ["CPUExecutionProvider"] if args.cpu else ["DmlExecutionProvider", "CPUExecutionProvider"]
        self.fidelity = args.fidelity
        self.temporal = args.temporal
        self.max_faces = args.max_faces
        self.nr_quality = args.nr_quality
        self.neural: NeuralRendering | None = None
        self.detector = FaceDetector()
        self.tracker = FaceTracker()
        self.light = NeuralLight()
        self.mask = box_mask(CROP_SIZE, 0.3)
        self.enhancers: dict[Enhancer, FaceEnhancer] = {}
        self.enhancers_lock = threading.Lock()
        self.worker = EnhanceWorker(self) if asynchronous else None
        if self.worker is not None:
            self.worker.start()

    def enhancer(self, kind: Enhancer) -> FaceEnhancer:
        with self.enhancers_lock:
            if kind not in self.enhancers:
                self.enhancers[kind] = FaceEnhancer(kind, self.providers, self.fidelity)
            return self.enhancers[kind]

    def enhance(self, track: Track, crop: np.ndarray, kind: Enhancer) -> np.ndarray:
        enhanced = self.enhancer(kind).run(crop)
        if track.enhanced is not None and self.temporal > 0:
            enhanced = cv2.addWeighted(enhanced, 1.0 - self.temporal, track.enhanced, self.temporal, 0)
        return enhanced

    @property
    def model_ms(self) -> float:
        return self.worker.last_ms if self.worker is not None else 0.0

    @property
    def model_runs(self) -> int:
        return self.worker.runs if self.worker is not None else 0

    def close(self) -> None:
        if self.worker is not None:
            self.worker.stop()
        if self.neural is not None:
            self.neural.close()

    def render_neural(self, frame: np.ndarray, state: State) -> tuple[np.ndarray, dict[str, float]]:
        height, width = frame.shape[:2]
        if self.neural is None or self.neural.size != (width, height):
            if self.neural is not None:
                self.neural.close()
            self.neural = NeuralRendering(width, height, self.nr_quality)
        started = time.perf_counter()
        result = self.neural.run(frame, state.intensity, state.style)
        return result, {"nr": (time.perf_counter() - started) * 1000}

    def process(self, frame: np.ndarray, state: State) -> tuple[np.ndarray, dict[str, float]]:
        if not state.enabled or state.strength <= 0:
            return frame, {}
        if state.enhancer is Enhancer.DLSS5:
            return self.render_neural(frame, state)
        started = time.perf_counter()
        faces = self.tracker.update(self.detector.detect(frame)[: self.max_faces], started)
        detected = time.perf_counter()
        result = frame.copy()
        amount = state.strength**0.5
        for face in faces:
            matrix, _ = cv2.estimateAffinePartial2D(
                face.landmarks, FFHQ_TEMPLATE, method=cv2.RANSAC, ransacReprojThreshold=100
            )
            if matrix is None:
                continue
            crop = cv2.warpAffine(
                frame, matrix, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            if self.worker is None:
                face.track.enhanced = self.enhance(face.track, crop, state.enhancer)
            else:
                self.worker.submit(face.track, crop, state.enhancer)
            if face.track.enhanced is not None:
                paste_back(result, face.track.enhanced, self.mask, matrix, amount)
        enhanced_at = time.perf_counter()
        result = self.light.apply(result, faces, state.strength)
        finished = time.perf_counter()
        return result, {
            "detect": (detected - started) * 1000,
            "face": (enhanced_at - detected) * 1000,
            "light": (finished - enhanced_at) * 1000,
            "faces": len(faces),
        }


def list_cameras() -> list[str]:
    from pygrabber.dshow_graph import FilterGraph

    return FilterGraph().get_input_devices()


def pick_camera(hint: str | None) -> tuple[int, str]:
    devices = list_cameras()
    for index, name in enumerate(devices):
        lowered = name.lower()
        if hint and hint.lower() in lowered:
            return index, name
        if not hint and not any(excluded in lowered for excluded in EXCLUDED_CAMERAS):
            return index, name
    raise SystemExit(f"Nenhuma webcam encontrada. Dispositivos: {devices}")


class FrameSource(threading.Thread):
    def __init__(self, args: argparse.Namespace):
        super().__init__(daemon=True)
        self.condition = threading.Condition()
        self.frame: np.ndarray | None = None
        self.sequence = 0
        self.running = True
        self.image: np.ndarray | None = None
        self.capture: cv2.VideoCapture | None = None
        self.interval = 0.0
        self.max_size: tuple[int, int] | None = None
        if args.source and Path(args.source).suffix.lower() in IMAGE_SUFFIXES:
            self.image = cv2.imread(args.source)
            if self.image is None:
                raise SystemExit(f"Nao consegui abrir {args.source}")
            self.name = Path(args.source).name
            self.interval = 1.0 / args.fps
            return
        if args.source:
            self.capture = cv2.VideoCapture(args.source)
            self.name = Path(args.source).name
            self.interval = 1.0 / (self.capture.get(cv2.CAP_PROP_FPS) or args.fps)
        else:
            index, self.name = pick_camera(args.camera)
            self.capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.size[0])
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.size[1])
            self.capture.set(cv2.CAP_PROP_FPS, args.fps)
            self.max_size = args.size
        if not self.capture.isOpened():
            raise SystemExit(f"Nao consegui abrir {self.name}")
        if self.max_size:
            native = (round(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)), round(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            if native != self.max_size:
                # Iriun only offers the resolution picked in its PC app and ignores the request.
                print(f"[fonte] {self.name} entrega {native[0]}x{native[1]}; reduzindo para caber em "
                      f"{self.max_size[0]}x{self.max_size[1]}")

    def run(self) -> None:
        next_time = time.perf_counter()
        while self.running:
            frame = self._read()
            if frame is None:
                time.sleep(0.02)
                continue
            if self.interval:
                now = time.perf_counter()
                next_time = max(next_time + self.interval, now - self.interval)
                time.sleep(max(0.0, next_time - now))
            with self.condition:
                self.frame = frame
                self.sequence += 1
                self.condition.notify_all()

    def _read(self) -> np.ndarray | None:
        if self.image is not None:
            return self.image.copy()
        ok, frame = self.capture.read()
        if ok:
            return self._fit(frame)
        if self.interval:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return None

    def _fit(self, frame: np.ndarray) -> np.ndarray:
        if self.max_size is None:
            return frame
        height, width = frame.shape[:2]
        scale = min(self.max_size[0] / width, self.max_size[1] / height)
        if scale >= 1.0:
            return frame
        return cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)

    def wait_next(self, after: int, timeout: float = 2.0) -> tuple[int, np.ndarray | None]:
        with self.condition:
            self.condition.wait_for(lambda: self.sequence > after, timeout)
            return self.sequence, self.frame

    def stop(self) -> None:
        self.running = False
        self.join(timeout=1.0)
        if self.capture is not None:
            self.capture.release()


def open_virtual_camera(width: int, height: int, fps: float):
    import pyvirtualcam

    try:
        camera = pyvirtualcam.Camera(width, height, fps, fmt=pyvirtualcam.PixelFormat.BGR, backend="obs")
    except RuntimeError as error:
        print(f"[vcam] nao iniciou: {error}")
        return None
    print(f"[vcam] enviando para '{camera.device}' ({width}x{height} @ {fps:g} fps)")
    return camera


def draw_badge(image: np.ndarray, text: str, x: int, color: tuple[int, int, int]) -> None:
    scale = image.shape[0] / 900
    thickness = max(1, round(image.shape[0] / 400))
    (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)
    pad = max(4, round(text_height * 0.6))
    y = pad * 2
    cv2.rectangle(image, (x, y), (x + text_width + 2 * pad, y + text_height + 2 * pad), color, cv2.FILLED)
    cv2.putText(
        image, text, (x + pad, y + pad + text_height), cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255),
        thickness, cv2.LINE_AA,
    )


def compose(original: np.ndarray, processed: np.ndarray, state: State) -> np.ndarray:
    if not state.split and not state.label:
        return processed
    output = processed.copy()
    margin = max(8, output.shape[1] // 80)
    on = state.enabled and state.strength > 0
    if state.split:
        half = output.shape[1] // 2
        output[:, :half] = original[:, :half]
        cv2.line(output, (half, 0), (half, output.shape[0]), (255, 255, 255), 2, cv2.LINE_AA)
        draw_badge(output, "ORIGINAL", margin, BADGE_GRAY)
        right_label = ENHANCER_LABELS[state.enhancer] if on else "DESLIGADO"
        draw_badge(output, right_label, half + margin, NVIDIA_GREEN if on else BADGE_GRAY)
        return output
    draw_badge(output, "DLSS 5 ON" if on else "DLSS 5 OFF", margin, NVIDIA_GREEN if on else BADGE_GRAY)
    return output


def draw_hud(image: np.ndarray, lines: list[str]) -> None:
    y = image.shape[0] - 12 - 22 * (len(lines) - 1)
    for line in lines:
        cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 22


def side_by_side(original: np.ndarray, processed: np.ndarray) -> np.ndarray:
    before, after = original.copy(), processed.copy()
    draw_badge(before, "DLSS 5 OFF", 12, BADGE_GRAY)
    draw_badge(after, "DLSS 5 ON", 12, NVIDIA_GREEN)
    return np.hstack([before, after])


def save_shot(original: np.ndarray, processed: np.ndarray, path: Path | None = None) -> Path:
    path = path or SHOTS_DIR / time.strftime("dlss5cam-%Y%m%d-%H%M%S.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), side_by_side(original, processed))
    return path


def run_bench(pipeline: Pipeline, frame: np.ndarray, state: State, iterations: int, save: Path | None) -> None:
    pipeline.process(frame, state)
    samples: dict[str, list[float]] = {"total": []}
    for _ in range(iterations):
        started = time.perf_counter()
        processed, timings = pipeline.process(frame, state)
        samples["total"].append((time.perf_counter() - started) * 1000)
        for name, value in timings.items():
            if name != "faces":
                samples.setdefault(name, []).append(value)
    summary = "  ".join(f"{name} {np.median(values):.1f} ms" for name, values in samples.items())
    print(f"[bench] {frame.shape[1]}x{frame.shape[0]} {state.enhancer.value}  {summary}")
    if save:
        print(f"[bench] salvo em {save_shot(frame, processed, save)}")


def adjust_strength(state: State, direction: int) -> None:
    if state.enhancer is Enhancer.DLSS5:
        state.intensity = min(3.0, max(0.25, round(state.intensity + 0.25 * direction, 2)))
        return
    state.strength = min(1.0, max(0.1, round(state.strength + 0.1 * direction, 2)))


def hud_detail(timings: dict[str, float], state: State, pipeline: Pipeline) -> str:
    if not timings:
        return "passthrough"
    if state.enhancer is Enhancer.DLSS5:
        return f"dlss5 {timings['nr']:.1f} ms  intensidade {state.intensity:.2f}  estilo {state.style}"
    return (
        f"{state.enhancer.value} forca {state.strength:.1f}  ia {pipeline.model_ms:.0f} ms  "
        f"luz {timings['light']:.0f} ms  rostos {timings['faces']}"
    )


def handle_key(key: int, state: State, pipeline: Pipeline, original: np.ndarray, processed: np.ndarray) -> bool:
    if key in (ord("q"), 27):
        return False
    if key == ord(" "):
        state.enabled = not state.enabled
    elif key == ord("s"):
        state.split = not state.split
    elif key == ord("l"):
        state.label = not state.label
    elif key == ord("h"):
        state.hud = not state.hud
    elif key == ord("e"):
        kinds = list(Enhancer)
        state.enhancer = kinds[(kinds.index(state.enhancer) + 1) % len(kinds)]
        if state.enhancer in ENHANCER_MODELS:
            pipeline.enhancer(state.enhancer)
    elif key == ord("t"):
        state.style = (state.style + 1) % NR_STYLES
    elif key in (ord("+"), ord("=")):
        adjust_strength(state, 1)
    elif key in (ord("-"), ord("_")):
        adjust_strength(state, -1)
    elif key == ord("p"):
        print(f"[print] {save_shot(original, processed)}")
    return True


def parse_size(text: str) -> tuple[int, int]:
    width, height = text.lower().split("x")
    return int(width), int(height)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filtro estilo DLSS 5 para webcam, saindo na OBS Virtual Camera.")
    parser.add_argument("--camera", help="parte do nome da webcam (padrao: a primeira que nao for virtual)")
    parser.add_argument("--source", help="imagem ou video no lugar da webcam (para testes)")
    parser.add_argument("--size", type=parse_size, default=(1280, 720), help="resolucao pedida a webcam")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--enhancer", choices=[kind.value for kind in Enhancer], default=Enhancer.DLSS5.value)
    parser.add_argument("--strength", type=float, default=0.8, help="gpen/codeformer: 0.1 a 1.0")
    parser.add_argument("--intensity", type=float, default=1.0, help="dlss5: 0.25 a 3.0")
    parser.add_argument("--style", type=int, default=0, choices=range(NR_STYLES), help="dlss5: estilo 0, 1 ou 2")
    parser.add_argument("--nr-quality", action="store_true", help="dlss5: modelo de qualidade (mais lento)")
    parser.add_argument("--fidelity", type=float, default=0.7, help="CodeFormer: 0 = mais IA, 1 = mais fiel")
    parser.add_argument("--temporal", type=float, default=0.3, help="mistura com o rosto anterior (anti-flicker)")
    parser.add_argument("--max-faces", type=int, default=2)
    parser.add_argument("--label", action="store_true", help="comeca com o selo DLSS 5 ON/OFF")
    parser.add_argument("--split", action="store_true", help="comeca com a comparacao antes/depois")
    parser.add_argument("--no-vcam", action="store_true", help="nao envia para a camera virtual")
    parser.add_argument("--no-preview", action="store_true", help="sem janela (Ctrl+C para sair)")
    parser.add_argument("--cpu", action="store_true", help="roda os modelos na CPU")
    parser.add_argument("--list", action="store_true", help="lista as cameras e sai")
    parser.add_argument("--bench", type=int, default=0, help="mede N iteracoes no primeiro frame e sai")
    parser.add_argument("--save", type=Path, help="com --bench: salva antes/depois neste PNG")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list:
        for index, name in enumerate(list_cameras()):
            print(index, name)
        return
    ort.set_default_logger_severity(3)
    state = State(
        strength=min(1.0, max(0.1, args.strength)),
        intensity=min(3.0, max(0.25, args.intensity)),
        style=args.style,
        enhancer=Enhancer(args.enhancer),
        label=args.label,
        split=args.split,
    )
    pipeline = Pipeline(args, asynchronous=not args.bench)
    if state.enhancer in ENHANCER_MODELS:
        print(f"[modelo] {state.enhancer.value} em {pipeline.enhancer(state.enhancer).provider}")
    source = FrameSource(args)
    source.start()
    sequence, frame = source.wait_next(0, timeout=10.0)
    if frame is None:
        source.stop()
        raise SystemExit(f"'{source.name}' nao entregou nenhum frame em 10 s.")
    height, width = frame.shape[:2]
    print(f"[fonte] {source.name} {width}x{height}")
    if args.bench:
        run_bench(pipeline, frame, state, args.bench, args.save)
        source.stop()
        pipeline.close()
        return

    vcam = None if args.no_vcam else open_virtual_camera(width, height, args.fps)
    if not args.no_preview:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_TITLE, min(width, 1280), min(height, 720))
    frame_ms = 1000.0 / args.fps
    last = time.perf_counter()
    stats_started, stats_frames, stats_runs = last, 0, 0
    running = True
    try:
        while running:
            sequence, frame = source.wait_next(sequence)
            if frame is None:
                continue
            processed, timings = pipeline.process(frame, state)
            output = compose(frame, processed, state)
            if vcam is not None:
                vcam.send(output)
            now = time.perf_counter()
            frame_ms = 0.9 * frame_ms + 0.1 * (now - last) * 1000
            last = now
            if args.no_preview:
                stats_frames += 1
                if now - stats_started >= 5.0:
                    elapsed = now - stats_started
                    print(
                        f"[stats] saida {stats_frames / elapsed:.1f} fps | {hud_detail(timings, state, pipeline)} | "
                        f"{(pipeline.model_runs - stats_runs) / elapsed:.1f} rostos/s",
                        flush=True,
                    )
                    stats_started, stats_frames, stats_runs = now, 0, pipeline.model_runs
                continue
            preview = output.copy() if state.hud else output
            if state.hud:
                status = "ON" if state.enabled else "OFF"
                draw_hud(preview, [
                    f"{1000 / frame_ms:.0f} fps  {status}  {hud_detail(timings, state, pipeline)}",
                    f"vcam: {vcam.device if vcam else 'desligada'}",
                    "[espaco] liga/desliga  [s] antes/depois  [l] selo  [e] modelo  [t] estilo  [+/-] forca  "
                    "[p] print  [h] hud  [q] sai",
                ])
            cv2.imshow(WINDOW_TITLE, preview)
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                running = handle_key(key, state, pipeline, frame, processed)
            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                running = False
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()
        pipeline.close()
        if vcam is not None:
            vcam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
