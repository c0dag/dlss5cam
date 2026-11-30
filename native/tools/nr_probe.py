"""Runs the forked DLSS NR pass on one image, times it and saves a side-by-side PNG."""

import ctypes
import sys
import time
from pathlib import Path

import cv2
import numpy as np

FORK = Path(__file__).resolve().parent.parent
PROJECT_ID = b"3f6d2c1e-8b4a-4f7e-9c2d-5a1b7e9f0c43"


class VcnParams(ctypes.Structure):
    _fields_ = [
        ("style", ctypes.c_int32),
        ("intensity", ctypes.c_float),
        ("tone", ctypes.c_float),
        ("structure", ctypes.c_float),
        ("skin", ctypes.c_float),
        ("auto_mask", ctypes.c_int32),
    ]


def main(source: str, target: str, performance: int) -> None:
    library = ctypes.CDLL(str(FORK / "build" / "veyra_cam_nr.dll"))
    library.vcn_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_char_p, ctypes.c_int]
    library.vcn_process.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(VcnParams), ctypes.c_int]
    library.vcn_last_error.restype = ctypes.c_char_p
    frame = cv2.imread(source)
    height, width = frame.shape[:2]
    started = time.perf_counter()
    if not library.vcn_create(width, height, str(FORK / "runtime" / "experimental"), PROJECT_ID, performance):
        raise SystemExit(f"create failed: {library.vcn_last_error().decode()}")
    print(f"create {time.perf_counter() - started:.1f} s")
    rgba = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA))
    output = np.empty_like(rgba)
    params = VcnParams(0, 1.0, 1.0, 1.0, -1.0, 0)
    samples = []
    for _ in range(20):
        begin = time.perf_counter()
        if not library.vcn_process(rgba.ctypes.data, output.ctypes.data, ctypes.byref(params), 1):
            raise SystemExit(f"process failed: {library.vcn_last_error().decode()}")
        samples.append((time.perf_counter() - begin) * 1000)
    print(f"process median {np.median(samples[3:]):.1f} ms (first {samples[0]:.0f} ms)")
    cv2.imwrite(target, np.hstack([frame, cv2.cvtColor(output, cv2.COLOR_RGBA2BGR)]))
    library.vcn_destroy()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
