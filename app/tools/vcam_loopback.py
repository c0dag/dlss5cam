"""Starts dlss5cam headless on a test source, reads the OBS Virtual Camera back and saves the last frame."""

import subprocess
import sys
import time

import cv2
from pygrabber.dshow_graph import FilterGraph


def main(app: str, source: str, seconds: float, snapshot: str) -> None:
    process = subprocess.Popen(
        [sys.executable, "-I", "-u", app, "--source", source, "--no-preview"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        time.sleep(8)
        capture = cv2.VideoCapture(FilterGraph().get_input_devices().index("OBS Virtual Camera"), cv2.CAP_DSHOW)
        frames, last, started = 0, None, time.perf_counter()
        while time.perf_counter() - started < seconds:
            ok, frame = capture.read()
            if ok:
                frames, last = frames + 1, frame
        elapsed = time.perf_counter() - started
        capture.release()
        print(f"[loopback] {frames} frames em {elapsed:.1f} s ({frames / elapsed:.1f} fps), shape {getattr(last, 'shape', None)}")
        if last is not None:
            cv2.imwrite(snapshot, last)
    finally:
        process.terminate()
        output, _ = process.communicate(timeout=15)
        print(output.strip())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4])
