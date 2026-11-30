"""Times raw session.run for each enhancer model on the given providers."""

import sys
import time

import numpy as np
import onnxruntime as ort


def time_model(path: str, providers: list[str], runs: int = 30) -> str:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(path, options, providers=providers)
    feeds = {"input": np.random.default_rng(0).uniform(-1, 1, (1, 3, 512, 512)).astype(np.float32)}
    if any(item.name == "weight" for item in session.get_inputs()):
        feeds["weight"] = np.array(0.7, dtype=np.float64)
    for _ in range(3):
        session.run(["output"], feeds)
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        session.run(["output"], feeds)
        samples.append((time.perf_counter() - started) * 1000)
    return f"{path.split('/')[-1]:32s} {session.get_providers()[0]:24s} median {np.median(samples):6.1f} ms  min {min(samples):6.1f} ms"


if __name__ == "__main__":
    provider = sys.argv[1]
    for model in sys.argv[2:]:
        print(time_model(model, [provider, "CPUExecutionProvider"]))
