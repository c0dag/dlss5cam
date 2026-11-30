"""Turns a portrait into a soft, dim, noisy 1280x720 frame that looks like a cheap webcam."""

import sys

import cv2
import numpy as np

FRAME_WIDTH, FRAME_HEIGHT = 1280, 720


def main(source: str, target: str) -> None:
    portrait = cv2.resize(cv2.imread(source), (FRAME_HEIGHT, FRAME_HEIGHT), interpolation=cv2.INTER_CUBIC)
    frame = cv2.GaussianBlur(cv2.resize(portrait, (FRAME_WIDTH, FRAME_HEIGHT)), (0, 0), 25)
    left = (FRAME_WIDTH - FRAME_HEIGHT) // 2
    frame[:, left : left + FRAME_HEIGHT] = portrait
    soft = cv2.resize(
        cv2.resize(frame, (FRAME_WIDTH // 2, FRAME_HEIGHT // 2), interpolation=cv2.INTER_AREA),
        (FRAME_WIDTH, FRAME_HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )
    noisy = soft.astype(np.float32) * 0.82 + np.random.default_rng(7).normal(0, 5, soft.shape)
    _, jpeg = cv2.imencode(".jpg", np.clip(noisy, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 55])
    cv2.imwrite(target, cv2.imdecode(jpeg, cv2.IMREAD_COLOR))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
