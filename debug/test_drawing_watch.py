#!/usr/bin/env python3
"""
The look while the arm draws (Dec 21 2026): sheet crop, cue wording, and
optionally a few chained calls against the running llama-server.

    python debug/test_drawing_watch.py                    # offline checks
    python debug/test_drawing_watch.py frame.jpg --live 4 # 4 chained calls on a frame taken mid-drawing
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from drawing.sheet_crop import watch_crop


def _synthetic(sheet: bool) -> np.ndarray:
    frame = np.full((720, 1280, 3), 70, np.uint8)
    if sheet:
        frame[540:720, 260:850] = 235
    return frame


def offline() -> None:
    crop = watch_crop(_synthetic(True))
    assert crop is not None, "a sheet low in the frame is found"
    assert crop.shape[0] < 720 * 0.5 and crop.shape[1] < 1280 * 0.6, f"the crop is the sheet, not the room: {crop.shape}"
    assert (crop > 200).mean() > 0.5, "most of the crop is paper"
    assert watch_crop(_synthetic(False)) is None, "no sheet in view means no look"
    print("offline checks pass")


def live(path: str, n: int) -> None:
    from captioner.prompts import get_monologue_system_prompt
    from config import config as cfg
    from utils.image_tokens import sized_jpeg
    from utils.inference import query_model
    from utils.state_manager import state_manager

    state_manager.current_drawing_phase = "executing"  # as it is while the arm draws: no pen-parked line
    frame = cv2.imread(path)
    crop = watch_crop(frame)
    assert crop is not None, "no sheet found in this frame"
    out = os.path.splitext(path)[0] + "_watchcrop.jpg"
    cv2.imwrite(out, crop)
    print("crop", crop.shape, "->", out)
    image = sized_jpeg(cv2.imencode(".jpg", crop)[1].tobytes(), 1024)
    system = get_monologue_system_prompt("observational")
    cues = [
        "Your arm is drawing. It has just started. The picture shows the paper below you and your hand on it. Your hand covers some of the marks. You set out to draw: Two figures viewed from behind.",
        "Your arm is drawing. It has been drawing for a few minutes. About a third of its lines are on the paper. The picture shows the paper below you and your hand on it. Your hand covers some of the marks.",
        "Your arm is drawing. It has been drawing for about seven minutes. About two thirds of its lines are on the paper. The picture shows the paper below you and your hand on it. Your hand covers some of the marks.",
        "Your arm is drawing. It has been drawing for about ten minutes. The drawing is nearly finished. The picture shows the paper below you and your hand on it. Your hand covers some of the marks.",
    ]
    history = []
    for i in range(n):
        cue = cues[min(i, len(cues) - 1)]
        text = query_model(
            prompt=cue,
            model=cfg.MODEL_NAME,
            image=image,
            system_prompt=system,
            timeout=90,
            options={
                "temperature": cfg.CAPTION_TEMP,
                "top_p": cfg.CAPTION_TOP_P,
                "min_p": cfg.CAPTION_MIN_P,
                "num_predict": 80,
                "repeat_penalty": cfg.CAPTION_REPEAT_PENALTY,
                "dry_multiplier": 0.85,
                "dry_base": 1.75,
                "dry_allowed_length": 3,
                "dry_penalty_last_n": cfg.CAPTION_DRY_LAST_N,
            },
            prompt_type="drawing_watch_test",
            history=list(history),
        )
        print(f"\n[{i + 1}] {cue}\n    -> {text}")
        history.append(text or "")


if __name__ == "__main__":
    offline()
    if "--live" in sys.argv:
        live(sys.argv[1], int(sys.argv[sys.argv.index("--live") + 1]))
