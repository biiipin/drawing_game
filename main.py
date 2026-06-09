import cv2 as cv
import time
import yaml
import numpy as np
import random

from labels import labels
from game_state import GameState
from clip_predictor import ClipPredictor
from hand_gesture_handler import HandGestureHandler
from ui_renderer import UIRenderer
from module import HandDetector


def normalize(text):
    return text.lower().strip()

def get_subject(text):
    return text.lower().strip().split()[-1]


def main():

    # ---------------- CONFIG ---------------- #
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    cam_w = cfg["camera"]["width"]
    cam_h = cfg["camera"]["height"]

    # ---------------- CAMERA ---------------- #
    cap = cv.VideoCapture(0)
    cap.set(3, cam_w)
    cap.set(4, cam_h)

    # ---------------- INIT ---------------- #
    detector = HandDetector(
        maxHands=cfg["hand_detector"]["max_hands"],
        detectionConfidence=cfg["hand_detector"]["detection_confidence"],
        trackingConfidence=cfg["hand_detector"]["tracking_confidence"]
    )

    state = GameState()
    state.reset_canvas(cam_w, cam_h)
    state.current_prompt = random.choice(labels)

    predictor = ClipPredictor(labels)
    gesture = HandGestureHandler(cfg)
    ui = UIRenderer(cfg)

    last_prediction_time = 0
    last_time = time.time()
    fps = 0

    # ---------------- LOOP ---------------- #
    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv.flip(frame, 1)

        now = time.time()
        fps = 1 / max(1e-5, (now - last_time))
        last_time = now

        # ---------------- HAND DETECTION ---------------- #
        frame = detector.findHands(frame)
        allHands = detector.findPositions(frame)

        gesture.process(frame, allHands, state, now)

        for handID, lmList in enumerate(allHands):
            if len(lmList) != 21:
                continue

            fingers = detector.fingersUp(lmList, handID)

            frame = gesture.apply_gesture(
                frame,
                lmList,
                fingers,
                handID,
                state,
                now
            )

        # ---------------- MERGE CANVAS ---------------- #
        frame = cv.addWeighted(frame, 1, state.canvas, 1, 0)

        # ---------------- CLIP PREDICTION ---------------- #
        if now - last_prediction_time > cfg["timing"]["prediction_interval"]:
            predictor.try_predict(state.canvas.copy())
            last_prediction_time = now

        pred, conf = predictor.get_result()

        if pred is not None and conf is not None:
            state.prediction = pred
            state.prediction_conf = float(conf)

        # ---------------- WIN CHECK ---------------- #
        prompt = normalize(state.current_prompt)
        match = get_subject(state.current_prompt) == get_subject(state.prediction)
        conf_ok = state.prediction_conf >= float(cfg["game"]["target_confidence"])


        print("PROMPT:", prompt)
        print("PRED:", pred)
        print("CONF:", conf)
        print("MATCH:", match)
        print("CONF_OK:", conf_ok)

        if not state.game_completed and match and conf_ok:
            print("WIN DETECTED")

            state.game_completed = True
            state.completion_time = time.time() - state.start_time

        # ---------------- TIMER ---------------- #
        remaining = state.remaining_time(cfg["timing"]["game_time_limit"])

        # ---------------- UI ---------------- #
        frame = ui.draw_hud(frame, state, fps, remaining)
        frame = ui.draw_hold_indicators(frame, state, now)

        # ---------------- WIN SCREEN ---------------- #
        if state.game_completed:
            ui.show_success_screen(state.completion_time)

            state.game_completed = False
            state.current_prompt = random.choice(labels)
            state.start_time = time.time()
            state.reset_canvas(cam_w, cam_h)
            predictor.reset()
            state.prediction = "Nothing"
            state.prediction_conf = 0.0
            

        # ---------------- SHOW ---------------- #
        cv.imshow("Draw Guess Game", frame)

        key = cv.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        # ---------------- TIMEOUT ---------------- #
        if remaining <= 0:
            ui.show_timeout_screen(state.current_prompt)

            state.current_prompt = random.choice(labels)
            state.start_time = time.time()
            state.reset_canvas(cam_w, cam_h)
            predictor.reset()
            state.prediction = "Nothing"
            state.prediction_conf = 0.0
            continue

if __name__ == "__main__":
    main()