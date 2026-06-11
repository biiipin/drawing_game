# import cv2 as cv
# import time
# import yaml
# import numpy as np
# import random

# from labels import labels
# from game_state import GameState
# from clip_predictor import ClipPredictor
# from hand_gesture_handler import HandGestureHandler
# from ui_renderer import UIRenderer
# from module import HandDetector
# from score_client import post_score


# import pygame
# pygame.mixer.init()

# def normalize(text):
#     return text.lower().strip()

# def get_subject(text):
#     return text.lower().strip().split()[-1]


# def main():

#     # ---------------- CONFIG ---------------- #
#     with open("config.yaml", "r") as f:
#         cfg = yaml.safe_load(f)

#     cam_w = cfg["camera"]["width"]
#     cam_h = cfg["camera"]["height"]

#     # ---------------- CAMERA ---------------- #
#     cap = cv.VideoCapture(0)
#     cap.set(3, cam_w)
#     cap.set(4, cam_h)

#     # ---------------- INIT ---------------- #
#     detector = HandDetector(
#         maxHands=cfg["hand_detector"]["max_hands"],
#         detectionConfidence=cfg["hand_detector"]["detection_confidence"],
#         trackingConfidence=cfg["hand_detector"]["tracking_confidence"]
#     )

#     state = GameState()
#     state.reset_canvas(cam_w, cam_h)

#     # cv.namedWindow("Draw Guess Game", cv.WINDOW_NORMAL)
#     # cv.setWindowProperty("Draw Guess Game", cv.WND_PROP_FULLSCREEN, cv.WINDOW_FULLSCREEN)



#     # ClipPredictor only needs the answer strings
#     predictor = ClipPredictor([l["answer"] for l in labels])
#     gesture = HandGestureHandler(cfg)
#     ui = UIRenderer(cfg)


#     # Pick first riddle
#     chosen = random.choice(labels)
#     state.current_riddle = chosen["riddle"]
#     state.current_prompt = chosen["answer"]
#     ui.reset_sounds()

#     last_prediction_time = 0
#     last_time = time.time()
#     fps = 0

#     # ---------------- LOOP ---------------- #
#     while True:
#         success, frame = cap.read()
#         if not success:
#             break

#         frame = cv.flip(frame, 1)

#         now = time.time()
#         fps = 1 / max(1e-5, (now - last_time))
#         last_time = now

#         # ---------------- HAND DETECTION ---------------- #
#         frame = detector.findHands(frame)
#         allHands = detector.findPositions(frame)

#         gesture.process(frame, allHands, state, now)

#         for handID, lmList in enumerate(allHands):
#             if len(lmList) != 21:
#                 continue

#             fingers = detector.fingersUp(lmList, handID)

#             frame = gesture.apply_gesture(
#                 frame,
#                 lmList,
#                 fingers,
#                 handID,
#                 state,
#                 now
#             )

#         # ---------------- MERGE CANVAS ---------------- #
#         frame = cv.addWeighted(frame, 1, state.canvas, 1, 0)

#         # ---------------- CLIP PREDICTION ---------------- #
#         if now - last_prediction_time > cfg["timing"]["prediction_interval"]:
#             predictor.try_predict(state.canvas.copy())
#             last_prediction_time = now

#         pred, conf = predictor.get_result()
#         drawn_pixels = cv.countNonZero(cv.cvtColor(state.canvas, cv.COLOR_BGR2GRAY))


#         if pred is not None and conf is not None and drawn_pixels >= cfg["drawing"]["draw_pixel_min"]:
#             state.prediction = pred
#             state.prediction_conf = float(conf)
#         else:
#             state.prediction="Nothing"
#             state.prediction_conf=0.0

#         # ---------------- WIN CHECK ---------------- #
#         prompt = normalize(state.current_prompt)
#         match   = get_subject(state.current_prompt) == get_subject(state.prediction)
#         conf_ok = state.prediction_conf >= float(cfg["game"]["target_confidence"])

#         print("PROMPT:", prompt)
#         print("PRED:", state.prediction)
#         print("CONF:", state.prediction_conf)
#         print("MATCH:", match)
#         print("CONF_OK:", conf_ok)

#         if not state.game_completed and match and conf_ok:
#             state.game_completed = True
#             state.completion_time = time.time() - state.start_time
#             post_score("Player1", state.completion_time)

#         # ---------------- TIMER ---------------- #
#         remaining = state.remaining_time(cfg["timing"]["game_time_limit"])

#         # ---------------- UI ---------------- #
#         frame = ui.draw_hud(frame, state, fps, remaining)
#         frame = ui.draw_hold_indicators(frame, state, now)
#         ui.maybe_play_tick(remaining)

#         # ---------------- WIN SCREEN ---------------- #
#         if state.game_completed:
#             ui.show_success_screen(state.completion_time, state.current_prompt)

#             state.game_completed = False
#             chosen = random.choice(labels)
#             state.current_riddle = chosen["riddle"]
#             state.current_prompt = chosen["answer"]
#             state.start_time = time.time()
#             state.reset_canvas(cam_w, cam_h)
#             predictor.reset()
#             ui.reset_sounds()

#             continue

#         # ---------------- SHOW ---------------- #
#         cv.imshow("Draw Guess Game", frame)

#         key = cv.waitKey(1) & 0xFF
#         if key == ord("q"):
#             break

#         # ---------------- TIMEOUT ---------------- #
#         if remaining <= 0:
#             ui.show_timeout_screen(state.current_prompt, state.current_riddle)

#             chosen = random.choice(labels)
#             state.current_riddle = chosen["riddle"]
#             state.current_prompt = chosen["answer"]
#             state.start_time = time.time()
#             state.reset_canvas(cam_w, cam_h)
#             predictor.reset()
#             ui.reset_sounds()


# if __name__ == "__main__":
#     main()

import cv2 as cv
import time
import requests
import yaml
import numpy as np
import random
import json

from labels import labels
from game_state import GameState
from clip_predictor import ClipPredictor
from hand_gesture_handler import HandGestureHandler
from ui_renderer import UIRenderer
from module import HandDetector
from score_client import post_score

import pygame

# ---------------- AUDIO INIT ---------------- #
try:
    pygame.mixer.init()
except:
    print("Warning: Audio system failed to initialize")


# ---------------- HELPERS ---------------- #
def normalize(text):
    return text.lower().strip()


def get_subject(text):
    return text.lower().strip().split()[-1]


def get_player_name():
    try:
        with open("current_player.json", "r") as f:
            name = json.load(f).get("name", "").strip()
            return name if name else "Anonymous"
    except:
        return "Anonymous"


def main():

    # ---------------- CONFIG ---------------- #
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    cam_w = cfg.get("camera", {}).get("width", 1280)
    cam_h = cfg.get("camera", {}).get("height", 720)

    cap = cv.VideoCapture(0, cv.CAP_DSHOW)

    cap.set(cv.CAP_PROP_FRAME_WIDTH, cam_w)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, cam_h)

    if not cap.isOpened():
        print("ERROR: Cannot open camera")
        return

    cv.namedWindow("Draw Guess Game", cv.WINDOW_NORMAL)
    cv.setWindowProperty("Draw Guess Game", cv.WND_PROP_FULLSCREEN, cv.WINDOW_FULLSCREEN)

    detector = HandDetector(
        maxHands=cfg["hand_detector"]["max_hands"],
        detectionConfidence=cfg["hand_detector"]["detection_confidence"],
        trackingConfidence=cfg["hand_detector"]["tracking_confidence"]
    )

    state = GameState()
    state.reset_canvas(cam_w, cam_h)

    predictor = ClipPredictor([l["answer"] for l in labels])
    gesture = HandGestureHandler(cfg)
    ui = UIRenderer(cfg)

    chosen = random.choice(labels)
    state.current_riddle = chosen["riddle"]
    state.current_prompt = chosen["answer"]
    state.start_time = time.time()

    last_prediction_time = 0
    last_time = time.time()

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv.flip(frame, 1)

            now = time.time()
            fps = 1 / max(1e-5, (now - last_time))
            last_time = now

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

            frame = cv.addWeighted(frame, 1, state.canvas, 1, 0)

            if now - last_prediction_time > cfg["timing"]["prediction_interval"]:
                predictor.try_predict(state.canvas.copy())
                last_prediction_time = now

            pred, conf = predictor.get_result()

            drawn_pixels = cv.countNonZero(
                cv.cvtColor(state.canvas, cv.COLOR_BGR2GRAY)
            )

            if pred is not None and conf is not None and drawn_pixels >= cfg["drawing"]["draw_pixel_min"]:
                state.prediction = pred
                state.prediction_conf = float(conf)
            else:
                state.prediction = "Nothing"
                state.prediction_conf = 0.0

            match = get_subject(state.current_prompt) == get_subject(state.prediction)
            conf_ok = state.prediction_conf >= float(cfg["game"]["target_confidence"])

            if not state.game_completed and match and conf_ok:
                state.game_completed = True
                state.completion_time = time.time() - state.start_time
                post_score(get_player_name(), state.completion_time)

            remaining = state.remaining_time(cfg["timing"]["game_time_limit"])

            frame = ui.draw_hud(frame, state, fps, remaining)
            frame = ui.draw_hold_indicators(frame, state, now)
            ui.maybe_play_tick(remaining)

            if state.game_completed:
                ui.show_success_screen(state.completion_time, state.current_prompt)
                time.sleep(2)
                break

                # state.game_completed = False

                # chosen = random.choice(labels)
                # state.current_riddle = chosen["riddle"]
                # state.current_prompt = chosen["answer"]

                # state.start_time = time.time()
                # state.reset_canvas(cam_w, cam_h)

                # predictor.reset()
                # ui.reset_sounds()


                # continue

            cv.imshow("Draw Guess Game", frame)

            key = cv.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if remaining <= 0:
                ui.show_timeout_screen(state.current_prompt, state.current_riddle)
                time.sleep(2)
                break
                # chosen = random.choice(labels)
                # state.current_riddle = chosen["riddle"]
                # state.current_prompt = chosen["answer"]

                # state.start_time = time.time()
                # state.reset_canvas(cam_w, cam_h)

                # predictor.reset()
                # ui.reset_sounds()

    finally:
        cap.release()
        cv.destroyAllWindows()

if __name__ == "__main__":
    main()