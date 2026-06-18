import cv2 as cv
import time
from game_state import GameState


class HandGestureHandler:

    def __init__(self, cfg: dict):
        self.brush_thickness  = cfg["drawing"]["brush_thickness"]
        self.eraser_thickness = cfg["drawing"]["eraser_thickness"]
        self.smooth_draw      = cfg["drawing"]["smooth_draw"]
        self.smooth_erase     = cfg["drawing"]["smooth_erase"]
        self.eraser_hold_time = cfg["timing"]["eraser_hold_time"]
        self.clear_hold_time  = cfg["timing"]["clear_hold_time"]
        self.cam_w            = cfg["camera"]["width"]
        self.cam_h            = cfg["camera"]["height"]

    # ------------------------------------------------------------------ #

    def process(self, frame, allHands: list, state: GameState, now: float):
        """
        Mutates `state` in place based on detected hand gestures.
        Returns the (possibly annotated) frame.
        """
        for handID, lmList in enumerate(allHands):

            if len(lmList) != 21:
                continue

            from module import HandDetector   # imported lazily to avoid circular deps
            # fingers resolved by the detector stored outside; passed via lmList
            # We receive fingers from the detector in main.py and pass them here,
            # but to keep the interface clean we call detector.fingersUp inside main.
            # So this method expects a pre-resolved fingers list — see main.py.

        return frame

    # ------------------------------------------------------------------ #

    def apply_gesture(
        self,
        frame,
        lmList: list,
        fingers: list,
        handID: int,
        state: GameState,
        now: float,
    ):
        """
        Apply a single hand's gesture to state.
        Called from main.py per hand, per frame.
        Returns the annotated frame.
        """
        xp, yp = state.prev_points.get(handID, [0, 0])

        x1, y1 = lmList[8][1:]   # index fingertip
        x2, y2 = lmList[12][1:]  # middle fingertip

        # ---- PAUSE: index + middle up --------------------------------- #
        if fingers[1] == 1 and fingers[2] == 1:
            state.mode = "PAUSE"
            state.prev_points[handID]  = [0, 0]
            state.eraser_mode          = False
            state.eraser_start_time    = None
            return frame

        # ---- CLEAR: thumb + pinky only -------------------------------- #
        if fingers[0] == 1 and fingers[4] == 1 and sum(fingers[1:4]) == 0:
            state.mode = "CLEAR"
            if state.clear_start_time is None:
                state.clear_start_time = now
            if now - state.clear_start_time >= self.clear_hold_time:
                state.reset_canvas(self.cam_w, self.cam_h)
                state.eraser_mode       = False
                state.eraser_start_time = None
            return frame

        # Reset clear timer when not holding clear gesture
        state.clear_start_time = None

        # ---- DRAW: index only ---------------------------------------- #
        if fingers[1] == 1 and fingers[2] == 0:
            state.mode              = "DRAW"
            state.eraser_mode       = False
            state.eraser_start_time = None

            cv.circle(frame, (x1, y1), 8, (255, 0, 255), cv.FILLED)

            if xp == 0 and yp == 0:
                xp, yp = x1, y1

            cx = int(xp + (x1 - xp) * self.smooth_draw)
            cy = int(yp + (y1 - yp) * self.smooth_draw)

            cv.line(frame,        (xp, yp), (cx, cy), state.color, self.brush_thickness, cv.LINE_AA)
            cv.line(state.canvas, (xp, yp), (cx, cy), state.color, self.brush_thickness, cv.LINE_AA)

            state.prev_points[handID] = [cx, cy]

        # ---- ERASER: middle + ring + pinky up ------------------------- #
        elif fingers[2] == 1 and fingers[3] == 1 and fingers[4] == 1:
            state.mode = "ERASER"

            if state.eraser_start_time is None:
                state.eraser_start_time = now

            elapsed  = now - state.eraser_start_time
            progress = elapsed / self.eraser_hold_time

            # Once fully activated, lock into eraser mode and hide the bar
            if progress >= 1.0:
                state.eraser_mode       = True
                state.eraser_start_time = None   # reset so bar disappears

            if state.eraser_mode:
                if xp == 0 and yp == 0:
                    xp, yp = x2, y2

                cx = int(xp + (x2 - xp) * self.smooth_erase)
                cy = int(yp + (y2 - yp) * self.smooth_erase)

                cv.circle(frame,        (cx, cy), self.eraser_thickness, (0, 0, 0), cv.FILLED)
                cv.circle(state.canvas, (cx, cy), self.eraser_thickness, (0, 0, 0), cv.FILLED)

                state.prev_points[handID] = [cx, cy]

        else:
            state.prev_points[handID] = [0, 0]
            state.eraser_start_time   = None
            state.eraser_mode         = False

        return frame