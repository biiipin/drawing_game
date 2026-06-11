import cv2 as cv
import numpy as np
import math
import time

try:
    import pygame
    PYGAME_AVAILABLE = True
except Exception:
    PYGAME_AVAILABLE = False


class UIRenderer:

    def __init__(self, cfg: dict):
        self.cam_w          = cfg["camera"]["width"]
        self.cam_h          = cfg["camera"]["height"]
        self.game_time_limit = cfg["timing"]["game_time_limit"]
        self.eraser_hold    = cfg["timing"]["eraser_hold_time"]
        self.clear_hold     = cfg["timing"]["clear_hold_time"]
        self.target_conf    = cfg["game"]["target_confidence"]

        # Sound state
        self._tick_played_at = -1
        self._success_played = False
        self._load_sounds(cfg)

    #  SOUNDS

    def _load_sounds(self, cfg):
        self.sound_success = None
        self.sound_tick    = None
        if not PYGAME_AVAILABLE:
            return
        try:
            self.sound_success = pygame.mixer.Sound(cfg["sounds"]["success"])
        except Exception:
             pass
    
        try:
            self.sound_tick = pygame.mixer.Sound(cfg["sounds"]["tick"])
        except Exception:
            pass


    def play_success(self):
        if self.sound_success and not self._success_played:
            self._success_played = True
            self.sound_success.play()

    def maybe_play_tick(self, remaining: float):
        """Play tick once per second during last 10 s."""
        if remaining > 10 or remaining <= 0:
            return
        second_mark = int(remaining)
        if second_mark != self._tick_played_at:
            self._tick_played_at = second_mark
            if self.sound_tick:
                self.sound_tick.play()

    def reset_sounds(self):
        self._tick_played_at = -1
        self._success_played = False

    #  MAIN HUD

    def draw_hud(self, frame, state, fps: float, remaining: float):
        """Draw FPS, timer, prediction box, prompt, mode onto frame."""

        # FPS
        cv.putText(frame, f"FPS: {int(fps)}", (10, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # Timer — pulses red in last 10 s
        timer_color = self._pulse_color(remaining)
        cv.putText(frame, f"Time Left: {int(remaining)}s", (1070, 50),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, timer_color, 2)

        # Prediction box background
        # cv.rectangle(frame, (10, 50), (520, 200), (30, 30, 30), cv.FILLED)

        # Prediction + confidence
        cv.putText(frame, f"Prediction: {state.prediction}", (20, 180),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv.putText(frame, f"Confidence: {state.prediction_conf:.1f}%", (20, 210),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Prompt
        words = state.current_riddle.split()
        mid   = len(words) // 2
        line1 = " ".join(words[:mid])
        line2 = " ".join(words[mid:])

        cv.putText(frame, line1, (500, 50),
                cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv.putText(frame, line2, (500, 80),
                cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        # Mode
        cv.putText(frame, f"Status: {state.mode}", (20, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        return frame

    #  ARC PROGRESS BARS

    def draw_hold_indicators(self, frame, state, now: float):
        """
        Draw a filling arc near the active fingertip when the user is
        holding the eraser-activate or clear gesture.
        """

        # -- Eraser hold arc (top-right area) --
        if state.eraser_start_time is not None and not state.eraser_mode:
            progress = min(1.0, (now - state.eraser_start_time) / self.eraser_hold)
            self._draw_arc(frame, center=(self.cam_w - 80, 100),
                           radius=40, progress=progress,
                           label="ERASER", color=(0, 200, 255))

        # -- Clear hold arc --
        if state.clear_start_time is not None:
            progress = min(1.0, (now - state.clear_start_time) / self.clear_hold)
            self._draw_arc(frame, center=(self.cam_w - 80, self.cam_h - 80),
                           radius=40, progress=progress,
                           label="CLEAR", color=(0, 80, 255))

        return frame

    def _draw_arc(self, frame, center, radius, progress, label, color):
        cx, cy = center
        angle  = int(360 * progress)

        # Background circle
        cv.circle(frame, (cx, cy), radius, (50, 50, 50), 3)

        # Filled arc approximated with polylines
        if angle > 0:
            pts = []
            for deg in range(-90, -90 + angle, 3):
                rad = math.radians(deg)
                pts.append((
                    int(cx + radius * math.cos(rad)),
                    int(cy + radius * math.sin(rad))
                ))
            if pts:
                pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv.polylines(frame, [pts_arr], False, color, 4, cv.LINE_AA)

        # Percentage text
        pct_text = f"{int(progress * 100)}%"
        tw, th   = cv.getTextSize(pct_text, cv.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
        cv.putText(frame, pct_text,
                   (cx - tw // 2, cy + th // 2),
                   cv.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv.LINE_AA)

        # Label below circle
        lw = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
        cv.putText(frame, label,
                   (cx - lw // 2, cy + radius + 18),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv.LINE_AA)

    #  CANVAS THUMBNAIL

    def draw_thumbnail(self, frame, canvas):
        """Paste a small canvas preview in the bottom-left corner."""
        thumb_w, thumb_h = 200, 112
        thumb = cv.resize(canvas, (thumb_w, thumb_h))

        x1, y1 = 10, self.cam_h - thumb_h - 10
        x2, y2 = x1 + thumb_w, y1 + thumb_h

        # Border
        cv.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (200, 200, 200), 2)

        # Blend thumbnail onto frame
        roi = frame[y1:y2, x1:x2]
        blended = cv.addWeighted(roi, 0.3, thumb, 0.7, 0)
        frame[y1:y2, x1:x2] = blended

        cv.putText(frame, "Canvas", (x1, y1 - 6),
                   cv.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        return frame

    #  END SCREENS

    def show_success_screen(self, completion_time: float, prompt: str):
        result = np.zeros((300, 600, 3), dtype=np.uint8)
        cv.putText(result, "YOU WIN!",
                (150, 100), cv.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv.putText(result, f"Time: {completion_time:.2f}s",
                (150, 170), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv.putText(result, f"Answer: {prompt}",
                (80, 240), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv.imshow("Result", result)
        cv.waitKey(5000)

    def show_timeout_screen(self, prompt: str, riddle: str):
        result = np.zeros((300, 700, 3), dtype=np.uint8)
        cv.putText(result, "TIME UP!",
               (180, 80), cv.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv.putText(result, f"Answer: {prompt}",
               (40, 180), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv.imshow("Result", result)
        cv.waitKey(5000)

   
    #  HELPERS
    
    def _pulse_color(self, remaining: float):
        """Return red (pulsing brightness) in last 10 s, else cyan."""
        if remaining > 10:
            return (0, 255, 255)
        # Pulse between dim and bright red ~2 Hz
        pulse = int(abs(math.sin(time.time() * math.pi * 2)) * 155 + 100)
        return (0, 0, pulse)