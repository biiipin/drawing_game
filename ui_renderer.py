import cv2 as cv
import numpy as np
import math
import time
import re

try:
    import pygame
    PYGAME_AVAILABLE = True
except Exception:
    PYGAME_AVAILABLE = False


class UIRenderer:

    def __init__(self, cfg: dict):
        self.cam_w           = cfg["camera"]["width"]
        self.cam_h           = cfg["camera"]["height"]
        self.game_time_limit = cfg["timing"]["game_time_limit"]
        self.eraser_hold     = cfg["timing"]["eraser_hold_time"]
        self.clear_hold      = cfg["timing"]["clear_hold_time"]
        self.target_conf     = cfg["game"]["target_confidence"]

        self._tick_played_at = -1
        self._success_played = False
        self._load_sounds(cfg)

    # ------------------------------------------------------------------ SOUNDS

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

    # ------------------------------------------------------------------ HELPERS

    def _alpha_rect(self, frame, x1, y1, x2, y2, color, alpha):
        """Draw a filled rectangle blended onto frame."""
        overlay = frame.copy()
        cv.rectangle(overlay, (x1, y1), (x2, y2), color, cv.FILLED)
        cv.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    def _rounded_rect(self, frame, x1, y1, x2, y2, color, alpha, radius=10):
        """Draw a filled rounded rectangle blended onto frame."""
        overlay = frame.copy()
        # Fill body
        cv.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, cv.FILLED)
        cv.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, cv.FILLED)
        # Corners
        for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                       (x1+radius, y2-radius), (x2-radius, y2-radius)]:
            cv.circle(overlay, (cx, cy), radius, color, cv.FILLED)
        cv.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    def _rounded_rect_border(self, frame, x1, y1, x2, y2, color, thickness=1, radius=10):
        """Draw a rounded rectangle outline."""
        cv.line(frame, (x1+radius, y1), (x2-radius, y1), color, thickness)
        cv.line(frame, (x1+radius, y2), (x2-radius, y2), color, thickness)
        cv.line(frame, (x1, y1+radius), (x1, y2-radius), color, thickness)
        cv.line(frame, (x2, y1+radius), (x2, y2-radius), color, thickness)
        cv.ellipse(frame, (x1+radius, y1+radius), (radius, radius), 180, 0, 90, color, thickness)
        cv.ellipse(frame, (x2-radius, y1+radius), (radius, radius), 270, 0, 90, color, thickness)
        cv.ellipse(frame, (x1+radius, y2-radius), (radius, radius),  90, 0, 90, color, thickness)
        cv.ellipse(frame, (x2-radius, y2-radius), (radius, radius),   0, 0, 90, color, thickness)

    def _clean_prediction(self, text: str) -> str:
        """Strip CLIP prefixes like 'a drawing of an', returning bare subject."""
        text = text.lower().strip()
        text = re.sub(
            r'^(a |an )?(drawing|photo|sketch|picture|image|painting|illustration)'
            r'\s+(of\s+)?(a |an |the )?', '', text)
        return text.strip().capitalize()

    def _timer_color(self, remaining: float):
        """Green → amber → red smooth transition. Returns BGR."""
        if remaining > 20:
            return (128, 222, 74)
        if remaining > 10:
            t = (remaining - 10) / 10.0
            return (int(128 + (60  - 128) * (1-t)),
                    int(222 + (146 - 222) * (1-t)),
                    int(74  + (251 - 74)  * (1-t)))
        if remaining > 0:
            t = remaining / 10.0
            return (int(60  + (113 - 60)  * (1-t)),
                    int(146 + (113 - 146) * (1-t)),
                    int(251 + (248 - 251) * (1-t)))
        return (113, 113, 248)

    def _conf_color(self, conf: float):
        """Green ≥ 70 %, amber 40–70 %, red < 40 %. Returns BGR."""
        if conf >= 70:
            return (74, 222, 128)    # green
        if conf >= 40:
            return (60, 146, 251)    # amber
        return (113, 113, 248)       # red

    # ------------------------------------------------------------------ TOP BAR

    def _draw_top_bar(self, frame, state, fps: float, remaining: float):
        """Dark semi-transparent bar: FPS pill | riddle two lines | timer."""

        font       = cv.FONT_HERSHEY_SIMPLEX
        riddle_fs  = 0.7
        riddle_clr = (0,165,255)

        riddle  = state.current_riddle
        eyebrow = "DRAW THIS"

        # Measure eyebrow
        (ew, eh), _ = cv.getTextSize(eyebrow, font, 0.5, 2)

        # -------- FORCE TWO LINE SPLIT --------
        words = riddle.split()

        if len(words) >= 2:
            mid = (len(words) + 1) // 2
            l1 = " ".join(words[:mid])
            l2 = " ".join(words[mid:])
        else:
            l1 = riddle
            l2 = ""

        (l1w, l1h), _ = cv.getTextSize(l1, font, riddle_fs, 2)
        (l2w, l2h), _ = cv.getTextSize(l2, font, riddle_fs, 2)

        bar_h = eh + 8 + l1h + 6 + (l2h if l2 else 0) + 24
        self._bar_h = bar_h

        # -------- BAR BACKGROUND --------
        self._alpha_rect(frame, 0, 0, self.cam_w, bar_h, (10, 14, 26), 0.82)
        cv.line(frame, (0, bar_h), (self.cam_w, bar_h), (40, 45, 60), 1)

        # -------- FPS PILL --------
        fps_text = f"{int(fps)} fps"
        (fw, fh), _ = cv.getTextSize(fps_text, font, 0.42, 1)

        px1, py1 = 12, 14
        px2, py2 = px1 + fw + 16, py1 + fh + 10

        self._rounded_rect(frame, px1, py1, px2, py2, (30, 35, 50), 0.9, radius=6)
        self._rounded_rect_border(frame, px1, py1, px2, py2, (70, 75, 95), 1, radius=6)

        cv.putText(
            frame,
            fps_text,
            (px1 + 8, py2 - 6),
            font,
            0.42,
            (140, 145, 160),
            1,
            cv.LINE_AA
        )

        # -------- EYEBROW --------
        ey = 8 + eh
        cv.putText(
            frame,
            eyebrow,
            (self.cam_w // 2 - ew // 2, ey),
            font,
            0.30,
            (255,200,200),
            1,
            cv.LINE_AA
        )

        # -------- RIDDLE (CENTERED, TWO LINES, BOLD) --------
        ry1 = ey + 8 + l1h

        cv.putText(
            frame,
            l1,
            (self.cam_w // 2 - l1w // 2, ry1),
            font,
            riddle_fs,
            riddle_clr,
            2,
            cv.LINE_AA
        )

        if l2:
            ry2 = ry1 + l2h + 6
            cv.putText(
                frame,
                l2,
                (self.cam_w // 2 - l2w // 2, ry2),
                font,
                riddle_fs,
                riddle_clr,
                2,
                cv.LINE_AA
            )

        # -------- TIMER PILL (RIGHT) --------
        t_color = self._timer_color(remaining)
        t_text  = f"{int(remaining)}s"

        (tw, th), _ = cv.getTextSize(t_text, font, 0.55, 1)

        dot_r = 5
        tx1   = self.cam_w - (dot_r * 2 + 6 + tw) - 24
        ty1   = 14

        dot_cx = tx1 + 8 + dot_r
        dot_cy = ty1 + th // 2 + 5

        cv.circle(frame, (dot_cx, dot_cy), dot_r, t_color, cv.FILLED, cv.LINE_AA)

        cv.putText(
            frame,
            t_text,
            (dot_cx + dot_r + 6, dot_cy + th // 2),
            font,
            0.55,
            t_color,
            1,
            cv.LINE_AA
        )

    # ------------------------------------------------------------------ PREDICTION CARD

    def _draw_prediction_card(self, frame, state):
        """Frosted card just below top bar on the left."""
        font   = cv.FONT_HERSHEY_SIMPLEX
        card_w = 200
        card_h = 90
        card_x = 14
        # Position just below the top bar
        bar_h  = getattr(self, '_bar_h', 52)
        card_y = bar_h + 70

        # Card background + border
        self._rounded_rect(frame, card_x, card_y,
                           card_x + card_w, card_y + card_h,
                           (10, 14, 26), 0.78, radius=10)
        self._rounded_rect_border(frame, card_x, card_y,
                                  card_x + card_w, card_y + card_h,
                                  (55, 60, 80), 1, radius=10)

        # "PREDICTION" eyebrow
        cv.putText(frame, "PREDICTION",
                   (card_x + 12, card_y + 16),
                   font, 0.32, (255,255,255), 1, cv.LINE_AA)

        # Prediction word
        conf        = state.prediction_conf
        color       = self._conf_color(conf)
        display_txt = self._clean_prediction(state.prediction)
        cv.putText(frame, display_txt,
                   (card_x + 12, card_y + 46),
                   font, 0.80, color, 2, cv.LINE_AA)

        # Confidence bar track
        bar_x1 = card_x + 12
        bar_x2 = card_x + card_w - 12
        bar_y  = card_y + card_h - 16
        bar_h2 = 4
        cv.rectangle(frame,
                     (bar_x1, bar_y - bar_h2),
                     (bar_x2, bar_y + bar_h2),
                     (35, 38, 52), cv.FILLED)
        # Fill
        fill_w = int((bar_x2 - bar_x1) * min(conf / 100.0, 1.0))
        if fill_w > 0:
            cv.rectangle(frame,
                         (bar_x1, bar_y - bar_h2),
                         (bar_x1 + fill_w, bar_y + bar_h2),
                         color, cv.FILLED)
        # Percentage label
        pct = f"{conf:.0f}%"
        (pw, ph), _ = cv.getTextSize(pct, font, 0.34, 1)
        cv.putText(frame, pct,
                   (bar_x2 - pw, bar_y - bar_h2 - 4),
                   font, 0.34, (110, 115, 140), 1, cv.LINE_AA)

    # ------------------------------------------------------------------ MODE BADGE

    def _draw_mode_badge(self, frame, state):
        """Rounded pill badge bottom-right."""
        font = cv.FONT_HERSHEY_SIMPLEX
        text = state.mode.lower()

        if "eras" in text:
            bg   = (30, 60, 80)
            fg   = (80, 168, 255)
            bd   = (60, 100, 140)
        elif "draw" in text:
            bg   = (15, 55, 35)
            fg   = (74, 222, 128)
            bd   = (40, 110, 70)
        else:
            bg   = (30, 32, 45)
            fg   = (140, 145, 160)
            bd   = (60, 65, 85)

        (tw, th), _ = cv.getTextSize(text, font, 0.40, 1)
        pad = 10
        bw  = tw + pad * 2
        bh  = th + pad * 2 - 4
        bx  = self.cam_w - bw - 14
        by  = self.cam_h - bh - 14

        self._rounded_rect(frame, bx, by, bx + bw, by + bh, bg, 0.88, radius=8)
        self._rounded_rect_border(frame, bx, by, bx + bw, by + bh, bd, 1, radius=8)
        cv.putText(frame, text,
                   (bx + pad, by + th + pad - 4),
                   font, 0.40, fg, 1, cv.LINE_AA)

    # ------------------------------------------------------------------ ARC CHIP

    def draw_hold_indicators(self, frame, state, now: float):
        """Arc chips bottom-right area for eraser-activate and clear gestures."""
        base_x = self.cam_w - 64
        base_y = self.cam_h - 160

        if state.eraser_start_time is not None and not state.eraser_mode:
            progress = min(1.0, (now - state.eraser_start_time) / self.eraser_hold)
            self._draw_arc_chip(frame,
                                center=(base_x, base_y),
                                radius=22,
                                progress=progress,
                                label="Eraser",
                                color=(80, 168, 255))

        if state.clear_start_time is not None:
            offset   = 80 if (state.eraser_start_time is not None
                              and not state.eraser_mode) else 0
            progress = min(1.0, (now - state.clear_start_time) / self.clear_hold)
            self._draw_arc_chip(frame,
                                center=(base_x, base_y - offset),
                                radius=22,
                                progress=progress,
                                label="Clear",
                                color=(100, 80, 255))

        return frame

    def _draw_arc_chip(self, frame, center, radius, progress, label, color):
        """Compact arc chip: rounded bg + track ring + progress arc + % + label."""
        cx, cy  = center
        chip_r  = radius + 20
        font    = cv.FONT_HERSHEY_SIMPLEX

        # Chip background
        self._rounded_rect(frame,
                           cx - chip_r - 40, cy - chip_r - 8,
                           cx + chip_r + 10, cy + chip_r + 8,
                           (10, 14, 26), 0.82, radius=12)
        self._rounded_rect_border(frame,
                                  cx - chip_r - 40, cy - chip_r - 8,
                                  cx + chip_r + 10, cy + chip_r + 8,
                                  (55, 60, 80), 1, radius=12)

        # Arc center inside chip (left part)
        arc_cx = cx - 14
        arc_cy = cy

        # Track ring
        cv.circle(frame, (arc_cx, arc_cy), radius, (40, 44, 60), 2, cv.LINE_AA)

        # Progress arc
        if progress > 0:
            angle = int(360 * progress)
            pts   = []
            for deg in range(-90, -90 + angle, 3):
                rad = math.radians(deg)
                pts.append((int(arc_cx + radius * math.cos(rad)),
                             int(arc_cy + radius * math.sin(rad))))
            if pts:
                arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv.polylines(frame, [arr], False, color, 3, cv.LINE_AA)

        # Percentage inside arc
        pct = f"{int(progress * 100)}%"
        (pw, ph), _ = cv.getTextSize(pct, font, 0.33, 1)
        cv.putText(frame, pct,
                   (arc_cx - pw // 2, arc_cy + ph // 2),
                   font, 0.33, color, 1, cv.LINE_AA)

        # Label to right of arc
        (lw, lh), _ = cv.getTextSize(label, font, 0.38, 1)
        cv.putText(frame, label,
                   (arc_cx + radius + 6, arc_cy + lh // 2),
                   font, 0.38, color, 1, cv.LINE_AA)

    # ------------------------------------------------------------------ MAIN HUD

    def draw_hud(self, frame, state, fps: float, remaining: float):
        self._draw_top_bar(frame, state, fps, remaining)
        self._draw_prediction_card(frame, state)
        self._draw_mode_badge(frame, state)
        return frame

    # ------------------------------------------------------------------ END SCREENS

    def show_success_screen(self, completion_time: float, prompt: str):
        w, h   = 620, 320
        result = np.zeros((h, w, 3), dtype=np.uint8)
        result[:] = (18, 22, 36)
        cv.rectangle(result, (0, 0), (w, 4), (74, 222, 128), cv.FILLED)
        font = cv.FONT_HERSHEY_SIMPLEX
        cv.putText(result, "You win!",
                   (40, 100), font, 2.0, (74, 222, 128), 3, cv.LINE_AA)
        cv.putText(result, f"Time: {completion_time:.2f}s",
                   (40, 160), font, 0.9, (200, 205, 220), 2, cv.LINE_AA)
        cv.putText(result, f"Answer: {prompt}",
                   (40, 210), font, 0.8, (125, 211, 252), 2, cv.LINE_AA)
        cv.putText(result, "Next round in 5s...",
                   (40, 280), font, 0.45, (70, 75, 95), 1, cv.LINE_AA)
        cv.imshow("Result", result)
        cv.waitKey(5000)

    def show_timeout_screen(self, prompt: str, riddle: str):
        w, h   = 680, 320
        result = np.zeros((h, w, 3), dtype=np.uint8)
        result[:] = (18, 22, 36)
        cv.rectangle(result, (0, 0), (w, 4), (113, 113, 248), cv.FILLED)
        font = cv.FONT_HERSHEY_SIMPLEX
        cv.putText(result, "Time's up!",
                   (40, 100), font, 2.0, (113, 113, 248), 3, cv.LINE_AA)
        cv.putText(result, f"The answer was: {prompt}",
                   (40, 170), font, 0.8, (125, 211, 252), 2, cv.LINE_AA)
        cv.putText(result, "Next round in 5s...",
                   (40, 285), font, 0.45, (70, 75, 95), 1, cv.LINE_AA)
        cv.imshow("Result", result)
        cv.waitKey(5000)