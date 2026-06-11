from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import time


@dataclass
class GameState:
    # Canvas
    canvas: np.ndarray = field(default=None)

    # Drawing state
    mode: str = "DRAW"
    color: tuple = (255, 255, 255)
    eraser_mode: bool = False
    eraser_start_time: Optional[float] = None
    clear_start_time: Optional[float] = None
    prev_points: dict = field(default_factory=lambda: {0: [0, 0], 1: [0, 0]})

    # Game state
    current_riddle: str = ""
    current_prompt: str = ""   
    start_time: float = field(default_factory=time.time)
    game_completed: bool = False
    completion_time: Optional[float] = None

    # Prediction state
    prediction: str = "Nothing"
    prediction_conf: float = 0.0

    def __post_init__(self):
        pass

    def reset_canvas(self, cam_w: int, cam_h: int):
        self.canvas = np.zeros((cam_h, cam_w, 3), np.uint8)
        self.prev_points = {0: [0, 0], 1: [0, 0]}
        self.prediction = "Nothing"
        self.prediction_conf = 0.0
        self.eraser_mode = False
        self.eraser_start_time = None
        self.clear_start_time = None
        self.mode = "DRAW"

    def remaining_time(self, game_time_limit: float) -> float:
        return max(0.0, game_time_limit - (time.time() - self.start_time))