import threading
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import cv2 as cv
class ClipPredictor:

    def __init__(self, labels: list):
        self.labels   = labels
        self.device   = "cuda" if torch.cuda.is_available() else "cpu"
        self.model    = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

        self._lock       = threading.Lock()
        self._running    = False
        self.prediction  = "Nothing"
        self.confidence  = 0.0


    def get_result(self):
        """Thread-safe read of latest prediction + confidence."""
        with self._lock:
            return self.prediction, self.confidence

    def set_result(self, prediction: str, confidence: float):
        with self._lock:
            self.prediction = prediction
            self.confidence = confidence

    def reset(self):
        with self._lock:
            self.prediction = "Nothing"
            self.confidence = 0.0


    def try_predict(self, canvas_snapshot):
        """
        Launch a background CLIP inference if one isn't already running.
        Returns immediately (non-blocking).
        """
        with self._lock:
            if self._running:
                return
            self._running = True

        threading.Thread(
            target=self._run,
            args=(canvas_snapshot,),
            daemon=True
        ).start()


    def _run(self, canvas_snapshot):
        try:
            rgb   = cv.cvtColor(canvas_snapshot, cv.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)

            inputs = self.processor(
                text=self.labels, images=image,
                return_tensors="pt", padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)

            probs    = outputs.logits_per_image.softmax(dim=1)[0]
            best_idx = torch.argmax(probs).item()

            with self._lock:
                self.prediction = self.labels[best_idx]
                self.confidence = probs[best_idx].item() * 100

        finally:
            with self._lock:
                self._running = False