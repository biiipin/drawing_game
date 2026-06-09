import warnings
warnings.filterwarnings("ignore")

import cv2 as cv
import mediapipe as mp


class HandDetector():

    def __init__(
        self,
        mode=False,
        maxHands=2,
        detectionConfidence=0.7,
        trackingConfidence=0.7
    ):

        self.mode = mode
        self.maxHands = maxHands
        self.detectionConfidence = detectionConfidence
        self.trackingConfidence = trackingConfidence

        self.mpHands = mp.solutions.hands

        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionConfidence,
            min_tracking_confidence=self.trackingConfidence
        )

        self.mpDraw = mp.solutions.drawing_utils

        self.tipIds = [4, 8, 12, 16, 20]

        self.alpha = 0.35

        self.prevLandmarks = {}
        self.smoothedLandmarks = {}

        # Separate gesture history per hand
        self.fingerHistory = {}
        self.stableFingers = {}

        self.historyLength = 3

        self.results = None
        self.handedness = []

    
    # HAND DETECTION
    

    def findHands(self, frame, draw=True):

        imgRGB = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        self.results = self.hands.process(imgRGB)

        self.handedness = []

        if self.results.multi_handedness:

            for h in self.results.multi_handedness:
                self.handedness.append(
                    h.classification[0].label
                )

        if self.results.multi_hand_landmarks:

            for handLms in self.results.multi_hand_landmarks:

                if draw:
                    self.mpDraw.draw_landmarks(
                        frame,
                        handLms,
                        self.mpHands.HAND_CONNECTIONS
                    )

        return frame

    
    # SINGLE HAND LANDMARKS
    

    def findPosition(self, frame, handNum=0, draw=False):

        lmList = []

        if not self.results or not self.results.multi_hand_landmarks:
            self._reset()
            return lmList

        if handNum >= len(self.results.multi_hand_landmarks):
            return lmList

        hand = self.results.multi_hand_landmarks[handNum]

        h, w, c = frame.shape

        if handNum not in self.smoothedLandmarks:
            self.smoothedLandmarks[handNum] = {}

        if handNum not in self.prevLandmarks:
            self.prevLandmarks[handNum] = {}

        for id, lm in enumerate(hand.landmark):

            cx, cy = int(lm.x * w), int(lm.y * h)

            if id in self.smoothedLandmarks[handNum]:

                px, py = self.smoothedLandmarks[handNum][id]

                cx = int(
                    self.alpha * cx +
                    (1 - self.alpha) * px
                )

                cy = int(
                    self.alpha * cy +
                    (1 - self.alpha) * py
                )

            if id in self.prevLandmarks[handNum]:

                vx, vy = self.prevLandmarks[handNum][id]

                cx = int((cx + vx) / 2)
                cy = int((cy + vy) / 2)

            self.prevLandmarks[handNum][id] = [cx, cy]
            self.smoothedLandmarks[handNum][id] = [cx, cy]

            lmList.append([id, cx, cy])

            if draw:
                cv.circle(
                    frame,
                    (cx, cy),
                    4,
                    (255, 0, 0),
                    cv.FILLED
                )

        return lmList

    
    # ALL HANDS LANDMARKS
    

    def findPositions(self, frame, draw=False):

        allHands = []

        if not self.results or not self.results.multi_hand_landmarks:
            self._reset()
            return allHands

        h, w, c = frame.shape

        for handNum, hand in enumerate(
            self.results.multi_hand_landmarks
        ):

            lmList = []

            if handNum not in self.smoothedLandmarks:
                self.smoothedLandmarks[handNum] = {}

            if handNum not in self.prevLandmarks:
                self.prevLandmarks[handNum] = {}

            for id, lm in enumerate(hand.landmark):

                cx, cy = int(lm.x * w), int(lm.y * h)

                if id in self.smoothedLandmarks[handNum]:

                    px, py = self.smoothedLandmarks[handNum][id]

                    cx = int(
                        self.alpha * cx +
                        (1 - self.alpha) * px
                    )

                    cy = int(
                        self.alpha * cy +
                        (1 - self.alpha) * py
                    )

                if id in self.prevLandmarks[handNum]:

                    vx, vy = self.prevLandmarks[handNum][id]

                    cx = int((cx + vx) / 2)
                    cy = int((cy + vy) / 2)

                self.prevLandmarks[handNum][id] = [cx, cy]
                self.smoothedLandmarks[handNum][id] = [cx, cy]

                lmList.append([id, cx, cy])

                if draw:
                    cv.circle(
                        frame,
                        (cx, cy),
                        4,
                        (255, 0, 0),
                        cv.FILLED
                    )

            allHands.append(lmList)

        return allHands

    
    # FINGERS UP
    

    def fingersUp(self, lmList, handNum=0):

        if len(lmList) != 21:

            if handNum in self.stableFingers:
                return self.stableFingers[handNum]

            return [0, 0, 0, 0, 0]

        fingers = []

        label = (
            self.handedness[handNum]
            if handNum < len(self.handedness)
            else "Right"
        )

        if label == "Right":
            fingers.append(
                1 if lmList[4][1] < lmList[2][1]
                else 0
            )
        else:
            fingers.append(
                1 if lmList[4][1] > lmList[2][1]
                else 0
            )

        for i in range(1, 5):

            fingers.append(
                1 if
                lmList[self.tipIds[i]][2]
                <
                lmList[self.tipIds[i] - 2][2]
                else 0
            )

        if handNum not in self.fingerHistory:
            self.fingerHistory[handNum] = []

        if handNum not in self.stableFingers:
            self.stableFingers[handNum] = None

        self.fingerHistory[handNum].append(fingers)

        if len(self.fingerHistory[handNum]) > self.historyLength:
            self.fingerHistory[handNum].pop(0)

        if len(self.fingerHistory[handNum]) == self.historyLength:

            if all(
                f == self.fingerHistory[handNum][0]
                for f in self.fingerHistory[handNum]
            ):
                self.stableFingers[handNum] = fingers

        return (
            self.stableFingers[handNum]
            if self.stableFingers[handNum] is not None
            else fingers
        )

    # RESET
  

    def _reset(self):

        self.smoothedLandmarks = {}
        self.prevLandmarks = {}

        self.fingerHistory = {}
        self.stableFingers = {}

        self.handedness = []