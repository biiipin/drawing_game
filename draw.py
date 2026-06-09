# import cv2 as cv
# import numpy as np
# import time
# import threading
# import torch
# from PIL import Image
# from transformers import CLIPProcessor, CLIPModel
# import module as htm
# from labels import labels
# import random

# CAM_W, CAM_H = 1280, 720

# BRUSH_THICKNESS   = 10
# ERASER_THICKNESS  = 15
# SMOOTH_DRAW       = 0.15
# SMOOTH_ERASE      = 0.18
# DRAW_PIXEL_MIN    = 1000
# ERASER_HOLD_TIME  = 1.0
# CLEAR_HOLD_TIME   = 1.5
# PREDICTION_INTERVAL = 2.0
# GAME_TIME_LIMIT   = 60
# TARGET_CONFIDENCE = 75


# #  CAMERA
# cap = cv.VideoCapture(0)
# if not cap.isOpened():
#     raise RuntimeError("Could not open camera.")
# cap.set(3, CAM_W)
# cap.set(4, CAM_H)

# #  STATE
# mode              = "DRAW"
# color             = (255, 255, 255)
# eraser_mode       = False
# eraser_start_time = None
# clear_start_time  = None

# prev_points = {0: [0, 0], 1: [0, 0]}
# imgCanvas   = np.zeros((CAM_H, CAM_W, 3), np.uint8)

# current_prompt  = random.choice(labels)
# start_time      = time.time()
# game_completed  = False
# completion_time = None

# #  HAND DETECTOR
# detector = htm.HandDetector(
#     maxHands=2,
#     detectionConfidence=0.65,
#     trackingConfidence=0.65
# )

# #  CLIP MODEL
# device    = "cuda" if torch.cuda.is_available() else "cpu"
# model     = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
# processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# # Shared prediction state, updated from background thread
# prediction           = "Nothing"
# prediction_conf      = 0.0
# clip_lock            = threading.Lock()
# clip_running         = False
# last_prediction_time = 0.0


# def run_clip(canvas_snapshot):
#     global prediction, prediction_conf, clip_running

#     rgb   = cv.cvtColor(canvas_snapshot, cv.COLOR_BGR2RGB)
#     image = Image.fromarray(rgb)

#     inputs = processor(text=labels, images=image, return_tensors="pt", padding=True)
#     inputs = {k: v.to(device) for k, v in inputs.items()}

#     with torch.no_grad():
#         outputs = model(**inputs)

#     probs    = outputs.logits_per_image.softmax(dim=1)[0]
#     best_idx = torch.argmax(probs).item()

#     with clip_lock:
#         prediction      = labels[best_idx]
#         prediction_conf = probs[best_idx].item() * 100
#         clip_running    = False


# #  MAIN LOOP
# pTime = 0.0

# while True:
#     success, frame = cap.read()
#     if not success:
#         break

#     frame    = cv.flip(frame, 1)
#     frame    = detector.findHands(frame)
#     allHands = detector.findPositions(frame, draw=False)
#     now      = time.time()

#     remaining_time = max(0, GAME_TIME_LIMIT - (now - start_time))

#     #  HAND PROCESSING
#     for handID, lmList in enumerate(allHands):

#         if len(lmList) != 21:
#             continue

#         fingers = detector.fingersUp(lmList, handID)
#         xp, yp  = prev_points.get(handID, [0, 0])

#         x1, y1 = lmList[8][1:]   # index fingertip
#         x2, y2 = lmList[12][1:]  # middle fingertip

#         # PAUSE — index + middle up
#         if fingers[1] == 1 and fingers[2] == 1:
#             mode = "PAUSE"
#             prev_points[handID] = [0, 0]
#             eraser_mode         = False
#             eraser_start_time   = None
#             continue

#         # CLEAR — thumb + pinky only
#         if fingers[0] == 1 and fingers[4] == 1 and sum(fingers[1:4]) == 0:
#             mode = "CLEAR"
#             if clear_start_time is None:
#                 clear_start_time = now
#             if now - clear_start_time >= CLEAR_HOLD_TIME:
#                 imgCanvas        = np.zeros((CAM_H, CAM_W, 3), np.uint8)
#                 prev_points      = {0: [0, 0], 1: [0, 0]}
#                 clear_start_time = None
#                 eraser_mode      = False
#                 eraser_start_time = None
#                 with clip_lock:
#                     prediction      = "Nothing"
#                     prediction_conf = 0.0
#             continue

#         # Reset clear timer when not in clear gesture
#         clear_start_time = None

#         # DRAW — index only
#         if fingers[1] == 1 and fingers[2] == 0:
#             mode              = "DRAW"
#             eraser_mode       = False
#             eraser_start_time = None

#             cv.circle(frame, (x1, y1), 8, (255, 0, 255), cv.FILLED)

#             if xp == 0 and yp == 0:
#                 xp, yp = x1, y1

#             cx = int(xp + (x1 - xp) * SMOOTH_DRAW)
#             cy = int(yp + (y1 - yp) * SMOOTH_DRAW)

#             cv.line(frame,     (xp, yp), (cx, cy), color, BRUSH_THICKNESS, cv.LINE_AA)
#             cv.line(imgCanvas, (xp, yp), (cx, cy), color, BRUSH_THICKNESS, cv.LINE_AA)

#             prev_points[handID] = [cx, cy]

#         # ERASER — middle + ring + pinky up
#         elif fingers[2] == 1 and fingers[3] == 1 and fingers[4] == 1:
#             mode = "ERASER"

#             if eraser_start_time is None:
#                 eraser_start_time = now

#             if now - eraser_start_time >= ERASER_HOLD_TIME:
#                 eraser_mode = True

#             if eraser_mode:
#                 if xp == 0 and yp == 0:
#                     xp, yp = x2, y2

#                 cx = int(xp + (x2 - xp) * SMOOTH_ERASE)
#                 cy = int(yp + (y2 - yp) * SMOOTH_ERASE)

#                 cv.circle(frame,     (cx, cy), ERASER_THICKNESS, (0, 0, 0), cv.FILLED)
#                 cv.circle(imgCanvas, (cx, cy), ERASER_THICKNESS, (0, 0, 0), cv.FILLED)

#                 prev_points[handID] = [cx, cy]

#         else:
#             prev_points[handID] = [0, 0]
#             eraser_start_time   = None
#             eraser_mode         = False

#     #  CLIP PREDICTION
#     if now - last_prediction_time > PREDICTION_INTERVAL:
#         last_prediction_time = now

#         gray = cv.cvtColor(imgCanvas, cv.COLOR_BGR2GRAY)

#         if cv.countNonZero(gray) > DRAW_PIXEL_MIN and not clip_running:
#             clip_running = True
#             threading.Thread(
#                 target=run_clip,
#                 args=(imgCanvas.copy(),),
#                 daemon=True
#             ).start()
#         elif cv.countNonZero(gray) <= DRAW_PIXEL_MIN:
#             with clip_lock:
#                 prediction      = "Nothing"
#                 prediction_conf = 0.0

#     #  FPS
#     cTime = now
#     fps   = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
#     pTime = cTime

#     #  READ PREDICTION (thread-safe)
#     with clip_lock:
#         disp_pred = prediction
#         disp_conf = prediction_conf

#     #  UI OVERLAY
#     cv.putText(frame, f"FPS: {int(fps)}", (10, 30),
#                cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
#     cv.putText(frame, f"Time Left: {int(remaining_time)}s", (1000, 50),
#                cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

#     cv.rectangle(frame, (10, 50), (420, 120), (30, 30, 30), cv.FILLED)

#     cv.putText(frame, f"Prediction: {disp_pred}", (20, 85),
#                cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
#     cv.putText(frame, f"Confidence: {disp_conf:.1f}%", (20, 112),
#                cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
#     cv.putText(frame, f"Draw: {current_prompt}", (500, 50),
#                cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
#     cv.putText(frame, f"Status: {mode}", (20, 150),
#                cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

#     frame = cv.addWeighted(frame, 1, imgCanvas, 1, 0)

#     #  SUCCESS CHECK
#     if (not game_completed and
#             disp_pred.lower() == current_prompt.lower() and
#             disp_conf >= TARGET_CONFIDENCE):

#         game_completed  = True
#         completion_time = now - start_time

#         print(f"SUCCESS!")
#         print(f"Time Taken: {completion_time:.2f} seconds")

#         cv.imshow("frame", frame)

#         result = np.zeros((300, 600, 3), dtype=np.uint8)
#         cv.putText(result, "YOU WIN!",
#                    (150, 120), cv.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
#         cv.putText(result, f"Time: {completion_time:.2f}s",
#                    (150, 200), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
#         cv.imshow("Result", result)
#         cv.waitKey(5000)
#         break

#     #  TIME UP CHECK (independent of success)
#     if remaining_time <= 0:
#         print("TIME UP!")

#         cv.putText(frame, "TIME UP!", (450, 350),
#                    cv.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
#         cv.imshow("frame", frame)

#         result = np.zeros((300, 700, 3), dtype=np.uint8)
#         cv.putText(result, "TIME UP!",
#                    (180, 100), cv.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
#         cv.putText(result, f"Prompt was: {current_prompt}",
#                    (100, 180), cv.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
#         cv.imshow("Result", result)
#         cv.waitKey(5000)
#         break

#     cv.imshow("frame", frame)

#     if cv.waitKey(1) & 0xFF == ord("q"):
#         break

# cap.release()
# cv.destroyAllWindows()