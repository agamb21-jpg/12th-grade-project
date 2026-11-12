import cv2
import mediapipe as mp
import urllib.request
import os

model_path = 'hand_landmarker.task'

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# הגדרת מזהה הידיים החדש
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

# פתיחת מצלמת הרשת של המחשב
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("לא ניתן לגשת למצלמה.")
        break

    # המרת הפריים לפורמט שהמודל החדש דורש
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    # זיהוי ידיים
    detection_result = detector.detect(mp_image)

    feedback_text = "Waiting for hand..."
    color = (0, 0, 255) # אדום כברירת מחדל

    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            h, w, _ = frame.shape
            
            # ציור הנקודות על המסך 
            for lm in hand_landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)
            hl = hand_landmarks
            
            # ש
            if hl[8].y < hl[5].y and hl[12].y < hl[9].y and hl[16].y < hl[13].y and hl[20].y > hl[17].y and hl[4].x < hl[0].x:
                feedback_text = "CORRECT (the letter 'ש')"
                color = (0, 255, 0) # ירוק
            # ל
            elif hl[8].y < hl[5].y and hl[12].y > hl[9].y and hl[16].y > hl[13].y and hl[20].y > hl[17].y and hl[4].x > hl[0].x:
                feedback_text = "CORRECT (the letter 'ל')"
                color = (0, 255, 0) # ירוק
            # ו
            elif hl[8].y < hl[5].y and hl[12].y > hl[9].y and hl[16].y > hl[13].y and hl[20].y > hl[17].y and hl[4].x < hl[1].x:
                feedback_text = "CORRECT (the letter 'ו')"
                color = (0, 255, 0) # ירוק
            # מ
            elif hl[8].y > hl[5].y and hl[12].y > hl[9].y and hl[16].y > hl[13].y and hl[20].y > hl[17].y and hl[4].y < hl[8].y and hl[4].z > hl[12].z:
                feedback_text = "CORRECT (the letter 'מ')"
                color = (0, 255, 0) # ירוק
            else:
                feedback_text = "INCORRECT (No)"
                color = (0, 0, 255) # אדום

    # הצגת המשוב על המסך
    cv2.putText(frame, feedback_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
    cv2.imshow('ISL POC - Gesture Check', frame)

    # לחיצה על מקש ''x לסגירה
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()