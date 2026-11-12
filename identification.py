import cv2
import mediapipe as mp
import urllib.request
import os

# הורדת קובץ המודל הנדרש לגרסה החדשה (אם אינו קיים כבר בתיקיה)
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("מוריד את קובץ המודל לזיהוי ידיים...")
    url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
    urllib.request.urlretrieve(url, model_path)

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

            # בדיקה: האם קצה האצבע המורה (נקודה 8) גבוה מהבסיס (נקודה 5)
            index_tip_y = hand_landmarks[8].y
            index_base_y = hand_landmarks[5].y

            if index_tip_y < index_base_y:
                feedback_text = "CORRECT (Yes)"
                color = (0, 255, 0) # ירוק
            else:
                feedback_text = "INCORRECT (No)"
                color = (0, 0, 255)

    # הצגת המשוב על המסך
    cv2.putText(frame, feedback_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
    cv2.imshow('ISL POC - Gesture Check', frame)

    # לחיצה על מקש 'q' לסגירה
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()