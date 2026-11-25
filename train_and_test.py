import cv2
import mediapipe as mp
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

print("טוען נתונים ומאמן מודל...")
data = pd.read_csv('isl_data.csv')
X = data.drop('label', axis=1)
y = data['label']

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)
print("המודל מוכן לשתי הידיים!")

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    detection_result = detector.detect(mp_image)

    prediction_text = "No hand detected"
    color = (0, 0, 255)

    if detection_result.hand_landmarks and detection_result.handedness:
        hl = detection_result.hand_landmarks[0]
        hand_side = detection_result.handedness[0][0].category_name
        
        h, w, _ = frame.shape
        for lm in hl:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)

        wrist_x, wrist_y, wrist_z = hl[0].x, hl[0].y, hl[0].z
        features = []
        for lm in hl:
            x_val = lm.x - wrist_x
            y_val = lm.y - wrist_y
            z_val = lm.z - wrist_z
            
            # אותו נרמול בדיוק כמו באיסוף הנתונים
            if hand_side == 'Left':
                x_val = -x_val
                
            features.extend([x_val, y_val, z_val])

        predicted_letter = model.predict([features])[0]
        confidence = max(model.predict_proba([features])[0]) * 100

        # הורדנו ל-60% כדי למנוע מהזיהוי "להיתקע"
        if confidence > 65:
            prediction_text = f"[{hand_side}] Letter: {predicted_letter} ({confidence:.0f}%)"
            color = (0, 255, 0)
        else:
            prediction_text = f"Uncertain... ({confidence:.0f}%)"
            color = (0, 165, 255)

    cv2.putText(frame, prediction_text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.imshow('ISL Both Hands Test', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()