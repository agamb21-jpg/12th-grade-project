import cv2
import mediapipe as mp
import csv
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

csv_file = 'isl_data.csv'

if not os.path.exists(csv_file):
    with open(csv_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        header = ['label']
        for i in range(21):
            header.extend([f'x{i}', f'y{i}', f'z{i}'])
        writer.writerow(header)

cap = cv2.VideoCapture(0)
counts = {'A': 0, 'M': 0, 'L': 0}

print("=== איסוף נתונים לשתי הידיים ===")
print("עשי את האותיות בימין ובשמאל ולחצי: 'a', 'm', 'l'. לחצי 'q' ליציאה.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    detection_result = detector.detect(mp_image)

    current_row = None
    hand_side = "Unknown"

    if detection_result.hand_landmarks and detection_result.handedness:
        hl = detection_result.hand_landmarks[0]
        # זיהוי האם זו יד ימין או שמאל לפי MediaPipe
        hand_side = detection_result.handedness[0][0].category_name  # 'Left' או 'Right'
        
        h, w, _ = frame.shape
        for lm in hl:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)

        # נרמול ביחס לשורש כף היד (נקודה 0)
        wrist_x, wrist_y, wrist_z = hl[0].x, hl[0].y, hl[0].z
        
        current_row = []
        for lm in hl:
            x_val = lm.x - wrist_x
            y_val = lm.y - wrist_y
            z_val = lm.z - wrist_z
            
            # אם זו יד שמאל - הופכים את ציר ה-X כדי שתיראה כמו יד ימין למודל!
            if hand_side == 'Left':
                x_val = -x_val
                
            current_row.extend([x_val, y_val, z_val])

    status_text = f"Hand: {hand_side} | A:{counts['A']} M:{counts['M']} L:{counts['L']}"
    cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.imshow('Data Collection - Both Hands', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key in [ord('a'), ord('m'), ord('l')] and current_row is not None:
        label = chr(key).upper()
        with open(csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([label] + current_row)
        counts[label] += 1
        print(f"נשמרה דוגמה ({hand_side}) עבור {label}! (סה״כ: {counts[label]})")

cap.release()
cv2.destroyAllWindows()