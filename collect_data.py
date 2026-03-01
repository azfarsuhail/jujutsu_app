import cv2
import mediapipe as mp
import csv
import os
import time

# 1. Configuration - CHANGE THIS FOR EACH SIGN YOU RECORD
SIGN_NAME = "neutral"  # e.g., "neutral", "fist", "palm", "thumbs_up", etc.
CSV_FILE = "jjk_hand_signs.csv"
is_recording = False
last_capture_time = 0

# Set up MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Create CSV and write headers if it's a new file
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        header = ['label']
        # 42 landmarks (2 hands * 21 points) * 3 coordinates (x, y, z)
        for i in range(42):
            header.extend([f'x{i}', f'y{i}', f'z{i}'])
        writer.writerow(header)

cap = cv2.VideoCapture(0)

# Initialize MediaPipe Hands
with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7, max_num_hands=2) as hands:
    print(f"--- Ready to record data for: {SIGN_NAME} ---")
    
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break

        # Flip for selfie view and convert colors
        image = cv2.flip(image, 1)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_image)

        # Draw landmarks on the screen
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Show recording status on the screen
        if is_recording:
            cv2.putText(image, "RECORDING...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            cv2.putText(image, "Paused (Press 'r' to start)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow('JJK Data Collection', image)
        key = cv2.waitKey(1) & 0xFF
        
        # Toggle recording on/off when 'r' is pressed
        if key == ord('r'):
            is_recording = not is_recording
            print(f"Recording {'STARTED' if is_recording else 'STOPPED'}")

        # Auto-capture logic: If recording is ON and hands are detected
        if is_recording and results.multi_hand_landmarks:
            current_time = time.time()
            
            # Only capture a frame every 0.3 seconds
            if current_time - last_capture_time > 0.3:
                row = [SIGN_NAME]
                hands_detected = 0
                
                for hand_landmarks in results.multi_hand_landmarks[:2]:
                    for landmark in hand_landmarks.landmark:
                        row.extend([landmark.x, landmark.y, landmark.z])
                    hands_detected += 1
                
                # Pad with zeros if only 1 hand is detected
                if hands_detected == 1:
                    row.extend([0.0] * 21 * 3)
                    
                with open(CSV_FILE, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(row)
                
                print(f"✅ Auto-recorded 1 frame for '{SIGN_NAME}'")
                last_capture_time = current_time

        # Quit when 'q' is pressed
        elif key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()