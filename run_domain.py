import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import pickle
# 1. LOAD YOUR TRAINED AI MODEL
with open('jjk_model.pkl', 'rb') as f:
    model = pickle.load(f)

# 2. MAP YOUR SIGNS TO VIDEO FILES
# Add the exact video file names you have downloaded into your folder!
video_paths = {
    'infinite_void': './domains/gojo_domain.mp4', 
    'malevolent_shrine': './domains/sukuna_domain.mp4',
    'mahoraga': './domains/gojo_bg.mp4',      # replace with a mahoraga video!
    'vitarka_mudra': './domains/gojo_bg.mp4', # replace with another video!
    'neutral': None # None means no video background
}

# Dictionary to hold the active video capture objects
video_caps = {}
for sign, path in video_paths.items():
    if path:
        video_caps[sign] = cv2.VideoCapture(path)

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_selfie = mp.solutions.selfie_segmentation
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
current_sign = 'neutral'
cooldown_counter = 0

print("🔥 Domain Expansion App is Live! Show your signs! 🔥")

with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7, max_num_hands=2) as hands, \
     mp_selfie.SelfieSegmentation(model_selection=1) as selfie_segmentation:

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break

        # Process the image
        image = cv2.flip(image, 1)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get Hand Landmarks and Background Silhouette
        hand_results = hands.process(rgb_image)
        seg_results = selfie_segmentation.process(rgb_image)

        # ----------------------------------------------------
        # PREDICT THE HAND SIGN
        # ----------------------------------------------------
        if hand_results.multi_hand_landmarks:
            row = []
            hands_detected = 0
            for hand_landmarks in hand_results.multi_hand_landmarks[:2]:
                for landmark in hand_landmarks.landmark:
                    row.extend([landmark.x, landmark.y, landmark.z])
                hands_detected += 1
            
            # Pad with zeros if only 1 hand is visible
            if hands_detected == 1:
                row.extend([0.0] * 21 * 3)
            
            # Use the model to predict what sign this is
            prediction = model.predict([row])[0]
            
            # Add a slight cooldown to prevent rapid flickering
            if prediction != current_sign:
                cooldown_counter += 1
                if cooldown_counter > 5: # Require sign to be held for ~5 frames
                    current_sign = prediction
                    cooldown_counter = 0
            else:
                cooldown_counter = 0

            # Optional: Draw the hand skeleton over the hands
            for hand_landmarks in hand_results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        else:
            # If no hands are shown, revert to neutral
            current_sign = 'neutral'

        # ----------------------------------------------------
        # BACKGROUND REPLACEMENT LOGIC
        # ----------------------------------------------------
        # Create a mask for where your body is
        condition = np.stack((seg_results.segmentation_mask,) * 3, axis=-1) > 0.5

        if current_sign != 'neutral' and video_paths.get(current_sign):
            vid_cap = video_caps[current_sign]
            ret, bg_frame = vid_cap.read()
            
            # Loop the video if it reaches the end
            if not ret:
                vid_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, bg_frame = vid_cap.read()

            if ret:
                # Resize the background video to match your webcam resolution
                bg_frame = cv2.resize(bg_frame, (image.shape[1], image.shape[0]))
                
                # Combine your silhouette with the video frame
                output_image = np.where(condition, image, bg_frame)
            else:
                output_image = image # Fallback if video fails
        else:
            # If neutral, just show the normal webcam feed
            output_image = image

        # Display the predicted sign on the screen
        color = (0, 255, 0) if current_sign != 'neutral' else (255, 255, 255)
        cv2.putText(output_image, f"Sign: {current_sign.upper()}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)

        cv2.imshow('Jujutsu Kaisen Domain Expansion App', output_image)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Cleanup
for vid_cap in video_caps.values():
    vid_cap.release()
cap.release()
cv2.destroyAllWindows()