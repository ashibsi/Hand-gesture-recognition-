import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import time
import os
import argparse

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def landmarks_to_feature(landmarks):
    # landmarks: list of 21 (x,y,z) normalized to image coordinates from MediaPipe
    # Convert to relative coordinates (wrist as origin) and scale by max distance
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
    # Use wrist (0) as origin
    origin = coords[0]
    rel = coords - origin
    # flatten
    flat = rel.flatten()
    # add pairwise distances between selected keypoints (optional)
    dists = []
    for i in range(len(coords)):
        for j in range(i+1, len(coords)):
            dists.append(np.linalg.norm(coords[i]-coords[j]))
    dists = np.array(dists)
    # normalize distances to max
    if dists.max() > 0:
        dists = dists / dists.max()
    feat = np.concatenate([flat, dists])
    return feat

def main(output_csv="gesture_data.csv"):
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", "-l", required=True, help="Label name for this recording (e.g., A, B, OK)")
    parser.add_argument("--count", "-c", type=int, default=1, help="Number of samples to collect (press space each time)")
    parser.add_argument("--outfile", "-o", default=output_csv)
    args = parser.parse_args()

    out_file = args.outfile
    label = args.label
    need_samples = args.count

    if not os.path.exists(os.path.dirname(out_file)) and os.path.dirname(out_file) != "":
        os.makedirs(os.path.dirname(out_file), exist_ok=True)

    df = pd.DataFrame()
    if os.path.exists(out_file):
        df = pd.read_csv(out_file)

    cap = cv2.VideoCapture(0)
    with mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
        print("Press SPACE to capture a sample for label:", label)
        print("Press ESC to quit.")
        collected = 0
        while cap.isOpened() and collected < need_samples:
            ret, frame = cap.read()
            if not ret:
                break
            h, w = frame.shape[:2]
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)
            if results.multi_hand_landmarks:
                lm = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            cv2.putText(frame, f"Label: {label}  ", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.imshow("Collect gestures - press SPACE", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            if key == 32:  # SPACE: capture sample
                if results.multi_hand_landmarks:
                    feat = landmarks_to_feature(results.multi_hand_landmarks[0].landmark)
                    row = np.concatenate([[label], feat])
                    # append to CSV
                    col_names = ["label"] + [f"f{i}" for i in range(len(feat))]
                    row_df = pd.DataFrame([row], columns=col_names)
                    # preserve existing columns if present
                    if df.empty:
                        df = row_df
                    else:
                        df = pd.concat([df, row_df], ignore_index=True)
                    df.to_csv(out_file, index=False)
                    collected += 1
                    print(f"Saved sample {collected}")
                else:
                    print("No hand detected — try again.")
    cap.release()
    cv2.destroyAllWindows()
    print("Done. Saved to", out_file)

if __name__ == "__main__":
    main()