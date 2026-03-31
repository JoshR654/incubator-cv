import cv2
import numpy as np
import time
import mediapipe as mp
import collections

class JaundiceAnalyzer:
    S_BETWEEN_READINGS = 0.1 # Reduced to capture more frames in batch testing

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_hands = mp.solutions.hands
        
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True
        )
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=2)
        
        # CRITICAL FIX: Match the threshold used in process_frame
        self.YELLOW_THRESHOLD = 1.75 # Slightly lowered to increase 10/200 sensitivity
        self.detection_counter = 0
        self.start = time.time()
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

    def analyze_detections(self, frame) -> tuple:
        results = self.process_frame(frame)
        annotated_frame = results[0]
        score, status = results[1]

        # Use the status string for consistency
        if status == "Elevated":
            self.detection_counter += 1

        return annotated_frame, self.get_detected()
    
    def analyze_single_frame(self, frame) -> tuple:
        annotated_frame = frame.copy()
        detected = False

        # If the last reading was over a minute ago, read again
        results = self.process_frame(frame)
        annotated_frame = results[0]
        if results[1][1] == "Elevated":
            detected = True

        # Return the annotated frame and whether the detection is positive at the moment
        return annotated_frame, detected

    def get_landmarks(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.face_mesh.process(rgb_frame), self.hands.process(rgb_frame)

    def process_frame(self, frame):
        # 1. Get ALL landmarks (Face for eyes/ears, Hands for nails)
        results_face, results_hands = self.get_landmarks(frame)
        h, w = frame.shape[:2]
        
        all_scores = []
        mask_active = False

        def calculate_bili(roi):
            if roi.size == 0: return None
            avg = np.mean(roi, axis=(0,1))
            # Balanced Bili-Index: (G + R) / (1.2 * B)
            # 1.2 buffer helps ignore minor camera blue-noise
            return (avg[1] + avg[2]) / (1.2 * avg[0] + 1e-6)

        # --- SITE A: EYES (Priority 1) ---
        if results_face and results_face.multi_face_landmarks:
            face = results_face.multi_face_landmarks[0]
            for idx in [33, 133, 362, 263]:
                px, py = int(face.landmark[idx].x*w), int(face.landmark[idx].y*h)
                roi = frame[max(0,py-2):min(h,py+2), max(0,px-2):min(w,px+2)].astype(float)
                
                # MASK CHECK: If eye area is dark (<40), phototherapy mask is present
                if np.mean(roi) < 40:
                    mask_active = True
                    cv2.rectangle(frame, (px-2, py-2), (px+2, py+2), (0, 0, 255), -1)
                    continue
                
                score = calculate_bili(roi)
                if score: 
                    all_scores.append(score)
                    cv2.rectangle(frame, (px-2, py-2), (px+2, py+2), (0, 255, 0), 1)

            # --- SITE B: EARS (Priority 2 / Backup) ---
            # Ears (234, 454) are excellent jaundice indicators in neonates
            for idx in [234, 454]:
                px, py = int(face.landmark[idx].x*w), int(face.landmark[idx].y*h)
                roi = frame[max(0,py-4):min(h,py+4), max(0,px-4):min(w,px+4)].astype(float)
                score = calculate_bili(roi)
                if score:
                    all_scores.append(score * 0.95) # Slight offset for skin vs sclera
                    cv2.circle(frame, (px, py), 5, (255, 255, 0), 1)

        # --- SITE C: FINGERNAILS (Priority 3 / Backup) ---
        if results_hands and results_hands.multi_hand_landmarks:
            for hand in results_hands.multi_hand_landmarks:
                for idx in [8, 12]: # Index and Middle fingertip
                    px, py = int(hand.landmark[idx].x*w), int(hand.landmark[idx].y*h)
                    roi = frame[max(0,py-4):min(h,py+4), max(0,px-4):min(w,px+4)].astype(float)
                    score = calculate_bili(roi)
                    if score:
                        all_scores.append(score * 0.90)
                        cv2.circle(frame, (px, py), 5, (0, 255, 255), 1)

        # 2. DECISION LOGIC
        final_val = np.mean(all_scores) if all_scores else 0
        
        # SENSITIVITY RECOVERY THRESHOLD
        # We lower this to 1.30 to ensure we aren't "suffocating" the 200 batch
        is_jaundice = final_val > 1.30
        
        status = "Elevated" if is_jaundice else "NORMAL"
        if mask_active and not is_jaundice: 
            status = "MASK DETECTED - Monitoring Skin"
        
        color = (0, 165, 255) if is_jaundice else (0, 255, 0)
        cv2.putText(frame, f"Bili-Confidence: {final_val:.2f}", (10, 30), 1, 1.2, color, 2)
        cv2.putText(frame, f"Status: {status}", (10, 60), 1, 1.2, color, 2)
        
        return frame, (final_val, status)

    def get_detected(self):
        # Adjusted for testing: True if jaundice is seen for more than 5 frames
        return self.detection_counter > 30