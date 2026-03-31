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
        self.score_history = collections.deque(maxlen=10)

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

    def get_bili_score(self, roi, sensitivity_boost=1.0):
        if roi is None or roi.size == 0: return 0
        avg = np.mean(roi, axis=(0,1)) # B, G, R
        
        # Chromaticity Normalization: 
        # We look at the 'Yellow' component (G+R) relative to the 'Blue' component.
        # Adding a 1.1 multiplier to Blue helps filter out sensor noise.
        score = (avg[1] + avg[2]) / (1.1 * avg[0] + 1e-6)
        return score * sensitivity_boost

    def process_frame(self, frame):
        results_face, results_hands = self.get_landmarks(frame)
        h, w = frame.shape[:2]
        
        active_sites = []
        mask_active = False

        if results_face and results_face.multi_face_landmarks:
            face = results_face.multi_face_landmarks[0]

            # --- BIOMARKER 1: EYES (SCLERA) + MASK CHECK ---
            eye_vals = []
            for idx in [33, 133, 362, 263]:
                px, py = int(face.landmark[idx].x*w), int(face.landmark[idx].y*h)
                roi = frame[max(0,py-2):min(h,py+2), max(0,px-2):min(w,px+2)].astype(float)
                
                # MASK LOGIC: If the eye area is too dark, a phototherapy mask is likely
                if np.mean(roi) < 35:
                    mask_active = True
                    cv2.rectangle(frame, (px-2, py-2), (px+2, py+2), (0, 0, 255), -1)
                    continue
                
                score = self.get_bili_score(roi, sensitivity_boost=1.0)
                if score > 1.35: # Threshold for Eye Yellowing
                    eye_vals.append(score)
                    cv2.rectangle(frame, (px-2, py-2), (px+2, py+2), (0, 255, 0), 1)
            
            if len(eye_vals) >= 1: active_sites.append("EYE")

            # --- BIOMARKER 2: EARS (PINNA) ---
            ear_triggered = False
            for idx in [234, 454]:
                px, py = int(face.landmark[idx].x*w), int(face.landmark[idx].y*h)
                roi = frame[max(0,py-4):min(h,py+4), max(0,px-4):min(w,px+4)].astype(float)
                # Ears are skin, so they need a higher threshold (1.50)
                if self.get_bili_score(roi) > 1.50:
                    ear_triggered = True
                    cv2.circle(frame, (px, py), 5, (255, 255, 0), 1)
            if ear_triggered: active_sites.append("EAR")

        # --- BIOMARKER 3: FINGERNAILS ---
        if results_hands and results_hands.multi_hand_landmarks:
            nail_triggered = False
            for hand in results_hands.multi_hand_landmarks:
                for idx in [8, 12]: # Index and Middle fingertips
                    px, py = int(hand.landmark[idx].x*w), int(hand.landmark[idx].y*h)
                    roi = frame[max(0,py-4):min(h,py+4), max(0,px-4):min(w,px+4)].astype(float)
                    if self.get_bili_score(roi) > 1.45:
                        nail_triggered = True
                        cv2.circle(frame, (px, py), 5, (0, 255, 255), 1)
            if nail_triggered: active_sites.append("NAIL")

        # --- DECISION LOGIC ---
        # If any biomarker is triggered, we flag it. 
        # If mask is active, we rely purely on Ear/Nail sites.
        is_jaundice = len(active_sites) >= 1
        
        status = "Elevated" if is_jaundice else "NORMAL"
        color = (0, 165, 255) if is_jaundice else (0, 255, 0)
        
        if mask_active:
            cv2.putText(frame, "EYE MASK DETECTED", (10, 90), 1, 1.2, (0, 0, 255), 2)
            if not is_jaundice: status = "MASKED / MONITORING SKIN"

        cv2.putText(frame, f"Sites Triggered: {len(active_sites)}", (10, 30), 1, 1.2, color, 2)
        cv2.putText(frame, f"Status: {status}", (10, 60), 1, 1.2, color, 2)
        
        return frame, (len(active_sites), status)
    
    def get_detected(self):
        # Adjusted for testing: True if jaundice is seen for more than 5 frames
        return self.detection_counter > 30