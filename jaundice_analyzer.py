import cv2
import numpy as np
import time
import mediapipe as mp
import collections

class JaundiceAnalyzer:
    S_BETWEEN_READINGS = 0.1

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_hands = mp.solutions.hands
        
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True
        )
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=2)
        
        self.YELLOW_THRESHOLD = 1.75
        self.detection_counter = 0
        self.consecutive_detection_counter = 0
        self.start = time.time()

    def analyze_detections(self, frame) -> tuple:
        results = self.process_frame(frame)
        annotated_frame = results[0]
        score, status = results[1]

        if status == "Elevated":
            self.detection_counter += 1
            if self.consecutive_detection_counter > 0:
                self.consecutive_detection_counter += 1
        else:
            self.consecutive_detection_counter = 0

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
        if roi is None or roi.size == 0:
            return 0

        b, g, r = np.mean(
            roi.astype(float),
            axis=(0, 1)
        )

        score = (r + g - 2 * b) / (r + g + b + 1e-6)

        return score * sensitivity_boost

    def process_frame(self, frame):
        results_face, results_hands = self.get_landmarks(frame)
        h, w = frame.shape[:2]
        
        active_sites = []
        mask_active = False
        bili_scores = [None, None, None]

        if results_face and results_face.multi_face_landmarks:
            face = results_face.multi_face_landmarks[0]

            # EYES (SCLERA) + MASK CHECK
            eye_vals = []
            for idx in [33, 133, 362, 263]:
                px, py = int(face.landmark[idx].x*w), int(face.landmark[idx].y*h)
                roi = frame[max(0,py-2):min(h,py+2), max(0,px-2):min(w,px+2)].astype(float)
                
                # if  eye area too dark, phototherapy mask is likely
                if np.mean(roi) < 35:
                    mask_active = True
                    cv2.rectangle(frame, (px-2, py-2), (px+2, py+2), (0, 0, 255), -1)
                    continue
                
                score = self.get_bili_score(roi, sensitivity_boost=1.0)
                if score > 0.25: # Threshold for Eye Yellowing
                    eye_vals.append(score)
                    bili_scores[0] = score
                    cv2.rectangle(frame, (px-2, py-2), (px+2, py+2), (0, 255, 0), 1)
            
            if len(eye_vals) >= 1: active_sites.append("EYE")

            # EARS (PINNA)
            ear_triggered = False
            for idx in [234, 454]:
                px, py = int(face.landmark[idx].x*w), int(face.landmark[idx].y*h)
                roi = frame[max(0,py-4):min(h,py+4), max(0,px-4):min(w,px+4)].astype(float)
                # Ears are skin, so they need a higher threshold (1.50)
                score = self.get_bili_score(roi)
                if score > 0.25:
                    ear_triggered = True
                    bili_scores[1] = score
                    cv2.circle(frame, (px, py), 5, (255, 255, 0), 1)
            if ear_triggered: active_sites.append("EAR")

        # FINGERNAILS
        if results_hands and results_hands.multi_hand_landmarks:
            nail_triggered = False
            for hand in results_hands.multi_hand_landmarks:
                for idx in [8, 12]: # Index and Middle fingertips
                    px, py = int(hand.landmark[idx].x*w), int(hand.landmark[idx].y*h)
                    roi = frame[max(0,py-4):min(h,py+4), max(0,px-4):min(w,px+4)].astype(float)
                    score = self.get_bili_score(roi)
                    if score > 0.2:
                        nail_triggered = True
                        bili_scores[2] = score
                        cv2.circle(frame, (px, py), 5, (0, 255, 255), 1)
            if nail_triggered: active_sites.append("NAIL")

        # If any biomarker is triggered flag jaundice
        # If mask is active, rely purely on Ear/Nail readings
        is_jaundice = len(active_sites) >= 1
        
        status = "Elevated" if is_jaundice else "NORMAL"
        color = (0, 165, 255) if is_jaundice else (0, 255, 0)
        
        if mask_active:
            cv2.putText(frame, "EYE MASK DETECTED", (10, 90), 1, 1.2, (0, 0, 255), 2)
            if not is_jaundice: status = "MASKED / MONITORING SKIN"

        # rounds scores so they don't take up the whole screen
        for i in range(3):
            if bili_scores[i] is None:
                bili_scores[i] = "Not Read"
            else:
                bili_scores[i] = round(bili_scores[i],3)
            
        cv2.putText(frame, f"Sites Triggered: {len(active_sites)}", (10, 30), 1, 1.2, color, 2)
        cv2.putText(frame, f"Status: {status}", (10, 60), 1, 1.2, color, 2)

        cv2.putText(frame, f"Bili Score: Eyes: {bili_scores[0]}, Ears: {bili_scores[1]}, Fingertips: {bili_scores[2]}", (10,90), 1,1.2, color, 2)
        
        return frame, (len(active_sites), status)
    
    def get_detected(self):
        return self.detection_counter > 30 and self.consecutive_detection_counter > 20
    
    def reset_detection_counter(self):
        self.detection_counter = 0
        self.consecutive_detection_counter = 0