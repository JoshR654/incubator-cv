import cv2
import numpy as np
import time
import mediapipe as mp
import collections

class JaundiceAnalyzer:
    S_BETWEEN_READINGS = 0.5

    def __init__(self):
        # These will now work after the downgrade
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_hands = mp.solutions.hands
        
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True
        )
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2
        )
        
        self.YELLOW_THRESHOLD = 12
        self.detection_counter = 0
        self.start = time.time()
        self.score_buffer = collections.deque(maxlen=10)

    def analyze_detections(self, frame) -> tuple:
        elapsed = time.time() - self.start
        annotated_frame = frame.copy()

        # If the last reading was over a minute ago, read again
        if elapsed > self.S_BETWEEN_READINGS:
            results = self.process_frame(frame)
            annotated_frame = results[0]
            # If the reading comes back positive, add to the detection counter
            if results[1][0] > self.YELLOW_THRESHOLD:
                self.detection_counter += 1

        # Return the annotated frame and whether the detection counter is over 30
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
        """
        Helper to run MediaPipe Face and Hand tracking.
        """
        # MediaPipe needs RGB, but OpenCV uses BGR
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        face_results = self.face_mesh.process(rgb_frame)
        hand_results = self.hands.process(rgb_frame)
        
        return face_results, hand_results

    def calculate_confidence(self, eye_count, hand_count, avg_L):
        """
        Returns a score from 0-100 based on data quality.
        """
        confidence = 0
        # Points for finding landmarks (Max 60)
        confidence += (eye_count * 10)  # 4 eyes landmarks = 40 pts
        confidence += (hand_count * 4)  # 5 fingers per hand = 20 pts
        
        # Points for lighting (Max 40)
        # Ideal L is between 150 and 220
        if 130 < avg_L < 240:
            confidence += 40
        elif avg_L > 80:
            confidence += 20
            
        return min(confidence, 100)

    def process_frame(self, frame):
        results_face, results_hands = self.get_landmarks(frame)
        h, w, _ = frame.shape
        annotated = frame.copy()
        
        eye_scores = []
        peripheral_scores = []

        def get_sclera_index(img, cx, cy, size=2):
            y1, y2 = max(0, cy-size), min(h, cy+size+1)
            x1, x2 = max(0, cx-size), min(w, cx+size+1)
            roi = img[y1:y2, x1:x2].astype(float)
            if roi.size == 0: return None
            avg = np.mean(roi, axis=(0, 1))
            b, g, r = avg[0], avg[1], avg[2]
            
            # SCLERA RATIO: In a white eye, R/B is ~1.1. 
            # In Jaundice, R/B climbs significantly (often > 1.6)
            return r / (b + 1e-6)

        if results_face and results_face.multi_face_landmarks:
            for face in results_face.multi_face_landmarks:
                # 1. MONITOR EYES (Sclera focus)
                for idx in [33, 133, 362, 263]:
                    px, py = int(face.landmark[idx].x * w), int(face.landmark[idx].y * h)
                    
                    # MASK CHECK:
                    # Red if too dark (fabric) or extremely blue (phototherapy lamp)
                    roi_sample = frame[max(0,py-1):py+1, max(0,px-1):px+1].astype(float)
                    avg_sample = np.mean(roi_sample, axis=(0,1))
                    
                    if np.mean(avg_sample) > 40 and avg_sample[0] < (avg_sample[1] * 1.4):
                        val = get_sclera_index(frame, px, py)
                        if val:
                            eye_scores.append(val)
                            # Draw GREEN if reading is taken
                            cv2.rectangle(annotated, (px-2, py-2), (px+2, py+2), (0, 255, 0), 1)
                    else:
                        # RED = Eye covered by mask or obstructed
                        cv2.rectangle(annotated, (px-2, py-2), (px+2, py+2), (0, 0, 255), -1)

                # 2. PERIPHERAL BACKUP (Ears)
                for idx in [234, 454]:
                    val = get_sclera_index(frame, int(face.landmark[idx].x*w), int(face.landmark[idx].y*h))
                    if val: peripheral_scores.append(val)

        # 3. DECISION LOGIC: THE R/B THRESHOLD
        is_jaundice = False
        score = 1.0
        method = "None"

        if eye_scores:
            score = np.mean(eye_scores)
            # Threshold: 1.35 is the "caution" zone for ocular jaundice
            is_jaundice = score > 1.35
            method = "Ocular Sclera"
        elif peripheral_scores:
            score = np.mean(peripheral_scores)
            # Skin is naturally more "Red" than the white of an eye
            is_jaundice = score > 1.85 
            method = "Peripheral Skin"

        # 4. UI
        status = "Elevated" if is_jaundice else "Normal"
        color = (0, 165, 255) if is_jaundice else (0, 255, 0)
        cv2.putText(annotated, f"Status: {status} ({method})", (10, 30), 1, 1.3, color, 2)
        cv2.putText(annotated, f"R/B Ratio: {score:.2f}", (10, 60), 1, 1.1, color, 2)
        
        return annotated, (score, status)

    def get_detected(self):
        return self.detection_counter > 30