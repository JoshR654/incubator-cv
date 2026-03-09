import cv2
import numpy as np
from ultralytics import YOLO
import time

class TorticollisSeizureAnalyzer:
    # Constants/Thresholds for torticollis detection
    ANGLE_THRESHOLD_EARS: float = 3
    ANGLE_THRESHOLD_EYES: float = 4
    ANGLE_THRESHOLD_RELATIVE_NOSE: float = 5
    NORMAL_ANGLE_EARS_EYES: float = 0
    NORMAL_ANGLE_RELATIVE_NOSE: float = 90
    DISTANCE_THRESHOLD_EARS_SHOULDERS = 10
    S_BETWEEEN_READINGS_TORTICOLLIS = 1
    S_BETWEEEN_READINGS_SEIZURE = 3
    SEIZURE_MOVEMENT_THRESHOLD = 10 # calculated in pixels per second

    # Colors
    green = (0, 255, 0)
    red = (0, 0, 255)
    blue = (255, 0, 0)

    def __init__(self, model_path):
        self.model = self.load_model(model_path)
        self.torticollis_start = time.time()
        self.seizure_start = time.time()
        self.torticollis_detection_counter = 0
        self.seizure_detection_counter = 0
        self.prev_keypoints = None
        self.last_seizure_reading = time.time()

    def load_model(self, model_path):
        return YOLO(model_path)
    
    def analyze_detections(self, frame) -> tuple:
        torticollis_elapsed = time.time() - self.torticollis_start
        seizure_elapsed = time.time() - self.seizure_start
        annotated_frame = frame.copy()

        if seizure_elapsed > self.S_BETWEEEN_READINGS_SEIZURE or torticollis_elapsed > self.S_BETWEEEN_READINGS_TORTICOLLIS:
            model_results = self.model(annotated_frame, verbose=False)

        # If the last reading was over a minute ago, read again
        if torticollis_elapsed > self.S_BETWEEEN_READINGS_TORTICOLLIS:
            results = self.process_torticollis(annotated_frame, model_results)
            annotated_frame = results[0]
            # If the reading comes back positive, add to the detection counter
            if results[1]: self.torticollis_detection_counter += 1
            self.torticollis_start = time.time()

        if seizure_elapsed > self.S_BETWEEEN_READINGS_SEIZURE:
            results = self.process_seizure(annotated_frame, model_results)
            annotated_frame = results[0]
            if results[1]: self.seizure_detection_counter += 1
            self.seizure_start = time.time()

        # Return the annotated frame and whether the detection counter is over 30
        return annotated_frame, (self.get_torticollis_detected(), self.get_seizure_detected())
    
    def analyze_single_frame(self, frame) -> tuple:
        annotated_frame = frame.copy()
        model_results = self.model(annotated_frame, verbose=False)

        # Reading torticollis
        # If the last reading was over a minute ago, read again
        results_tort = self.process_torticollis(annotated_frame, model_results)
        annotated_frame = results_tort[0]

        # Return the annotated frame and whether the detections have come back positive
        return annotated_frame, results_tort[1]

    def reset_detection_counter(self):
        self.torticollis_detection_counter = 0
        self.seizure_detection_counter = 0

    def get_torticollis_detected(self) -> bool:
        return self.torticollis_detection_counter > 30

    def get_seizure_detected(self) -> bool:
        return self.seizure_detection_counter > 30
    
    def process_seizure(self, frame, model_results) -> tuple:
        # 1. Calculate time difference correctly (Current - Last)
        current_time = time.time()
        elapsed = current_time - self.last_seizure_reading
        
        annotated_frame = frame.copy()
        detected = False
        
        # Ensure elapsed is not zero to avoid DivisionByZero errors
        if elapsed <= 0:
            elapsed = 0.001 

        for r in model_results:
            # Check if keypoints were actually detected
            if r.keypoints is None or len(r.keypoints.data) == 0: 
                continue # Skip to next result if empty
            
            # Get keypoints and move to cpu
            coords = r.keypoints.data[0].cpu().numpy()

            # --- THE FIX: Handle the first frame or missing data ---
            if self.prev_keypoints is None:
                self.prev_keypoints = coords
                self.last_seizure_reading = current_time
                return annotated_frame, False 

            # Ensure coords has enough keypoints for the indices we want
            if coords.shape[0] < 17: 
                continue

            # 2. Focus on limb keypoints (Wrists: 9, 10; Ankles: 15, 16)
            limb_indices = [9, 10, 15, 16]
            try:
                current_limbs = coords[limb_indices, :2]
                prev_limbs = self.prev_keypoints[limb_indices, :2]

                # 3. Calculate Euclidean Distance and Velocity
                distances = np.linalg.norm(current_limbs - prev_limbs, axis=1)
                movement_index = np.mean(distances)
                average_velocity = movement_index / elapsed

                # 4. Check against Threshold
                if average_velocity > self.SEIZURE_MOVEMENT_THRESHOLD:
                    detected = True
                    cv2.putText(annotated_frame, "HIGH MOVEMENT ALERT", (50, 100), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            except Exception as e:
                print(f"Error calculating movement: {e}")
                continue
                
        # 5. Update state for the next frame
        self.prev_keypoints = coords
        self.last_seizure_reading = current_time

        return annotated_frame, detected


    def process_torticollis(self, frame, model_results) -> tuple:
        # Use stream=False for more stable single-frame processing in threads
        results = model_results
        annotated_frame = frame.copy()

        for r in results:
            if r.keypoints is None or len(r.keypoints.data) == 0: 
                return frame, False
            
            # Get keypoints and move to cpu once
            coords = r.keypoints.data[0].cpu().numpy()

            if coords.shape[0] < 7: continue

            # Keypoint mapping
            nose = coords[0][:2]
            left_eye, right_eye = coords[1][:2], coords[2][:2]
            left_ear, right_ear = coords[3][:2], coords[4][:2]
            left_sh, right_sh = coords[5][:2], coords[6][:2]

            # Shoulder angle for reference
            sh_ang = self.findAngleDeg(left_sh, right_sh)

            # Ear Angle
            ears_detected = self.analyzeAngle(annotated_frame, left_ear, right_ear, "Ear", self.NORMAL_ANGLE_EARS_EYES, sh_ang, self.ANGLE_THRESHOLD_EARS)

            # Eye Angle
            eyes_detected = self.analyzeAngle(annotated_frame, left_eye, right_eye, "Eye", self.NORMAL_ANGLE_EARS_EYES, sh_ang, self.ANGLE_THRESHOLD_EYES)

            # Nose/Eye Midpoint Angle
            eyes_midp = np.array([(right_eye[0] + left_eye[0]) / 2, (right_eye[1] + left_eye[1]) / 2])
            eyes_nose_detected = self.analyzeAngle(annotated_frame, nose, eyes_midp, "Nose-Rel", self.NORMAL_ANGLE_RELATIVE_NOSE, sh_ang, self.ANGLE_THRESHOLD_RELATIVE_NOSE)

            # Shoulder-Ear Distance comparison
            shoulder_ear_detected = self.compareDist(annotated_frame, (right_ear, right_sh), (left_ear, left_sh))

            detected = sum([ears_detected, eyes_detected, eyes_nose_detected, shoulder_ear_detected]) >= 3
        
            # Final Decision Logic
            if detected:
                cv2.putText(annotated_frame, "TORTICOLLIS DETECTED", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 2)

        return (annotated_frame, detected)
        
    def compareDist(self, annotated_frame, rightPair, leftPair) -> bool:
        # Use standard distance formula
        distR = np.linalg.norm(rightPair[0] - rightPair[1])
        distL = np.linalg.norm(leftPair[0] - leftPair[1])

        detected = abs(distR - distL) > self.DISTANCE_THRESHOLD_EARS_SHOULDERS

        color = self.red if detected else self.green
        
        # Draw lines
        cv2.line(annotated_frame, tuple(rightPair[0].astype(int)), tuple(rightPair[1].astype(int)), color, 2)
        cv2.line(annotated_frame, tuple(leftPair[0].astype(int)), tuple(leftPair[1].astype(int)), color, 2)
        # cv2.putText(annotated_frame, f"Delta {abs(distR-distL)}", (100,100), cv2.FONT_HERSHEY_COMPLEX, 1.2, (0,0,255), 3)
        
        return detected

    def analyzeAngle(self, annotated_frame, p1, p2, label, normal, sh_ang, threshold) -> bool:
        angle_deg = self.findAngleDeg(p1, p2)
        
        delta = abs(angle_deg - sh_ang - normal)
        detected = delta > threshold
        color = (0, 0, 255) if detected else (0, 255, 0)
        
        cv2.line(annotated_frame, tuple(p1.astype(int)), tuple(p2.astype(int)), color, 2)
        cv2.putText(annotated_frame, f"{label} delta: {delta:.1f}", 
                    (int(p2[0]), int(p2[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1) 
        return detected

    def findAngleDeg(self, p1, p2) -> float:
        dx, dy = p1[0] - p2[0], p1[1] - p2[1]
        angle_deg = np.degrees(np.arctan2(dy, dx))

        return angle_deg