import cv2
import numpy as np
import time

class JaundiceAnalyzer:
    S_BETWEEN_READINGS = 0.5

    def __init__(self):
        # Thresholds (Heuristic only - NOT CLINICAL)
        # In Lab color, 'b' represents the yellow-blue axis. 
        # Positive values are yellow.
        self.YELLOW_THRESHOLD = -15 
        self.start = time.time()
        self.detection_counter = 0
        self.detected = False
        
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
        # If the reading comes back positive, add to the detection counter
        if results[1][0] > self.YELLOW_THRESHOLD:
            detected = True

        # Return the annotated frame and whether the detection is positive at the moment
        return annotated_frame, detected
    
    def process_frame(self, frame):
        """
        Analyzes the yellow pigment levels in the skin.
        """
        # 1. Convert to LAB color space
        # L = Lightness, a = Green/Red, b = Blue/Yellow
        lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab_frame)

        # 2. Create a skin mask (Simple heuristic)
        # We only want to analyze skin, not the incubator or blankets
        # Skin usually has specific ranges in 'a' and 'b'
        skin_mask = cv2.inRange(lab_frame, np.array([0, 133, 77]), np.array([255, 173, 127]))
        
        # 3. Calculate mean 'b' (yellow) value within the skin area
        yellow_pixels = cv2.bitwise_and(b, b, mask=skin_mask)
        mean_yellow = cv2.mean(b, mask=skin_mask)[0]
        
        # 4. Normalize (Lab 'b' is usually offset by 128 in OpenCV)
        # Shift so that 0 is neutral
        jaundice_score = mean_yellow - 128
        
        # 5. Determine Status
        status = "Normal"
        color = (0, 255, 0)
        if jaundice_score > self.YELLOW_THRESHOLD:
            status = "Elevated Yellowness"
            color = (0, 165, 255) # Orange

        # Visualization
        annotated = frame.copy()
        cv2.putText(annotated, f"Jaundice Index: {jaundice_score:.1f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(annotated, f"Jaundice Status: {status}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return annotated, (jaundice_score, status)
    
    def get_detected(self):
        return self.detection_counter > 30
    
    def reset_detection_counter(self):
        self.detection_counter = 0

    def get_eye_sclera_mask(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define range for "Yellowish-White"
        # Hue: 20-35 (Yellow range)
        # Saturation: 20-150 (Low to mid; avoids pure white and deep skin tones)
        # Value: 150-255 (High; ensures we are looking at the bright part of the eye)
        lower_yellow_white = np.array([20, 20, 150])
        upper_yellow_white = np.array([35, 150, 255])
        
        mask = cv2.inRange(hsv, lower_yellow_white, upper_yellow_white)
        return mask