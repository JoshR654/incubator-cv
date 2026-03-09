import cv2
import numpy as np
import time
from collections import deque

class RespiratoryAnalyzer:
    S_BETWEEN_READINGS = 60

    def __init__(self):
        # Configuration
        self.roi_ratio = 0.4
        self.alpha = 0.3  # Smoothing factor
        self.window_seconds = 0.5
        
        # State variables
        self.last_frame_gray = None
        self.sternum_x_filtered = None
        self.motion_history = deque(maxlen=900)  # ~30 seconds at 30fps

        # Detection tracking variables
        self.detection_counter = 0
        self.start = time.time()
        
    def analyze_detections(self, frame) -> tuple:
        elapsed = time.time() - self.start
        annotated_frame = frame.copy()

        # If the last reading was over a minute ago, read again
        if elapsed > self.S_BETWEEN_READINGS:
            results = self.process_frame(frame)
            annotated_frame = results[0]
            # If the reading comes back positive, add to the detection counter
            status = results[1][0]
            if not status == "ok" or not status == "unknown" or not status == "No data" or not status == "collecting" or not status == "..." or not status == "Stable rhythm":
                self.detection_counter += 1

        # Return the annotated frame and whether the detection counter is over 30
        return annotated_frame, self.get_detected()
    
    def analyze_single_frame(self, frame) -> tuple:
        annotated_frame = frame.copy()

        results = self.process_frame(frame)
        annotated_frame = results[0]
        # If the reading comes back positive, add to the detection counter
        status = results[1][0]
        detected = False
        if not status == "ok" or not status == "unknown" or not status == "No data" or not status == "collecting" or not status == "..." or not status == "Stable rhythm":
            detected = True

        # Return the annotated frame and whether the detection comes back positive
        return annotated_frame, detected

    def process_frame(self, frame):
        """
        Main entry point. Logic mirrored from your prototype but 
        returning (annotated_frame, status_text, altitude)
        """
        h, w = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        now = time.time()

        # 1. Compute ROI
        x1, y1, x2, y2 = self.compute_chest_roi(frame_gray)
        chest_roi = frame_gray[y1:y2, x1:x2]

        # 2. Estimate Sternum Position via Motion Centroid
        sternum_x = (x1 + x2) // 2
        sternum_y = (y1 + y2) // 2

        if self.last_frame_gray is not None:
            prev_roi = self.last_frame_gray[y1:y2, x1:x2]
            if prev_roi.shape == chest_roi.shape:
                diff = cv2.absdiff(chest_roi, prev_roi)
                total_motion = float(np.sum(diff))
                
                if total_motion > 1e-3:
                    col_sums = diff.sum(axis=0).astype(np.float32)
                    row_sums = diff.sum(axis=1).astype(np.float32)
                    
                    x_coords = np.arange(diff.shape[1], dtype=np.float32)
                    y_coords = np.arange(diff.shape[0], dtype=np.float32)

                    centroid_x_local = float(np.sum(col_sums * x_coords) / (total_motion + 1e-6))
                    centroid_y_local = float(np.sum(row_sums * y_coords) / (total_motion + 1e-6))

                    sternum_x = int(x1 + centroid_x_local)
                    sternum_y = int(y1 + centroid_y_local)

        # 3. Temporal Smoothing
        if self.sternum_x_filtered is None:
            self.sternum_x_filtered = sternum_x
        else:
            self.sternum_x_filtered = int(self.alpha * sternum_x + (1 - self.alpha) * self.sternum_x_filtered)

        self.last_frame_gray = frame_gray

        # 4. Spine Distance (Altitude)
        spine_x = w // 2
        altitude = abs(self.sternum_x_filtered - spine_x)
        self.motion_history.append((now, altitude))

        # 5. Analyze Motion
        state, explanation = self.analyze_motion()

        # 6. Visualization
        annotated = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        # Draw Spine
        cv2.line(annotated, (spine_x, int(h*0.25)), (spine_x, int(h*0.9)), (0, 255, 0), 2)
        # Draw ROI
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 1)
        # Draw Sternum + Altitude line
        cv2.circle(annotated, (self.sternum_x_filtered, sternum_y), 6, (0, 0, 255), -1)
        cv2.line(annotated, (self.sternum_x_filtered, sternum_y), (spine_x, sternum_y), (0, 255, 255), 2)
        
        # On-screen text
        color = (0, 255, 0) if state == "ok" else (0, 165, 255)
        cv2.putText(annotated, f"Resp Status: {state.upper()}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return annotated, (state, altitude)

    def compute_chest_roi(self, frame_gray):
        h, w = frame_gray.shape[:2]
        roi_w, roi_h = int(w * self.roi_ratio), int(h * self.roi_ratio)
        x1 = w // 2 - roi_w // 2
        y1 = h // 2
        return x1, y1, x1 + roi_w, y1 + roi_h

    def analyze_motion(self):
        if not self.motion_history:
            return "unknown", "No data"

        now = self.motion_history[-1][0]
        recent = [v for (t, v) in self.motion_history if now - t <= self.window_seconds]
        
        if len(recent) < 3:
            return "collecting", "..."

        arr = np.array(recent, dtype=np.float32)
        mean_motion = float(np.mean(arr))
        motion_std = float(np.std(arr))

        if mean_motion < 2.0: return "low_motion", "Possible apnea/shallow"
        if motion_std > 15.0: return "erratic", "Movement noise"
        return "ok", "Stable rhythm"
    
    def get_detected(self):
        return self.detection_counter > 30
    
    def reset_detection_counter(self):
        self.detection_counter = 0