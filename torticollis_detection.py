import cv2
from ultralytics import YOLO
import numpy as np
import streamlit as st
import threading
import time

# Optional: prefer browser-side camera via WebRTC to avoid server-side camera locking.
try:
    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
    import av
    HAVE_WRTC = True
except Exception:
    HAVE_WRTC = False

# Constants/Thresholds for torticollis detection
ANGLE_THRESHOLD_EARS: float = 5
ANGLE_THRESHOLD_EYES: float = 5
ANGLE_THRESHOLD_RELATIVE_NOSE: float = 5
NORMAL_ANGLE_EARS_EYES: float = 0
NORMAL_ANGLE_RELATIVE_NOSE: float = 90
DISTANCE_THRESHOLD_EARS_SHOULDERS = 20

# Colors
green = (0, 255, 0)
red = (0, 0, 255)
blue = (255, 0, 0)

@st.cache_resource
def load_model():
    return YOLO('YOLO_POSE_MODEL.pt')


def process_frame(frame, model):
    """Run pose estimation on a frame and return an annotated BGR image."""
    results = model(frame, stream=True)
    annotated_frame = frame.copy()

    for r in results:
        annotated_frame = r.plot()
        keypoints = getattr(r, 'keypoints', None)
        if keypoints is None:
            continue
        coords_tensor = keypoints.data

        for person_keypoints in coords_tensor:
            person_xy = person_keypoints[:, 0:2].int().cpu().numpy()

            # guard against missing keypoints
            if person_xy.shape[0] < 7:
                continue

            left_eye = person_xy[1]
            right_eye = person_xy[2]
            right_ear = person_xy[4]
            left_ear = person_xy[3]
            right_shoulder = person_xy[6]
            left_shoulder = person_xy[5]
            nose = person_xy[0]

            # Ear angle
            ears_deteced = analyzeAngle(annotated_frame, left_ear, right_ear, "Ear Angle", NORMAL_ANGLE_EARS_EYES, ANGLE_THRESHOLD_EARS)

            # Eye angle
            eyes_detected = analyzeAngle(annotated_frame, right_eye, left_eye, "Eye Angle", NORMAL_ANGLE_EARS_EYES, ANGLE_THRESHOLD_EYES)

            # Relative Eyes -> Nose angle
            eyes_midp = np.ndarray([(right_eye[0] + left_eye[0]) // 2, (right_eye[1] + left_eye[1]) // 2])
            eyes_nose_detected = analyzeAngle(annotated_frame, nose, eyes_midp, "Relative Eyes -> Nose", NORMAL_ANGLE_RELATIVE_NOSE, ANGLE_THRESHOLD_RELATIVE_NOSE)

            # Comparing Shoulder -> Ear distance
            shoulder = compareDist(annotated_frame, np.ndarray([right_eye, right_shoulder], [left_eye, left_shoulder]))
            
            if sum([ears_deteced, eyes_detected, eyes_nose_detected, shoulder_ear_detected]) >= 3:
                cv2.putText(annotated_frame, "Torticollis Detected!", (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, red, 3)

    return annotated_frame

def compareDist(annotated_frame, rightPair: np.ndarray, leftPair: np.ndarray) -> bool:
    rightDist = dist(rightPair[0], rightPair[1])
    leftDist = dist(leftPair[0], leftPair[1])

    detected = abs(rightDist - leftDist) > DISTANCE_THRESHOLD_EARS_SHOULDERS

    rightLonger = rightDist - leftDist > 0

    rightColor = blue if rightLonger else green
    cv2.line(annotated_frame, rightPair[0], rightPair[1], rightColor, 2)
    leftColor = green if rightLonger else blue
    cv2.line(annotated_frame, leftPair[0], leftPair[1], leftColor, 2)

    return detected

def dist(firstPoint: np.ndarray, secondPoint: np.ndarray) -> float:
    dx = abs(firstPoint[0] - secondPoint[0])
    dy = abs(firstPoint[1] - secondPoint[1])
    distance = np.sqrt(dx ** 2 + dy ** 2)

    return distance

def analyzeAngle(annotated_frame, firstPoint: np.ndarray, secondPoint: np.ndarray, detectionName: str, normalAngle: float, angleThreshold: float) -> bool:
     # Measuring ear angle
    dx = firstPoint[0] - secondPoint[0]
    dy = firstPoint[1] - secondPoint[1]
    angle = np.arctan2(dy, dx)
    angle_deg = np.degrees(angle)

    # Ear angle analysis
    detected = abs(angle_deg - normalAngle) > angleThreshold
    color = red if detected else green
    cv2.line(annotated_frame, (int(firstPoint[0]), int(firstPoint[1])), (int(secondPoint[0]), int(secondPoint[1])), color, 2)
    cv2.putText(annotated_frame, f"{detectionName}: {angle_deg:.1f} deg",
                (int(secondPoint[0]), int(secondPoint[1]) - 10),
    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return detected

class YoloProcessor(VideoProcessorBase):
    def __init__(self):
        self.model = load_model()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        
        # Process the image
        annotated_img = process_frame(img, self.model)
        
        return av.VideoFrame.from_ndarray(annotated_img, format="bgr24")

def main():
    st.title("Torticollis Detection")
    
    # This is the only thing that needs to run
    webrtc_streamer(
        key="torticollis-check",
        video_processor_factory=YoloProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True, # Critical for keeping the UI responsive
    )

if __name__ == "__main__":
    main()