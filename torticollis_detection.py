import cv2
from ultralytics import YOLO
import numpy as np
import streamlit as st
import threading
import time

# Optional: prefer browser-side camera via WebRTC to avoid server-side camera locking.
try:
    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
    import av
    HAVE_WRTC = True
except Exception:
    HAVE_WRTC = False

# Define the STUN servers (standard for WebRTC to find the camera)
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# Constants/Thresholds for torticollis detection
ANGLE_THRESHOLD_EARS: float = 3
ANGLE_THRESHOLD_EYES: float = 4
ANGLE_THRESHOLD_RELATIVE_NOSE: float = 5
NORMAL_ANGLE_EARS_EYES: float = 0
NORMAL_ANGLE_RELATIVE_NOSE: float = 90
DISTANCE_THRESHOLD_EARS_SHOULDERS = 10

# Colors
green = (0, 255, 0)
red = (0, 0, 255)
blue = (255, 0, 0)

@st.cache_resource
def load_model():
    return YOLO('YOLO_POSE_MODEL.pt')

import cv2
from ultralytics import YOLO
import numpy as np
import streamlit as st
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

def process_frame(frame, model):
    # Use stream=False for more stable single-frame processing in threads
    results = model(frame, verbose=False)
    annotated_frame = frame.copy()

    for r in results:
        if r.keypoints is None: continue
        
        # Get keypoints and move to cpu once
        coords = r.keypoints.data[0].cpu().numpy()

        if coords.shape[0] < 7: continue

        # Keypoint mapping
        nose = coords[0][:2]
        left_eye, right_eye = coords[1][:2], coords[2][:2]
        left_ear, right_ear = coords[3][:2], coords[4][:2]
        left_sh, right_sh = coords[5][:2], coords[6][:2]

        # Shoulder angle for reference
        sh_ang = findAngleDeg(left_sh, right_sh)

        # Ear Angle
        ears_detected = analyzeAngle(annotated_frame, left_ear, right_ear, "Ear", NORMAL_ANGLE_EARS_EYES, sh_ang, ANGLE_THRESHOLD_EARS)

        # Eye Angle
        eyes_detected = analyzeAngle(annotated_frame, left_eye, right_eye, "Eye", NORMAL_ANGLE_EARS_EYES, sh_ang, ANGLE_THRESHOLD_EYES)

        # Nose/Eye Midpoint Angle
        eyes_midp = np.array([(right_eye[0] + left_eye[0]) / 2, (right_eye[1] + left_eye[1]) / 2])
        eyes_nose_detected = analyzeAngle(annotated_frame, nose, eyes_midp, "Nose-Rel", NORMAL_ANGLE_RELATIVE_NOSE, sh_ang, ANGLE_THRESHOLD_RELATIVE_NOSE)

        # Shoulder-Ear Distance comparison
        shoulder_ear_detected = compareDist(annotated_frame, (right_ear, right_sh), (left_ear, left_sh))

        detected = sum([ears_detected, eyes_detected, eyes_nose_detected, shoulder_ear_detected]) >= 3
    
        # Final Decision Logic
        if detected:
            cv2.putText(annotated_frame, "TORTICOLLIS DETECTED", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    return annotated_frame

def compareDist(annotated_frame, rightPair, leftPair) -> bool:
    # Use standard distance formula
    distR = np.linalg.norm(rightPair[0] - rightPair[1])
    distL = np.linalg.norm(leftPair[0] - leftPair[1])

    detected = abs(distR - distL) > DISTANCE_THRESHOLD_EARS_SHOULDERS

    color = red if detected else green
    
    # Draw lines
    cv2.line(annotated_frame, tuple(rightPair[0].astype(int)), tuple(rightPair[1].astype(int)), color, 2)
    cv2.line(annotated_frame, tuple(leftPair[0].astype(int)), tuple(leftPair[1].astype(int)), color, 2)
    # cv2.putText(annotated_frame, f"Delta {abs(distR-distL)}", (100,100), cv2.FONT_HERSHEY_COMPLEX, 1.2, (0,0,255), 3)
    
    return detected

def analyzeAngle(annotated_frame, p1, p2, label, normal, sh_ang, threshold) -> bool:
    angle_deg = findAngleDeg(p1, p2)
    
    delta = abs(angle_deg - sh_ang - normal)
    detected = delta > threshold
    color = (0, 0, 255) if detected else (0, 255, 0)
    
    cv2.line(annotated_frame, tuple(p1.astype(int)), tuple(p2.astype(int)), color, 2)
    cv2.putText(annotated_frame, f"{label} delta: {delta:.1f}", 
                (int(p2[0]), int(p2[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1) 
    return detected

def findAngleDeg(p1, p2) -> float:
    dx, dy = p1[0] - p2[0], p1[1] - p2[1]
    angle_deg = np.degrees(np.arctan2(dy, dx))

    return angle_deg

class YoloProcessor(VideoProcessorBase):
    def __init__(self):
        self.model = load_model()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        try:
            annotated_img = process_frame(img, self.model)
            return av.VideoFrame.from_ndarray(annotated_img, format="bgr24")
        except Exception as e:
            # This will print errors in processing
            print(f"Error in processing: {e}")
            return av.VideoFrame.from_ndarray(img, format="bgr24")

def main():
    st.title("Torticollis Detection")
    
    # 1. Sidebar for selection
    mode = st.sidebar.selectbox("Choose Input Mode", ["Webcam", "Upload Image"])
    model = load_model()

    if mode == "Webcam":
        # WebRTC logic
        webrtc_streamer(
            key="torticollis-check",
            video_processor_factory=YoloProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

    else:
        # Image Upload Logic
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            # Convert the file to an OpenCV image
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, 1)

            # Run pipeline
            annotated_image = process_frame(image, model)

            # Display the result
            # Streamlit needs RGB, OpenCV uses BGR
            st.image(annotated_image, channels="BGR", use_container_width=True)
            st.success("Analysis Complete")

if __name__ == "__main__":
    main()