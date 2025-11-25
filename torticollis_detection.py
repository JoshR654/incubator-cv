import cv2
from ultralytics import YOLO
import numpy as np
import streamlit as st
import threading
import time

# Optional: prefer browser-side camera via WebRTC to avoid server-side camera locking.
try:
    from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
    HAVE_WRTC = True
except Exception:
    HAVE_WRTC = False

# Constants/Thresholds for torticollis detection
ANGLE_THRESHOLD_EARS = 5
ANGLE_THRESHOLD_RELATIVE = 5
NORMAL_ANGLE = 0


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

            ear_dx = left_ear[0] - right_ear[0]
            ear_dy = left_ear[1] - right_ear[1]
            ear_angle = np.arctan2(ear_dy, ear_dx)
            ear_angle_deg = np.degrees(ear_angle)

            shoulder_midp_x = (left_shoulder[0] + right_shoulder[0]) // 2
            eyes_midp_x = (left_eye[0] + right_eye[0]) // 2
            relative_dx = eyes_midp_x - shoulder_midp_x

            shoulder_midp_y = (left_shoulder[1] + right_shoulder[1]) // 2
            eyes_midp_y = (left_eye[1] + right_eye[1]) // 2
            relative_dy = eyes_midp_y - shoulder_midp_y

            shoulder_midp = (int(shoulder_midp_x), int(shoulder_midp_y))
            eyes_midp = (int(eyes_midp_x), int(eyes_midp_y))

            relative_angle = np.arctan2(relative_dy, relative_dx)
            relative_angle_deg = np.degrees(relative_angle) + 90

            torticollis_ears_detected = abs(ear_angle_deg - NORMAL_ANGLE) > ANGLE_THRESHOLD_EARS
            torticollis_relative_detected = abs(relative_angle_deg - NORMAL_ANGLE) > ANGLE_THRESHOLD_RELATIVE

            green = (0, 255, 0)
            red = (0, 0, 255)

            ears_color = red if torticollis_ears_detected else green
            relative_color = red if torticollis_relative_detected else green

            cv2.line(annotated_frame, (int(right_ear[0]), int(right_ear[1])), (int(left_ear[0]), int(left_ear[1])), ears_color, 2)
            cv2.putText(annotated_frame, f"Ear Angle: {ear_angle_deg:.1f} deg",
                        (int(right_ear[0]), int(right_ear[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, ears_color, 2)

            cv2.line(annotated_frame, shoulder_midp, eyes_midp, relative_color, 2)
            cv2.putText(annotated_frame, f"Rel Angle: {relative_angle_deg:.1f} deg",
                        (eyes_midp[0], eyes_midp[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, relative_color, 2)

    return annotated_frame


def main_streamlit():
    st.title('Torticollis Detection — Live Webcam')

    # auto-load model (cached)
    _ = load_model()

    # copy module-level flag into a local variable to avoid UnboundLocalError
    have_wrtc = HAVE_WRTC

    # session keys
    if 'frame' not in st.session_state:
        st.session_state['frame'] = None
    if 'camera_thread' not in st.session_state:
        st.session_state['camera_thread'] = None

    # If WebRTC is available, use browser camera (recommended)
    if have_wrtc:
        st.write('Using browser camera via WebRTC (no page reloads).')

        class YoloTransformer(VideoTransformerBase):
            def __init__(self):
                self.model = load_model()

            def transform(self, frame):
                img = frame.to_ndarray(format='bgr24')
                h, w = img.shape[:2]
                target_w = 640
                if w > target_w:
                    scale = target_w / float(w)
                    small = cv2.resize(img, (target_w, int(h * scale)))
                else:
                    small = img

                annotated_small = process_frame(small, self.model)
                if annotated_small.shape[1] != w:
                    annotated = cv2.resize(annotated_small, (w, h))
                else:
                    annotated = annotated_small

                # Return BGR array (same format as `frame.to_ndarray(format='bgr24')`).
                # Converting to RGB here caused colors to appear inverted in the browser.
                return annotated

        try:
            webrtc_streamer(key='yolo-webrtc', video_transformer_factory=YoloTransformer,
                            media_stream_constraints={"video": True, "audio": False})
            return
        except Exception as e:
            st.error(f'WebRTC streamer failed: {e}. Falling back to server-side capture.')
            have_wrtc = False

    # Fallback: server-side continuous capture in a background thread (no meta-refresh)
    def camera_loop(camera_index=0, sleep_s=0.03):
        model = load_model()
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            st.error('Could not open webcam on server fallback')
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # downscale for speed
            h, w = frame.shape[:2]
            target_w = 640
            if w > target_w:
                scale = target_w / float(w)
                small = cv2.resize(frame, (target_w, int(h * scale)))
            else:
                small = frame

            annotated = process_frame(small, model)
            st.session_state['frame'] = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            time.sleep(sleep_s)

        try:
            cap.release()
        except Exception:
            pass

    # start thread if not running
    t = st.session_state.get('camera_thread')
    if t is None or not getattr(t, 'is_alive', lambda: False)():
        t = threading.Thread(target=camera_loop, args=(0,), daemon=True)
        st.session_state['camera_thread'] = t
        t.start()

    # display latest frame
    frame_placeholder = st.empty()
    frame = st.session_state.get('frame')
    if frame is not None:
        frame_placeholder.image(frame, channels='RGB')
    else:
        frame_placeholder.write('Starting webcam — please wait and allow permissions if using WebRTC.')


if __name__ == '__main__':
    main_streamlit()
