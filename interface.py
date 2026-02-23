import sys
import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget, QLabel, QVBoxLayout, QHBoxLayout
from PyQt6.QtCore import QTimer, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from ultralytics import YOLO

class InferenceThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    data_signal = pyqtSignal(dict)

    def run(self):
        # Load model (Mac uses Metal/MPS automatically if available)
        model = YOLO('yolov8n-pose.pt') 
        
        # On Mac, index 0 is usually the built-in FaceTime HD camera
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            if not ret: continue

            # --- YOUR PIPELINE LOGIC ---
            results = model(frame, verbose=False)
            torticollis_count = 0
            
            if len(results) > 0 and results[0].keypoints is not None:
                # Plot the skeletons
                frame = results[0].plot()
                
                # Simple tilt logic example (Ear Angle)
                coords = results[0].keypoints.data[0].cpu().numpy()
                if coords.shape[0] > 4:
                    left_ear, right_ear = coords[3][:2], coords[4][:2]
                    detected, angle = analyzeAngle(frame, left_ear, right_ear, "Ear", 0, 5)
                    
                    # Send info back to UI
                    self.data_signal.emit({
                        "tilt": f"{angle:.1f}°",
                        "status": "TILT DETECTED" if detected else "NORMAL"
                    })

            self.change_pixmap_signal.emit(frame)

class MacMonitor(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Incubator Pipeline Test")
        self.setMinimumSize(1000, 700)
        self.setStyleSheet("background-color: #1e1e1e; color: #ffffff;")

        # UI Elements
        self.video_label = QLabel("Starting Camera...")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.tilt_val = QLabel("--")
        self.status_val = QLabel("IDLE")
        
        # Layout
        main_layout = QHBoxLayout()
        side_bar = QVBoxLayout()
        
        side_bar.addWidget(QLabel("HEAD TILT:"))
        side_bar.addWidget(self.tilt_val)
        side_bar.addWidget(QLabel("STATUS:"))
        side_bar.addWidget(self.status_val)
        side_bar.addStretch()

        main_layout.addWidget(self.video_label, stretch=4)
        main_layout.addLayout(side_bar, stretch=1)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        # Threading
        self.thread = InferenceThread()
        self.thread.change_pixmap_signal.connect(self.update_frame)
        self.thread.data_signal.connect(self.update_labels)
        self.thread.start()

    def update_frame(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        qt_img = QImage(rgb_image.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_img).scaled(
            self.video_label.width(), self.video_label.height(), Qt.AspectRatioMode.KeepAspectRatio))

    def update_labels(self, data):
        self.tilt_val.setText(data['tilt'])
        self.status_val.setText(data['status'])
        self.status_val.setStyleSheet("color: red;" if "TILT" in data['status'] else "color: green;")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MacMonitor()
    window.show()
    sys.exit(app.exec())