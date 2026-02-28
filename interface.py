from PyQt6.QtWidgets import (QApplication, QMainWindow, QLabel, QVBoxLayout, 
                             QHBoxLayout, QWidget, QPushButton, QFileDialog, QSizePolicy, QComboBox)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt, QThread, pyqtSignal
import cv2
import sys
from torticollis_analyzer import TorticollisAnalyzer
from respiratory_analyzer import RespiratoryAnalyzer
from jaundice_analyzer import JaundiceAnalyzer
import numpy as np

class VideoWorker(QThread):
    image_ready = pyqtSignal(object)
    data_ready = pyqtSignal(int)
    resp_ready = pyqtSignal(str) # New signal for Respiratory text
    jaundice_ready = pyqtSignal(int)

    def run(self):
        self.tilt_analyzer = TorticollisAnalyzer("yolo26n-pose.pt")
        self.jaundice_analyzer = JaundiceAnalyzer()
        
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if ret:
                # 1. Run Torticollis
                frame, tilt_detected = self.tilt_analyzer.analyze_detections(frame)

                # 3. Run Jaundice
                frame, jaundice_score, status = self.jaundice_analyzer.process_frame(frame)
                
                # Send data back to GUI
                self.image_ready.emit(frame)
                self.data_ready.emit(self.tilt_analyzer.detection_counter)
                self.jaundice_ready.emit(jaundice_score)
            else:
                break
        cap.release()

class CameraWorker(QThread):
    image_ready = pyqtSignal(object)
    data_ready = pyqtSignal(object)
    
    def __init__(self, camera_index, processing_function, reset_function):
        super.__init__()
        self.camera_index = camera_index
        self.processing_function = processing_function
        self.reset_function = reset_function
        self.running = False

    def run(self):
        cap = cv2.VideoCapture(self.camera_index)
        while(self.running):
            ret, frame = cap.read
            if ret:
                processing_frame, data = self.processing_function(frame)

                self.image_ready.emit(processing_frame)
                self.data_ready.emit(data)

    def reset_stats(self):
        self.reset_function()


class IncubatorInterface(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Incubator Monitoring System")
        self.setStyleSheet("background-color: #121212; color: white;")
        
        # Initialize the analyzer for static uploads
        # (The worker thread will have its own instance for live video)
        self.tort_analyzer = TorticollisAnalyzer("yolo26n-pose.pt")
        self.resp_analyzer = RespiratoryAnalyzer()
        self.jaun_analyzer = JaundiceAnalyzer()

        # UI Elements
        self.video_label = QLabel("Select Source")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("border: 1px solid #333; background: black;")
        self.video_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.video_label.setMinimumSize(640, 480)
        
        self.counter_label = QLabel("Detection Counter: 0")

        # Dropdown for source selection
        self.source_dropdown = QComboBox()
        self.source_dropdown.addItems(["Select an Option...", "Live Stream", "Uploaded Image"])
        self.source_dropdown.currentIndexChanged.connect(self.handle_source_change)
        
        # Buttons
        self.btn_reset = QPushButton("Reset Stats")
        self.btn_reset.clicked.connect(self.reset_stats)

        # Respiratory Status 
        self.resp_label = QLabel("Breathing: Waiting...")

        # Jaundice Status
        self.jaundice_label = QLabel("Analyzing Jaundice...")

        # Layout
        layout = QHBoxLayout()
        sidebar = QVBoxLayout()
        sidebar.addWidget(QLabel("CONTROLS"))
        sidebar.addWidget(self.source_dropdown)
        sidebar.addSpacing(20)
        sidebar.addWidget(self.counter_label)
        sidebar.addWidget(self.btn_reset)
        sidebar.addWidget(self.resp_label) 
        sidebar.addWidget(self.jaundice_label) 
        sidebar.addStretch()

        layout.addWidget(self.video_label, stretch=4)
        layout.addLayout(sidebar, stretch=1)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.jaun_worker = None # We'll start this only when 'Live' is clicked
        self.tort_worker = None
        self.resp_worker = None

    def handle_source_change(self, index):
        # index = self.source_dropdown.currentIndex()

        if index == 1:
            self.start_live_feed()

        elif index == 2:
            if self.workers_defined and self.workers_running():
                self.stop_live_feed()
            self.upload_image()

        else:
            if self.workers_defined() and self.workers_running():
                self.stop_live_feed()

    def workers_defined(self) -> bool:
        return self.tort_worker and self.jaun_worker and self.resp_worker

    def workers_running(self) -> bool:
        return self.tort_worker.isRunning() and self.jaun_worker.isRunning() and self.resp_worker.isRunning()

    def upload_image(self):
        if self.workers_defined and self.workers_running():
            self.stop_live_feed()

        file_path, _ = QFileDialog.getOpenFileName(self, "Open Test Image", "", "Images (*.png *.jpg *.jpeg)")
        if not file_path:
            return

        frame = cv2.imread(file_path)
        if frame is None:
            return

        # Start with the raw frame
        current_frame = frame.copy()

        # STEP 1: Torticollis
        # try:
        current_frame = self.tilt_analyzer.process_frame(current_frame)[0]
        current_frame = self.resp_analyzer.process_frame(current_frame)[0]
        current_frame = self.jaundice_analyzer.process_frame(current_frame)[0]

        # FINAL STEP: Send to UI
        self.update_video(current_frame)

    def stop_live_feed(self):
        if self.workers_defined and self.workers_running():
            self.worker.terminate
            self.worker.wait
            self.video_label.setText("Camera Stopped")

    def start_live_feed(self):
        if not self.workers_defined or not self.workers_running():
            from interface import CameraWorker # Assuming your thread is in main_gui
            self.jaun_worker = CameraWorker(0, self.jaun_analyzer.analyze_detections, self.jaun_analyzer.reset_detection_counter)
            self.tort_worker = CameraWorker(0, self.tort_analyzer.analyze_detections, self.tort_analyzer.reset_detection_counter)
            self.resp_worker = CameraWorker(0, self.resp_analyzer.analyze_detections, self.resp_analyzer.reset_detection_counter)
            self.jaun_worker.image_ready.connect(self.update_video)
            self.tort_worker.data_ready.connect(self.update_torticollis_stats)
            self.resp_worker.data_ready.connect(self.update_resp_ui)
            self.jaun_worker.data_ready.connect(self.update_jaundice_ui)
            self.jaun_worker.image_ready
            self.worker.start()
        else:
            self.worker.terminate()

    def update_video(self, frame):
        rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        qt_img = QImage(rgb_img.data, w, h, ch * w, QImage.Format.Format_RGB888)

        pixmap = QPixmap.fromImage(qt_img).scaled(
            self.video_label.width(), self.video_label.height(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        self.video_label.setPixmap(pixmap)

    def update_resp_ui(self, status):
        self.resp_label.setText(f"Breathing: {status.upper()}")
        # You can even change the color based on the status!
        if status == "ok":
            self.resp_label.setStyleSheet("color: green;")
        else:
            self.resp_label.setStyleSheet("color: orange;")

    def update_jaundice_ui(self, count):
        self.jaundice_label.setText(f"Jaundice Detection: {count}")

    def update_torticollis_stats(self, count):
        self.counter_label.setText(f"Detection Counter: {count}")

    def reset_stats(self):
        self.tort_worker.reset_stats()
 
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = IncubatorInterface()
    window.show()         # This makes the window visible
    sys.exit(app.exec())  # This starts the loop that keeps the app running