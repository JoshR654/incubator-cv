from PyQt6.QtWidgets import (QApplication, QMainWindow, QLabel, QVBoxLayout, 
                             QHBoxLayout, QWidget, QPushButton, QFileDialog, QSizePolicy, QComboBox)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt, QThread, pyqtSignal
import cv2
import sys
from torticollis_analyzer import TorticollisAnalyzer

class VideoWorker(QThread):
    image_ready = pyqtSignal(object)
    data_ready = pyqtSignal(int)

    def run(self):
        # Use the correct model name we discussed earlier
        self.analyzer = TorticollisAnalyzer("yolo26n-pose.pt")
        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if ret:
                # Process the frame and emit signals back to the UI
                annotated_frame, detected = self.analyzer.analyze_detections(frame)
                self.image_ready.emit(annotated_frame)
                self.data_ready.emit(self.analyzer.detection_counter)
            else:
                break
        cap.release()

class IncubatorInterface(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Incubator Monitoring System")
        self.setStyleSheet("background-color: #121212; color: white;")
        
        # Initialize the analyzer for static uploads
        # (The worker thread will have its own instance for live video)
        self.analyzer = TorticollisAnalyzer("yolo26n-pose.pt")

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
        self.source_dropdown.currentIndexChanged.connect(self.handle_source_change())
        
        # Buttons
        self.btn_reset = QPushButton("Reset Stats")
        self.btn_reset.clicked.connect(self.reset_stats)

        # Layout
        layout = QHBoxLayout()
        sidebar = QVBoxLayout()
        sidebar.addWidget(QLabel("CONTROLS"))
        sidebar.addWidget(self.source_dropdown)
        sidebar.addSpacing(20)
        sidebar.addWidget(self.counter_label)
        sidebar.addWidget(self.btn_reset)
        sidebar.addStretch()

        layout.addWidget(self.video_label, stretch=4)
        layout.addLayout(sidebar, stretch=1)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.worker = None # We'll start this only when 'Live' is clicked

    def handle_source_change(self):
        index = self.source_dropdown.currentIndex


        if index == 1:
            self.start_live_feed()

        elif index == 2:
            if self.worker and self.worker.isRunning():
                self.stop_live_feed()
            self.upload_image()

        else:
            if self.worker and self.worker.isRunning():
                self.stop_live_feed()

    def upload_image(self):
        # 1. Stop live feed if it's running
        if self.worker and self.worker.isRunning():
            self.stop_live_feed

        # 2. Open file explorer
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Test Image", "", "Images (*.png *.jpg *.jpeg)"
        )

        if file_path:
            # 3. Process the static image
            frame = cv2.imread(file_path)
            if frame is not None:
                # We use the direct process_frame method here for immediate results
                annotated_frame, detected = self.analyzer.process_frame(frame)
                
                # 4. Update UI
                self.update_video(annotated_frame)
                if detected:
                    # In a real scenario, you might not want an upload 
                    # to increment the permanent NICU counter, 
                    # but here is how you would do it:
                    self.analyzer.detection_counter += 1
                    self.update_stats(self.analyzer.detection_counter)

    def stop_live_feed(self):
        if self.worker and self.worker.isRunning():
            self.worker.terminate
            self.worker.wait
            self.video_label.setText("Camera Stopped")

    def start_live_feed(self):
        if self.worker is None or not self.worker.isRunning():
            from interface import VideoWorker # Assuming your thread is in main_gui
            self.worker = VideoWorker()
            self.worker.image_ready.connect(self.update_video)
            self.worker.data_ready.connect(self.update_stats)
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

    def update_stats(self, count):
        self.counter_label.setText(f"Detection Counter: {count}")

    def reset_stats(self):
        self.analyzer.detection_counter = 0
        if self.worker:
            self.worker.analyzer.detection_counter = 0
        self.update_stats(0)
 
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = IncubatorInterface()
    window.show()         # This makes the window visible
    sys.exit(app.exec())  # This starts the loop that keeps the app running