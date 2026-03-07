from torticollis_seizure_analyzer import TorticollisSeizureAnalyzer
from jaundice_analyzer import JaundiceAnalyzer
from respiratory_analyzer import RespiratoryAnalyzer
import sys
import cv2
import numpy as np
import time
from collections import deque
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, 
                             QPushButton, QVBoxLayout, QHBoxLayout, QGridLayout, QFileDialog, QGroupBox)
from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtGui import QImage, QPixmap

class VideoWorker(QThread):
    image_ready = pyqtSignal(QImage, str)

    def __init__(self, source=0, task="torticollis and seizure"):
        super().__init__()
        self.source = source
        self.task = task
        self.running = True
        
        if task == "torticollis and seizure": self.analyzer = TorticollisSeizureAnalyzer()
        elif task == "jaundice": self.analyzer = JaundiceAnalyzer()
        elif task == "respiratory": self.analyzer = RespiratoryAnalyzer()

    def run(self):
        cap = cv2.VideoCapture(self.source)
        while self.running:
            ret, frame = cap.read()
            if not ret: 
                time.sleep(0.1)
                continue

            processed_frame = self.analyzer.analyze_detections(frame)
            self.emit_processed_frame(processed_frame)
            
        cap.release()

    def emit_processed_frame(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        qt_img = QImage(rgb_image.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self.image_ready.emit(qt_img, self.task)

    def stop(self):
        self.running = False
        self.wait()

# --- MAIN INTERFACE ---

class NeonatalApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Global Neonatal Diagnostic Suite")
        self.setStyleSheet("background-color: #1e1e2e; color: #cdd6f4; font-family: Arial;")

        # Layout Setup
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        grid = QGridLayout(main_widget)

        # Build UI Panels
        self.feed_labels = {}
        self.analyzers = {
            "torticollis": TorticollisSeizureAnalyzer(),
            "jaundice": JaundiceAnalyzer(),
            "respiratory": RespiratoryAnalyzer()
        }

        # Define the three sections
        sections = [
            ("torticollis", "Torticollis & Seizure", 0, 0),
            ("jaundice", "Jaundice Detection", 0, 1),
            ("respiratory", "Respiratory Distress", 1, 0)
        ]

        for key, title, r, c in sections:
            group = QGroupBox(title)
            group.setStyleSheet("QGroupBox { font-weight: bold; border: 1px solid #45475a; margin-top: 10px; }")
            vbox = QVBoxLayout()
            
            lbl = QLabel("Awaiting Feed...")
            lbl.setFixedSize(600, 400)
            lbl.setStyleSheet("background-color: black; border: 1px solid #313244;")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.feed_labels[key] = lbl
            
            btn = QPushButton(f"Upload Image for {title}")
            btn.setStyleSheet("background-color: #89b4fa; color: #11111b; padding: 5px;")
            # Use a lambda to capture the current key
            btn.clicked.connect(lambda checked, k=key: self.upload_for_task(k))
            
            vbox.addWidget(lbl)
            vbox.addWidget(btn)
            group.setLayout(vbox)
            
            # For respiratory, we make it span 2 columns
            if key == "respiratory":
                grid.addWidget(group, r, c, 1, 2)
            else:
                grid.addWidget(group, r, c)

        # Initialize 3 Live Threads
        self.threads = {
            "torticollis": VideoWorker(0, "torticollis"),
            "jaundice": VideoWorker(1, "jaundice"), 
            "respiratory": VideoWorker(2, "respiratory")
        }

        for thread in self.threads.values():
            thread.image_ready.connect(self.update_screen)
            thread.start()

    def update_screen(self, qt_img, task):
        pix = QPixmap.fromImage(qt_img).scaled(600, 400, Qt.AspectRatioMode.KeepAspectRatio)
        self.feed_labels[task].setPixmap(pix)

    def upload_for_task(self, task):
        path, _ = QFileDialog.getOpenFileName(self, f"Select Image for {task}", "", "Images (*.jpg *.png *.jpeg)")
        if path:
            # 1. Stop the live thread for this specific task
            if task in self.threads:
                self.threads[task].stop()
                del self.threads[task] # Remove from active threads
            
            # 2. Process the static image
            img = cv2.imread(path)
            if img is not None:
                processed = self.analyzers[task].process_frame(img)
                
                # 3. Convert and display
                rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
                self.update_screen(qt_img, task)

    def closeEvent(self, event):
        for thread in self.threads.values():
            thread.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = NeonatalApp()
    window.showMaximized()
    sys.exit(app.exec())