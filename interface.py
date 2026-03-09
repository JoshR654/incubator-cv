from jaundice_analyzer import JaundiceAnalyzer
from torticollis_seizure_analyzer import TorticollisSeizureAnalyzer
from respiratory_analyzer import RespiratoryAnalyzer
import sys
import cv2
import numpy as np
import time
import sqlite3
from collections import deque
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, 
                             QPushButton, QVBoxLayout, QGridLayout, QFileDialog, QGroupBox)
from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtGui import QImage, QPixmap

# --- DATABASE LAYER ---

class DatabaseManager:
    def __init__(self, db_name="neonatal_results.db"):
        self.conn = sqlite3.connect(db_name, check_same_thread=False)
        self.cursor = self.conn.cursor()
        self.setup_table()

    def setup_table(self):
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                condition_type TEXT,
                status TEXT
            )
        ''')
        self.conn.commit()

    def log_detection(self, condition, detected):
        # We only log if detected is True, or you can log every status change
        status_text = "Detected" if detected else "Normal"
        self.cursor.execute(
            "INSERT INTO detections (condition_type, status) VALUES (?, ?)",
            (condition, status_text)
        )
        self.conn.commit()

# --- WORKER THREAD ---

class VideoWorker(QThread):
    image_ready = pyqtSignal(QImage, str)
    # Signal to pass detection data (task_name, is_detected)
    detection_update = pyqtSignal(str, bool)

    def __init__(self, source=0, task="Torticollis and Seizure", analyzer=None):
        super().__init__()
        self.source = source
        self.task = task
        self.analyzer = analyzer
        self.running = True

    def run(self):
        cap = cv2.VideoCapture(self.source)
        while self.running:
            ret, frame = cap.read()
            if not ret: 
                time.sleep(0.1)
                continue

            # Unpack based on the specific analyzer return type
            if self.task == "Torticollis and Seizure":
                # Assuming your class returns: frame, (bool, bool)
                annotated_frame, (tort_detected, seiz_detected) = self.analyzer.analyze_detections(frame)
                
                self.emit_processed_frame(annotated_frame)
                
                # Emit two separate updates for the DB and GUI
                self.detection_update.emit("Torticollis", tort_detected)
                self.detection_update.emit("Seizure", seiz_detected)
            else:
                # Jaundice and Respiratory return: frame, bool
                annotated_frame, detected = self.analyzer.analyze_detections(frame)
                self.emit_processed_frame(annotated_frame)
                self.detection_update.emit(self.task, detected)
            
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
        self.setWindowTitle("Neonatal Diagnostic Suite & Database")
        self.db = DatabaseManager()
        
        # Initialize Analyzers (assuming you have imported your Torticollis, Jaundice, Resp classes)
        self.analyzers = {
            "Torticollis and Seizure": TorticollisSeizureAnalyzer('yolo26n-pose.pt'), # Placeholder or actual class
            "jaundice": JaundiceAnalyzer(),
            "respiratory": RespiratoryAnalyzer()
        }

        # UI Setup
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        grid = QGridLayout(main_widget)

        self.feed_labels = {}
        self.status_labels = {} # Labels to show "DETECTED" in red on the UI

        sections = [
            ("Torticollis and Seizure", "Torticollis/Seizure", 0, 0),
            ("jaundice", "Jaundice Detection", 0, 1),
            ("respiratory", "Respiratory Distress", 1, 0)
        ]
        
        for key, title, r, c in sections:
            group = QGroupBox(title)
            vbox = QVBoxLayout()
            
            # 1. Image Feed Label
            lbl_img = QLabel("Loading...")
            lbl_img.setFixedSize(480, 360)
            lbl_img.setStyleSheet("background: black; border: 1px solid #444;")
            lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.feed_labels[key] = lbl_img
            
            # 2. Main Status Label (Torticollis, Jaundice, or Respiratory)
            # We use the 'key' as the primary lookup for status_labels
            self.status_labels[key] = QLabel(f"{title}: Monitoring...")
            self.status_labels[key].setStyleSheet("font-weight: bold; color: #55ff55;")
            
            vbox.addWidget(lbl_img)
            vbox.addWidget(self.status_labels[key])

            # 3. EXTRA: Seizure Status Label (Only for the torticollis section)
            if key == "Torticollis and Seizure":
                self.status_labels["seizure"] = QLabel("Seizure Status: Monitoring...")
                self.status_labels["seizure"].setStyleSheet("font-weight: bold; color: #55ff55;")
                vbox.addWidget(self.status_labels["seizure"])
            
            # 4. Upload Button
            btn = QPushButton(f"Upload Image for {key.capitalize()}")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda chk, k=key: self.upload_for_task(k))
            
            vbox.addWidget(btn)
            group.setLayout(vbox)
            grid.addWidget(group, r, c)

        # Start Threads
        self.threads = {}
        for i, key in enumerate(["Torticollis and Seizure", "jaundice", "respiratory"]):
            worker = VideoWorker(source=i, task=key, analyzer=self.analyzers[key])
            worker.image_ready.connect(self.update_screen)
            worker.detection_update.connect(self.handle_detection)
            worker.start()
            self.threads[key] = worker

    def update_screen(self, qt_img, task):
        if qt_img.isNull():
            print(f"Error: QImage for {task} is null!")
            return
            
        # Convert QImage to QPixmap
        pixmap = QPixmap.fromImage(qt_img)
        
        # Scale it to fit the label while keeping aspect ratio
        scaled_pixmap = pixmap.scaled(
            self.feed_labels[task].size(), 
            Qt.AspectRatioMode.KeepAspectRatio, 
            Qt.TransformationMode.SmoothTransformation
        )
        
        self.feed_labels[task].setPixmap(scaled_pixmap)
        # Force the UI to refresh
        self.feed_labels[task].update()

    def handle_detection(self, task, detected):
        """
        task: string (e.g., 'torticollis', 'seizure', 'jaundice', or 'respiratory')
        detected: boolean
        """
        # 1. Update the UI Label specifically for this task
        label = self.status_labels.get(task)
        if label:
            if detected:
                label.setText(f"{task.capitalize()}: DETECTED")
                label.setStyleSheet("color: #ff5555; font-weight: bold;")
                
                # 2. Log ONLY detections to the database to keep it clean
                # This uses the DatabaseManager class we created earlier
                self.db.log_detection(task, "Detected")
            else:
                label.setText(f"{task.capitalize()}: Normal")
                label.setStyleSheet("color: #55ff55; font-weight: bold;")

    def upload_for_task(self, task):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.jpg *.png)")
        if path:
            # 1. STOP THE THREAD FIRST
            if task in self.threads:
                self.threads[task].stop()
                # Disconnect the signal so the camera doesn't overwrite your upload
                self.threads[task].image_ready.disconnect() 

            img = cv2.imread(path)
            if img is not None:
                # 2. PROCESS
                if task == "Torticollis and Seizure":
                    final_frame, tort = self.analyzers[task].analyze_single_frame(img)
                    self.handle_detection("torticollis", tort)
                else:
                    final_frame, detected = self.analyzers[task].analyze_single_frame(img)
                    self.handle_detection(task, detected)

                # 3. DISPLAY
                qt_img = self.convert_to_qt(final_frame)
                self.update_screen(qt_img, task)

    def convert_to_qt(self, cv_img):
        if cv_img is None:
            return QImage()
            
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        
        # Create the QImage
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        
        # IMPORTANT: .copy() prevents the image from disappearing when 
        # the local rgb_image variable goes out of scope
        return qt_image.copy()

    def closeEvent(self, event):
        for t in self.threads.values(): t.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = NeonatalApp()
    window.show()
    sys.exit(app.exec())