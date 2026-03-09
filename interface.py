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
        status_text = "Detected" if detected else "Normal"
        self.cursor.execute(
            "INSERT INTO detections (condition_type, status) VALUES (?, ?)",
            (condition, status_text)
        )
        self.conn.commit()

# --- WORKER THREAD ---

class VideoWorker(QThread):
    image_ready = pyqtSignal(QImage, str)
    detection_update = pyqtSignal(str, bool)

    def __init__(self, source=0, task="torticollis", analyzer=None):
        super().__init__()
        self.source = source
        self.task = task  # Standardized to lowercase slugs
        self.analyzer = analyzer
        self.running = True

    def run(self):
        cap = cv2.VideoCapture(self.source)
        while self.running:
            ret, frame = cap.read()
            if not ret: 
                time.sleep(0.1)
                continue

            if self.task == "torticollis":
                # Ensure analyzer returns (frame, (bool, bool))
                annotated_frame, (tort_detected, seiz_detected) = self.analyzer.analyze_detections(frame)
                self.emit_processed_frame(annotated_frame)
                
                # Emit lowercase keys matching self.status_labels
                self.detection_update.emit("torticollis", tort_detected)
                self.detection_update.emit("seizure", seiz_detected)
            else:
                annotated_frame, detected = self.analyzer.analyze_detections(frame)
                self.emit_processed_frame(annotated_frame)
                self.detection_update.emit(self.task, detected)
            
        cap.release()

    def emit_processed_frame(self, frame):
        qt_img = self.convert_to_qt_logic(frame)
        self.image_ready.emit(qt_img, self.task)

    def convert_to_qt_logic(self, cv_img):
        # Helper for internal thread use
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        qt_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format.Format_RGB888)
        return qt_image.copy()

    def stop(self):
        self.running = False
        self.wait()

# --- MAIN INTERFACE ---

class NeonatalApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Neonatal Diagnostic Suite & Database")
        self.db = DatabaseManager()
        
        # LOWERCASE KEYS for dictionary consistency
        self.analyzers = {
            "torticollis": TorticollisSeizureAnalyzer('yolo26n-pose.pt'),
            "jaundice": JaundiceAnalyzer(),
            "respiratory": RespiratoryAnalyzer()
        }

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        grid = QGridLayout(main_widget)

        self.feed_labels = {}
        self.status_labels = {} 

        # Unified task keys
        sections = [
            ("torticollis", "Torticollis/Seizure", 0, 0),
            ("jaundice", "Jaundice Detection", 0, 1),
            ("respiratory", "Respiratory Distress", 1, 0)
        ]
        
        for key, title, r, c in sections:
            group = QGroupBox(title)
            vbox = QVBoxLayout()
            
            lbl_img = QLabel("Loading...")
            lbl_img.setFixedSize(480, 360)
            lbl_img.setStyleSheet("background: black; border: 1px solid #444;")
            lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.feed_labels[key] = lbl_img
            
            # Use the 'key' (e.g., 'torticollis') to store the label
            self.status_labels[key] = QLabel(f"Status: Monitoring...")
            self.status_labels[key].setStyleSheet("font-weight: bold; color: #55ff55;")
            
            vbox.addWidget(lbl_img)
            vbox.addWidget(self.status_labels[key])

            if key == "torticollis":
                # Explicitly add the 'seizure' label to the dictionary
                self.status_labels["seizure"] = QLabel("Seizure Status: Monitoring...")
                self.status_labels["seizure"].setStyleSheet("font-weight: bold; color: #55ff55;")
                vbox.addWidget(self.status_labels["seizure"])
            
            btn = QPushButton(f"Upload Image for {title}")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            # Standardizing key passing
            btn.clicked.connect(lambda chk, k=key: self.upload_for_task(k))
            
            vbox.addWidget(btn)
            group.setLayout(vbox)
            grid.addWidget(group, r, c)

        self.threads = {}
        for i, key in enumerate(["torticollis", "jaundice", "respiratory"]):
            worker = VideoWorker(source=i, task=key, analyzer=self.analyzers[key])
            worker.image_ready.connect(self.update_screen)
            worker.detection_update.connect(self.handle_detection)
            worker.start()
            self.threads[key] = worker

    def update_screen(self, qt_img, task):
        if qt_img.isNull(): return
        pixmap = QPixmap.fromImage(qt_img)
        scaled_pixmap = pixmap.scaled(
            self.feed_labels[task].size(), 
            Qt.AspectRatioMode.KeepAspectRatio, 
            Qt.TransformationMode.SmoothTransformation
        )
        self.feed_labels[task].setPixmap(scaled_pixmap)
        self.feed_labels[task].update()

    def handle_detection(self, task, detected):
        # Now matches 'torticollis', 'seizure', 'jaundice', etc.
        label = self.status_labels.get(task)
        if label:
            if detected:
                label.setText(f"{task.capitalize()}: DETECTED")
                label.setStyleSheet("color: #ff5555; font-weight: bold;")
                self.db.log_detection(task, True)
            else:
                label.setText(f"{task.capitalize()}: Normal")
                label.setStyleSheet("color: #55ff55; font-weight: bold;")
            label.repaint()

    def upload_for_task(self, task):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.jpg *.png)")
        if path:
            if task in self.threads:
                self.threads[task].stop()
                try: self.threads[task].image_ready.disconnect()
                except: pass

            img = cv2.imread(path)
            if img is not None:
                if task == "torticollis":
                    # Handle the (frame, (bool, bool)) return format
                    final_frame, tort = self.analyzers[task].analyze_single_frame(img)
                    self.handle_detection("torticollis", tort)
                else:
                    final_frame, detected = self.analyzers[task].analyze_single_frame(img)
                    self.handle_detection(task, detected)

                qt_img = self.convert_to_qt(final_frame)
                self.update_screen(qt_img, task)

    def convert_to_qt(self, cv_img):
        if cv_img is None: return QImage()
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        qt_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format.Format_RGB888)
        return qt_image.copy()

    def closeEvent(self, event):
        for t in self.threads.values(): t.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = NeonatalApp()
    window.show()
    sys.exit(app.exec())