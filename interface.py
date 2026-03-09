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
from PyQt6.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView, QDialog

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

class HistoryWindow(QDialog):
    def __init__(self, db_manager):
        super().__init__()
        self.db = db_manager
        self.setWindowTitle("Detection History Log")
        self.setMinimumSize(600, 400)
        
        layout = QVBoxLayout()
        
        # Table Setup
        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["ID", "Timestamp", "Condition", "Status"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers) # Make read-only
        
        layout.addWidget(self.table)
        
        # Refresh Button
        self.btn_refresh = QPushButton("Refresh Data")
        self.btn_refresh.clicked.connect(self.load_data)
        layout.addWidget(self.btn_refresh)
        
        self.setLayout(layout)
        self.load_data()

    def load_data(self):
        """Fetches all rows from the database and populates the table."""
        try:
            self.db.cursor.execute("SELECT * FROM detections ORDER BY timestamp DESC")
            rows = self.db.cursor.fetchall()
            
            self.table.setRowCount(len(rows))
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    self.table.setItem(i, j, QTableWidgetItem(str(value)))
        except Exception as e:
            print(f"Error loading history: {e}")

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

        sections = [
            ("torticollis", "Torticollis/Seizure", 0, 0),
            ("jaundice", "Jaundice Detection", 0, 1),
            ("respiratory", "Respiratory Distress", 1, 0)
        ]
        
        for key, title, r, c in sections:
            group = QGroupBox(title)
            vbox = QVBoxLayout()
            
            # 1. Image Feed
            lbl_img = QLabel("Loading...")
            lbl_img.setFixedSize(480, 360)
            lbl_img.setStyleSheet("background: black; border: 1px solid #444;")
            lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.feed_labels[key] = lbl_img
            vbox.addWidget(lbl_img)
            
            # 2. Status Labels
            self.status_labels[key] = QLabel(f"Status: Monitoring...")
            self.status_labels[key].setStyleSheet("font-weight: bold; color: #55ff55;")
            vbox.addWidget(self.status_labels[key])

            if key == "torticollis":
                self.status_labels["seizure"] = QLabel("Seizure Status: Monitoring...")
                self.status_labels["seizure"].setStyleSheet("font-weight: bold; color: #55ff55;")
                vbox.addWidget(self.status_labels["seizure"])
            
            # 3. Action Buttons (Horizontal Layout)
            btn_layout = QVBoxLayout()
            
            btn_upload = QPushButton("Upload Image")
            btn_upload.clicked.connect(lambda chk, k=key: self.upload_for_task(k))
            
            # NEW: Reset Button
            btn_reset = QPushButton("Reset Counter")
            btn_reset.setStyleSheet("background-color: #44475a; color: white;")
            btn_reset.clicked.connect(lambda chk, k=key: self.reset_analyzer_logic(k))
            
            btn_layout.addWidget(btn_upload)
            btn_layout.addWidget(btn_reset)
            
            vbox.addLayout(btn_layout)
            group.setLayout(vbox)
            grid.addWidget(group, r, c)

        # Global History Button
        self.btn_view_history = QPushButton("📋 View Full Detection History")
        self.btn_view_history.setStyleSheet("""
            QPushButton {
                background-color: #6272a4; 
                color: white; 
                font-weight: bold; 
                padding: 10px;
                border-radius: 5px;
            }
            QPushButton:hover { background-color: #50fa7b; color: black; }
        """)
        self.btn_view_history.clicked.connect(self.open_history)
        grid.addWidget(self.btn_view_history, 2, 0, 1, 2) # Spans across bottom

    
        # ... (Keep Thread initialization the same) ...
        self.threads = {}
        for i, key in enumerate(["torticollis", "jaundice", "respiratory"]):
            worker = VideoWorker(source=i, task=key, analyzer=self.analyzers[key])
            worker.image_ready.connect(self.update_screen)
            worker.detection_update.connect(self.handle_detection)
            worker.start()
            self.threads[key] = worker

    def reset_analyzer_logic(self, task):
        """Calls the internal analyzer reset and clears the UI status."""
        # 1. Call the method in the analyzer class
        if task in self.analyzers:
            self.analyzers[task].reset_detection_counter()
            print(f"DEBUG: Internal counter reset for {task}")

        # 2. Reset the main status label for this section
        if task in self.status_labels:
            self.status_labels[task].setText(f"{task.capitalize()}: Normal")
            self.status_labels[task].setStyleSheet("color: #55ff55; font-weight: bold;")
        
        # 3. Special case: Reset seizure label if torticollis was reset
        if task == "torticollis" and "seizure" in self.status_labels:
            self.status_labels["seizure"].setText("Seizure: Normal")
            self.status_labels["seizure"].setStyleSheet("color: #55ff55; font-weight: bold;")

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
        label = self.status_labels.get(task)
        if label:
            if detected:
                label.setText(f"{task.capitalize()}: DETECTED")
                label.setStyleSheet("color: #ff5555; font-weight: bold;")
                
                # Log to DB whenever a detection occurs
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
    
    def open_history(self):
        """Opens the history dialog."""
        self.history_dialog = HistoryWindow(self.db)
        self.history_dialog.exec() # .exec() makes it a modal pop-up

    def closeEvent(self, event):
        for t in self.threads.values(): t.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = NeonatalApp()
    window.show()
    sys.exit(app.exec())