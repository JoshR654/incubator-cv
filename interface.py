from jaundice_analyzer import JaundiceAnalyzer
from torticollis_seizure_analyzer import TorticollisSeizureAnalyzer
from respiratory_analyzer import RespiratoryAnalyzer
import sys
import cv2
import numpy as np
import os
import time
import sqlite3
from collections import deque
from PyQt6.QtPrintSupport import QPrinter
from PyQt6.QtGui import QImage, QPixmap, QTextDocument
from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, 
                             QPushButton, QVBoxLayout, QGridLayout, QFileDialog, 
                             QGroupBox, QTextEdit, QHBoxLayout, QDialog,
                             QTableWidget, QTableWidgetItem, QHeaderView,
                             QProgressDialog, QMessageBox, QComboBox)
import requests
import threading
import asyncio
from stream_server import run_bridge 
import firebase_admin
from firebase_admin import credentials, messaging
import datetime

# Initialize Firebase Admin with your service account key
# Make sure 'serviceAccountKey.json' is in the same folder as this script!
if not firebase_admin._apps:
    cred = credentials.Certificate('serviceAccountKey.json')
    firebase_admin.initialize_app(cred)

def start_stream():
    # This creates a brand new "loop" just for the video stream
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(run_bridge())

class CameraSettingsDialog(QDialog):
    def __init__(self, current_configs):
        super().__init__()
        self.setWindowTitle("Camera Configuration")
        self.layout = QVBoxLayout(self)
        self.configs = current_configs
        self.combos = {}

        # Scan for available cameras (Check indices 0-5)
        available_ids = self.scan_cameras()

        for task in self.configs.keys():
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{task.capitalize()} Source:"))
            
            combo = QComboBox()
            for cam_id in available_ids:
                combo.addItem(f"Camera {cam_id}", cam_id)
            
            # Set current index if it exists in available list
            index = combo.findData(self.configs[task])
            if index >= 0: combo.setCurrentIndex(index)
            
            self.combos[task] = combo
            row.addWidget(combo)
            self.layout.addLayout(row)

        self.save_btn = QPushButton("Save & Restart Feeds")
        self.save_btn.clicked.connect(self.accept)
        self.layout.addWidget(self.save_btn)

    def scan_cameras(self):
        """Probes system for available camera indices."""
        available = []
        for i in range(5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                available.append(i)
                cap.release()
        return available if available else [0] # Default to 0 if none found

    def get_results(self):
        return {task: combo.currentData() for task, combo in self.combos.items()}

class StatsDashboard(QDialog):
    def __init__(self, db_manager):
        super().__init__()
        self.db = db_manager
        self.setWindowTitle("AI Accuracy Dashboard")
        self.setMinimumSize(500, 500)
        layout = QVBoxLayout(self)

        self.stats_box = QTextEdit()
        self.stats_box.setReadOnly(True)
        self.stats_box.setStyleSheet("""
            background-color: #1e1e2e; 
            color: #cdd6f4; 
            font-family: 'Courier New', monospace;
            font-size: 12px;
        """)
        
        layout.addWidget(QLabel("<b>Clinical Validation Metrics & Confusion Matrix</b>"))
        layout.addWidget(self.stats_box)
        
        # Action Buttons
        btn_layout = QVBoxLayout()
        self.btn_print = QPushButton("📄 Export to PDF")
        self.btn_print.setStyleSheet("background-color: #8be9fd; color: black; font-weight: bold;")
        self.btn_print.clicked.connect(self.export_to_pdf)
        
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.close)
        
        btn_layout.addWidget(self.btn_print)
        btn_layout.addWidget(self.btn_close)
        layout.addLayout(btn_layout)
        
        # Add this to your StatsDashboard layout
        self.btn_refresh = QPushButton("🔄 Refresh Data")
        self.btn_refresh.clicked.connect(self.update_metrics)
        layout.addWidget(self.btn_refresh)

        self.update_metrics()

    def update_metrics(self):
        # Query all results
        self.db.cursor.execute("SELECT condition_type, status FROM detections")
        rows = self.db.cursor.fetchall()

        stats = {}
        for condition, status in rows:
            cond = condition.lower()
            if cond not in stats:
                stats[cond] = {"TP": 0, "FP": 0}
            
            # Use "in" to catch "Detected", "Torticollis Detected", etc.
            if "Detected" in status:
                stats[cond]["TP"] += 1
            elif "False Positive" in status:
                stats[cond]["FP"] += 1

        # Build the display string
        report = f"{'CONDITION':<15} | {'CONFIRMED':<10} | {'REJECTED':<10} | {'PRECISION'}\n"
        report += "=" * 60 + "\n"

        for cond, data in stats.items():
            tp = data["TP"]
            fp = data["FP"]
            precision = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0
            report += f"{cond.upper():<15} | {tp:<10} | {fp:<10} | {precision:.1f}%\n"

        self.stats_box.setText(report)

    def export_to_pdf(self):
        """Generates a PDF report of the current statistics."""
        file_path, _ = QFileDialog.getSaveFileName(self, "Export PDF", "AI_Performance_Report.pdf", "PDF Files (*.pdf)")
        
        if file_path:
            printer = QPrinter(QPrinter.PrinterMode.HighResolution)
            printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
            printer.setOutputFileName(file_path)

            # Create a document for printing
            doc = QTextDocument()
            # Wrap the text in HTML for better PDF formatting
            html_content = f"""
            <h1>Neonatal AI Performance Report</h1>
            <p><b>Date:</b> {time.ctime()}</p>
            <hr>
            <pre style="font-family: monospace;">
            {self.stats_box.toPlainText()}
            </pre>
            <br>
            <p><i>
            """
            doc.setHtml(html_content)
            doc.print(printer)
            
            QMessageBox.information(self, "Export Successful", f"Report saved to:\n{file_path}")

class ReviewGallery(QDialog):
    def __init__(self, title, image_list, db_manager, total_count=0):
        super().__init__()
        self.db = db_manager
        self.task = title
        self.total_count = total_count # Store the total processed images
        self.setWindowTitle(f"Audit Detections: {title}")
        self.setMinimumSize(800, 650)
        self.images = image_list 
        self.index = 0

        layout = QVBoxLayout()
        
        self.info_label = QLabel("")
        self.info_label.setStyleSheet("font-weight: bold; color: #ffb86c; font-size: 14px;")
        layout.addWidget(self.info_label)

        self.img_label = QLabel()
        self.img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_label.setStyleSheet("background-color: #282a36; border: 2px solid #44475a;")
        self.img_label.setFixedSize(760, 500)
        layout.addWidget(self.img_label)
        
        nav_layout = QVBoxLayout()
        self.btn_prev = QPushButton("◀ Previous")
        self.btn_next = QPushButton("Next ▶")
        self.btn_false_positive = QPushButton("❌ False Positive (Remove)")
        self.btn_false_positive.setStyleSheet("background-color: #ff5555; color: white; font-weight: bold;")
        self.btn_export = QPushButton("💾 Save Confirmed Report")
        self.btn_export.setStyleSheet("background-color: #50fa7b; color: black; font-weight: bold;")

        self.btn_prev.clicked.connect(self.prev_img)
        self.btn_next.clicked.connect(self.next_img)
        self.btn_false_positive.clicked.connect(self.mark_false_positive)
        self.btn_export.clicked.connect(self.export_final_report)
        
        nav_layout.addWidget(self.btn_prev)
        nav_layout.addWidget(self.btn_false_positive)
        nav_layout.addWidget(self.btn_next)
        layout.addLayout(nav_layout)
        layout.addWidget(self.btn_export)

        self.setLayout(layout)
        self.display_current()

    def display_current(self):
        if not self.images:
            self.img_label.setText("No images remaining in review.")
            self.info_label.setText("Review Complete")
            return

        path, status = self.images[self.index]
        pix = QPixmap(path)
        if not pix.isNull():
            scaled = pix.scaled(self.img_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.img_label.setPixmap(scaled)
            self.info_label.setText(f"Flagged Image {self.index + 1}/{len(self.images)}: {os.path.basename(path)}\nReason: {status}")
        
        self.btn_prev.setEnabled(self.index > 0)
        self.btn_next.setEnabled(self.index < len(self.images) - 1)

    def mark_false_positive(self):
        if self.images:
            self.db.remove_last_detection(self.task)
            self.images.pop(self.index)
            if self.index >= len(self.images) and self.index > 0:
                self.index -= 1
            self.display_current()

    def export_final_report(self):
        """Saves the confirmed images and the detection ratio."""
        if not self.images:
            QMessageBox.warning(self, "Empty", "No confirmed detections to export.")
            return
            
        save_path, _ = QFileDialog.getSaveFileName(self, "Export Confirmed Report", f"confirmed_{self.task}_report.txt", "Text Files (*.txt)")
        if save_path:
            with open(save_path, 'w') as f:
                f.write(f"CONFIRMED CLINICAL REPORT: {self.task.upper()}\n")
                f.write(f"Review Date: {time.ctime()}\n")
                f.write("-" * 40 + "\n")
                
                f.write(f"Total Images Processed in Batch: {self.total_count}\n")
                f.write(f"Confirmed Flagged Cases:        {len(self.images)}\n")
                
                if self.total_count > 0:
                    percentage = (len(self.images) / self.total_count) * 100
                    f.write(f"Detection Percentage:           {percentage:.2f}%\n")
                
                f.write("-" * 40 + "\n")
                for path, status in self.images:
                    f.write(f"FILE: {os.path.basename(path)} | STATUS: {status}\n")
            QMessageBox.information(self, "Success", "Confirmed report with stats has been saved.")

    def next_img(self):
        if self.index < len(self.images) - 1:
            self.index += 1
            self.display_current()

    def prev_img(self):
        if self.index > 0:
            self.index -= 1
            self.display_current()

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

    def remove_last_detection(self, condition):
        """Removes the most recent detection for a specific condition."""
        self.cursor.execute("""
            DELETE FROM detections 
            WHERE id = (SELECT MAX(id) FROM detections WHERE condition_type = ?)
        """, (condition,))
        self.conn.commit()

    def log_false_positive(self, condition):
        """Logs that an AI detection was manually rejected by a human."""
        self.cursor.execute(
            "INSERT INTO detections (condition_type, status) VALUES (?, ?)",
            (condition, "False Positive")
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
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers) 
        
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

class NeonatalApp(QMainWindow):
    def __init__(self):
        self.start = time.time()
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
            group.setStyleSheet("font-weight: bold; color: #8be9fd; border: 1px solid #44475a; margin-top: 10px;")
            vbox = QVBoxLayout()

            # This is where the camera feed or uploaded images are displayed
            feed = QLabel("No Video Feed")
            feed.setAlignment(Qt.AlignmentFlag.AlignCenter)
            feed.setFixedSize(600, 300) # Adjust size as needed
            feed.setStyleSheet("background-color: black; border: 1px solid #282a36;")
            
            self.feed_labels[key] = feed 
            vbox.addWidget(feed)

            # Status Label
            label = QLabel("Status: Normal")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet("font-size: 14px; color: #50fa7b; padding: 5px;")
            self.status_labels[key] = label
            vbox.addWidget(label)

            # Action Buttons
            btn_layout = QHBoxLayout()

            btn_upload = QPushButton("Upload")
            btn_upload.clicked.connect(lambda chk, k=key: self.upload_for_task(k))

            btn_batch = QPushButton("Batch")
            btn_batch.setStyleSheet("background-color: #bd93f9; color: black;")
            btn_batch.clicked.connect(lambda chk, k=key: self.batch_process_folder(k))

            btn_reset = QPushButton("Reset Counter")
            btn_reset.clicked.connect(lambda chk, k=key: self.reset_analyzer_logic(k))

            btn_layout.addWidget(btn_upload)
            btn_layout.addWidget(btn_batch)
            btn_layout.addWidget(btn_reset)

            vbox.addLayout(btn_layout)
            group.setLayout(vbox)
            grid.addWidget(group, r, c)

        bottom_nav = QHBoxLayout()
        self.btn_view_history = QPushButton("📋 View Full Detection Log")
        self.btn_stats = QPushButton("📊 Performance Stats")
        
        for btn in [self.btn_view_history, self.btn_stats]:
            btn.setMinimumHeight(45)
            btn.setStyleSheet("font-weight: bold; font-size: 13px;")

        self.btn_view_history.clicked.connect(self.open_history)
        self.btn_stats.clicked.connect(self.open_stats)

        bottom_nav.addWidget(self.btn_view_history)
        bottom_nav.addWidget(self.btn_stats)
        grid.addLayout(bottom_nav, 2, 0, 1, 2)

        self.btn_settings = QPushButton("⚙ Camera Settings")
        self.btn_settings.setMinimumHeight(45)
        self.btn_settings.clicked.connect(self.open_camera_settings)
        bottom_nav.addWidget(self.btn_settings)
    
        self.threads = {}
        for i, key in enumerate(["torticollis", "jaundice", "respiratory"]):
            worker = VideoWorker(source=i, task=key, analyzer=self.analyzers[key])
            worker.image_ready.connect(self.update_screen)
            worker.detection_update.connect(self.handle_detection)
            worker.start()
            self.threads[key] = worker

    def trigger_mobile_alert(self, condition, severity="High"):
        if time.time() - self.start > 5 :
            # Define a small sub-function that does the actual work
            def send_task():
                now = datetime.datetime.now().strftime("%H:%M:%S") # e.g., 21:45:02

                message = messaging.Message(
                    notification=messaging.Notification(
                        title=f"⚠️ {condition} Alert",
                        body=f"[{now}] AI detected {condition}. Review live stream.", # Timestamp makes it unique
                    ),
                    topic="incubator_alerts",
                )

                message = messaging.Message(
                    notification=messaging.Notification(
                        title=f"⚠️ {condition} Alert",
                        body=f"AI detected {condition}. Review live stream.",
                    ),
                    topic="incubator_alerts",
                )
                try:
                    messaging.send(message)
                    print(f"✅ Background alert sent for {condition}")
                except Exception as e:
                    print(f"❌ Background alert failed: {e}")
            self.start = time.time()

            # Start the sub-function in a separate thread so it doesn't stop the video
            alert_thread = threading.Thread(target=send_task)
            alert_thread.start()

    def open_camera_settings(self):
        # Get current IDs from active threads
        current_ids = {key: thread.source for key, thread in self.threads.items()}
        
        dialog = CameraSettingsDialog(current_ids)
        if dialog.exec():
            new_configs = dialog.get_results()
            
            # Restart Threads with new IDs
            for task, new_id in new_configs.items():
                if self.threads[task].source != new_id:
                    print(f"Restarting {task} on Camera {new_id}")
                    self.threads[task].stop()
                    
                    # Create new worker
                    worker = VideoWorker(source=new_id, task=task, analyzer=self.analyzers[task])
                    worker.image_ready.connect(self.update_screen)
                    worker.detection_update.connect(self.handle_detection)
                    worker.start()
                    self.threads[task] = worker

    def open_stats(self):
        self.stats_window = StatsDashboard(self.db)
        self.stats_window.exec()

    def reset_analyzer_logic(self, task):
        """Calls the internal analyzer reset and clears the UI status."""
        # Call the method in the analyzer class
        if task in self.analyzers:
            self.analyzers[task].reset_detection_counter()
            print(f"DEBUG: Internal counter reset for {task}")

        # Reset the main status label for this section
        if task in self.status_labels:
            self.status_labels[task].setText(f"{task.capitalize()}: Normal")
            self.status_labels[task].setStyleSheet("color: #55ff55; font-weight: bold;")
        
        # Special case: Reset seizure label if torticollis was reset
        if task == "torticollis" and "seizure" in self.status_labels:
            self.status_labels["seizure"].setText("Seizure: Normal")
            self.status_labels["seizure"].setStyleSheet("color: #55ff55; font-weight: bold;")

    def update_screen(self, task, q_img):   
        """Displays the camera frame in the correct UI box."""
        
        if isinstance(task, QImage):
            task, q_img = q_img, task

        if task not in self.feed_labels:
            print(f"Warning: No feed label found for task: {task}")
            return

        # Ensure there is image to display
        if q_img is None or q_img.isNull():
            return

        pixmap = QPixmap.fromImage(q_img)
        
        # Scale the image to fit the specific label's current size
        scaled_pixmap = pixmap.scaled(
            self.feed_labels[task].size(), 
            Qt.AspectRatioMode.KeepAspectRatio, 
            Qt.TransformationMode.SmoothTransformation
        )
        self.feed_labels[task].setPixmap(scaled_pixmap)

    def handle_detection(self, task, result):
        """Updates the UI labels based on detection results.
           Handles both single boolean (Uploads) and tuples (Live Video)."""
        label = self.status_labels.get(task)
        if not label:
            return

        if task == "torticollis":
            if isinstance(result, (list, tuple)):
                is_tilt, is_seizure = result
            else:
                is_tilt = result
                is_seizure = False # Default for single frame if analyzer doesn't support it

            if is_seizure:
                label.setText("Seizure: DETECTED")
                label.setStyleSheet("font-size: 14px; color: #ff5555; font-weight: bold; padding: 5px;")
                self.db.log_detection("seizure", True)
                self.trigger_mobile_alert("Seizure")
            elif is_tilt:
                label.setText("Torticollis: DETECTED")
                label.setStyleSheet("font-size: 14px; color: #ffb86c; font-weight: bold; padding: 5px;")
                self.db.log_detection("torticollis", True)
                self.trigger_mobile_alert("Torticollis")
            else:
                label.setText("Status: Normal")
                label.setStyleSheet("font-size: 14px; color: #50fa7b; padding: 5px;")
        else:
            # Standard logic for Jaundice and Respiratory
            if result:
                label.setText(f"{task.capitalize()}: DETECTED")
                label.setStyleSheet("font-size: 14px; color: #ff5555; font-weight: bold; padding: 5px;")
                self.db.log_detection(task, True)
                if task == "jaundice" :
                    self.trigger_mobile_alert("Jaundice")
                else :
                    self.trigger_mobile_alert("Respiratory Distress")
            else:
                label.setText("Status: Normal")
                label.setStyleSheet("font-size: 14px; color: #50fa7b; padding: 5px;")

    def upload_for_task(self, task):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.jpg *.png)")
        if path:
            # Stop the camera thread for this section to prevent resource conflict
            if task in self.threads:
                self.threads[task].stop()

            img = cv2.imread(path)
            if img is not None:
                # Get analysis from the specific analyzer
                final_frame, result = self.analyzers[task].analyze_single_frame(img)
                
                # Update the status label
                self.handle_detection(task, result)

                # Convert and update the image display
                qt_img = self.convert_to_qt(final_frame)
                self.update_screen(task, qt_img)

    def batch_process_folder(self, task):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Folder")
        if not folder_path: return

        temp_dir = os.path.join(folder_path, "ai_results_temp")
        os.makedirs(temp_dir, exist_ok=True)

        files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        total_count = len(files) # Calculate the total here
        flagged_items = []

        progress = QProgressDialog(f"Analyzing {total_count} images...", "Cancel", 0, total_count, self)
        progress.show()

        for i, filename in enumerate(files):
            if progress.wasCanceled(): break
            
            file_path = os.path.join(folder_path, filename)
            img = cv2.imread(file_path)
            
            if img is not None:
                if task == "torticollis":
                    annotated_frame, tort = self.analyzers[task].analyze_single_frame(img)
                    is_positive = tort
                    reason = "Tilt Detected" if tort else ""
                else:
                    annotated_frame, is_positive = self.analyzers[task].analyze_single_frame(img)
                    reason = "Detected"

                if is_positive:
                    out_path = os.path.join(temp_dir, f"AI_{filename}")
                    cv2.imwrite(out_path, annotated_frame)
                    flagged_items.append((out_path, reason))
                    self.db.log_detection(task, True)

            progress.setValue(i + 1)
            QApplication.processEvents()

        # Update this part to pass total_count
        if flagged_items and not progress.wasCanceled():
            self.gallery = ReviewGallery(task, flagged_items, self.db, total_count)
            self.gallery.show()

    def save_batch_report(self, task, results):
        """Helper to save the list of detections to a text file."""
        save_path, _ = QFileDialog.getSaveFileName(self, "Save Report", f"{task}_report.txt", "Text Files (*.txt)")
        if save_path:
            with open(save_path, 'w') as f:
                f.write(f"Batch Analysis Report: {task.upper()}\n")
                f.write(f"Date: {time.ctime()}\n")
                f.write("-" * 30 + "\n")
                for line in results:
                    f.write(line + "\n")
            QMessageBox.information(self, "Saved", "Report saved successfully.")

    def convert_to_qt(self, cv_img):
        if cv_img is None: return QImage()
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        qt_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format.Format_RGB888)
        return qt_image.copy()
    
    def open_history(self):
        """Opens the history dialog."""
        self.history_dialog = HistoryWindow(self.db)
        self.history_dialog.exec()

    def closeEvent(self, event):
        for t in self.threads.values(): t.stop()
        event.accept()

if __name__ == "__main__":
    stream_thread = threading.Thread(target=start_stream, daemon=True)
    stream_thread.start()
    
    app = QApplication(sys.argv)
    window = NeonatalApp()
    window.show()
    sys.exit(app.exec())