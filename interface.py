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
from stream_server import run_bridge, video_track
import firebase_admin
from firebase_admin import credentials, messaging
import datetime

# Initialize Firebase Admin
if not firebase_admin._apps:
    cred = credentials.Certificate('serviceAccountKey.json')
    firebase_admin.initialize_app(cred)

def start_stream():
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
        available = []
        for i in [0, 2, 4, 6, 8, 10]: 
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    available.append(i)
                cap.release()
                
        for known in [0, 2, 4]:
            if known not in available:
                available.append(known)
            
        return sorted(list(set(available)))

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
            
            if "Detected" in status:
                stats[cond]["TP"] += 1
            elif "False Positive" in status:
                stats[cond]["FP"] += 1

        # Build the display string
        report = f"{'CONDITION':<15} | {'CONFIRMED':<10} | {'REJECTED(FP)':<12} | {'PRECISION'}\n"
        report += "=" * 65 + "\n"

        for cond, data in stats.items():
            tp = data["TP"]
            fp = data["FP"]
            precision = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0
            report += f"{cond.upper():<15} | {tp:<10} | {fp:<12} | {precision:.1f}%\n"

        self.stats_box.setText(report)

    def export_to_pdf(self):
        """Generates a PDF report of the current statistics."""
        file_path, _ = QFileDialog.getSaveFileName(self, "Export PDF", "AI_Performance_Report.pdf", "PDF Files (*.pdf)")
        
        if file_path:
            printer = QPrinter(QPrinter.PrinterMode.HighResolution)
            printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
            printer.setOutputFileName(file_path)

            doc = QTextDocument()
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
        self.total_count = total_count
        self.setWindowTitle(f"Batch Review: {title}")
        self.setMinimumSize(800, 650)
        self.images = image_list
        self.index = 0

        layout = QVBoxLayout()
        
        self.info_label = QLabel("")
        self.info_label.setStyleSheet("font-size: 14px;")
        layout.addWidget(self.info_label)

        self.img_label = QLabel()
        self.img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_label.setStyleSheet("background-color: #282a36; border: 2px solid #44475a;")
        self.img_label.setFixedSize(760, 500)
        layout.addWidget(self.img_label)
        
        nav_layout = QHBoxLayout()
        self.btn_prev = QPushButton("◀ Previous")
        self.btn_next = QPushButton("Next ▶")
        
        self.btn_false_positive = QPushButton("❌ Mark as False Positive")
        self.btn_false_positive.setStyleSheet("background-color: #ff5555; color: white; font-weight: bold;")
        
        nav_layout.addWidget(self.btn_prev)
        nav_layout.addWidget(self.btn_false_positive)
        nav_layout.addWidget(self.btn_next)
        
        self.btn_export = QPushButton("💾 Export Full Batch Report")
        self.btn_export.setStyleSheet("background-color: #50fa7b; color: black; font-weight: bold;")

        self.btn_prev.clicked.connect(self.prev_img)
        self.btn_next.clicked.connect(self.next_img)
        self.btn_false_positive.clicked.connect(self.mark_false_positive)
        self.btn_export.clicked.connect(self.export_final_report)
        
        layout.addLayout(nav_layout)
        layout.addWidget(self.btn_export)

        self.setLayout(layout)
        self.display_current()

    def display_current(self):
        if not self.images:
            self.img_label.setText("No images to review.")
            self.info_label.setText("Review Complete")
            return

        path, reason, is_positive = self.images[self.index]
        pix = QPixmap(path)
        if not pix.isNull():
            scaled = pix.scaled(self.img_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.img_label.setPixmap(scaled)
            
            color = "#ff5555" if is_positive else "#50fa7b"
            status_text = "FLAGGED" if is_positive else "NORMAL"
            
            self.info_label.setText(f"Image {self.index + 1}/{len(self.images)}: {os.path.basename(path)}\nStatus: {status_text} | Details: {reason}")
            self.info_label.setStyleSheet(f"font-weight: bold; color: {color}; font-size: 14px;")
            
            self.btn_false_positive.setEnabled(is_positive and "False Positive" not in reason)

        self.btn_prev.setEnabled(self.index > 0)
        self.btn_next.setEnabled(self.index < len(self.images) - 1)

    def mark_false_positive(self):
        if self.images:
            path, reason, is_positive = self.images[self.index]
            
            if self.task == "torticollis":
                self.db.mark_last_as_false_positive("torticollis")
                self.db.mark_last_as_false_positive("seizure")
            else:
                self.db.mark_last_as_false_positive(self.task)
            
            # Update the list memory so the display changes and the export file reflects the override
            self.images[self.index] = (path, f"False Positive Override (Was: {reason})", False)
            self.display_current()

    def export_final_report(self):
        """Saves a detailed report including both positives and negatives."""
        if not self.images:
            QMessageBox.warning(self, "Empty", "No images to export.")
            return
            
        save_path, _ = QFileDialog.getSaveFileName(self, "Export Batch Report", f"batch_{self.task}_report.txt", "Text Files (*.txt)")
        if save_path:
            pos_count = sum(1 for item in self.images if item[2] is True)
            neg_count = self.total_count - pos_count
            
            with open(save_path, 'w') as f:
                f.write(f"FULL CLINICAL BATCH REPORT: {self.task.upper()}\n")
                f.write(f"Review Date: {time.ctime()}\n")
                f.write("=" * 60 + "\n")
                f.write(f"Total Images Processed: {self.total_count}\n")
                f.write(f"Total Positive (Flagged): {pos_count}\n")
                f.write(f"Total Negative (Cleared): {neg_count}\n")
                
                if self.total_count > 0:
                    percentage = (pos_count / self.total_count) * 100
                    f.write(f"Detection Percentage: {percentage:.2f}%\n")
                
                f.write("=" * 60 + "\n")
                f.write("DETAILED BREAKDOWN:\n")
                f.write("-" * 60 + "\n")
                
                for path, reason, is_pos in self.images:
                    status_flag = "[FLAGGED]" if is_pos else "[CLEARED]"
                    f.write(f"{status_flag:<10} | FILE: {os.path.basename(path):<20} | REASON: {reason}\n")
                    
            QMessageBox.information(self, "Success", "Full batch report has been saved.")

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

    def mark_last_as_false_positive(self, condition):
        """Changes the most recent 'Detected' status to 'False Positive' for accurate stats."""
        self.cursor.execute("""
            UPDATE detections 
            SET status = 'False Positive' 
            WHERE id = (
                SELECT MAX(id) FROM detections 
                WHERE condition_type = ? AND status = 'Detected'
            )
        """, (condition,))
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
    image_update = pyqtSignal(np.ndarray, str)
    detection_update = pyqtSignal(str, bool)

    def __init__(self, source, name, analyzers):
        super().__init__()
        self.source = source
        self.name = name
        self.analyzers = analyzers if isinstance(analyzers, list) else [analyzers]
        self.running = True

    def run(self):
        cap = cv2.VideoCapture(self.source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(1)
                continue

            processed_output = frame.copy()

            for analyzer in self.analyzers:
                try:
                    processed_output, result = analyzer.analyze_detections(processed_output)
                    
                    # Handle Signal Updates
                    if "Torticollis" in analyzer.__class__.__name__:
                        self.detection_update.emit("torticollis", bool(result[0]))
                        self.detection_update.emit("seizure", bool(result[1]))
                    elif "Jaundice" in analyzer.__class__.__name__:
                        self.detection_update.emit("jaundice", bool(result))
                    elif "Respiratory" in analyzer.__class__.__name__:
                        self.detection_update.emit("respiratory", bool(result))


                    if self.name == "shared":
                        video_track.update_frame(processed_output)

                    self.image_update.emit(processed_output, self.name)
                except Exception as e:
                    print(f"Analyzer Error in {self.name}: {e}")

            self.image_update.emit(processed_output, self.name)
            time.sleep(0.01) 

        cap.release()

    def stop(self):
        self.running = False
        self.quit()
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

            feed = QLabel("No Video Feed")
            feed.setAlignment(Qt.AlignmentFlag.AlignCenter)
            feed.setFixedSize(600, 300) 
            feed.setStyleSheet("background-color: black; border: 1px solid #282a36;")
            
            self.feed_labels[key] = feed 
            vbox.addWidget(feed)

            if key == "torticollis":
                label_tort = QLabel("Torticollis: Normal")
                label_seiz = QLabel("Seizure: Normal")
                
                for lbl in [label_tort, label_seiz]:
                    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    lbl.setStyleSheet("font-size: 14px; color: #50fa7b; padding: 5px;")
                    vbox.addWidget(lbl)
                    
                self.status_labels["torticollis"] = label_tort
                self.status_labels["seizure"] = label_seiz
            else:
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

        self.show()
        self.start_monitoring()
        # for i, key in enumerate(["torticollis", "jaundice", "respiratory"]):
        #     worker = VideoWorker(source=i, task=key, analyzer=self.analyzers[key])
        #     worker.image_ready.connect(self.update_screen)
        #     worker.detection_update.connect(self.handle_detection)
        #     worker.start()
        #     self.threads[key] = worker

    def start_monitoring(self):
        """Initializes and starts the camera threads."""
        self.stop_threads()

        self.threads = {
            "shared": VideoWorker(0, "shared", [self.analyzers["torticollis"], self.analyzers["jaundice"]]),
            "respiratory": VideoWorker(2, "respiratory", [self.analyzers["respiratory"]])
        }

        for name, thread in self.threads.items():
            thread.image_update.connect(self.update_screen)
            thread.detection_update.connect(self.handle_detection) 
            
            thread.start()
            print(f"System: {name} monitoring started on camera {thread.source}")

    def trigger_mobile_alert(self, condition, severity="High"):
        if time.time() - self.start > 5 :
            def send_task():
                now = datetime.datetime.now().strftime("%H:%M:%S")

                message = messaging.Message(
                    notification=messaging.Notification(
                        title=f"⚠️ {condition} Alert",
                        body=f"[{now}] Incubator detected {condition}. Review live stream.", 
                    ),
                    topic="incubator_alerts",
                )
                try:
                    messaging.send(message)
                    print(f"✅ Background alert sent for {condition}")
                except Exception as e:
                    print(f"❌ Background alert failed: {e}")
            self.start = time.time()

            alert_thread = threading.Thread(target=send_task)
            alert_thread.start()

    def open_camera_settings(self):
        current_ids = {key: thread.source for key, thread in self.threads.items()}
        dialog = CameraSettingsDialog(current_ids)
        if dialog.exec():
            new_configs = dialog.get_results()
            
            for task, new_id in new_configs.items():
                if self.threads[task].source != new_id:
                    self.threads[task].stop()
                    
                    # Fix the arguments here:
                    analyzer_list = [self.analyzers[task]]
                    if task == "shared":
                        analyzer_list = [self.analyzers["torticollis"], self.analyzers["jaundice"]]
                    else:
                        analyzer_list = [self.analyzers[task]]
                    
                    worker = VideoWorker(new_id, task, analyzer_list)
                    worker.image_update.connect(self.update_screen)
                    worker.detection_update.connect(self.handle_detection)
                    worker.start()
                    self.threads[task] = worker

    def open_stats(self):
        self.stats_window = StatsDashboard(self.db)
        self.stats_window.exec()

    def reset_analyzer_logic(self, task):
        if task in self.analyzers:
            self.analyzers[task].reset_detection_counter()
            print(f"DEBUG: Internal counter reset for {task}")

        if task == "torticollis":
            self.status_labels["torticollis"].setText("Torticollis: Normal")
            self.status_labels["torticollis"].setStyleSheet("font-size: 14px; color: #50fa7b; padding: 5px;")
            self.status_labels["seizure"].setText("Seizure: Normal")
            self.status_labels["seizure"].setStyleSheet("font-size: 14px; color: #50fa7b; padding: 5px;")
        elif task in self.status_labels:
            self.status_labels[task].setText("Status: Normal")
            self.status_labels[task].setStyleSheet("font-size: 14px; color: #50fa7b; padding: 5px;")

    def update_screen(self, frame, name):
        if frame is None or not isinstance(frame, np.ndarray):
            return

        try:
            q_img = self.convert_to_qt(frame) # Make sure this helper exists!
            if q_img is None or q_img.isNull():
                return

            # Check if name is 'shared' (for Torticollis/Jaundice) or 'respiratory'
            if "shared" in name.lower() or "torticollis" in name.lower():
                self.feed_labels["torticollis"].setPixmap(q_img)
                self.feed_labels["jaundice"].setPixmap(q_img)
            elif "respiratory" in name.lower():
                self.feed_labels["respiratory"].setPixmap(q_img)

        except Exception as e:
            print(f"Error in update_screen for {name}: {e}")

    def handle_detection(self, task, result):
        label = self.status_labels.get(task)
        if not label:
            return

        if task == "seizure":
            if result:
                label.setText("Seizure: DETECTED")
                label.setStyleSheet("font-size: 14px; color: #ff5555; font-weight: bold; padding: 5px;")
                self.db.log_detection("seizure", True)
                self.trigger_mobile_alert("Seizure")
            else:
                label.setText("Seizure: Normal")
                label.setStyleSheet("font-size: 14px; color: #50fa7b; padding: 5px;")
        elif task == "torticollis":
            if result:
                label.setText("Torticollis: DETECTED")
                label.setStyleSheet("font-size: 14px; color: #ffb86c; font-weight: bold; padding: 5px;")
                self.db.log_detection("torticollis", True)
                self.trigger_mobile_alert("Torticollis")
            else:
                label.setText("Torticollis: Normal")
                label.setStyleSheet("font-size: 14px; color: #50fa7b; padding: 5px;")
        else:
            if result:
                label.setText(f"{task.capitalize()}: DETECTED")
                label.setStyleSheet("font-size: 14px; color: #ff5555; font-weight: bold; padding: 5px;")
                self.db.log_detection(task, True)
                
                alert_title = "Jaundice" if task == "jaundice" else "Respiratory Distress"
                self.trigger_mobile_alert(alert_title)
            else:
                label.setText("Status: Normal")
                label.setStyleSheet("font-size: 14px; color: #50fa7b; padding: 5px;")

    def upload_for_task(self, task):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.jpg *.png)")
        if path:
            if task in self.threads:
                self.threads[task].stop()

            img = cv2.imread(path)
            if img is not None:
                final_frame, result = self.analyzers[task].analyze_single_frame(img)
                
                if task == "torticollis":
                    self.handle_detection("torticollis", result[0])
                    self.handle_detection("seizure", result[1])
                else:
                    self.handle_detection(task, result)

                pixmap = self.convert_to_qt(final_frame)
                self.feed_labels[task].setPixmap(pixmap)

    def batch_process_folder(self, task):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Folder")
        if not folder_path: return

        temp_dir = os.path.join(folder_path, "results_temp")
        os.makedirs(temp_dir, exist_ok=True)

        files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        total_count = len(files) 
        
        all_items = []

        progress = QProgressDialog(f"Analyzing {total_count} images...", "Cancel", 0, total_count, self)
        progress.show()

        for i, filename in enumerate(files):
            if progress.wasCanceled(): break
            
            file_path = os.path.join(folder_path, filename)
            img = cv2.imread(file_path)
            
            if img is not None:
                if task == "torticollis":
                    annotated_frame, (tort, seiz) = self.analyzers[task].analyze_single_frame(img)
                    is_positive = tort or seiz
                    
                    reasons = []
                    if tort: reasons.append("Tilt Detected")
                    if seiz: reasons.append("Seizure Detected")
                    reason_str = " & ".join(reasons) if reasons else "Clear (Normal)"
                    
                else:
                    annotated_frame, is_positive = self.analyzers[task].analyze_single_frame(img)
                    reason_str = "Elevated Biomarkers" if is_positive else "Clear (Normal)"

                out_path = os.path.join(temp_dir, f"AI_{filename}")
                cv2.imwrite(out_path, annotated_frame)
                
                all_items.append((out_path, reason_str, is_positive))

                if is_positive:
                    if task == "torticollis":
                        if tort: self.db.log_detection("torticollis", True)
                        if seiz: self.db.log_detection("seizure", True)
                    else:
                        self.db.log_detection(task, True)

            progress.setValue(i + 1)
            QApplication.processEvents()

        if all_items and not progress.wasCanceled():
            self.gallery = ReviewGallery(task, all_items, self.db, total_count)
            self.gallery.show()

    def convert_to_qt(self, cv_img):
        if cv_img is None: return QPixmap()
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        qt_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format.Format_RGB888)
        
        return QPixmap.fromImage(qt_image).scaled(600, 300, Qt.AspectRatioMode.KeepAspectRatio)
    
    def open_history(self):
        self.history_dialog = HistoryWindow(self.db)
        self.history_dialog.exec()

    def closeEvent(self, event):
        for t in self.threads.values(): t.stop()
        event.accept()

    def stop_threads(self):
        for name, thread in self.threads.items():
            if thread.isRunning():
                thread.running = False
                thread.wait() 
        print("All threads stopped safely.")

if __name__ == "__main__":
    # Start the WebRTC bridge in a background thread
    # It will wait for the update_frame calls from the GUI
    stream_thread = threading.Thread(target=start_stream, daemon=True)
    stream_thread.start()
    
    app = QApplication(sys.argv)
    window = NeonatalApp()
    window.show()
    sys.exit(app.exec())