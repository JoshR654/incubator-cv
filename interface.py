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
import os
from PyQt6.QtWidgets import QMessageBox
from PyQt6.QtWidgets import QMessageBox, QProgressDialog

# --- DATABASE LAYER ---

class StatsDashboard(QDialog):
    def __init__(self, db_manager):
        super().__init__()
        self.db = db_manager
        self.setWindowTitle("Clinical Performance Dashboard")
        self.setMinimumSize(400, 300)
        
        layout = QVBoxLayout()
        self.stats_label = QLabel("Loading Statistics...")
        self.stats_label.setStyleSheet("font-size: 16px; padding: 10px; background: #282a36; color: #f8f8f2; border-radius: 5px;")
        
        layout.addWidget(QLabel("<b>AI Accuracy Summary</b>"))
        layout.addWidget(self.stats_label)
        
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        layout.addWidget(btn_close)
        
        self.setLayout(layout)
        self.calculate_stats()

    def calculate_stats(self):
        # We query the DB for "Detected" (Confirmed) vs. your general history
        # Note: To track "False Positives" accurately, you'd log them specifically 
        # before deleting. For now, we'll show current valid logs.
        self.db.cursor.execute("SELECT condition_type, COUNT(*) FROM detections GROUP BY condition_type")
        rows = self.db.cursor.fetchall()
        
        if not rows:
            self.stats_label.setText("No data recorded yet.")
            return

        text = "Current Confirmed Detections:\n\n"
        for condition, count in rows:
            text += f"• {condition.capitalize()}: {count}\n"
        
        self.stats_label.setText(text)

class ReviewGallery(QDialog):
    def __init__(self, title, image_list, db_manager):
        super().__init__()
        self.db = db_manager
        self.task = title
        self.setWindowTitle(f"Audit Detections: {title}")
        self.setMinimumSize(800, 650)
        self.images = image_list # List of (filepath, status_text)
        self.index = 0

        layout = QVBoxLayout()
        
        # Header
        self.info_label = QLabel("")
        self.info_label.setStyleSheet("font-weight: bold; color: #ffb86c; font-size: 14px;")
        layout.addWidget(self.info_label)

        # Image Display
        self.img_label = QLabel()
        self.img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_label.setStyleSheet("background-color: #282a36; border: 2px solid #44475a;")
        self.img_label.setFixedSize(760, 500)
        layout.addWidget(self.img_label)
        
        # Controls
        nav_layout = QVBoxLayout()
        self.btn_prev = QPushButton("◀ Previous")
        self.btn_next = QPushButton("Next ▶")
        
        # Audit Buttons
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
            self.btn_next.setEnabled(False)
            self.btn_prev.setEnabled(False)
            self.btn_false_positive.setEnabled(False)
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
        """Removes the current image from the list and the database."""
        if self.images:
            # 1. Identify what we are removing
            path, status = self.images[self.index]
            
            # 2. Remove from Database
            # We use self.task (e.g., 'torticollis') to find the log entry
            self.db.remove_last_detection(self.task)
            print(f"CLEANUP: Removed {self.task} log for {os.path.basename(path)}")

            # 3. Remove from the Gallery UI list
            self.images.pop(self.index)
            
            # Adjust index if we were at the end of the list
            if self.index >= len(self.images) and self.index > 0:
                self.index -= 1
                
            self.display_current()
            
            # 4. Feedback
            QMessageBox.information(self, "Database Updated", "False positive removed from logs.")

    def export_final_report(self):
        """Saves only the remaining (confirmed) images to a text file."""
        if not self.images:
            QMessageBox.warning(self, "Empty", "No confirmed detections to export.")
            return
            
        save_path, _ = QFileDialog.getSaveFileName(self, "Export Confirmed Report", f"confirmed_{self.task}_report.txt", "Text Files (*.txt)")
        if save_path:
            with open(save_path, 'w') as f:
                f.write(f"CONFIRMED CLINICAL REPORT: {self.task.upper()}\n")
                f.write(f"Review Date: {time.ctime()}\n")
                f.write(f"Total Confirmed Cases: {len(self.images)}\n")
                f.write("-" * 40 + "\n")
                for path, status in self.images:
                    f.write(f"FILE: {os.path.basename(path)} | STATUS: {status}\n")
            QMessageBox.information(self, "Success", "Confirmed report has been saved.")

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
            
            self.btn_stats = QPushButton("📊 Performance Stats")
            self.btn_stats.clicked.connect(self.open_stats)
            grid.addWidget(self.btn_stats, 2, 1) # Next to History button
         # Updated Action Buttons (Horizontal Layout)
            btn_layout = QVBoxLayout()
            
            btn_upload = QPushButton("Upload")
            btn_upload.clicked.connect(lambda chk, k=key: self.upload_for_task(k))
            
            btn_batch = QPushButton("Batch")
            btn_batch.setStyleSheet("background-color: #bd93f9; color: black;")
            btn_batch.clicked.connect(lambda chk, k=key: self.batch_process_folder(k))
            
            btn_reset = QPushButton("Reset")
            btn_reset.clicked.connect(lambda chk, k=key: self.reset_analyzer_logic(k))
            
            btn_layout.addWidget(btn_upload)
            btn_layout.addWidget(btn_batch) # Added Batch button
            btn_layout.addWidget(btn_reset)
            
            vbox.addLayout(btn_layout)
            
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

    def open_stats(self):
        self.stats_window = StatsDashboard(self.db)
        self.stats_window.exec()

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

    def batch_process_folder(self, task):
        folder_path = QFileDialog.getExistingDirectory(self, f"Select Folder for {task} Batch")
        if not folder_path: return

        supported_ext = ('.jpg', '.jpeg', '.png', '.bmp')
        files = [f for f in os.listdir(folder_path) if f.lower().endswith(supported_ext)]
        
        if not files:
            QMessageBox.warning(self, "No Images", "No supported image files found.")
            return

        total_files = len(files)
        flagged_items = [] # Stores (path, reason)

        progress = QProgressDialog(f"Processing {total_files} images...", "Cancel", 0, total_files, self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.show()

        for i, filename in enumerate(files):
            if progress.wasCanceled(): break
            
            file_path = os.path.join(folder_path, filename)
            img = cv2.imread(file_path)
            
            if img is not None:
                if task == "torticollis":
                    _, tort = self.analyzers[task].analyze_single_frame(img)
                    if tort:
                        reason = f"{'Tilt ' if tort else ''}"
                        flagged_items.append((file_path, reason))
                        self.db.log_detection(task, True) # Log initially
                else:
                    _, detected = self.analyzers[task].analyze_single_frame(img)
                    if detected:
                        flagged_items.append((file_path, "Detected"))
                        self.db.log_detection(task, True)

            progress.setValue(i + 1)
            QApplication.processEvents()

        if not progress.wasCanceled():
            if flagged_items:
                msg = QMessageBox(self)
                msg.setWindowTitle("Batch Complete")
                msg.setText(f"AI flagged {len(flagged_items)} images.\nWould you like to review them now?")
                btn_review = msg.addButton("Review & Audit", QMessageBox.ButtonRole.ActionRole)
                btn_skip = msg.addButton("Skip Review", QMessageBox.ButtonRole.RejectRole)
                msg.exec()

                if msg.clickedButton() == btn_review:
                    # Open the gallery with the "Clean Database" logic built-in
                    self.gallery = ReviewGallery(task, flagged_items, self.db)
                    self.gallery.show()
            else:
                QMessageBox.information(self, "Batch Complete", "No detections found in this folder.")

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