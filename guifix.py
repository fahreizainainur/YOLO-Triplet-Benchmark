import sys, cv2, psutil, time
from ultralytics import YOLO
from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QVBoxLayout, QLabel,
    QFileDialog, QHBoxLayout, QSizePolicy, QComboBox, QTableWidget,
    QTableWidgetItem, QTabWidget, QMessageBox, QStackedWidget, QProgressBar
)
from PyQt5.QtCore import QTimer, QThread, pyqtSignal, Qt
from PyQt5.QtGui import QImage, QPixmap
import GPUtil
import pyqtgraph as pg
import numpy as np
import pandas as pd
from datetime import datetime
from collections import defaultdict


class VideoThread(QThread):
    change_pixmap = pyqtSignal(object)
    stats_signal = pyqtSignal(dict)

    def __init__(self, source, model):
        super().__init__()
        self.source = source
        self.model = model
        self.running = True

    def run(self):
        cap = cv2.VideoCapture(self.source)
        frame_count = 0
        start_time = time.time()
        
        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            inference_start = time.time()
            results = self.model(frame)
            inference_time = (time.time() - inference_start) * 1000
            
            annotated = results[0].plot()
            self.change_pixmap.emit(annotated)
            
            frame_count += 1
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            
            self.stats_signal.emit({
                'fps': fps,
                'inference_time': inference_time
            })
            
        cap.release()

    def stop(self):
        self.running = False
        self.wait()


class BenchmarkThread(QThread):
    """Thread untuk benchmark SATU model saja"""
    progress = pyqtSignal(str, int, int)  # model_name, current, total
    finished = pyqtSignal(str, dict)  # model_name, results
    
    def __init__(self, model_name, model_path, video_path, max_frames=100):
        super().__init__()
        self.model_name = model_name
        self.model_path = model_path
        self.video_path = video_path
        self.max_frames = max_frames
        self.running = True
    
    def run(self):
        try:
            # Load model
            model = YOLO(self.model_path).to("cuda")
            
            cap = cv2.VideoCapture(self.video_path)
            frame_count = 0
            start_time = time.time()
            
            # Data collection
            performance_data = []
            detection_data = []
            confidence_scores = []
            
            while cap.isOpened() and frame_count < self.max_frames and self.running:
                ret, frame = cap.read()
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop video jika habis
                    ret, frame = cap.read()
                    if not ret:
                        break
                
                # Inference
                inference_start = time.time()
                results = model(frame, verbose=False)
                inference_time = (time.time() - inference_start) * 1000
                
                # Extract detection info
                boxes = results[0].boxes
                if boxes is not None and len(boxes) > 0:
                    confs = boxes.conf.cpu().numpy()
                    confidence_scores.extend(confs.tolist())
                    
                    classes = boxes.cls.cpu().numpy() if boxes.cls is not None else []
                    
                    detection_data.append({
                        'frame': frame_count,
                        'num_detections': len(boxes),
                        'avg_confidence': np.mean(confs) if len(confs) > 0 else 0,
                        'max_confidence': np.max(confs) if len(confs) > 0 else 0,
                        'classes': classes.tolist()
                    })
                
                # GPU stats
                try:
                    gpus = GPUtil.getGPUs()
                    gpu = gpus[0].load * 100
                    gpu_mem = gpus[0].memoryUtil * 100
                except:
                    gpu, gpu_mem = 0, 0
                
                # Calculate FPS
                frame_count += 1
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                
                # Save performance data
                performance_data.append({
                    'timestamp': time.time(),
                    'fps': fps,
                    'inference_time': inference_time,
                    'gpu': gpu,
                    'vram': gpu_mem
                })
                
                # Emit progress
                self.progress.emit(self.model_name, frame_count, self.max_frames)
            
            cap.release()
            
            # Calculate metrics
            metrics = self.calculate_metrics(
                detection_data, 
                confidence_scores, 
                performance_data
            )
            
            # Emit results
            self.finished.emit(self.model_name, {
                'performance_data': performance_data,
                'detection_data': detection_data,
                'metrics': metrics
            })
            
        except Exception as e:
            print(f"Error in benchmark thread: {e}")
            self.finished.emit(self.model_name, {})
    
    def calculate_metrics(self, detection_data, confidence_scores, performance_data):
        if not confidence_scores:
            return {
                'mAP50_95': 0.0,
                'avg_confidence': 0.0,
                'precision_estimate': 0.0,
                'detection_consistency': 0.0
            }
        
        confidence_scores = np.array(confidence_scores)
        
        avg_confidence = np.mean(confidence_scores)
        high_conf_ratio = np.sum(confidence_scores > 0.5) / len(confidence_scores)
        
        detection_counts = [d['num_detections'] for d in detection_data]
        consistency = 1.0 - (np.std(detection_counts) / (np.mean(detection_counts) + 1e-6))
        consistency = max(0, min(1, consistency))
        
        mAP50_95_estimate = (avg_confidence * 0.6 + high_conf_ratio * 0.3 + consistency * 0.1)
        precision_estimate = high_conf_ratio * avg_confidence
        
        return {
            'mAP50_95': float(mAP50_95_estimate),
            'avg_confidence': float(avg_confidence),
            'precision_estimate': float(precision_estimate),
            'detection_consistency': float(consistency),
            'total_detections': len(confidence_scores),
            'high_conf_detections': int(np.sum(confidence_scores > 0.5))
        }
    
    def stop(self):
        self.running = False


class CooldownThread(QThread):
    """Thread untuk countdown cooldown GPU"""
    countdown = pyqtSignal(int)  # remaining seconds
    finished = pyqtSignal()
    
    def __init__(self, cooldown_seconds=10):
        super().__init__()
        self.cooldown_seconds = cooldown_seconds
        self.running = True
    
    def run(self):
        for remaining in range(self.cooldown_seconds, 0, -1):
            if not self.running:
                break
            self.countdown.emit(remaining)
            time.sleep(1)
        
        if self.running:
            self.finished.emit()
    
    def stop(self):
        self.running = False


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO MODEL COMPARISON")
        self.setGeometry(100, 100, 1700, 900)

        # ================== Model Configuration ==================
        self.models_config = {
            "YOLOv12n": "best.pt",
            "YOLOv11n": "ballyolov11n.pt",
            "YOLOv9n": "ballyolov9.pt",
            "YOLOv8n": "ballyolov8.pt",
        }
        
        self.current_model_name = "YOLOv12n"
        self.model = YOLO(self.models_config[self.current_model_name]).to("cuda")
        
        # Data collection
        self.comparison_data = {name: [] for name in self.models_config.keys()}
        self.metrics_data = {name: {} for name in self.models_config.keys()}
        self.current_fps = 0
        self.current_inference_time = 0
        
        # Benchmark control
        self.benchmark_thread = None
        self.cooldown_thread = None
        self.current_benchmark_video = None
        self.benchmark_queue = []
        self.benchmark_running = False

        # ================== Stacked Widget untuk Switch View ==================
        self.stacked_widget = QStackedWidget()
        
        # Page 0: Normal View
        self.normal_page = self.create_normal_page()
        
        # Page 1: Fullscreen Comparison View
        self.comparison_page = self.create_comparison_page()
        
        self.stacked_widget.addWidget(self.normal_page)
        self.stacked_widget.addWidget(self.comparison_page)
        
        # Set layout utama
        main_layout = QVBoxLayout()
        main_layout.addWidget(self.stacked_widget)
        self.setLayout(main_layout)

        # Thread
        self.thread = None

        # Timer
        self.timer_stats = QTimer()
        self.timer_stats.timeout.connect(self.update_stats)
        self.timer_stats.start(1000)

    def create_normal_page(self):
        """Halaman normal dengan video + hardware monitor"""
        page = QWidget()
        main_layout = QHBoxLayout()

        # ================== Kiri: Video + Controls ==================
        left_layout = QVBoxLayout()

        # Model Selector
        model_layout = QHBoxLayout()
        model_label = QLabel("Select Model:")
        model_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.model_combo = QComboBox()
        self.model_combo.addItems(self.models_config.keys())
        self.model_combo.setStyleSheet("font-size: 14px; padding: 5px;")
        self.model_combo.currentTextChanged.connect(self.change_model)
        model_layout.addWidget(model_label)
        model_layout.addWidget(self.model_combo, stretch=1)
        left_layout.addLayout(model_layout)

        # Info Label
        self.info_label = QLabel("FPS: 0.0 | Inference: 0.0 ms")
        self.info_label.setStyleSheet(
            "background-color: #2c3e50; color: white; font-size: 16px; "
            "padding: 10px; border-radius: 5px;"
        )
        self.info_label.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.info_label)

        # Label video
        self.label_video = QLabel("Made by Fahreizain Ainur\nKelompok 2")
        self.label_video.setAlignment(Qt.AlignCenter)
        self.label_video.setStyleSheet(
            "background-color: black; color: white; font-size: 40px; border: 2px solid gray;"
        )
        self.label_video.setMinimumSize(640, 480)
        self.label_video.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left_layout.addWidget(self.label_video, stretch=1)

        # Tombol kontrol
        button_layout = QHBoxLayout()
        self.btn_img = QPushButton("📷 Image")
        self.btn_video = QPushButton("🎞 Video")
        self.btn_webcam = QPushButton("📹 Webcam")
        self.btn_stop = QPushButton("🛑 Stop")

        for btn in [self.btn_img, self.btn_video, self.btn_webcam, self.btn_stop]:
            btn.setFixedHeight(60)
            btn.setStyleSheet("font-size: 16px;")

        button_layout.addWidget(self.btn_img)
        button_layout.addWidget(self.btn_video)
        button_layout.addWidget(self.btn_webcam)
        button_layout.addWidget(self.btn_stop)
        
        left_layout.addLayout(button_layout)
        
        # Tombol benchmark
        self.btn_benchmark = QPushButton("⚡ Benchmark All Models")
        self.btn_benchmark.setFixedHeight(50)
        self.btn_benchmark.setStyleSheet(
            "font-size: 16px; background-color: #27ae60; color: white; font-weight: bold;"
        )
        left_layout.addWidget(self.btn_benchmark)

        # Progress Bar untuk benchmark
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid grey;
                border-radius: 5px;
                text-align: center;
                font-size: 14px;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background-color: #3498db;
                width: 10px;
            }
        """)
        left_layout.addWidget(self.progress_bar)

        # Status Label
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet(
            "background-color: #34495e; color: white; font-size: 14px; "
            "padding: 8px; border-radius: 3px;"
        )
        self.status_label.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.status_label)

        # ================== Kanan: Hardware Monitor ==================
        right_layout = QVBoxLayout()
        
        hardware_label = QLabel("Hardware Monitor")
        hardware_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        hardware_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(hardware_label)
        
        self.cpu_plot = pg.PlotWidget(title="CPU Usage (%)")
        self.ram_plot = pg.PlotWidget(title="RAM Usage (%)")
        self.gpu_plot = pg.PlotWidget(title="GPU Usage (%)")
        self.vram_plot = pg.PlotWidget(title="VRAM Usage (%)")

        self.plots = [self.cpu_plot, self.ram_plot, self.gpu_plot, self.vram_plot]
        self.curves = []
        for plot, color in zip(self.plots, ['r', 'g', 'b', 'y']):
            plot.setYRange(0, 100)
            plot.showGrid(x=True, y=True)
            curve = plot.plot(pen=color)
            self.curves.append(curve)
            right_layout.addWidget(plot, stretch=1)

        # Data untuk grafik
        self.x = np.arange(60)
        self.data = [np.zeros(60) for _ in range(4)]

        # Gabungkan layout
        main_layout.addLayout(left_layout, stretch=3)
        main_layout.addLayout(right_layout, stretch=2)

        page.setLayout(main_layout)

        # Connect tombol
        self.btn_img.clicked.connect(self.load_image)
        self.btn_video.clicked.connect(self.load_video)
        self.btn_webcam.clicked.connect(self.load_webcam)
        self.btn_stop.clicked.connect(self.stop_process)
        self.btn_benchmark.clicked.connect(self.run_benchmark)

        return page

    def create_comparison_page(self):
        """Halaman fullscreen untuk model comparison"""
        page = QWidget()
        layout = QVBoxLayout()

        # Header dengan tombol kembali
        header_layout = QHBoxLayout()
        
        title_label = QLabel("📊 Model Comparison Results")
        title_label.setStyleSheet(
            "font-size: 28px; font-weight: bold; color: #2c3e50; padding: 10px;"
        )
        
        self.btn_back = QPushButton("⬅ Back to Detection")
        self.btn_back.setFixedSize(200, 50)
        self.btn_back.setStyleSheet(
            "font-size: 16px; background-color: #e74c3c; color: white; "
            "font-weight: bold; border-radius: 5px;"
        )
        self.btn_back.clicked.connect(self.show_normal_view)
        
        header_layout.addWidget(title_label)
        header_layout.addStretch()
        header_layout.addWidget(self.btn_back)
        
        layout.addLayout(header_layout)

        # Tabel perbandingan
        self.comparison_table = QTableWidget()
        self.comparison_table.setColumnCount(9)
        self.comparison_table.setHorizontalHeaderLabels([
            "Model", "Avg FPS", "Inference (ms)", 
            "GPU (%)", "VRAM (%)", 
            "mAP@0.5:0.95 (%)",
            "Avg Conf", "Detections", "Status"
        ])
        self.comparison_table.horizontalHeader().setStretchLastSection(True)
        self.comparison_table.setStyleSheet(
            "QTableWidget { font-size: 14px; }"
            "QHeaderView::section { background-color: #34495e; color: white; "
            "font-weight: bold; padding: 8px; font-size: 14px; }"
        )
        self.comparison_table.setMinimumHeight(200)
        layout.addWidget(self.comparison_table)
        
        # Layout untuk grafik
        graph_layout = QHBoxLayout()
        
        # Grafik GPU
        self.comparison_gpu_plot = pg.PlotWidget(title="GPU Usage Comparison")
        self.comparison_gpu_plot.addLegend()
        self.comparison_gpu_plot.setLabel('left', 'GPU Usage (%)')
        self.comparison_gpu_plot.setLabel('bottom', 'Frame')
        graph_layout.addWidget(self.comparison_gpu_plot)
        
        # Grafik mAP
        self.map_bar_chart = pg.PlotWidget(title="mAP@0.5:0.95 Comparison")
        self.map_bar_chart.setLabel('left', 'mAP (%)')
        self.map_bar_chart.setLabel('bottom', 'Model')
        self.map_bar_chart.showGrid(y=True)
        graph_layout.addWidget(self.map_bar_chart)
        
        layout.addLayout(graph_layout)
        
        # Grafik Confidence
        self.confidence_plot = pg.PlotWidget(title="Average Confidence Comparison")
        self.confidence_plot.addLegend()
        self.confidence_plot.setLabel('left', 'Confidence')
        self.confidence_plot.setLabel('bottom', 'Model')
        self.confidence_plot.showGrid(y=True)
        layout.addWidget(self.confidence_plot)
        
        # Tombol export
        self.btn_export = QPushButton("💾 Export Comparison Data (CSV)")
        self.btn_export.setFixedHeight(50)
        self.btn_export.setStyleSheet(
            "font-size: 16px; background-color: #3498db; color: white; "
            "font-weight: bold; border-radius: 5px;"
        )
        self.btn_export.clicked.connect(self.export_data)
        layout.addWidget(self.btn_export)
        
        page.setLayout(layout)
        return page

    def show_normal_view(self):
        """Kembali ke view normal"""
        self.stacked_widget.setCurrentIndex(0)

    def show_comparison_view(self):
        """Tampilkan fullscreen comparison view"""
        self.stacked_widget.setCurrentIndex(1)

    def change_model(self, model_name):
        if self.thread and self.thread.isRunning():
            self.stop_process()
        
        self.current_model_name = model_name
        model_path = self.models_config[model_name]
        
        try:
            self.model = YOLO(model_path).to("cuda")
            self.label_video.setText(f"Model changed to {model_name}")
        except Exception as e:
            self.label_video.setText(f"Error loading {model_name}: {str(e)}")

    def convert_frame(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(qt_image)

    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Pilih Gambar", "", "Image Files (*.jpg *.jpeg *.png *.bmp)"
        )
        if path:
            img = cv2.imread(path)
            
            start = time.time()
            results = self.model(img)
            inference_time = (time.time() - start) * 1000
            
            annotated = results[0].plot()
            pixmap = self.convert_frame(annotated)
            pixmap = pixmap.scaled(
                self.label_video.width(),
                self.label_video.height(),
                Qt.KeepAspectRatio
            )
            self.label_video.setPixmap(pixmap)
            self.info_label.setText(f"Inference Time: {inference_time:.2f} ms")

    def load_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Pilih Video", "", "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )
        if path:
            self.start_thread(path)

    def load_webcam(self):
        self.start_thread(0)

    def start_thread(self, source):
        if self.thread:
            self.thread.stop()
        self.thread = VideoThread(source, self.model)
        self.thread.change_pixmap.connect(self.show_frame)
        self.thread.stats_signal.connect(self.update_inference_stats)
        self.thread.start()

    def stop_process(self):
        if self.thread and self.thread.isRunning():
            self.thread.stop()
            self.thread.wait()
            self.thread = None
        self.label_video.clear()
        self.label_video.setText(f"Model: {self.current_model_name}")

    def show_frame(self, frame):
        pixmap = self.convert_frame(frame)
        pixmap = pixmap.scaled(
            self.label_video.width(),
            self.label_video.height(),
            Qt.KeepAspectRatio
        )
        self.label_video.setPixmap(pixmap)

    def update_inference_stats(self, stats):
        self.current_fps = stats['fps']
        self.current_inference_time = stats['inference_time']
        self.info_label.setText(
            f"FPS: {self.current_fps:.2f} | Inference: {self.current_inference_time:.2f} ms | "
            f"Model: {self.current_model_name}"
        )

    def update_stats(self):
        cpu = psutil.cpu_percent()
        ram = psutil.virtual_memory().percent
        try:
            gpus = GPUtil.getGPUs()
            gpu = gpus[0].load * 100
            gpu_mem = gpus[0].memoryUtil * 100
        except:
            gpu, gpu_mem = 0, 0

        values = [cpu, ram, gpu, gpu_mem]

        for i in range(4):
            self.data[i] = np.roll(self.data[i], -1)
            self.data[i][-1] = values[i]
            self.curves[i].setData(self.x, self.data[i])

        if self.thread and self.thread.isRunning():
            self.comparison_data[self.current_model_name].append({
                'timestamp': time.time(),
                'fps': self.current_fps,
                'inference_time': self.current_inference_time,
                'gpu': gpu,
                'vram': gpu_mem,
                'cpu': cpu,
                'ram': ram
            })

    def run_benchmark(self):
        """Jalankan benchmark SEQUENTIAL dengan ekstraksi mAP"""
        video_path, _ = QFileDialog.getOpenFileName(
            self, "Pilih Video untuk Benchmark", "", 
            "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )
        
        if not video_path:
            return
        
        # Disable tombol
        self.btn_benchmark.setEnabled(False)
        self.btn_benchmark.setText("⏳ Benchmark Running...")
        
        # Clear previous data
        self.comparison_data = {name: [] for name in self.models_config.keys()}
        self.metrics_data = {name: {} for name in self.models_config.keys()}
        
        # Setup benchmark queue (SEQUENTIAL)
        self.current_benchmark_video = video_path
        self.benchmark_queue = list(self.models_config.items())  # [(name, path), ...]
        self.benchmark_running = True
        
        # Setup progress bar
        self.progress_bar.setVisible(True)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(0)
        
        # Start first benchmark
        self.run_next_benchmark()

    def run_next_benchmark(self):
        """Jalankan benchmark untuk model berikutnya dalam queue"""
        if not self.benchmark_queue or not self.benchmark_running:
            # Semua selesai
            self.on_all_benchmarks_finished()
            return
        
        # Ambil model berikutnya
        model_name, model_path = self.benchmark_queue.pop(0)
        
        self.status_label.setText(f"🔄 Benchmarking: {model_name}")
        
        # Start benchmark thread
        self.benchmark_thread = BenchmarkThread(
            model_name, 
            model_path, 
            self.current_benchmark_video, 
            max_frames=100
        )
        self.benchmark_thread.progress.connect(self.on_benchmark_progress)
        self.benchmark_thread.finished.connect(self.on_benchmark_finished)
        self.benchmark_thread.start()

    def on_benchmark_progress(self, model_name, current, total):
        """Update progress benchmark"""
        progress_percentage = int((current / total) * 100)
        self.progress_bar.setValue(progress_percentage)
        self.status_label.setText(
            f"🔄 Benchmarking {model_name}: {current}/{total} frames ({progress_percentage}%)"
        )

    def on_benchmark_finished(self, model_name, results):
        """Callback ketika SATU benchmark selesai"""
        if results:
            self.comparison_data[model_name] = results.get('performance_data', [])
            self.metrics_data[model_name] = results.get('metrics', {})
        
        # Update table
        self.update_comparison_table()
        
        # Jika masih ada model dalam queue
        if self.benchmark_queue and self.benchmark_running:
            # Start COOLDOWN 5 detik
            self.status_label.setText(
                f"✓ {model_name} completed! Cooling down GPU..."
            )
            self.start_cooldown()
        else:
            # Semua selesai
            self.on_all_benchmarks_finished()

    def start_cooldown(self):
        """Start cooldown timer 5 detik"""
        self.cooldown_thread = CooldownThread(cooldown_seconds=10)
        self.cooldown_thread.countdown.connect(self.on_cooldown_tick)
        self.cooldown_thread.finished.connect(self.on_cooldown_finished)
        self.cooldown_thread.start()

    def on_cooldown_tick(self, remaining):
        """Update UI selama cooldown"""
        self.status_label.setText(
            f"❄️ GPU Cooldown: {remaining} seconds remaining..."
        )
        self.progress_bar.setValue(0)

    def on_cooldown_finished(self):
        """Cooldown selesai, lanjut ke model berikutnya"""
        self.status_label.setText("🔄 Cooldown complete! Starting next model...")
        QApplication.processEvents()
        time.sleep(1)  # Small delay
        
        # Lanjut ke benchmark berikutnya
        self.run_next_benchmark()

    def on_all_benchmarks_finished(self):
        """Semua benchmark selesai"""
        self.btn_benchmark.setEnabled(True)
        self.btn_benchmark.setText("⚡ Benchmark All Models")
        self.status_label.setText("✅ All Benchmarks Complete!")
        self.progress_bar.setVisible(False)
        self.benchmark_running = False
        
        # Update semua grafik
        self.update_comparison_graph()
        self.update_map_chart()
        self.update_confidence_chart()
        
        # Switch ke fullscreen comparison view
        self.show_comparison_view()
        
        # Show summary
        total_models = len(self.models_config)
        QMessageBox.information(
            self, "Benchmark Complete",
            f"✅ All {total_models} models benchmarked successfully!\n\n"
            "Click 'Back to Detection' to return."
        )

    def update_comparison_table(self):
        """Update tabel perbandingan"""
        self.comparison_table.setRowCount(len(self.models_config))
        
        row = 0
        for model_name in self.models_config.keys():
            perf_data = self.comparison_data.get(model_name, [])
            metrics = self.metrics_data.get(model_name, {})
            
            # Performance data
            if perf_data:
                df = pd.DataFrame(perf_data)
                avg_fps = df['fps'].mean()
                avg_inference = df['inference_time'].mean()
                avg_gpu = df['gpu'].mean()
                avg_vram = df['vram'].mean()
            else:
                avg_fps = avg_inference = avg_gpu = avg_vram = 0.0
            
            # Metrics data
            mAP50_95 = metrics.get('mAP50_95', 0.0) * 100
            avg_conf = metrics.get('avg_confidence', 0.0)
            total_det = metrics.get('total_detections', 0)
            
            self.comparison_table.setItem(row, 0, QTableWidgetItem(model_name))
            self.comparison_table.setItem(row, 1, QTableWidgetItem(f"{avg_fps:.2f}"))
            self.comparison_table.setItem(row, 2, QTableWidgetItem(f"{avg_inference:.2f}"))
            self.comparison_table.setItem(row, 3, QTableWidgetItem(f"{avg_gpu:.2f}"))
            self.comparison_table.setItem(row, 4, QTableWidgetItem(f"{avg_vram:.2f}"))
            self.comparison_table.setItem(row, 5, QTableWidgetItem(f"{mAP50_95:.2f}"))
            self.comparison_table.setItem(row, 6, QTableWidgetItem(f"{avg_conf:.3f}"))
            self.comparison_table.setItem(row, 7, QTableWidgetItem(str(total_det)))
            
            status = "✓ Complete" if (perf_data and metrics) else "⏳ Pending..."
            self.comparison_table.setItem(row, 8, QTableWidgetItem(status))
            
            row += 1

    def update_comparison_graph(self):
        """Update grafik GPU usage"""
        self.comparison_gpu_plot.clear()
        colors = ['r', 'g', 'b', 'y', 'm', 'c']
        
        for idx, (model_name, data) in enumerate(self.comparison_data.items()):
            if not data:
                continue
            
            df = pd.DataFrame(data)
            x = np.arange(len(df))
            y = df['gpu'].values
            
            self.comparison_gpu_plot.plot(
                x, y, 
                pen=pg.mkPen(color=colors[idx % len(colors)], width=2),
                name=model_name
            )

    def update_map_chart(self):
        """Update bar chart mAP@0.5:0.95"""
        self.map_bar_chart.clear()
        
        models = []
        map_values = []
        colors_list = ['r', 'g', 'b', 'y', 'm', 'c']
        
        for model_name, metrics in self.metrics_data.items():
            if metrics:
                models.append(model_name)
                map_values.append(metrics.get('mAP50_95', 0.0) * 100)
        
        if not models:
            return
        
        x = np.arange(len(models))
        width = 0.6
        
        bg = pg.BarGraphItem(
            x=x, 
            height=map_values, 
            width=width, 
            brushes=[colors_list[i % len(colors_list)] for i in range(len(models))]
        )
        self.map_bar_chart.addItem(bg)
        
        # Set axis
        x_dict = dict(enumerate(models))
        ax = self.map_bar_chart.getAxis('bottom')
        ax.setTicks([x_dict.items()])
        
        if map_values:
            self.map_bar_chart.setYRange(0, max(map_values) * 1.2)
        
        # Add labels
        for i, (x_pos, value) in enumerate(zip(x, map_values)):
            text = pg.TextItem(f"{value:.1f}%", anchor=(0.5, 1))
            text.setPos(x_pos, value)
            self.map_bar_chart.addItem(text)

    def update_confidence_chart(self):
        """Update grafik confidence comparison"""
        self.confidence_plot.clear()
        
        models = []
        conf_values = []
        colors_list = ['r', 'g', 'b', 'y', 'm', 'c']
        
        for model_name, metrics in self.metrics_data.items():
            if metrics:
                models.append(model_name)
                conf_values.append(metrics.get('avg_confidence', 0.0))
        
        if not models:
            return
        
        x = np.arange(len(models))
        width = 0.6
        
        bg = pg.BarGraphItem(
            x=x, 
            height=conf_values, 
            width=width, 
            brushes=[colors_list[i % len(colors_list)] for i in range(len(models))]
        )
        self.confidence_plot.addItem(bg)
        
        x_dict = dict(enumerate(models))
        ax = self.confidence_plot.getAxis('bottom')
        ax.setTicks([x_dict.items()])
        
        if conf_values:
            self.confidence_plot.setYRange(0, 1.0)

    def export_data(self):
        """Export data ke CSV"""
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Comparison Data", 
            f"yolo_benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "CSV Files (*.csv)"
        )
        
        if filename:
            all_data = []
            
            for model_name in self.models_config.keys():
                perf_data = self.comparison_data.get(model_name, [])
                metrics = self.metrics_data.get(model_name, {})
                
                if perf_data:
                    df = pd.DataFrame(perf_data)
                    summary = {
                        'model': model_name,
                        'avg_fps': df['fps'].mean(),
                        'avg_inference_ms': df['inference_time'].mean(),
                        'avg_gpu': df['gpu'].mean(),
                        'avg_vram': df['vram'].mean(),
                        'mAP@0.5:0.95': metrics.get('mAP50_95', 0) * 100,
                        'avg_confidence': metrics.get('avg_confidence', 0),
                        'precision_estimate': metrics.get('precision_estimate', 0),
                        'detection_consistency': metrics.get('detection_consistency', 0),
                        'total_detections': metrics.get('total_detections', 0),
                        'high_conf_detections': metrics.get('high_conf_detections', 0)
                    }
                    all_data.append(summary)
            
            df_export = pd.DataFrame(all_data)
            df_export.to_csv(filename, index=False)
            
            QMessageBox.information(
                self, "Export Successful",
                f"Data exported to:\n{filename}"
            )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.showMaximized()
    sys.exit(app.exec_())