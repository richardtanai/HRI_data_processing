import sys
import bisect
import numpy as np
import csv
from scipy.signal import find_peaks
import os
import pickle
import argparse
import time

# Import PyQt5 BEFORE cv2 to prevent qt plugin conflicts
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                             QWidget, QLabel, QSlider, QPushButton, QTextEdit, 
                             QGroupBox, QSizePolicy, QCheckBox, QComboBox)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

class BagData:
    def __init__(self):
        self.start_time = None
        self.end_time = None
        
        self.color_images = []
        self.depth_images = []
        
        self.weight_t = []
        self.weight_v = []
        
        self.led_t = []
        self.led_v = []
        
        self.joint_t = []
        self.joint_positions = [] 
        self.joint_names = []
        
        self.state_logs = []
        self.led_logs = []
        self.led_cmd_logs = []
        
        self.tf_z_t = []
        self.tf_z_v = []
        
        self.human_hand_t = []
        self.human_hand_x = []
        self.human_hand_y = []
        self.human_hand_open_state = []
        self.human_hand_results_dict = {}
        
        self.human_base_x = []
        self.human_base_y = []
        self.human_base_z = []
        
        self.human_vel_x = []
        self.human_vel_y = []
        self.human_vel_z = []
        self.human_acc_x = []
        self.human_acc_y = []
        self.human_acc_z = []

def load_bag(path):
    print(f"Loading bag: {path}...")
    import cv2
    import mediapipe as mp
    mp_holistic = mp.solutions.holistic
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1, 
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5)

    data = BagData()
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=path, storage_id='mcap')
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader.open(storage_options, converter_options)
    
    type_map = {}
    for topic_meta in reader.get_all_topics_and_types():
        type_map[topic_meta.name] = topic_meta.type
        
    count = 0
    while reader.has_next():
        topic, msg_data, t = reader.read_next()
        
        if topic not in type_map:
            continue
            
        msg_type = get_message(type_map[topic])
        try:
            msg = deserialize_message(msg_data, msg_type)
        except Exception:
            continue
        
        if data.start_time is None:
            data.start_time = t
        if data.end_time is None or t > data.end_time:
            data.end_time = t
            
        if topic == '/camera/camera/color/image_raw/compressed':
            data.color_images.append((t, msg.data))
            
            # MediaPipe extraction
            np_arr = np.frombuffer(msg.data, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is not None:
                rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                results = holistic.process(rgb_img)
                data.human_hand_results_dict[t] = results
                
                if results.right_hand_landmarks:
                    landmarks = results.right_hand_landmarks.landmark
                    x = landmarks[0].x * img.shape[1]
                    y = landmarks[0].y * img.shape[0]
                    data.human_hand_t.append(t)
                    data.human_hand_x.append(x)
                    data.human_hand_y.append(y)
                    
                    def dist(p1, p2):
                        return ((p1.x - p2.x)**2 + (p1.y - p2.y)**2)**0.5
                    
                    d_tip = dist(landmarks[0], landmarks[12])
                    d_mcp = dist(landmarks[0], landmarks[9])
                    
                    is_open = 1.0 if d_tip > 1.3 * d_mcp else 0.0
                    data.human_hand_open_state.append(is_open)
                    
        elif topic == '/camera/camera/aligned_depth_to_color/image_raw/compressedDepth':
            data.depth_images.append((t, msg.data, msg.format))
        elif topic == '/arduino/weight':
            data.weight_t.append(t)
            data.weight_v.append(msg.data)
        elif topic == '/arduino/led_value':
            data.led_t.append(t)
            data.led_v.append(msg.data)
        elif topic == '/joint_states':
            data.joint_t.append(t)
            if not data.joint_names:
                data.joint_names = list(msg.name)
            data.joint_positions.append(list(msg.position))
        elif topic == '/arduino/state':
            data.state_logs.append((t, msg.data))
        elif topic == '/arduino/led_color_status':
            data.led_logs.append((t, msg.data))
        elif topic == '/arduino/led_color_cmd':
            data.led_cmd_logs.append((t, msg.data))
        elif topic == '/tf':
            for transform in msg.transforms:
                if transform.header.frame_id == 'base' and transform.child_frame_id == 'tool0_controller':
                    data.tf_z_t.append(t)
                    data.tf_z_v.append(transform.transform.translation.z)
            
        count += 1
        if count % 1000 == 0:
            print(f"Loaded {count} messages...")
            
    # Post Process 3D Coordinates
    T_opt_base = np.array([
        [ 7.41726342e-04,  5.24007735e-04, -9.99999588e-01, -9.99455058e-01],
        [ 9.99996582e-01, -2.50747518e-03,  7.40410176e-04, -1.47014642e-02],
        [-2.50708616e-03, -9.99996719e-01, -5.25865804e-04,  1.87677928e-04],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
    ])
    fx, fy = 925.8408, 926.2170
    cx, cy = 641.95, 362.177
    d_times = [x[0] for x in data.depth_images]
    for t_color, x_pix, y_pix in zip(data.human_hand_t, data.human_hand_x, data.human_hand_y):
        idx_d = bisect.bisect_right(d_times, t_color)
        idx_d = max(0, idx_d - 1)
        bx, by, bz = 0.0, 0.0, 0.0
        if idx_d < len(data.depth_images):
            d_msg = data.depth_images[idx_d]
            fmt = d_msg[2]
            header_size = 12 if "compressedDepth" in fmt else 0
            np_arr = np.frombuffer(d_msg[1][header_size:], np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
            if img is not None:
                px = int(np.clip(x_pix, 0, img.shape[1]-1))
                py = int(np.clip(y_pix, 0, img.shape[0]-1))
                z_m = img[py, px] / 1000.0
                if z_m < 0.1: z_m = 0.5 
                X_opt = (x_pix - cx) * z_m / fx
                Y_opt = (y_pix - cy) * z_m / fy
                vec = np.array([X_opt, Y_opt, z_m, 1.0])
                p_base = T_opt_base @ vec
                bx, by, bz = p_base[0], p_base[1], p_base[2]
        data.human_base_x.append(bx)
        data.human_base_y.append(by)
        data.human_base_z.append(bz)

    def compute_deriv(pos, time_ns, window=5):
        if len(pos) < 2: return [0.0]*len(pos)
        raw = [0.0]
        for i in range(1, len(pos)):
            dt = (time_ns[i] - time_ns[i-1]) / 1e9
            if dt > 0: raw.append((pos[i] - pos[i-1]) / dt)
            else: raw.append(0.0)
        smoothed = []
        for i in range(len(raw)):
            start_idx = max(0, i - window + 1)
            chunk = raw[start_idx:i+1]
            smoothed.append(sum(chunk)/len(chunk))
        return smoothed

    data.human_vel_x = compute_deriv(data.human_base_x, data.human_hand_t)
    data.human_vel_y = compute_deriv(data.human_base_y, data.human_hand_t)
    data.human_vel_z = compute_deriv(data.human_base_z, data.human_hand_t)
    
    data.human_acc_x = compute_deriv(data.human_vel_x, data.human_hand_t)
    data.human_acc_y = compute_deriv(data.human_vel_y, data.human_hand_t)
    data.human_acc_z = compute_deriv(data.human_vel_z, data.human_hand_t)

    print("Bag loaded completely.")
    return data

class PlaybackApp(QMainWindow):
    def __init__(self, bag_data):
        super().__init__()
        self.bag_data = bag_data
        self.setup_ui()
        
        # Time variables - align t=0 to first LED state topic
        if self.bag_data.led_logs:
            self.t_start = self.bag_data.led_logs[0][0]
        else:
            self.t_start = self.bag_data.start_time
        self.t_end = self.bag_data.end_time
        self.duration_sec = (self.t_end - self.t_start) / 1e9 if self.t_end else 1.0
        
        self.is_playing = False
        self.timer = QTimer()
        self.timer.timeout.connect(self.timer_tick)
        
        self.setup_plots()
        self.update_view(0.0)

    def setup_ui(self):
        self.setWindowTitle('ROS 2 Bag Playback Application')
        self.resize(1200, 900)
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        
        main_layout = QVBoxLayout()
        main_widget.setLayout(main_layout)
        
        # Top Panel: Video + Text Logs
        top_layout = QHBoxLayout()
        
        # Video streams
        video_group = QGroupBox("Camera Feeds")
        video_layout = QHBoxLayout()
        self.color_label = QLabel("Color Image")
        self.color_label.setAlignment(Qt.AlignCenter)
        self.color_label.setMinimumSize(320, 240)
        self.depth_label = QLabel("Depth Image")
        self.depth_label.setAlignment(Qt.AlignCenter)
        self.depth_label.setMinimumSize(320, 240)
        video_layout.addWidget(self.color_label)
        video_layout.addWidget(self.depth_label)
        video_group.setLayout(video_layout)
        
        # Text Logs
        log_group = QGroupBox("Status Logs")
        log_layout = QVBoxLayout()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Courier", 11))
        self.log_text.setMaximumWidth(400)
        log_layout.addWidget(self.log_text)
        log_group.setLayout(log_layout)
        
        top_layout.addWidget(video_group, stretch=2)
        top_layout.addWidget(log_group, stretch=1)
        
        # Middle Panel: Matplotlib Plots
        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.canvas.setMinimumHeight(600)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        self.plot_window = QWidget()
        self.plot_window.setWindowTitle("Hand Tracking Data")
        self.plot_layout = QVBoxLayout()
        self.figure2 = Figure()
        self.canvas2 = FigureCanvas(self.figure2)
        self.toolbar2 = NavigationToolbar(self.canvas2, self.plot_window)
        self.plot_layout.addWidget(self.toolbar2)
        self.plot_layout.addWidget(self.canvas2)
        self.plot_window.setLayout(self.plot_layout)
        self.plot_window.resize(600, 800)
        self.plot_window.show()
        
        # Bottom Panel: Controls
        control_layout = QHBoxLayout()
        self.play_btn = QPushButton("Play")
        self.play_btn.clicked.connect(self.toggle_play)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self.slider_callback)
        self.time_label = QLabel("0.00s")
        
        self.use_motion_timing_chk = QCheckBox("Use Motion Timing")
        self.use_motion_timing_chk.setChecked(False)

        self.export_btn = QPushButton("Export Events CSV")
        self.export_btn.clicked.connect(self.export_csv)
        
        control_layout.addWidget(self.play_btn)
        control_layout.addWidget(self.slider)
        control_layout.addWidget(self.time_label)
        control_layout.addWidget(self.use_motion_timing_chk)
        control_layout.addWidget(self.export_btn)
        
        main_layout.addLayout(top_layout)
        main_layout.addWidget(self.toolbar)
        main_layout.addWidget(self.canvas)
        main_layout.addLayout(control_layout)

    def setup_plots(self):
        self.ax_weight = self.figure.add_subplot(411)
        self.ax_led = self.figure.add_subplot(412)
        self.ax_joints = self.figure.add_subplot(413)
        self.ax_z = self.figure.add_subplot(414)
        
        self.ax_hx = self.figure2.add_subplot(611)
        self.ax_hy = self.figure2.add_subplot(612)
        self.ax_hz = self.figure2.add_subplot(613)
        self.ax_vel = self.figure2.add_subplot(614)
        self.ax_acc = self.figure2.add_subplot(615)
        self.ax_hopen = self.figure2.add_subplot(616)
        
        self.figure.tight_layout(pad=1.0)
        self.figure2.tight_layout(pad=1.0)
        
        # Plot Weight
        if self.bag_data.weight_t:
            t_sec = [(x - self.t_start)/1e9 for x in self.bag_data.weight_t]
            self.ax_weight.plot(t_sec, self.bag_data.weight_v, 'b-')
        self.ax_weight.set_ylabel('Weight')
        
        # Plot LED
        if self.bag_data.led_logs:
            t_sec = [(x[0] - self.t_start)/1e9 for x in self.bag_data.led_logs]
            def c2i(c):
                c = c.upper()
                if 'RED' in c: return 1
                if 'BLUE' in c: return -1
                return 0
            vals = [c2i(x[1]) for x in self.bag_data.led_logs]
            self.ax_led.step(t_sec, vals, 'c-', where='post')
            self.ax_led.set_yticks([-1, 0, 1])
            self.ax_led.set_yticklabels(['BLUE', 'OFF', 'RED'])
            self.ax_led.set_ylim(-1.5, 1.5)
        self.ax_led.set_ylabel('LED State')
        
        # Plot Joints
        if self.bag_data.joint_t:
            t_sec = [(x - self.t_start)/1e9 for x in self.bag_data.joint_t]
            positions = np.array(self.bag_data.joint_positions)
            for i, name in enumerate(self.bag_data.joint_names):
                self.ax_joints.plot(t_sec, positions[:, i], label=name)
            if len(self.bag_data.joint_names) <= 6:
                self.ax_joints.legend(loc='upper right', fontsize='small')
        self.ax_joints.set_ylabel('Joint Pos')
        
        # Plot Z
        if self.bag_data.tf_z_t:
            t_sec = [(x - self.t_start)/1e9 for x in self.bag_data.tf_z_t]
            self.ax_z.plot(t_sec, self.bag_data.tf_z_v, 'g-')
        self.ax_z.set_ylabel('Robot Z')
        
        # Plot Hand Position (Base 3D)
        if self.bag_data.human_hand_t:
            t_sec = [(x - self.t_start)/1e9 for x in self.bag_data.human_hand_t]
            self.ax_hx.plot(t_sec, self.bag_data.human_base_x, 'r-', label='X')
            self.ax_hy.plot(t_sec, self.bag_data.human_base_y, 'g-', label='Y')
            self.ax_hz.plot(t_sec, self.bag_data.human_base_z, 'b-', label='Z')
        self.ax_hx.set_ylabel('X Pos')
        self.ax_hy.set_ylabel('Y Pos')
        self.ax_hz.set_ylabel('Z Pos')

        # Plot Hand Vel
        if self.bag_data.human_hand_t:
            t_sec = [(x - self.t_start)/1e9 for x in self.bag_data.human_hand_t]
            self.ax_vel.plot(t_sec, self.bag_data.human_vel_x, 'r-', label='X')
            self.ax_vel.plot(t_sec, self.bag_data.human_vel_y, 'g-', label='Y')
            self.ax_vel.plot(t_sec, self.bag_data.human_vel_z, 'b-', label='Z')
            self.ax_vel.legend(loc='upper right', fontsize='small')
        self.ax_vel.set_ylabel('Vel (m/s)')
        
        # Plot Hand Acc
        if self.bag_data.human_hand_t:
            t_sec = [(x - self.t_start)/1e9 for x in self.bag_data.human_hand_t]
            self.ax_acc.plot(t_sec, self.bag_data.human_acc_x, 'r-', label='X')
            self.ax_acc.plot(t_sec, self.bag_data.human_acc_y, 'g-', label='Y')
            self.ax_acc.plot(t_sec, self.bag_data.human_acc_z, 'b-', label='Z')
            self.ax_acc.legend(loc='upper right', fontsize='small')
        self.ax_acc.set_ylabel('Acc (m/s²)')

        # Plot Hand Open State
        if self.bag_data.human_hand_t:
            t_sec = [(x - self.t_start)/1e9 for x in self.bag_data.human_hand_t]
            self.ax_hopen.step(t_sec, self.bag_data.human_hand_open_state, 'k-', where='post', label='Actual')
            
            target_v = []
            for t_ns in self.bag_data.human_hand_t:
                tgt = self.get_target_hand_state(t_ns)
                if tgt == "OPEN": target_v.append(1)
                elif tgt == "CLOSED": target_v.append(0)
                else: target_v.append(np.nan)
            self.ax_hopen.step(t_sec, target_v, 'r--', where='post', label='Target')
            
            self.ax_hopen.set_yticks([0, 1])
            self.ax_hopen.set_yticklabels(['CLOSED', 'OPEN'])
            self.ax_hopen.set_ylim(-0.5, 1.5)
            self.ax_hopen.legend(loc='upper right', fontsize='small')
        self.ax_hopen.set_ylabel('Hand State')
        self.ax_hopen.set_xlabel('Time (s)')

        from matplotlib.ticker import MultipleLocator
        for ax in [self.ax_weight, self.ax_led, self.ax_joints, self.ax_z, self.ax_hx, self.ax_hy, self.ax_hz, self.ax_vel, self.ax_acc, self.ax_hopen]:
            ax.set_xlim(0, self.duration_sec)
            ax.xaxis.set_major_locator(MultipleLocator(1.0))
            ax.xaxis.set_minor_locator(MultipleLocator(0.1))
            ax.grid(which='major', axis='x', linestyle='-', linewidth=0.5, alpha=0.4)
            ax.grid(which='minor', axis='x', linestyle=':', linewidth=0.3, alpha=0.3)
        
        self.vline_w = self.ax_weight.axvline(0, color='k', linestyle='--')
        self.vline_l = self.ax_led.axvline(0, color='k', linestyle='--')
        self.vline_j = self.ax_joints.axvline(0, color='k', linestyle='--')
        self.vline_z = self.ax_z.axvline(0, color='k', linestyle='--')
        self.vline_hx = self.ax_hx.axvline(0, color='k', linestyle='--')
        self.vline_hy = self.ax_hy.axvline(0, color='k', linestyle='--')
        self.vline_hz = self.ax_hz.axvline(0, color='k', linestyle='--')
        self.vline_vel = self.ax_vel.axvline(0, color='k', linestyle='--')
        self.vline_acc = self.ax_acc.axvline(0, color='k', linestyle='--')
        self.vline_hopen = self.ax_hopen.axvline(0, color='k', linestyle='--')
        
        self.canvas.draw()
        self.canvas2.draw()
        
    def toggle_play(self):
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.play_btn.setText("Pause")
            self.real_start_time = time.time()
            self.bag_start_time = (self.slider.value() / 1000.0) * self.duration_sec
            self.timer.start(33) # Update roughly at 30 fps
        else:
            self.play_btn.setText("Play")
            self.timer.stop()

    def timer_tick(self):
        elapsed_real = time.time() - self.real_start_time
        current_bag_time = self.bag_start_time + elapsed_real
        
        if current_bag_time >= self.duration_sec:
            current_bag_time = self.duration_sec
            val = 1000
            self.slider.blockSignals(True)
            self.slider.setValue(val)
            self.slider.blockSignals(False)
            self.update_view(current_bag_time)
            self.toggle_play()
            return
            
        val = int((current_bag_time / self.duration_sec) * 1000)
        self.slider.blockSignals(True)
        self.slider.setValue(val)
        self.slider.blockSignals(False)
        self.update_view(current_bag_time)

    def slider_callback(self, value):
        self.update_view()
        
    def get_target_hand_state(self, t):
        idx_led = self.find_nearest_idx([x[0] for x in self.bag_data.led_logs], t)
        if idx_led < 0: return "N/A"
        current_led = self.bag_data.led_logs[idx_led][1]
        if current_led == "OFF":
            for i in range(idx_led, -1, -1):
                if self.bag_data.led_logs[i][1] == "RED": return "OPEN"
                if self.bag_data.led_logs[i][1] == "BLUE": return "CLOSED"
        return "N/A"

    def export_csv(self):
        bag = self.bag_data
        if not bag.weight_t or not bag.tf_z_t: return
        
        w_vals = np.array(bag.weight_v)
        w_times = np.array(bag.weight_t)
        
        edge_events = []
        is_above_5 = False
        for i, val in enumerate(w_vals):
            if not is_above_5 and val > 5:
                edge_events.append((i, 'Weight Rising Edge'))
                is_above_5 = True
            elif is_above_5 and val <= 5:
                is_above_5 = False

        led_events = []
        if self.use_motion_timing_chk.isChecked():
            if len(bag.tf_z_v) > 0:
                z_arr = np.array(bag.tf_z_v)
                z_times = np.array(bag.tf_z_t)
                
                peaks, _ = find_peaks(z_arr, distance=10, prominence=0.03)
                troughs, _ = find_peaks(-z_arr, distance=10, prominence=0.03)
                
                for p in peaks:
                    led_events.append((z_times[p], "Perfect Human Beat"))
                for t in troughs:
                    led_events.append((z_times[t], "Robot Beat"))
                
                led_events.sort(key=lambda x: x[0])
        else:
            if len(bag.led_logs) > 1:
                for i in range(1, len(bag.led_logs)):
                    prev_c = bag.led_logs[i-1][1]
                    curr_c = bag.led_logs[i][1]
                    if prev_c in ["RED", "BLUE"] and curr_c == "OFF":
                        led_events.append((bag.led_logs[i][0], "Robot Beat"))
                    elif prev_c == "OFF" and curr_c in ["RED", "BLUE"]:
                        led_events.append((bag.led_logs[i][0], "Perfect Human Beat"))

        try:
            import csv
            with open('bag_events_log.csv', 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Time (s)', 'Event Type', 'Latency (ms)', 'Robot Z (m)', 'Load Cell Value', 'LED Status', 'Target Hand State', 'Hand Pos X', 'Hand Vel X', 'Hand Vel Y', 'Hand Vel Z', 'Hand Acc X', 'Hand Acc Y', 'Hand Acc Z', 'Hand State'])
                

                z_arr = np.array(bag.tf_z_v)
                z_mid = (z_arr.min() + z_arr.max()) / 2.0
                hx_arr = np.array(bag.human_base_x) if bag.human_base_x else np.array([0])
                hx_mid = (hx_arr.min() + hx_arr.max()) / 2.0

                robot_beats = [x[0] for x in led_events if x[1] == "Robot Beat"]
                human_beats = [x[0] for x in led_events if x[1] == "Perfect Human Beat"]

                for idx_w, event_name in edge_events:
                    t = w_times[idx_w]
                    
                    latency_ms = ""
                    idx_z = self.find_nearest_idx(bag.tf_z_t, t)
                    z_val = bag.tf_z_v[idx_z] if idx_z >= 0 else 0
                    idx_h = self.find_nearest_idx(bag.human_hand_t, t)
                    hx = bag.human_base_x[idx_h] if idx_h >= 0 else 0

                    if z_val < z_mid:
                        event_name = "Robot Touch"
                        if robot_beats:
                            closest_bt = min(robot_beats, key=lambda bt: abs(t - bt))
                            latency_ms = round((t - closest_bt) / 1e6, 2)
                    elif hx > hx_mid:
                        event_name = "Human Touch"
                        if human_beats:
                            closest_bt = min(human_beats, key=lambda bt: abs(t - bt))
                            latency_ms = round((t - closest_bt) / 1e6, 2)

                    idx_led = self.find_nearest_idx([x[0] for x in bag.led_logs], t)
                    led = bag.led_logs[idx_led][1] if idx_led >= 0 else "UNKNOWN"
                    target_ho = self.get_target_hand_state(t)
                    vx, vy, vz, ax, ay, az, ho = 0, 0, 0, 0, 0, 0, "UNKNOWN"
                    if idx_h >= 0:
                        hx = bag.human_base_x[idx_h]
                        vx = bag.human_vel_x[idx_h]
                        vy = bag.human_vel_y[idx_h]
                        vz = bag.human_vel_z[idx_h]
                        ax = bag.human_acc_x[idx_h]
                        ay = bag.human_acc_y[idx_h]
                        az = bag.human_acc_z[idx_h]
                        ho = "OPEN" if bag.human_hand_open_state[idx_h] > 0 else "CLOSED"
                        
                    writer.writerow([round((t - self.t_start)/1e9, 3), event_name, latency_ms, round(z_val, 3), round(w_vals[idx_w], 2), led, target_ho, round(hx, 2), round(vx, 3), round(vy, 3), round(vz, 3), round(ax, 3), round(ay, 3), round(az, 3), ho])

                for t, event_name in led_events:
                    idx_z = self.find_nearest_idx(bag.tf_z_t, t)
                    z_val = bag.tf_z_v[idx_z] if idx_z >= 0 else 0
                    idx_led = self.find_nearest_idx([x[0] for x in bag.led_logs], t)
                    led = bag.led_logs[idx_led][1] if idx_led >= 0 else "UNKNOWN"
                    target_ho = self.get_target_hand_state(t)
                    idx_h = self.find_nearest_idx(bag.human_hand_t, t)
                    hx, vx, vy, vz, ax, ay, az, ho = 0, 0, 0, 0, 0, 0, 0, "UNKNOWN"
                    if idx_h >= 0:
                        hx = bag.human_base_x[idx_h]
                        vx = bag.human_vel_x[idx_h]
                        vy = bag.human_vel_y[idx_h]
                        vz = bag.human_vel_z[idx_h]
                        ax = bag.human_acc_x[idx_h]
                        ay = bag.human_acc_y[idx_h]
                        az = bag.human_acc_z[idx_h]
                        ho = "OPEN" if bag.human_hand_open_state[idx_h] > 0 else "CLOSED"
                        
                    idx_w = self.find_nearest_idx(bag.weight_t, t)
                    w_val = round(bag.weight_v[idx_w], 2) if idx_w >= 0 else ''
                    writer.writerow([round((t - self.t_start)/1e9, 3), event_name, '', round(z_val, 3), w_val, led, target_ho, round(hx, 2), round(vx, 3), round(vy, 3), round(vz, 3), round(ax, 3), round(ay, 3), round(az, 3), ho])

            self.log_text.setHtml(self.log_text.toHtml() + "<br/><br/><font color='green'><b>CSV Saved Successfully to 'bag_events_log.csv'</b></font>")
        except Exception as e:
            self.log_text.setHtml(self.log_text.toHtml() + f"<br/><br/><font color='red'><b>Export Failed: {e}</b></font>")

    def find_nearest_idx(self, t_list, t_target):
        if not t_list: return -1
        idx = bisect.bisect_right(t_list, t_target)
        return max(0, idx - 1)

    def update_view(self, t_sec=None):
        if t_sec is None:
            val = self.slider.value()
            t_sec = (val / 1000.0) * self.duration_sec
            
        t_target = self.t_start + int(t_sec * 1e9)
        self.time_label.setText(f"{t_sec:.2f}s")
        
        # Update Plots
        import cv2
        try:
            self.vline_w.set_xdata([t_sec, t_sec])
            self.vline_l.set_xdata([t_sec, t_sec])
            self.vline_j.set_xdata([t_sec, t_sec])
            self.vline_z.set_xdata([t_sec, t_sec])
            self.vline_hx.set_xdata([t_sec, t_sec])
            self.vline_hy.set_xdata([t_sec, t_sec])
            self.vline_hz.set_xdata([t_sec, t_sec])
            self.vline_vel.set_xdata([t_sec, t_sec])
            self.vline_acc.set_xdata([t_sec, t_sec])
            self.vline_hopen.set_xdata([t_sec, t_sec])
            self.canvas.draw_idle()
            self.canvas2.draw_idle()
        except:
            pass
            
        # Update Images
        c_times = [x[0] for x in self.bag_data.color_images]
        idx_c = self.find_nearest_idx(c_times, t_target)
        if idx_c >= 0:
            t_img = c_times[idx_c]
            data = self.bag_data.color_images[idx_c][1]
            np_arr = np.frombuffer(data, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            
            # Draw MediaPipe overlays
            if t_img in self.bag_data.human_hand_results_dict:
                import mediapipe as mp
                mp_drawing = mp.solutions.drawing_utils
                mp_holistic = mp.solutions.holistic
                results = self.bag_data.human_hand_results_dict[t_img]
                if results.right_hand_landmarks:
                    mp_drawing.draw_landmarks(img, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(img, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            
            qpix = self.cv2_to_qpixmap(img)
            w = self.color_label.width()
            qpix = qpix.scaledToWidth(w, Qt.SmoothTransformation)
            self.color_label.setPixmap(qpix)
            
        d_times = [x[0] for x in self.bag_data.depth_images]
        idx_d = self.find_nearest_idx(d_times, t_target)
        if idx_d >= 0:
            data = self.bag_data.depth_images[idx_d][1]
            fmt = self.bag_data.depth_images[idx_d][2]
            header_size = 12 if "compressedDepth" in fmt else 0
            
            try:
                np_arr = np.frombuffer(data[header_size:], np.uint8)
                img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
                if img is not None and img.dtype == np.uint16:
                    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                    img = cv2.applyColorMap(img, cv2.COLORMAP_JET)
                qpix = self.cv2_to_qpixmap(img)
                w = self.depth_label.width()
                qpix = qpix.scaledToWidth(w, Qt.SmoothTransformation)
                self.depth_label.setPixmap(qpix)
            except:
                pass
                
        # Update Logs
        logs_html = f"<b>Status Logs at <font color='red'>{t_sec:.2f}s</font>:</b><br/><br/>"
        
        # Add Weight
        w_times = self.bag_data.weight_t
        idx_w = self.find_nearest_idx(w_times, t_target)
        if idx_w >= 0:
            logs_html += f"Weight (Load Cell): <b>{self.bag_data.weight_v[idx_w]:.2f}</b><br/>"
            
        # Add Robot Z
        z_times = self.bag_data.tf_z_t
        idx_z = self.find_nearest_idx(z_times, t_target)
        if idx_z >= 0:
            logs_html += f"Robot Z: <b>{self.bag_data.tf_z_v[idx_z]:.3f} m</b><br/>"
        
        s_times = [x[0] for x in self.bag_data.state_logs]
        idx_s = self.find_nearest_idx(s_times, t_target)
        if idx_s >= 0:
            logs_html += f"State: <font color='blue'>{self.bag_data.state_logs[idx_s][1]}</font><br/>"
            
        l_times = [x[0] for x in self.bag_data.led_logs]
        idx_l = self.find_nearest_idx(l_times, t_target)
        if idx_l >= 0:
            logs_html += f"LED Status: <font color='green'>{self.bag_data.led_logs[idx_l][1]}</font><br/>"
            
        c_times = [x[0] for x in self.bag_data.led_cmd_logs]
        idx_c = self.find_nearest_idx(c_times, t_target)
        if idx_c >= 0:
            logs_html += f"LED Cmd: {self.bag_data.led_cmd_logs[idx_c][1]}<br/>"
            
        h_times = self.bag_data.human_hand_t
        idx_h = self.find_nearest_idx(h_times, t_target)
        if idx_h >= 0:
            hx, hy, hz = self.bag_data.human_base_x[idx_h], self.bag_data.human_base_y[idx_h], self.bag_data.human_base_z[idx_h]
            logs_html += f"Hand Pos (X,Y,Z): <b>({hx:.2f}, {hy:.2f}, {hz:.2f}) m</b><br/>"
            is_open = self.bag_data.human_hand_open_state[idx_h]
            state_text = "<font color='purple'>OPEN</font>" if is_open > 0 else "<font color='orange'>CLOSED</font>"
            logs_html += f"Human Hand: {state_text}<br/>"
            
        self.log_text.setHtml(logs_html)


    def cv2_to_qpixmap(self, cv_img):
        import cv2
        if cv_img is None: return QPixmap()
        if len(cv_img.shape) == 3:
            h, w, ch = cv_img.shape
            bytes_per_line = ch * w
            rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
            return QPixmap.fromImage(qimg)
        elif len(cv_img.shape) == 2:
            h, w = cv_img.shape
            bytes_per_line = w
            qimg = QImage(cv_img.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
            return QPixmap.fromImage(qimg)
        return QPixmap()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="ROS 2 Bag Playback Application")
    parser.add_argument("bag_path", type=str, help="Path to the bag file/folder")
    parser.add_argument("--recompute", action="store_true", help="Bypass cache and recompute data")
    args, unknown = parser.parse_known_args()
    
    bag_path = args.bag_path
    
    # Setup cache directory
    workspace_dir = os.path.dirname(os.path.abspath(__file__))
    cache_dir = os.path.join(workspace_dir, "processed_cache")
    os.makedirs(cache_dir, exist_ok=True)
    
    # Generate a cache filename
    bag_basename = os.path.basename(os.path.normpath(bag_path))
    cache_path = os.path.join(cache_dir, f"{bag_basename}.pkl")
    
    bag_data = None
    if not args.recompute and os.path.exists(cache_path):
        print(f"Loading cached data from {cache_path}...")
        try:
            with open(cache_path, 'rb') as f:
                bag_data = pickle.load(f)
            print("Cache loaded successfully.")
        except Exception as e:
            print(f"Failed to load cache: {e}. Recomputing...")
            bag_data = None

    if bag_data is None:
        bag_data = load_bag(bag_path)
        print(f"Saving processed data to cache at {cache_path}...")
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(bag_data, f)
            print("Cache saved successfully.")
        except Exception as e:
            print(f"Failed to save cache: {e}")
    
    app = QApplication([sys.argv[0]] + unknown)
    window = PlaybackApp(bag_data)
    window.show()
    
    sys.exit(app.exec_())
