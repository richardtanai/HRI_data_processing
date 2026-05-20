import numpy as np
from scipy.signal import find_peaks
from bag_utils import load_bag_fast as load_bag

def analyze_sync(path):
    bag = load_bag(path)
    
    # 1. Z peaks and troughs
    z_vals = np.array(bag.tf_z_v)
    z_times = np.array(bag.tf_z_t)
    
    if len(z_vals) == 0:
        print("No Z data found.")
        return

    # Find Top Peaks (maxima) and Bottom Peaks (minima)
    peaks, _ = find_peaks(z_vals, distance=100, prominence=0.01)
    troughs, _ = find_peaks(-z_vals, distance=100, prominence=0.01)
    
    peak_times = z_times[peaks]
    trough_times = z_times[troughs]
    
    all_z_event_times = np.sort(np.concatenate([peak_times, trough_times]))

    # 2. LED State Changes
    led_changes = []
    if len(bag.led_logs) > 1:
        for i in range(1, len(bag.led_logs)):
            t_prev, stat_prev = bag.led_logs[i-1]
            t_curr, stat_curr = bag.led_logs[i]
            if stat_curr != stat_prev:
                led_changes.append((t_curr, stat_prev, stat_curr))

    print("\n--- LED State Change to Robot Z-Sync Analysis ---")
    print(f"Path: {path}")
    print(f"| LED Change Time (s) | From -> To | Nearest Z Event | Time Diff (ms) |")
    print(f"| :--- | :--- | :--- | :--- |")
    
    diffs = []
    for t_led, s_from, s_to in led_changes:
        # Find nearest Z event time
        if len(all_z_event_times) == 0:
            continue
            
        distances = np.abs(all_z_event_times - t_led)
        min_idx = np.argmin(distances)
        nearest_z_t = all_z_event_times[min_idx]
        
        # Determine if it was a peak or trough
        is_peak = nearest_z_t in peak_times
        z_type = "Peak" if is_peak else "Bottom"
        
        diff_ms = (t_led - nearest_z_t) / 1e6
        diffs.append(diff_ms)
        
        t_rel = (t_led - bag.start_time) / 1e9
        print(f"| {t_rel:.3f} | {s_from} -> {s_to} | {z_type} | {diff_ms:+.2f} |")

    if diffs:
        print(f"\nAverage Absolute Offset: {np.mean(np.abs(diffs)):.2f} ms")
        print(f"Mean Offset: {np.mean(diffs):.2f} ms")
        print(f"Std Dev: {np.std(diffs):.2f} ms")

if __name__ == '__main__':
    analyze_sync('recordings/ff25_2026_02_24-18_29_40')
