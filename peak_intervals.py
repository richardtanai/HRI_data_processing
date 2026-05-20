import numpy as np
from scipy.signal import find_peaks
from bag_utils import load_bag_fast as load_bag

def analyze_intervals(path):
    bag = load_bag(path)
    
    # Analyze Z-position peaks (top peaks)
    z_vals = np.array(bag.tf_z_v)
    z_times = np.array(bag.tf_z_t)
    
    if len(z_vals) == 0:
        print("No Z data found.")
        return

    # Peaks (maxima)
    peaks, _ = find_peaks(z_vals, distance=100, prominence=0.01)
    peak_times = z_times[peaks]
    peak_intervals = np.diff(peak_times) / 1e9
    
    # Troughs (minima)
    troughs, _ = find_peaks(-z_vals, distance=100, prominence=0.01)
    trough_times = z_times[troughs]
    trough_intervals = np.diff(trough_times) / 1e9
    
    print("\n--- Robot Arm Z-Movement Analysis ---")
    print(f"Path: {path}")
    
    print("\n[Top Peaks (Maxima)]")
    if len(peak_intervals) > 0:
        print(f"Count: {len(peaks)}")
        print(f"Intervals (s): {peak_intervals}")
        print(f"Average Interval: {np.mean(peak_intervals):.3f}s")
        print(f"Std Dev: {np.std(peak_intervals):.3f}s")
    else:
        print("Not enough peaks found.")

    print("\n[Bottom Peaks (Minima/Troughs)]")
    if len(trough_intervals) > 0:
        print(f"Count: {len(troughs)}")
        print(f"Intervals (s): {trough_intervals}")
        print(f"Average Interval: {np.mean(trough_intervals):.3f}s")
        print(f"Std Dev: {np.std(trough_intervals):.3f}s")
    else:
        print("Not enough troughs found.")

if __name__ == '__main__':
    analyze_intervals('recordings/ff25_2026_02_24-18_29_40')
