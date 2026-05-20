import bisect
import numpy as np
from scipy.signal import find_peaks
from playback_app import load_bag

def find_nearest_idx(t_list, t_target):
    if not t_list: return -1
    idx = bisect.bisect_right(t_list, t_target)
    return max(0, idx - 1)

def analyze(path):
    bag = load_bag(path)
    
    # 1. Z bottom peaks
    z_vals = np.array(bag.tf_z_v)
    z_times = np.array(bag.tf_z_t)
    peaks_z, _ = find_peaks(-z_vals, distance=300, prominence=0.03)
    
    # 2. Weight Rising Edges
    w_vals = np.array(bag.weight_v)
    w_times = np.array(bag.weight_t)
    
    peaks_w = []
    is_above_5 = False
    for i, val in enumerate(w_vals):
        if not is_above_5 and val > 5:
            peaks_w.append(i)
            is_above_5 = True
        elif is_above_5 and val <= 5:
            is_above_5 = False
    
    with open('/home/richard/.gemini/antigravity/brain/a4ac97f5-9145-41fe-bd98-cceb2b8205d2/event_log_table.md', 'w') as f:
        f.write("# Interaction Events Log\n\n")
        
        f.write("## 1. Robot Z-Position Bottom Peaks\n\n")
        f.write("| Time (s) | Robot Z (m) | LED Status | Hand Pos (X, Y, Z) | Hand State |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- |\n")
        for p in peaks_z:
            t = z_times[p]
            z_val = z_vals[p]
            
            idx_led = find_nearest_idx([x[0] for x in bag.led_logs], t)
            led_stat = bag.led_logs[idx_led][1] if idx_led >= 0 else "UNKNOWN"
            
            idx_hand = find_nearest_idx(bag.human_hand_t, t)
            if idx_hand >= 0:
                hx, hy, hz = bag.human_base_x[idx_hand], bag.human_base_y[idx_hand], bag.human_base_z[idx_hand]
                h_open = bag.human_hand_open_state[idx_hand]
                h_open_str = "OPEN" if h_open > 0 else "CLOSED"
            else:
                hx, hy, hz, h_open_str = 0,0,0,"UNKNOWN"
            
            f.write(f"| {((t - bag.start_time)/1e9):.2f}s | {z_val:.3f} | {led_stat} | ({hx:.2f}, {hy:.2f}, {hz:.2f}) | {h_open_str} |\n")
        
        f.write("\n## 2. Arduino Load Cell Rising Edges (> 5)\n\n")
        f.write("| Time (s) | Load Cell | Robot Z | LED Status | Hand Pos (X, Y, Z) | Hand State |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for p in peaks_w:
            t = w_times[p]
            w_val = w_vals[p]
            
            idx_z = find_nearest_idx(bag.tf_z_t, t)
            z_val = bag.tf_z_v[idx_z] if idx_z >= 0 else 0
            
            idx_led = find_nearest_idx([x[0] for x in bag.led_logs], t)
            led_stat = bag.led_logs[idx_led][1] if idx_led >= 0 else "UNKNOWN"
            
            idx_hand = find_nearest_idx(bag.human_hand_t, t)
            if idx_hand >= 0:
                hx, hy, hz = bag.human_base_x[idx_hand], bag.human_base_y[idx_hand], bag.human_base_z[idx_hand]
                h_open = bag.human_hand_open_state[idx_hand]
                h_open_str = "OPEN" if h_open > 0 else "CLOSED"
            else:
                hx, hy, hz, h_open_str = 0,0,0,"UNKNOWN"
            
            f.write(f"| {((t - bag.start_time)/1e9):.2f}s | {w_val:.2f} | {z_val:.3f} | {led_stat} | ({hx:.2f}, {hy:.2f}, {hz:.2f}) | {h_open_str} |\n")

if __name__ == '__main__':
    analyze('recordings/ff25_2026_02_24-18_29_40')
