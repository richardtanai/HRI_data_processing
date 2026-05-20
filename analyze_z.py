import sys
import numpy as np
sys.path.append('.')
from playback_app import load_bag
bag = load_bag('recordings/ff25_2026_02_24-18_29_40')
z_vals = np.array(bag.tf_z_v)
z_times = np.array(bag.tf_z_t)
dz = np.diff(z_vals)
print("Initial Z:", z_vals[:10])
print("Z min, max:", z_vals.min(), z_vals.max())
if len(dz) > 0:
    for i in range(len(dz)):
        if dz[i] < -0.01:
            print("First significant drop at index", i, "dz:", dz[i], "Z jumps from", z_vals[i], "to", z_vals[i+1])
            print("Time difference from bag start:", (z_times[i] - bag.start_time) / 1e9)
            break
