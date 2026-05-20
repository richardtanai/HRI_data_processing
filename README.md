# HRI Kinematic Data Analytics

This repository contains tools for processing and visualizing HRI (Human-Robot Interaction) kinematic data. It specializes in analyzing ROS 2 `.mcap` recordings, extracting 3D hand positions using MediaPipe, and computing advanced kinematic metrics like velocity and acceleration.

## Features

- **ROS 2 Bag Playback**: Synchronized playback of robot states, sensor data, and video feeds.
- **Hand Tracking**: Automated 3D hand keypoint extraction from camera feeds.
- **Kinematic Analysis**: Real-time smoothing and derivation of XYZ velocity and acceleration.
- **Multi-Window Visualization**: Dedicated plots for load cell values, robot position, hand tracking, and kinematic traces.
- **Beat Detection**: Identification of "Robot Beats" (LED transitions) and "Human Beats" (Load cell interactions).
- **Data Export**: Comprehensive CSV export of all synchronized metrics for further analysis.

## Prerequisites

Ensure you have a ROS 2 Humble environment sourced.

### Dependencies

Install the required Python packages. **Note: Specific versions are required for MediaPipe compatibility.**

```bash
pip install "numpy<2" "opencv-python<4.10" scipy PyQt5 matplotlib mediapipe mcap mcap-ros2-support
```

## Running the Application

To launch the visualization and analysis GUI, run the `playback_app.py` script using `python3` and provide the path to your recording.

### Command Line Arguments

The script accepts a single argument, which can be:
- **A directory path**: The script will automatically look for the first `.mcap` file inside that directory and its associated `metadata.yaml`.
- **An MCAP file path**: Direct path to the `.mcap` file.

```bash
# Example 1: Providing a directory (Targeting your recording)
python3 playback_app.py recordings/ff25_2026_02_24-18_29_40

# Example 2: Providing a specific file
python3 playback_app.py recordings/ff25_2026_02_24-18_29_40/ff25_2026_02_24-18_29_40_0.mcap


python3 playback_app.py "/media/richard/T7 Shield/HRI/v31-richard_2026_05_15-18_33_27"
```

### Troubleshooting
- **`Command 'python' not found`**: Use `python3` explicitly.
- **Library Conflicts**: Ensure you install PyQt5 before OpenCV to avoid plugin initialization errors.
- **ROS 2 Environment**: Always run the script in a terminal where ROS 2 Humble is sourced (`source /opt/ros/humble/setup.bash`).

## Usage Guide

1. **Playback Control**: Use the Play/Pause button and the Seek Slider to navigate the timeline. Adjust playback speed (1.0x, 0.5x, 0.25x) via the dropdown.
2. **Visual Traces**:
   - **Main Window**: Video feed + Robot Z position + Load Cell values.
   - **Hand Tracking Window**: X/Y/Z hand coordinates + Velocity + Acceleration traces.
3. **Exporting Data**: Click the **"Export Events CSV"** button to generate `bag_events_log.csv`. This file includes synchronized timestamps for all metrics and identified beat events.

## Coordinate System

The hand tracking data is transformed into a task-relevant frame using a calibration matrix (`T_opt_base`). If your camera setup changes, ensure you update the transformation matrix in `playback_app.py`.
