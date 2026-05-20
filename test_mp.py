import cv2
import mediapipe as mp
import numpy as np

def test():
    print("OpenCV:", cv2.__version__)
    print("MediaPipe:", mp.__version__)
    print("Numpy:", np.__version__)
    
    mp_holistic = mp.solutions.holistic
    holistic = mp_holistic.Holistic(static_image_mode=True)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    res = holistic.process(img)
    print("Process success:", type(res))

if __name__ == '__main__':
    test()
