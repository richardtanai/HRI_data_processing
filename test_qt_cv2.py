import sys
from PyQt5.QtWidgets import QApplication

def main():
    print("Initializing PyQt5 app...")
    app = QApplication(sys.argv)
    
    print("Importing cv2...")
    import cv2
    
    print("Success!")

if __name__ == "__main__":
    main()
