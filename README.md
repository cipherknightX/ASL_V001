# Sign Language Translator

A real-time sign language translator built using **OpenCV** and **MediaPipe**.  
It lets you **train hand gestures on the fly**, recognize them live, and turn them into readable text — all offline.

## Features

- Real-time hand tracking using webcam  
- One-shot learning (train a gesture with just one example)
- Gesture hold system to avoid false inputs
- Live sentence building from gestures
- Smart word autocomplete (TAB to complete)
- Fully offline (no internet, no GPU needed)

## 🛠️ Tech Stack
- Python  
- OpenCV  
- MediaPipe  
- NumPy  
##  How It Works

1. Your webcam tracks hand landmarks in real time  
2. Gestures are normalized (scale + position invariant)  
3. Input gestures are matched against saved templates  
4. Holding a gesture confirms the character  
5. Characters form words and sentences on screen  

---

## 🎮 Controls

- **L** – Learning mode  
- **P** – Prediction mode  
- **A–Z** – Save gesture (Learning mode)  
- **Space** – Add space  
- **Backspace** – Delete character  
- **TAB** – Autocomplete word  
- **Enter** – Print sentence to console  
- **Q** – Quit
- 
## 📦 Setup
pip install opencv-python mediapipe numpy
python main.py
