Yoga Pose Detection with GUI
📌 Overview

This project is a real-time Yoga Pose Detection system built using Python, OpenCV, and MediaPipe.
It detects multiple yoga poses through a webcam, provides text-to-speech feedback using pyttsx3, and features an interactive Tkinter-based GUI for user engagement.

🚀 Features

✅ Real-time pose detection using webcam

✅ Multi-pose recognition (e.g., Tree Pose, Warrior Pose, T-Pose, etc.)

✅ Interactive Tkinter GUI for ease of use

✅ Voice feedback with pyttsx3

✅ Lightweight and runs locally without GPU requirements

🛠️ Tech Stack

Programming Language: Python

Libraries: OpenCV, MediaPipe, NumPy, pyttsx3, Tkinter

📂 Project Structure
Yoga-Pose-Detection/
│
├── main.py              # Main code (GUI + Pose Detection)
├── requirements.txt     # List of dependencies
├── README.md            # Project documentation
├── poses/               # (Optional) yoga pose images for docs

⚙️ Installation & Setup

Clone the repository

git clone https://github.com/yourusername/Yoga-Pose-Detection.git
cd Yoga-Pose-Detection


Install dependencies

pip install -r requirements.txt


Run the project

python main.py

🎯 Future Enhancements

Add more yoga poses with accuracy scoring

Mobile app integration (using Kivy/Flutter)

AI-driven feedback for posture correction

📸 Demo

![Yoga Pose Detection Demo](poses/demo1.png)

🙌 Acknowledgements

MediaPipe for Pose Detection

OpenCV for real-time image processing