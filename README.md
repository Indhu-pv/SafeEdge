# SafeEdge

SafeEdge is a proof-of-concept desktop/web application for real-time operator fatigue and safety monitoring in industrial heavy machinery environments. It uses a laptop webcam to process video in real time, detect facial fatigue indicators, and raise offline alerts.

## Features

- Real-time webcam monitoring
- Face and landmark detection using MediaPipe
- Fatigue detection via:
  - Eye Aspect Ratio (EAR)
  - Eye closure duration
  - Yawning / mouth opening
  - Head tilt estimation
- Dynamic fatigue score (0-100)
- Multi-level alert system with visual and audio warnings
- Offline voice alerts using `pyttsx3`
- Event logging with SQLite
- Industrial-themed Streamlit dashboard
- Demo mode for safe hackathon presentations

## Installation

1. Create a Python 3.11+ virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Activate the same virtual environment before launching Streamlit:

```bash
.venv\Scripts\activate
streamlit run app.py
```

If the camera or OpenCV import fails, reinstall dependencies with:

```bash
pip install -r requirements.txt
```

Open the local URL shown in the terminal.

### Camera troubleshooting
- This app uses the local Python webcam driver, so browser camera permission is not required.
- Close other apps using the webcam before running the app.
- On Windows, go to `Settings > Privacy & security > Camera` and enable camera access for desktop apps.
- If the webcam still does not work, try a different `Webcam ID` in the Streamlit controls.

## Project Structure

- `app.py` - Streamlit dashboard and camera capture loop
- `fatigue_detector.py` - Frame analysis, landmark extraction, and fatigue logic
- `alerts.py` - Offline audio buzzer and voice alert handling
- `database.py` - SQLite event logging and retrieval
- `assets/` - Support media files and icons
- `logs/` - Generated SQLite database storage

## Architecture

```text
SafeEdge
├── app.py
├── fatigue_detector.py
├── alerts.py
├── database.py
├── requirements.txt
├── assets/
│   └── logo.png
├── logs/
│   └── events.db
└── README.md
```

### Architecture Components

- `Streamlit` renders a professional industrial dashboard with live video, score cards, alerts, and logs.
- `OpenCV` captures webcam frames and draws overlay landmarks.
- `MediaPipe Face Mesh` detects face landmarks for eyes, mouth, and head position.
- `fatigue_detector.py` calculates EAR, mouth opening ratio, and head tilt to derive a fatigue score.
- `alerts.py` emits offline buzzer sounds and voice prompts.
- `database.py` saves event logs for review in the dashboard.

## Demo Mode

Enable demo mode to simulate fatigue behavior and show warnings without requiring a real operator.

## Notes

- The app works fully offline.
- For Windows, `winsound` is used for buzzers. Non-Windows platforms fall back to `playsound`.
- Ensure the webcam is enabled and allowed by the browser.
