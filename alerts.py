import pyttsx3
import platform

try:
    if platform.system() == "Windows":
        import winsound
    else:
        from playsound import playsound
except ImportError:
    winsound = None

engine = pyttsx3.init()
engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)


def play_beep(level: int = 1):
    if platform.system() == "Windows" and winsound:
        frequency = 800 if level == 1 else 1200 if level == 2 else 1600
        duration = 200 if level == 1 else 400 if level == 2 else 700
        winsound.Beep(frequency, duration)
    else:
        try:
            beep_file = "assets/beep.wav"
            playsound(beep_file)
        except Exception:
            pass


def speak_alert(message: str):
    try:
        engine.say(message)
        engine.runAndWait()
    except Exception:
        pass


def trigger_alert(alert_level: str, fatigue_score: int):
    if alert_level == "WARNING":
        play_beep(level=1)
        speak_alert("Attention. Fatigue detected. Please stay alert.")
        return "Level 1 warning"
    if alert_level == "CRITICAL":
        play_beep(level=2)
        speak_alert("Critical fatigue detected. Please stop operation safely and take a break.")
        return "Level 2 critical"
    return "No alert"
