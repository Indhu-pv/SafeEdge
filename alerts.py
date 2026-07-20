import pyttsx3
import platform
import threading
import queue
import time

try:
    if platform.system() == "Windows":
        import winsound
    else:
        from playsound import playsound
except ImportError:
    winsound = None

# Thread-safe queue to manage voice and beep commands without blocking the video stream
alert_queue = queue.Queue()
worker_thread = None
is_speaking = False

def alert_worker():
    global is_speaking
    
    # Initialize pyttsx3 speech engine inside the background thread
    # to avoid COM/threading errors on Windows.
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        engine.setProperty("volume", 1.0)
    except Exception:
        engine = None

    while True:
        try:
            item = alert_queue.get(timeout=1.0)
            if item is None:
                break
            
            level, message, voice_on, beep_on = item
            is_speaking = True
            
            # Play beep tone first if enabled
            if beep_on:
                if platform.system() == "Windows" and winsound:
                    frequency = 800 if level == 1 else 1600
                    duration = 300 if level == 1 else 800
                    winsound.Beep(frequency, duration)
                else:
                    try:
                        beep_file = "assets/beep.wav"
                        playsound(beep_file)
                    except Exception:
                        pass
            
            # Speak text alert if enabled
            if voice_on and engine and message:
                try:
                    engine.say(message)
                    engine.runAndWait()
                except Exception:
                    pass
            
            is_speaking = False
            alert_queue.task_done()
        except queue.Empty:
            continue
        except Exception:
            is_speaking = False

def start_worker():
    global worker_thread
    if worker_thread is None or not worker_thread.is_alive():
        worker_thread = threading.Thread(target=alert_worker, daemon=True)
        worker_thread.start()

def trigger_alert(alert_level: str, fatigue_score: int, voice_on: bool = True, beep_on: bool = True):
    start_worker()
    
    # Avoid spamming the alert queue if there is already an alert in queue
    if not alert_queue.empty():
        return "Alert queued"
        
    if alert_level == "WARNING":
        message = "Attention. Fatigue detected. Please stay alert."
        alert_queue.put((1, message, voice_on, beep_on))
        return "Level 1 warning"
    elif alert_level == "CRITICAL":
        message = "Critical fatigue detected. Please stop operation safely and take a break."
        alert_queue.put((2, message, voice_on, beep_on))
        return "Level 2 critical"
    return "No alert"

