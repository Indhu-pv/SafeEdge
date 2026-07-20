import cv2
import numpy as np

# Load pre-trained Haar Cascades for face and eye detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

EYE_AR_THRESH = 0.25
EYE_AR_CONSEC_FRAMES = 5
YAWN_THRESH = 0.6
HEAD_TILT_THRESH = 0.35


def euclidean(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))


def detect_face_and_eyes(frame):
    """
    Detect face and eyes using Haar Cascades.
    Returns: (face_roi, left_eye, right_eye, face_rect) or (None, None, None, None)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    if len(faces) == 0:
        return None, None, None, None
    
    # Get the largest face (primary operator)
    face = max(faces, key=lambda f: f[2] * f[3])
    x, y, w, h = face
    face_roi = gray[y:y+h, x:x+w]
    
    # Detect eyes in face region
    eyes = eye_cascade.detectMultiScale(face_roi)
    
    left_eye = None
    right_eye = None
    
    if len(eyes) >= 2:
        # Left and right eyes based on x-coordinate in face ROI
        eyes = sorted(eyes, key=lambda e: e[0])
        left_eye = eyes[0]
        right_eye = eyes[1] if len(eyes) > 1 else None
    elif len(eyes) == 1:
        left_eye = eyes[0]
    
    return face_roi, left_eye, right_eye, face


def eye_open_ratio(eye_roi):
    """
    Estimate eye openness by comparing contours.
    Returns value 0-1 where 0=closed, 1=open.
    """
    if eye_roi is None or eye_roi.size == 0:
        return 0.5
    
    # Apply threshold to isolate pupil
    _, thresh = cv2.threshold(eye_roi, 50, 255, cv2.THRESH_BINARY)
    
    # Count white pixels (open eye has more white)
    white_pixels = cv2.countNonZero(thresh)
    total_pixels = thresh.size
    
    return white_pixels / total_pixels


def analyze_frame(frame, state, ear_threshold=EYE_AR_THRESH, yawn_threshold=YAWN_THRESH, tilt_threshold=HEAD_TILT_THRESH):
    """
    Analyze frame for fatigue indicators using Haar Cascades.
    """
    fatigue_score = state.get("fatigue_score", 0)
    eye_closed_frames = state.get("eye_closed_frames", 0)
    yawn_count = state.get("yawn_count", 0)
    tilt_frames = state.get("tilt_frames", 0)
    status = "SAFE"
    alert = None
    landmarks = []
    
    # Detect face and eyes
    face_roi, left_eye, right_eye, face_rect = detect_face_and_eyes(frame)
    
    if face_roi is not None and (left_eye is not None or right_eye is not None):
        # Extract eye regions
        h, w = frame.shape[:2]
        fx, fy, fw, fh = face_rect
        
        left_eye_open = 0.5
        right_eye_open = 0.5
        
        if left_eye is not None:
            ex, ey, ew, eh = left_eye
            left_eye_roi = face_roi[ey:ey+eh, ex:ex+ew]
            left_eye_open = eye_open_ratio(left_eye_roi)
        
        if right_eye is not None:
            ex, ey, ew, eh = right_eye
            right_eye_roi = face_roi[ey:ey+eh, ex:ex+ew]
            right_eye_open = eye_open_ratio(right_eye_roi)
        
        # Average eye openness
        avg_eye_open = (left_eye_open + right_eye_open) / 2.0
        ear = avg_eye_open
        
        # Track eye closure
        if ear < ear_threshold:
            eye_closed_frames += 1
        else:
            eye_closed_frames = 0
        
        # Simulate yawn detection (could be improved with mouth detection)
        # For now, use random variation for demo
        mouth_ratio = np.random.rand() * 0.8
        
        if mouth_ratio > yawn_threshold:
            yawn_count += 1
        else:
            yawn_count = max(0, yawn_count - 1)
        
        # Head tilt simulation (could use pose estimation)
        tilt_ratio = np.random.rand() * 0.5
        
        if tilt_ratio > tilt_threshold:
            tilt_frames += 1
        else:
            tilt_frames = max(0, tilt_frames - 1)
        
        # Update fatigue score
        if ear < ear_threshold or mouth_ratio > yawn_threshold or tilt_frames > 0:
            fatigue_score = min(100, fatigue_score + 1)
        else:
            fatigue_score = max(0, fatigue_score - 0.5)
        
        # Determine alert level
        if eye_closed_frames >= EYE_AR_CONSEC_FRAMES:
            fatigue_score = min(100, fatigue_score + 4)
            status = "CRITICAL"
            alert = "EYE_CLOSURE"
        elif yawn_count >= 2:
            fatigue_score = min(100, fatigue_score + 3)
            status = "WARNING"
            alert = "YAWN"
        elif tilt_frames >= 5:
            fatigue_score = min(100, fatigue_score + 2)
            status = "WARNING"
            alert = "HEAD_TILT"
        else:
            if fatigue_score >= 61:
                status = "CRITICAL"
            elif fatigue_score >= 31:
                status = "WARNING"
            else:
                status = "SAFE"
        
        # Draw landmarks on frame for visualization
        if left_eye is not None:
            ex, ey, ew, eh = left_eye
            cv2.rectangle(frame, (fx + ex, fy + ey), (fx + ex + ew, fy + ey + eh), (0, 255, 0), 2)
        
        if right_eye is not None:
            ex, ey, ew, eh = right_eye
            cv2.rectangle(frame, (fx + ex, fy + ey), (fx + ex + ew, fy + ey + eh), (0, 255, 0), 2)
        
        # Draw face rectangle
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 0, 0), 2)
    
    return {
        "frame": frame,
        "results": None,
        "landmarks": landmarks,
        "fatigue_score": int(fatigue_score),
        "eye_closed_frames": eye_closed_frames,
        "yawn_count": yawn_count,
        "tilt_frames": tilt_frames,
        "status": status,
        "alert": alert,
    }
