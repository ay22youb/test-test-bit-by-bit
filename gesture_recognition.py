import cv2
import mediapipe as mp
import numpy as np
import os
import time
from PIL import Image

# l3ibat dial mediapipe
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
hands = mp_hands.Hands(
    min_detection_confidence=0.7, 
    min_tracking_confidence=0.7,
    max_num_hands=1
)
face_mesh = mp_face_mesh.FaceMesh(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# half screen   
PANEL_WIDTH = 640
PANEL_HEIGHT = 480
FULL_WIDTH = PANEL_WIDTH * 2
FULL_HEIGHT = PANEL_HEIGHT

# Check 
print("Checking for image files...")
image_files = {
    'image_finger_mouth.jpg': 'Finger in mouth (original)',
    'image_pointing.jpg': 'Pointing (original)',
    'image_scratching.jpg': 'Scratching head',
    'image_open_mouth.jpg': 'Open mouth (shocked face)',
    'image_ape_pointing.jpg': 'Ape pointing up',
    'image_idle.jpg': 'Idle/Staying still',
    'image_thumbs_up.gif': 'Thumbs up (animated)',
    'image_tongue_out.jpg': 'Tongue out',
    'image_dio_surprise.jpg': 'Surprise meme - It was me Dio!'
}

images = {}
gif_frames = {}
gif_frame_index = 0

for filename, description in image_files.items():
    if os.path.exists(filename):
        if filename.endswith('.gif'):
            # Load GIF frames
            gif = Image.open(filename)
            frames = []
            try:
                while True:
                    frame = gif.copy()
                    frame = frame.convert('RGB')
                    frame = np.array(frame)
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    frame = cv2.resize(frame, (PANEL_WIDTH, PANEL_HEIGHT))
                    frames.append(frame)
                    gif.seek(gif.tell() + 1)
            except EOFError:
                pass
            gif_frames[filename] = frames
            print(f"✓ Loaded {filename} - {description} ({len(frames)} frames)")
        else:
            img = cv2.imread(filename)
            if img is not None:
                images[filename] = img
                print(f"✓ Loaded {filename} - {description}")
            else:
                print(f"✗ Failed to load {filename}")
    else:
        print(f"✗ Missing {filename}")

# Resize images to panel size
for key in images:
    images[key] = cv2.resize(images[key], (PANEL_WIDTH, PANEL_HEIGHT))

# webcam setup
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, PANEL_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PANEL_HEIGHT)

if not cap.isOpened():
    print("ERROR: Could not open webcam!")
    exit()

# Gesture smoothing
gesture_history = []
HISTORY_SIZE = 8
last_stable_gesture = None
gesture_hold_frames = 0
MIN_HOLD_FRAMES = 10

# Surprise 
successful_gestures_count = 0
last_gesture_triggered = None
surprise_active = False
surprise_start_time = 0
SURPRISE_DURATION = 3.0
GESTURES_BEFORE_SURPRISE = 5

def is_finger_in_mouth(hand_landmarks):
    """Original gesture: finger in mouth zone - improved accuracy"""
    index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    
    in_mouth_zone = (0.35 < index_finger_tip.x < 0.65 and 
                     0.40 < index_finger_tip.y < 0.70)
    
    fingers_close = abs(index_finger_tip.x - middle_finger_tip.x) < 0.08
    
    if in_mouth_zone and fingers_close:
        return True
    return False

def is_pointing_gesture(hand_landmarks):
    """Original gesture: pointing (index extended, others curled)"""
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    middle_pip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    ring_pip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_PIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    pinky_pip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_PIP]
    
    index_extended = index_tip.y < index_pip.y
    middle_curled = middle_tip.y > middle_pip.y - 0.05
    ring_curled = ring_tip.y > ring_pip.y - 0.05
    pinky_curled = pinky_tip.y > pinky_pip.y - 0.05
    
    if index_extended and middle_curled and ring_curled and pinky_curled:
        return True
    return False

def is_scratching_gesture(hand_landmarks):
    """New gesture: hand near head (top of frame)"""
    for i in range(5, 21):
        tip = hand_landmarks.landmark[i]
        if tip.y < 0.3:
            return True
    return False

def is_mouth_open(face_landmarks):
    """Detect if mouth is open using face landmarks"""
    if face_landmarks is None:
        return False
    
    upper_lip = face_landmarks.landmark[13]
    lower_lip = face_landmarks.landmark[14]
    
    mouth_opening = abs(upper_lip.y - lower_lip.y)
    
    if mouth_opening > 0.02:
        return True
    return False

def is_tongue_out(face_landmarks):
    """Detect if tongue is sticking out"""
    if face_landmarks is None:
        return False
    
    upper_lip = face_landmarks.landmark[13]
    lower_lip = face_landmarks.landmark[14]
    left_mouth = face_landmarks.landmark[78]
    right_mouth = face_landmarks.landmark[308]
    
    mouth_opening = abs(upper_lip.y - lower_lip.y)
    mouth_width = abs(left_mouth.x - right_mouth.x)
    
    mouth_moderately_open = 0.01 < mouth_opening < 0.03
    mouth_wide = mouth_width > 0.08
    
    if mouth_moderately_open and mouth_wide:
        return True
    return False

def is_ape_pointing_gesture(hand_landmarks):
    """New gesture: arm raised up high (hand in upper portion of frame)"""
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
    
    hand_raised = wrist.y < 0.4 and index_tip.y < 0.35
    index_extended = index_tip.y < index_pip.y
    
    if hand_raised and index_extended:
        return True
    return False

def is_thumbs_up(hand_landmarks):
    """New gesture: thumbs up (thumb extended up, other fingers curled)"""
    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]
    thumb_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_MCP]
    
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
    pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]
    
    index_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
    wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
    
    thumb_extended = thumb_tip.y < thumb_ip.y < thumb_mcp.y
    
    fingers_curled = (index_tip.y > index_mcp.y - 0.05 and
                      middle_tip.y > wrist.y - 0.1 and
                      ring_tip.y > wrist.y - 0.1 and
                      pinky_tip.y > wrist.y - 0.1)
    
    if thumb_extended and fingers_curled:
        return True
    return False

def smooth_gesture(gesture):
    """Smooth gesture detection to avoid flickering"""
    global last_stable_gesture, gesture_hold_frames
    
    gesture_history.append(gesture)
    if len(gesture_history) > HISTORY_SIZE:
        gesture_history.pop(0)
    
    gesture_count = gesture_history.count(gesture)
    threshold = HISTORY_SIZE * 0.6
    
    if gesture is not None and gesture_count > threshold:
        gesture_hold_frames += 1
        if gesture_hold_frames >= MIN_HOLD_FRAMES:
            last_stable_gesture = gesture
    else:
        gesture_hold_frames = max(0, gesture_hold_frames - 1)
        if gesture is None and gesture_hold_frames == 0:
            none_count = gesture_history.count(None)
            if none_count > HISTORY_SIZE * 0.7:
                last_stable_gesture = None
    
    return last_stable_gesture

print("\n" + "=" * 60)
print("MediaPipe Gesture Recognition")
print("=" * 60)
print("\nInstructions:")
print("1. Finger in mouth - Move finger to mouth area")
print("2. Thumbs up - Thumb extended up, other fingers curled")
print("3. Pointing - Extend index finger, curl others")
print("4. Scratching - Move hand to top of screen")
print("5. Open mouth - Open your mouth wide")
print("6. Tongue out - Stick your tongue out")
print("7. Ape pointing - Raise arm up high with index extended")
print("8. Idle - Stay still, no gesture (shows calm monkey)")
print("\n** SURPRISE: Do 3 gestures to see a special meme! **")
print("\nPress 'q' to quit")
print("=" * 60 + "\n")

gesture_display = np.zeros((PANEL_HEIGHT, PANEL_WIDTH, 3), dtype=np.uint8)
cv2.putText(gesture_display, 'No gesture detected', (100, 220),
           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
cv2.putText(gesture_display, 'Waiting for gesture...', (120, 270),
           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (PANEL_WIDTH, PANEL_HEIGHT))
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Check if surprise is active
    current_time = time.time()
    if surprise_active:
        if current_time - surprise_start_time < SURPRISE_DURATION:
            camera_display = frame.copy()
            if 'image_dio_surprise.jpg' in images:
                gesture_display = images['image_dio_surprise.jpg'].copy()
            else:
                gesture_display = np.zeros((PANEL_HEIGHT, PANEL_WIDTH, 3), dtype=np.uint8)
                cv2.putText(gesture_display, 'SURPRISE!', (200, 240),
                           cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 3)
            
            cv2.putText(camera_display, "IT WAS ME, DIO!", (150, 240),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            
            combined_display = np.hstack([camera_display, gesture_display])
            gif_frame_index += 1
            cv2.imshow('Gesture Recognition', combined_display)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue
        else:
            surprise_active = False
            successful_gestures_count = 0
    
    # Process hands and face
    hand_results = hands.process(rgb_frame)
    face_results = face_mesh.process(rgb_frame)
    
    camera_display = frame.copy()
    detected_gesture = None
    
    # Check face gestures
    mouth_open = False
    tongue_out = False
    if face_results.multi_face_landmarks:
        for face_landmarks in face_results.multi_face_landmarks:
            if is_tongue_out(face_landmarks):
                tongue_out = True
                detected_gesture = "tongue_out"
                break
            elif is_mouth_open(face_landmarks):
                mouth_open = True
                detected_gesture = "shocked"
                break
    
    # Check hand gestures
    if not mouth_open and not tongue_out and hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                camera_display, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=4),
                mp_draw.DrawingSpec(color=(0, 255, 0), thickness=3)
            )
            
            if is_finger_in_mouth(hand_landmarks):
                detected_gesture = "finger_in_mouth"
            elif is_thumbs_up(hand_landmarks):
                detected_gesture = "thumbs_up"
            elif is_pointing_gesture(hand_landmarks):
                detected_gesture = "pointing"
            elif is_scratching_gesture(hand_landmarks):
                detected_gesture = "scratching"
            elif is_ape_pointing_gesture(hand_landmarks):
                detected_gesture = "ape_pointing"
    
    smooth_detected = smooth_gesture(detected_gesture)
    
    # Track gestures for surprise
    if smooth_detected and smooth_detected != last_gesture_triggered:
        successful_gestures_count += 1
        last_gesture_triggered = smooth_detected
        print(f"Gesture count: {successful_gestures_count}/{GESTURES_BEFORE_SURPRISE}")
        
        if successful_gestures_count >= GESTURES_BEFORE_SURPRISE:
            surprise_active = True
            surprise_start_time = time.time()
            print("SURPRISE ACTIVATED!")
    
    if smooth_detected is None:
        last_gesture_triggered = None
    
    # Map gestures to images
    gesture_to_image = {
        "finger_in_mouth": 'image_finger_mouth.jpg',
        "pointing": 'image_pointing.jpg',
        "scratching": 'image_scratching.jpg',
        "shocked": 'image_open_mouth.jpg',
        "ape_pointing": 'image_ape_pointing.jpg',
        "thumbs_up": 'image_thumbs_up.gif',
        "tongue_out": 'image_tongue_out.jpg'
    }
    
    if smooth_detected and smooth_detected in gesture_to_image:
        img_key = gesture_to_image[smooth_detected]
        if img_key in images:
            gesture_display = images[img_key].copy()
        elif img_key in gif_frames:
            frames = gif_frames[img_key]
            gesture_display = frames[gif_frame_index % len(frames)].copy()
    elif smooth_detected is None:
        if 'image_idle.jpg' in images:
            gesture_display = images['image_idle.jpg'].copy()
        else:
            gesture_display = np.zeros((PANEL_HEIGHT, PANEL_WIDTH, 3), dtype=np.uint8)
            cv2.putText(gesture_display, 'No gesture detected', (100, 220),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(gesture_display, 'Waiting for gesture...', (120, 270),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)
    
    status_text = "No gesture" if detected_gesture is None else f"Detected: {detected_gesture}"
    cv2.putText(camera_display, status_text, (15, 35),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    # Show gesture count
    cv2.putText(camera_display, f"Count: {successful_gestures_count}/{GESTURES_BEFORE_SURPRISE}", 
               (15, PANEL_HEIGHT - 50),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    if detected_gesture is not None:
        progress = min(gesture_hold_frames / MIN_HOLD_FRAMES, 1.0)
        bar_width = int(300 * progress)
        cv2.rectangle(camera_display, (15, 55), (315, 80), (100, 100, 100), 2)
        if bar_width > 0:
            color = (0, 255, 0) if progress >= 1.0 else (0, 165, 255)
            cv2.rectangle(camera_display, (15, 55), (15 + bar_width, 80), color, -1)
        cv2.putText(camera_display, "Stability", (330, 72),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    cv2.putText(camera_display, "Press 'q' to quit", (15, PANEL_HEIGHT - 15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    combined_display = np.hstack([camera_display, gesture_display])
    
    gif_frame_index += 1
    
    cv2.imshow('Gesture Recognition', combined_display)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Gesture recognition stopped. Goodbye!")