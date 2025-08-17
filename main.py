import cv2
import mediapipe as mp
import numpy as np
import time
import json
import os
from collections import deque


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)

cap = cv2.VideoCapture(0)


tip_ids = [4, 8, 12, 16, 20]


finger_history = deque(maxlen=100)
gesture_history = deque(maxlen=50)
start_time = time.time()
recording = False
recorded_data = []


def count_fingers(hand_landmarks, hand_type):
    fingers = []


    if hand_type == "Right":
        fingers.append(1 if hand_landmarks.landmark[tip_ids[0]].x < hand_landmarks.landmark[tip_ids[0] - 1].x else 0)
    else:
        fingers.append(1 if hand_landmarks.landmark[tip_ids[0]].x > hand_landmarks.landmark[tip_ids[0] - 1].x else 0)

 
    for i in range(1, 5):
        fingers.append(1 if hand_landmarks.landmark[tip_ids[i]].y < hand_landmarks.landmark[tip_ids[i] - 2].y else 0)

    return fingers, sum(fingers)


def recognize_gesture(fingers):
    if fingers == [0, 1, 1, 0, 0]:  
        return "Peace Sign"
    elif fingers == [1, 0, 0, 0, 0]:  
        return "Thumbs Up"
    elif fingers == [1, 1, 1, 1, 1]:  
        return "Open Hand"
    elif fingers == [0, 0, 0, 0, 0]:  
        return "Fist"
    elif fingers == [1, 1, 0, 0, 0]:  
        return "Gun"
    elif fingers == [0, 1, 0, 0, 1]:  
        return "Rock & Roll"
    else:
        return f"{sum(fingers)} fingers"


def calculate_hand_distance(hand_landmarks):
    wrist = hand_landmarks.landmark[0]
    middle_tip = hand_landmarks.landmark[12]
    distance = np.sqrt((wrist.x - middle_tip.x)**2 + (wrist.y - middle_tip.y)**2)
    return distance * 1000  


def draw_statistics(img, finger_count, gesture):
    current_time = time.time() - start_time
    
    cv2.putText(img, f'Session Time: {int(current_time)}s', (10, img.shape[0] - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    if len(finger_history) > 0:
        avg_fingers = sum(finger_history) / len(finger_history)
        cv2.putText(img, f'Avg Fingers: {avg_fingers:.1f}', (10, img.shape[0] - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    cv2.putText(img, f'Total Readings: {len(finger_history)}', (10, img.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    if recording:
        cv2.circle(img, (img.shape[1] - 30, 30), 10, (0, 0, 255), -1)
        cv2.putText(img, 'REC', (img.shape[1] - 60, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)


print("Enhanced Finger Counter Controls:")
print("Q - Quit")
print("R - Start/Stop Recording")
print("S - Save session data")
print("C - Clear history")
print("H - Show/Hide help")

show_help = True

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks and result.multi_handedness:
        for hand_landmark, hand_info in zip(result.multi_hand_landmarks, result.multi_handedness):
            hand_type = hand_info.classification[0].label  
            fingers, count = count_fingers(hand_landmark, hand_type)
            gesture = recognize_gesture(fingers)
            distance = calculate_hand_distance(hand_landmark)
            
            finger_history.append(count)
            gesture_history.append(gesture)
            
            if recording:
                recorded_data.append({
                    'time': time.time() - start_time,
                    'hand_type': hand_type,
                    'fingers': fingers,
                    'count': count,
                    'gesture': gesture,
                    'distance': distance
                })

      
            mp_drawing.draw_landmarks(img, hand_landmark, mp_hands.HAND_CONNECTIONS)

            y_pos = 30 if hand_type == "Right" else 120
            cv2.putText(img, f'{hand_type}: {gesture}',
                        (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(img, f'Distance: {distance:.0f}px',
                        (10, y_pos + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    draw_statistics(img, count if 'count' in locals() else 0, gesture if 'gesture' in locals() else "None")
    
    if show_help:
        cv2.putText(img, 'Press H to hide help', (img.shape[1] - 200, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        help_text = ["Q-Quit", "R-Record", "S-Save", "C-Clear"]
        for i, text in enumerate(help_text):
            cv2.putText(img, text, (img.shape[1] - 100, 40 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    cv2.imshow("Enhanced Finger Counter", img)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        recording = not recording
        print(f"Recording {'started' if recording else 'stopped'}")
    elif key == ord('s'):
        if recorded_data:
            filename = f"finger_session_{int(time.time())}.json"
            with open(filename, 'w') as f:
                json.dump(recorded_data, f, indent=2)
            print(f"Session data saved to {filename}")
    elif key == ord('c'):
        finger_history.clear()
        gesture_history.clear()
        recorded_data.clear()
        print("History cleared")
    elif key == ord('h'):
        show_help = not show_help


cap.release()
cv2.destroyAllWindows()

