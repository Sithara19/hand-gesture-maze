import cv2
from collections import deque
from model import KeyPointClassifier, PointHistoryClassifier
from utils import calc_landmark_list, pre_process_landmark, pre_process_point_history

# Global point history for smooth gestures
point_history_global = deque(maxlen=16)

def get_gesture_from_frame(frame, hands, keypoint_classifier, point_history_classifier):
    """
    Returns 'UP', 'DOWN', 'LEFT', 'RIGHT', or None
    Uses persistent point_history for tracking hand movement
    """
    global point_history_global

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    gesture = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Extract landmarks
            landmark_list = calc_landmark_list(frame, hand_landmarks)
            pre_landmark = pre_process_landmark(landmark_list)

            # ---- FIXED: use .classify() instead of calling object directly ----
            hand_sign_id = keypoint_classifier.classify(pre_landmark)

            # If gesture not applicable, add point history of index finger
            if hand_sign_id == 0:  # adjust if your 'Not applicable' ID differs
                point_history_global.append(landmark_list[8])  # tip of index finger
            else:
                point_history_global.append([0, 0])

            # Only start detecting movement when history is full
            if len(point_history_global) == point_history_global.maxlen:
                pre_point = pre_process_point_history(frame, point_history_global)

                # ---- FIXED: use .classify() instead of calling object directly ----
                finger_gesture_id = point_history_classifier.classify(pre_point)

                gesture_map = {
                    0: "UP",
                    1: "DOWN",
                    2: "LEFT",
                    3: "RIGHT"
                }
                gesture = gesture_map.get(finger_gesture_id, None)

    return gesture
