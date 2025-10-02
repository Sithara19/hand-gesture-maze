import numpy as np

def calc_landmark_list(frame, hand_landmarks):
    landmark_list = []
    for lm in hand_landmarks.landmark:
        h, w, _ = frame.shape
        landmark_list.append([int(lm.x * w), int(lm.y * h)])
    return landmark_list

def pre_process_landmark(landmark_list):
    base_x, base_y = landmark_list[0]
    pre_processed = [[x - base_x, y - base_y] for x, y in landmark_list]
    return np.array(pre_processed).flatten().tolist()

def pre_process_point_history(frame, point_history):
    h, w, _ = frame.shape
    normalized = [[int(x / w * 100), int(y / h * 100)] for x, y in point_history]
    return np.array(normalized).flatten().tolist()
