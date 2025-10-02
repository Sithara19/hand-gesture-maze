import sys
import os
import pygame
import cv2
import mediapipe as mp
from collections import deque

# Add path to hand gesture app
sys.path.append(os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../hand-gesture-recognition-mediapipe-main-main")
))

from model import KeyPointClassifier, PointHistoryClassifier
from utils import calc_landmark_list, pre_process_landmark, pre_process_point_history
from maze import Maze
from player import Player
from game import Game
from clock import Clock

pygame.init()
pygame.font.init()

# Global point history for smooth gestures
point_history_global = deque(maxlen=16)

def get_gesture_from_frame(frame, hands, keypoint_classifier, point_history_classifier):
    """
    Returns 'UP', 'DOWN', 'LEFT', 'RIGHT', or None
    Uses persistent point_history for tracking hand movement
    """
    global point_history_global
    gesture = None
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            landmark_list = calc_landmark_list(frame, hand_landmarks)
            pre_landmark = pre_process_landmark(landmark_list)

            # Use classify method
            hand_sign_id = keypoint_classifier.classify(pre_landmark)

            # Track index finger only when gesture is not detected
            if hand_sign_id == 0:  # adjust '0' if your 'Not applicable' ID differs
                point_history_global.append(landmark_list[8])  # tip of index finger
            else:
                point_history_global.append([0, 0])

            # Only classify movement when history is full
            if len(point_history_global) == point_history_global.maxlen:
                pre_point = pre_process_point_history(frame, point_history_global)
                finger_gesture_id = point_history_classifier.classify(pre_point)
                gesture_map = {0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT"}
                gesture = gesture_map.get(finger_gesture_id, None)

    return gesture

class Main:
    def __init__(self, screen):
        self.screen = screen
        self.font = pygame.font.SysFont("impact", 30)
        self.running = True
        self.game_over = False
        self.FPS = pygame.time.Clock()

    def _draw(self, maze, tile, player, game, clock):
        [cell.draw(self.screen, tile) for cell in maze.grid_cells]
        game.add_goal_point(self.screen)
        player.draw(self.screen)
        player.update()

        if self.game_over:
            clock.stop_timer()
            self.screen.blit(game.message(), (610, 120))
        else:
            clock.update_timer()

        self.screen.blit(clock.display_timer(), (625, 200))
        pygame.display.flip()

    def main(self, frame_size, tile, keypoint_classifier, point_history_classifier):
        cols, rows = frame_size[0] // tile, frame_size[1] // tile
        maze = Maze(cols, rows)
        game = Game(maze.grid_cells[-1], tile)
        player = Player(tile // 3, tile // 3)
        clock = Clock()
        maze.generate_maze()
        clock.start_timer()

        # Camera setup
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("ERROR: Could not open camera!")
            sys.exit()

        last_gesture = None
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )

        while self.running:
            self.screen.fill(pygame.Color("darkslategray"), (0, 0, frame_size[0]+150, frame_size[1]))
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                    break

            if not self.game_over:
                ret, frame = cap.read()
                if ret:
                    try:
                        gesture = get_gesture_from_frame(frame, hands, keypoint_classifier, point_history_classifier)
                        if gesture:
                            last_gesture = gesture
                    except Exception as e:
                        print("Gesture error:", e)
                        last_gesture = None

                # Apply last gesture
                player.up_pressed = last_gesture == "UP"
                player.down_pressed = last_gesture == "DOWN"
                player.left_pressed = last_gesture == "LEFT"
                player.right_pressed = last_gesture == "RIGHT"

            # Move player
            player.check_move(tile, maze.grid_cells, maze.thickness)

            # Check game over
            if game.is_game_over(player):
                self.game_over = True
                player.up_pressed = player.down_pressed = player.left_pressed = player.right_pressed = False

            # Draw everything
            self._draw(maze, tile, player, game, clock)
            self.FPS.tick(60)

        # Cleanup
        hands.close()
        cap.release()
        cv2.destroyAllWindows()
        pygame.quit()
        sys.exit()

if __name__ == "__main__":
    window_size = (602, 602)
    screen_size = (window_size[0] + 150, window_size[1])
    tile_size = 30
    screen = pygame.display.set_mode(screen_size)
    pygame.display.set_caption("Maze")

    keypoint_classifier = KeyPointClassifier()
    point_history_classifier = PointHistoryClassifier()

    game = Main(screen)
    game.main(window_size, tile_size, keypoint_classifier, point_history_classifier)
