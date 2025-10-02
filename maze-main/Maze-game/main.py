import sys
import pygame
import cv2
import mediapipe as mp

sys.path.append("../hand-gesture-recognition-mediapipe-main-main")
from app import get_gesture_from_frame
from model import KeyPointClassifier, PointHistoryClassifier

from maze import Maze
from player import Player
from game import Game
from clock import Clock

pygame.init()
pygame.font.init()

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

        cap = cv2.VideoCapture(0)
        last_gesture = None

        # Mediapipe hands
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )

        while self.running:
            self.screen.fill("gray")
            self.screen.fill(pygame.Color("darkslategray"), (603, 0, 752, 752))

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                    pygame.quit()
                    cap.release()
                    hands.close()
                    cv2.destroyAllWindows()
                    sys.exit()

            # Gesture control
            if not self.game_over:
                ret, frame = cap.read()
                if ret:
                    gesture = get_gesture_from_frame(frame, hands, keypoint_classifier, point_history_classifier)
                    if gesture:
                        last_gesture = gesture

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

            self._draw(maze, tile, player, game, clock)
            self.FPS.tick(60)

        hands.close()
        cap.release()
        cv2.destroyAllWindows()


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
