import cv2
import numpy as np
import mediapipe as mp
# import time
import random


CAM_INDEX = 0
WIDTH, HEIGHT = 960, 540        
PADDLE_W, PADDLE_H = 150, 18
BALL_R = 14
BALL_SPEED = 7                   
MAX_LIVES = 3


WHITE = (255, 255, 255)
GREEN = (0, 200, 0)
RED   = (0, 0, 255)
BLUE  = (255, 120, 0)
SHADOW = (40, 40, 40)


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def clamp(a, lo, hi): return max(lo, min(hi, a))

def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    hands = mp_hands.Hands(
        model_complexity=0,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


    paddle_x = WIDTH // 2
    paddle_y = HEIGHT - 60
    ball_x, ball_y = WIDTH // 2, HEIGHT // 3
    vel = np.array([random.choice([-1, 1]) * BALL_SPEED, BALL_SPEED], dtype=float)
    score = 0
    lives = MAX_LIVES
    start_time = time.time()
    last_hit_time = 0

    instructions_shown = True
    pause = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break


        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


        results = hands.process(rgb)
        if results.multi_hand_landmarks:
    
            hand_landmarks = results.multi_hand_landmarks[0]
            index_tip = hand_landmarks.landmark[8]
          
            x_px = int(index_tip.x * WIDTH)
       
            paddle_x = int(0.7 * paddle_x + 0.3 * x_px)


        if not pause and lives > 0:
            ball_x += vel[0]
            ball_y += vel[1]


            if ball_x - BALL_R <= 0 or ball_x + BALL_R >= WIDTH:
                vel[0] *= -1
                ball_x = clamp(ball_x, BALL_R, WIDTH - BALL_R)
            if ball_y - BALL_R <= 0:
                vel[1] *= -1
                ball_y = BALL_R + 1

  
            paddle_left = paddle_x - PADDLE_W // 2
            paddle_right = paddle_x + PADDLE_W // 2
            if (paddle_left <= ball_x <= paddle_right) and (paddle_y - BALL_R <= ball_y <= paddle_y + PADDLE_H):
       
                offset = (ball_x - paddle_x) / (PADDLE_W / 2)
                vel[0] = (BALL_SPEED + 2) * offset * 1.2
                vel[1] = -abs(vel[1]) - 0.5  # speed up a bit
                score += 1
                last_hit_time = time.time()

         
            if ball_y - BALL_R > HEIGHT:
                lives -= 1
          
                ball_x, ball_y = WIDTH // 2, HEIGHT // 3
                vel = np.array([random.choice([-1, 1]) * BALL_SPEED, BALL_SPEED], dtype=float)

    
        overlay = frame.copy()


        px1, py1 = paddle_x - PADDLE_W // 2, paddle_y
        px2, py2 = paddle_x + PADDLE_W // 2, paddle_y + PADDLE_H
        cv2.rectangle(overlay, (px1, py1), (px2, py2), BLUE, -1)
        cv2.rectangle(overlay, (px1, py1), (px2, py2), SHADOW, 2)

   
        cv2.circle(overlay, (int(ball_x), int(ball_y)), BALL_R+2, SHADOW, -1)
        cv2.circle(overlay, (int(ball_x), int(ball_y)), BALL_R, GREEN, -1)

       
        cv2.rectangle(overlay, (0, 0), (WIDTH, 40), (0, 0, 0), -1)
        cv2.putText(overlay, f"Score: {score}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
        cv2.putText(overlay, f"Lives: {lives}", (180, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
        cv2.putText(overlay, "Press P: Pause/Resume | R: Reset | Q/Esc: Quit", (360, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2, cv2.LINE_AA)


        if time.time() - last_hit_time < 0.1:
            cv2.rectangle(overlay, (0, 0), (WIDTH, HEIGHT), (30, 255, 30), 10)

 
        frame = cv2.addWeighted(overlay, 0.92, frame, 0.08, 0)


        if results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.multi_hand_landmarks[0],
                mp_hands.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
                connection_drawing_spec=mp_styles.get_default_hand_connections_style()
            )


        if instructions_shown and time.time() - start_time < 4:
            cv2.rectangle(frame, (60, 80), (WIDTH - 60, 200), (0, 0, 0), -1)
            cv2.putText(frame, "Move your INDEX FINGER left/right to control the paddle!",
                        (80, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "Catch the ball. Don't let it fall!",
                        (80, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


        if lives <= 0:
            cv2.rectangle(frame, (140, 180), (WIDTH - 140, 360), (0, 0, 0), -1)
            cv2.putText(frame, "GAME OVER", (WIDTH//2 - 170, 240), cv2.FONT_HERSHEY_SIMPLEX, 2.0, RED, 4, cv2.LINE_AA)
            cv2.putText(frame, f"Final Score: {score}", (WIDTH//2 - 160, 290), cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 3, cv2.LINE_AA)
            cv2.putText(frame, "Press R to Restart or Q/Esc to Quit",
                        (WIDTH//2 - 270, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2, cv2.LINE_AA)


        if pause and lives > 0:
            cv2.putText(frame, "PAUSED", (WIDTH//2 - 90, HEIGHT//2), cv2.FONT_HERSHEY_SIMPLEX, 1.6, WHITE, 3, cv2.LINE_AA)

        cv2.imshow("Hand Paddle Game - MediaPipe + OpenCV", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in [ord('q'), 27]: 
            break
        if key == ord('p'):
            pause = not pause
        if key == ord('r'):
            score, lives = 0, MAX_LIVES
            ball_x, ball_y = WIDTH // 2, HEIGHT // 3
            vel = np.array([random.choice([-1, 1]) * BALL_SPEED, BALL_SPEED], dtype=float)
            start_time = time.time()
            instructions_shown = True

    hands.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
