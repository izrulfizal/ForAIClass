import cv2
import numpy as np
import mediapipe as mp
import time, random

CAM_INDEX = 0
WIDTH, HEIGHT = 960, 540
BASKET_W, BASKET_H = 160, 26
BASKET_Y = HEIGHT - 70
SPAWN_INTERVAL = 0.9      
FRUIT_MIN_SPEED = 4.0
FRUIT_MAX_SPEED = 8.0
FRUIT_R = 18
MAX_LIVES = 3


WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (60, 190, 60)
RED   = (40, 40, 220)
YELLOW= (40, 230, 230)
ORANGE= (0, 140, 255)
MAGENTA=(255, 0, 255)
CYAN  = (255, 255, 0)
HUD_BG= (0, 0, 0)

FRUIT_COLORS = [GREEN, YELLOW, ORANGE, MAGENTA, CYAN]

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def clamp(v, lo, hi): return max(lo, min(hi, v))

class Fruit:
    def __init__(self):
        self.x = random.randint(FRUIT_R, WIDTH - FRUIT_R)
        self.y = -FRUIT_R
        self.speed = random.uniform(FRUIT_MIN_SPEED, FRUIT_MAX_SPEED)
        self.color = random.choice(FRUIT_COLORS)
        self.r = FRUIT_R
        self.alive = True
    def update(self):
        self.y += self.speed
        if self.y - self.r > HEIGHT + 40:
            self.alive = False

def draw_basket(img, x_center):
    x1 = x_center - BASKET_W // 2
    x2 = x_center + BASKET_W // 2
    y1, y2 = BASKET_Y, BASKET_Y + BASKET_H

    cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 40), 2)

    cv2.rectangle(img, (x1, y1), (x2, y2), (90, 90, 255), -1)

    for i in range(6):
        xi = int(np.interp(i, [0,5], [x1+6, x2-6]))
        cv2.line(img, (xi, y1+3), (xi, y2-3), (60, 60, 180), 2)
    return (x1, y1, x2, y2)

def circle_rect_collision(cx, cy, r, rx1, ry1, rx2, ry2):

    nearest_x = clamp(cx, rx1, rx2)
    nearest_y = clamp(cy, ry1, ry2)
    dx, dy = cx - nearest_x, cy - nearest_y
    return dx*dx + dy*dy <= r*r

def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    hands = mp_hands.Hands(
        model_complexity=0, max_num_hands=1,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    )

 
    basket_x = WIDTH // 2
    fruits = []
    score = 0
    lives = MAX_LIVES
    last_spawn = time.time()
    start_time = time.time()
    flash_time = 0
    paused = False

    spawn_interval = SPAWN_INTERVAL

    while True:
        ok, frame = cap.read()
        if not ok: break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

  
        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0]
            idx = lm.landmark[8]
            target_x = int(idx.x * WIDTH)
            basket_x = int(0.75 * basket_x + 0.25 * target_x)

        now = time.time()

 
        elapsed = now - start_time
        spawn_interval = max(0.35, SPAWN_INTERVAL - elapsed * 0.01)  
        speed_boost = min(4.0, elapsed * 0.02)                       

 
        if not paused and lives > 0 and (now - last_spawn) >= spawn_interval:
            f = Fruit()
            f.speed += speed_boost
            fruits.append(f)
            last_spawn = now

    
        if not paused and lives > 0:
            for f in fruits:
                f.update()


        overlay = frame.copy()

 
        bx1, by1, bx2, by2 = draw_basket(overlay, basket_x)


        caught_indices = []
        missed_indices = []
        for i, f in enumerate(fruits):
            if not f.alive: 
                missed_indices.append(i)
                continue
            cv2.circle(overlay, (int(f.x), int(f.y)), f.r+2, (40, 40, 40), -1)
            cv2.circle(overlay, (int(f.x), int(f.y)), f.r, f.color, -1)
  
            cv2.line(overlay, (int(f.x), int(f.y - f.r)), (int(f.x)-4, int(f.y - f.r - 10)), (0, 120, 0), 3)

      
            if circle_rect_collision(f.x, f.y, f.r, bx1, by1, bx2, by2):
                caught_indices.append(i)

   
            if f.y - f.r > HEIGHT + 5:
                missed_indices.append(i)


        if not paused and lives > 0:
            if caught_indices:
                score += len(caught_indices)
                flash_time = now
            if missed_indices:
               
                misses = 0
                for idx in missed_indices:
                    if idx < len(fruits) and fruits[idx].alive is False:
                        misses += 1
                if misses > 0:
                    lives -= 1
                    flash_time = now

      
        for i in sorted(set(caught_indices + missed_indices), reverse=True):
            if 0 <= i < len(fruits): fruits.pop(i)

   
        cv2.rectangle(overlay, (0, 0), (WIDTH, 44), HUD_BG, -1)
        cv2.putText(overlay, f"Score: {score}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
        cv2.putText(overlay, f"Lives: {lives}", (185, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
        cv2.putText(overlay, "P: Pause  R: Reset  Q/Esc: Quit", (360, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2, cv2.LINE_AA)


        if now - flash_time < 0.08:
            cv2.rectangle(overlay, (0, 0), (WIDTH, HEIGHT), (30, 255, 30), 12)


        frame = cv2.addWeighted(overlay, 0.92, frame, 0.08, 0)

  
        if results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
                connection_drawing_spec=mp_styles.get_default_hand_connections_style()
            )


        if now - start_time < 4 and lives == MAX_LIVES and score == 0:
            cv2.rectangle(frame, (60, 80), (WIDTH - 60, 200), (0, 0, 0), -1)
            cv2.putText(frame, "Move your INDEX FINGER to slide the basket.",
                        (80, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "Catch the fruits. Don't miss three!",
                        (80, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

  
        if lives <= 0:
            cv2.rectangle(frame, (140, 180), (WIDTH - 140, 360), (0, 0, 0), -1)
            cv2.putText(frame, "GAME OVER", (WIDTH//2 - 170, 240), cv2.FONT_HERSHEY_SIMPLEX, 2.0, RED, 4, cv2.LINE_AA)
            cv2.putText(frame, f"Final Score: {score}", (WIDTH//2 - 160, 290), cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 3, cv2.LINE_AA)
            cv2.putText(frame, "Press R to Restart or Q/Esc to Quit",
                        (WIDTH//2 - 270, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2, cv2.LINE_AA)

   
        if (cv2.waitKey(1) & 0xFF) == ord('p'):
            paused = not paused
        elif cv2.waitKey(1) & 0xFF in [ord('q'), 27]:
            break
        elif cv2.waitKey(1) & 0xFF == ord('r'):
            fruits.clear()
            score, lives = 0, MAX_LIVES
            start_time = time.time()
            last_spawn = start_time
            paused = False

        cv2.imshow("Fruit Catch - MediaPipe + OpenCV", frame)

    hands.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
