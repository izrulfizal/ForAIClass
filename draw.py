import cv2
import numpy as np
import mediapipe as mp
import time


WIDTH, HEIGHT = 960, 540
BRUSH_THICKNESS_INIT = 8
PINCH_THRESHOLD = 0.06  
SMOOTHING = 0.6         

COLORS = {
    "1": (0, 255, 0),     
    "2": (255, 0, 0),     
    "3": (0, 165, 255),
    "4": (0, 255, 255),   
    "5": (255, 0, 255), 
}
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
HUD_BG = (0, 0, 0)


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def norm_dist(a, b):
    return ((a.x - b.x)**2 + (a.y - b.y)**2) ** 0.5

def put_text(img, text, org, scale=0.7, color=(255,255,255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    hands = mp_hands.Hands(
        model_complexity=0,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )


    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    color = COLORS["1"]
    brush = BRUSH_THICKNESS_INIT
    eraser = False
    show_landmarks = True
    drawing = False
    last_px, last_py = None, None
    last_draw_time = 0

    start = time.time()

    while True:
        ok, frame = cap.read()
        if not ok: break
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        pinch_dist = 1.0
        ix_px, iy_px = None, None

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0].landmark
            tip_index = lm[8]
            tip_thumb = lm[4]
            pinch_dist = norm_dist(tip_index, tip_thumb)

 
            target_x = int(tip_index.x * WIDTH)
            target_y = int(tip_index.y * HEIGHT)

           
            if last_px is None:
                last_px, last_py = target_x, target_y
            else:
                ix_px = int(SMOOTHING * last_px + (1 - SMOOTHING) * target_x)
                iy_px = int(SMOOTHING * last_py + (1 - SMOOTHING) * target_y)
                last_px, last_py = ix_px, iy_px
        else:
            last_px, last_py = None, None


        now = time.time()
        if pinch_dist < PINCH_THRESHOLD and ix_px is not None:
            if not drawing:
                drawing = True
               
                last_draw_time = now
       
            draw_color = BLACK if eraser else color
            thickness = max(brush, 2) if not eraser else max(brush*2, 10)
            if last_draw_time == now:  
                cv2.circle(canvas, (ix_px, iy_px), thickness//2, draw_color, -1, cv2.LINE_AA)
            else:
                
                cv2.circle(canvas, (ix_px, iy_px), 1, draw_color, -1, cv2.LINE_AA)

                pass

        else:
            drawing = False

        if not hasattr(main, "prev_pt"): main.prev_pt = None
        if drawing and ix_px is not None:
            if main.prev_pt is None:
                main.prev_pt = (ix_px, iy_px)
            cv2.line(canvas, main.prev_pt, (ix_px, iy_px),
                     BLACK if eraser else color,
                     max(brush*2, 10) if eraser else max(brush, 2),
                     cv2.LINE_AA)
            main.prev_pt = (ix_px, iy_px)
        else:
            main.prev_pt = None


        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        inv = cv2.bitwise_not(mask)
        bg = cv2.bitwise_and(frame, frame, mask=inv)
        fg = cv2.bitwise_and(canvas, canvas, mask=mask)
        out = cv2.add(bg, fg)

        
        cv2.rectangle(out, (0, 0), (WIDTH, 46), HUD_BG, -1)
        put_text(out, f"[Pinch=Draw]  Brush:{brush}  Mode:{'Eraser' if eraser else 'Brush'}", (12, 30))
        x0 = 380
        put_text(out, "Colors:", (x0, 30))
        cx = x0 + 115
        for k in ["1","2","3","4","5"]:
            c = COLORS[k]
            cv2.rectangle(out, (cx, 12), (cx+28, 34), c, -1)
            cv2.rectangle(out, (cx, 12), (cx+28, 34), (40,40,40), 1)
            put_text(out, k, (cx+9, 50), 0.55, WHITE, 1)
            cx += 40
        put_text(out, "Keys: 1-5 color  E eraser  B brush  +/- size  C clear  S save  H landmarks  Q/Esc quit", (12, HEIGHT-12), 0.6)

       
        if show_landmarks and results.multi_hand_landmarks:
            mp_draw.draw_landmarks(out, results.multi_hand_landmarks[0],
                                   mp_hands.HAND_CONNECTIONS,
                                   mp_styles.get_default_hand_landmarks_style(),
                                   mp_styles.get_default_hand_connections_style())

      
        if ix_px is not None:
            col = (0,255,0) if pinch_dist < PINCH_THRESHOLD else (0,128,255)
            cv2.circle(out, (ix_px, iy_px), 10, col, 2, cv2.LINE_AA)

        cv2.imshow("Air Drawing - MediaPipe + OpenCV", out)

        key = cv2.waitKey(1) & 0xFF
        if key in [27, ord('q')]:
            break
        elif key == ord('c'):
            canvas[:] = 0
        elif key == ord('s'):
            fname = f"air_drawing_{int(time.time())}.png"

            cv2.imwrite(fname, out)
            print(f"Saved {fname}")
        elif key == ord('e'):
            eraser = True
        elif key == ord('b'):
            eraser = False
        elif key == ord('h'):
            show_landmarks = not show_landmarks
        elif key in [ord('+'), ord('=')]:
            brush = min(64, brush + 2)
        elif key in [ord('-'), ord('_')]:
            brush = max(2, brush - 2)
        elif chr(key) in COLORS:
            color = COLORS[chr(key)]
            eraser = False  

    hands.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
