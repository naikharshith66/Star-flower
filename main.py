import cv2
import mediapipe as mp
import numpy as np
import math

def draw_star(img, center, size=8, color=(0, 215, 255), thickness=2):
    x, y = center
    pts = []
    outer = size
    inner = size * 0.45
    
    for i in range(10):
       angle = math.radians(i * 36 - 90)
        
       r = outer if i % 2 == 0 else inner
        
       px = int(x + r * math.cos(angle))
       py = int(y + r * math.sin(angle))
        
       pts.append((px, py))
        
    for i in range(10):
        cv2.line(img,
           pts[i],
           pts[(i + 1) % 10],
           color,
           thickness,
           cv2.LINE_AA
        )
    cv2.circle(img, center, 2, (255, 255, 255), -1)
        
    
BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)

detector = HandLandmarker.create_from_options(options)

flower = cv2.imread("assets/flower.png", cv2.IMREAD_UNCHANGED)

if flower is None:
    print("Could not load flower.png")
    exit()

smooth_x = 0
smooth_y = 0
smooth_size = 50

frame_count = 0
cap = cv2.VideoCapture(0)


def draw_glow_line(img, pt1, pt2):
    
    cv2.line(
        img,
        pt1,
        pt2,
        (255, 180, 255),
        4,
        cv2.LINE_AA
    )

    cv2.line(
        img,
        pt1,
        pt2,
        (220, 80, 255),
        2,
        cv2.LINE_AA
    )

    cv2.line(
        img,
        pt1,
        pt2,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )
    
    
while True:

    success, frame = cap.read()
    frame_count += 1
    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp_ms = frame_count * 33  # Approximately 30 FPS

    result = detector.detect_for_video(
        mp_image,
        timestamp_ms
   )

    h, w, _ = frame.shape

    hand_centers = []

    if result.hand_landmarks:

        for hand in result.hand_landmarks:

            
            center_x = 0
            center_y = 0

            for landmark in hand:
                center_x += landmark.x
                center_y += landmark.y

            center_x /= len(hand)
            center_y /= len(hand)

            pixel_x = int(center_x * w)
            pixel_y = int(center_y * h)

            hand_centers.append((pixel_x, pixel_y))

            cv2.circle(frame, (pixel_x, pixel_y), 10, (0, 0, 255), -1)

           
            connections = [
                (0,1),(1,2),(2,3),(3,4),
                (0,5),(5,6),(6,7),(7,8),
                (5,9),(9,10),(10,11),(11,12),
                (9,13),(13,14),(14,15),(15,16),
                (13,17),(17,18),(18,19),(19,20),
                (0,17)
            ]

            for start, end in connections:

                x1 = int(hand[start].x * w)
                y1 = int(hand[start].y * h)

                x2 = int(hand[end].x * w)
                y2 = int(hand[end].y * h)

                draw_glow_line(frame, (x1, y1), (x2, y2))
                
            for landmark in hand:
    
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                
                draw_star(frame, (x, y), size=8)



    if len(hand_centers) == 2:
        x1, y1 = hand_centers[0]
        x2, y2 = hand_centers[1]

        distance = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5

        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)

        cv2.putText(
            frame,
            f"Distance: {int(distance)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        mid_x = (x1 + x2) // 2
        mid_y = (y1 + y2) // 2
       
        smooth_x = int(smooth_x * 0.85 + mid_x * 0.15)
        smooth_y = int(smooth_y * 0.85 + mid_y * 0.15)

        min_size = 50
        max_size = 250

        distance = max(50, min(distance, 500))

        target_size = int(
        max_size - ((distance - 50) / (500 - 50)) * (max_size - min_size)
      )

        smooth_size = int(smooth_size * 0.85 + target_size * 0.15)

        flower_size = smooth_size
        flower_size = max(20, flower_size)
        
        
        
        
        if distance < 120:
            flower_size += int(8 * math.sin(frame_count * 0.3))
       
        flower_resized = cv2.resize(
             flower,
            (flower_size, flower_size),
            interpolation=cv2.INTER_AREA
        )

        float_x = int(8 * math.sin(frame_count * 0.05))
        float_y = int(5 * math.cos(frame_count * 0.04))

        x = smooth_x - flower_size // 2 + float_x
        y = smooth_y - flower_size // 2 + float_y
       
        glow = frame.copy()
        
        glow_radius = int(flower_size * 0.75)
        
        cv2.circle(
            glow,
            (smooth_x + float_x, smooth_y + float_y),
            glow_radius,
            (255, 180, 255), # Soft pink
            -1
        )
        
        frame = cv2.addWeighted(glow, 0.25, frame, 0.75, 0)

        if (
            x >= 0
            and y >= 0
            and x + flower_size <= frame.shape[1]
            and y + flower_size <= frame.shape[0]
        ):

            alpha = flower_resized[:, :, 3] / 255.0

            for c in range(3):
                  frame[y:y+flower_size, x:x+flower_size, c] = (
                      alpha * flower_resized[:, :, c]
                      + (1 - alpha) * frame[y:y+flower_size, x:x+flower_size, c]
            )

    cv2.imshow("Hand Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()