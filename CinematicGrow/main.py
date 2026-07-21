import cv2
import mediapipe as mp
import numpy as np
import math
        
    
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

flower = cv2.imread("assets/flower.png", cv2.IMREAD_UNCHANGED)
star = cv2.imread("assets/star.png", cv2.IMREAD_UNCHANGED)

if star is None:
    print("Could not load star.png")
    exit()

if flower is None:
    print("Could not load flower.png")
    exit()

smooth_x = 0
smooth_y = 0
smooth_size = 50

frame_count = 0
flower_angle = 0
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera could not be opened.")
    exit()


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
    
def overlay_png(frame, png, x, y, size, angle=0):
    
    # Resize image
    png = cv2.resize(
        png,
        (size, size),
        interpolation=cv2.INTER_AREA
    )

    # Rotate image
    if angle != 0:

        h, w = png.shape[:2]

        matrix = cv2.getRotationMatrix2D(
            (w / 2, h / 2),
            angle,
            1
        )

        png = cv2.warpAffine(
            png,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0)
        )

    h, w = png.shape[:2]

    x -= w // 2
    y -= h // 2

    if (
        x < 0 or
        y < 0 or
        x + w > frame.shape[1] or
        y + h > frame.shape[0]
    ):
        return

    if png.shape[2] == 4:
        alpha = png[:, :, 3] / 255.0
    else:
        alpha = np.ones((h, w), dtype=np.float32)

    for c in range(3):

        frame[y:y+h, x:x+w, c] = (
            alpha * png[:, :, c]
            + (1 - alpha)
            * frame[y:y+h, x:x+w, c]
        )
    
try:
    while True:

        success, frame = cap.read()
        if not success:
            break

        frame_count += 1
        flower_angle = (flower_angle + 0.8) % 360

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = hands.process(rgb)

        h, w, _ = frame.shape
        hand_centers = []

        if result.multi_hand_landmarks:

            connections = [
                (0,1),(1,2),(2,3),(3,4),
                (0,5),(5,6),(6,7),(7,8),
                (5,9),(9,10),(10,11),(11,12),
                (9,13),(13,14),(14,15),(15,16),
                (13,17),(17,18),(18,19),(19,20),
                (0,17)
            ]

            fingertips = [4, 8, 12, 16, 20]

            for hand in result.multi_hand_landmarks:

                center_x = 0
                center_y = 0

                for landmark in hand.landmark:
                    center_x += landmark.x
                    center_y += landmark.y

                center_x /= len(hand.landmark)
                center_y /= len(hand.landmark)

                pixel_x = int(center_x * w)
                pixel_y = int(center_y * h)

                hand_centers.append((pixel_x, pixel_y))

                cv2.circle(frame, (pixel_x, pixel_y), 8, (0, 0, 255), -1)

                for start, end in connections:

                    x1 = int(hand.landmark[start].x * w)
                    y1 = int(hand.landmark[start].y * h)

                    x2 = int(hand.landmark[end].x * w)
                    y2 = int(hand.landmark[end].y * h)

                    draw_glow_line(frame, (x1, y1), (x2, y2))

                for i, landmark in enumerate(hand.landmark):

                    x = int(landmark.x * w)
                    y = int(landmark.y * h)

                    if i in fingertips:
                        overlay_png(frame, star, x, y, 24)
                    else:
                        overlay_png(frame, star, x, y, 14)


        if len(hand_centers) == 2:

            x1, y1 = hand_centers[0]
            x2, y2 = hand_centers[1]

            distance = math.hypot(x2 - x1, y2 - y1)

            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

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
                max_size - ((distance - 50) / (500 - 50))
                * (max_size - min_size)
            )

            smooth_size = int(smooth_size * 0.85 + target_size * 0.15)

            flower_size = max(20, smooth_size)

            if distance < 120:
                flower_size += int(8 * math.sin(frame_count * 0.3))

            float_x = int(8 * math.sin(frame_count * 0.05))
            float_y = int(5 * math.cos(frame_count * 0.04))

            glow = frame.copy()

            glow_radius = int(flower_size * 0.75)

            cv2.circle(
                glow,
                (smooth_x + float_x, smooth_y + float_y),
                glow_radius,
                (255, 180, 255),
                -1
            )

            frame = cv2.addWeighted(glow, 0.25, frame, 0.75, 0)

            overlay_png(
                frame,
                flower,
                smooth_x + float_x,
                smooth_y + float_y,
                flower_size,
                flower_angle
            )

        cv2.imshow("Hand Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

except Exception as e:
    print(e)
    input("Press Enter to exit...")
cap.release()
hands.close()
cv2.destroyAllWindows()