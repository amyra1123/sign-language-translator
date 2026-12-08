import cv2, mediapipe as mp, csv, os
from collections import Counter

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

def normalize(lm):
    bx, by, bz = lm[0].x, lm[0].y, lm[0].z
    pts = [(p.x - bx, p.y - by, p.z - bz) for p in lm]
    scale = max(max(abs(c) for c in pt) for pt in pts) or 1
    return [v / scale for pt in pts for v in pt]

FILE = "my_data.csv"
counts = Counter()
if os.path.exists(FILE):
    with open(FILE) as f:
        for row in csv.reader(f):
            counts[row[-1]] += 1

f = open(FILE, "a", newline="")
writer = csv.writer(f)
last = ""

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC to quit
        break
    if res.multi_hand_landmarks:
        hand = res.multi_hand_landmarks[0]
        draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        if 97 <= key <= 122:  # keys a-z
            letter = chr(key).upper()
            writer.writerow(normalize(hand.landmark) + [letter])
            counts[letter] += 1
            last = letter
    text = f"Saved {last}: {counts[last]}" if last else "Make a sign, press its letter key"
    cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "ESC to quit", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
    cv2.imshow("Collect", frame)

f.close()
cap.release()
cv2.destroyAllWindows()