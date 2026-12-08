import cv2, mediapipe as mp, pickle
from collections import deque, Counter

model = pickle.load(open("model.pkl", "rb"))
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

def normalize(lm):
    bx, by, bz = lm[0].x, lm[0].y, lm[0].z
    pts = [(p.x - bx, p.y - by, p.z - bz) for p in lm]
    scale = max(max(abs(c) for c in pt) for pt in pts) or 1
    return [v / scale for pt in pts for v in pt]

recent = deque(maxlen=10)
sentence = ""
last_added = None

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if res.multi_hand_landmarks:
        hand = res.multi_hand_landmarks[0]
        draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        pred = model.predict([normalize(hand.landmark)])[0]
        recent.append(pred)
        letter, n = Counter(recent).most_common(1)[0]
        cv2.putText(frame, f"Seeing: {letter}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 200, 0), 2)
        if n >= 9 and letter != last_added:
            sentence += letter
            last_added = letter
    else:
        recent.clear()
        last_added = None

    cv2.putText(frame, sentence, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Sign to Text", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord(' '):
        sentence += " "
    if key in (8,127):
        sentence = sentence[:-1]
    if key == ord('c'):
        sentence = ""

cap.release()
cv2.destroyAllWindows()