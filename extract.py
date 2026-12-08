import cv2, mediapipe as mp, csv, os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1,
                       min_detection_confidence=0.5)

DATA_DIR = "asl_alphabet_train"
PER_LETTER = 200  # samples per letter

def normalize(lm):
    bx, by, bz = lm[0].x, lm[0].y, lm[0].z
    pts = [(p.x - bx, p.y - by, p.z - bz) for p in lm]
    scale = max(max(abs(c) for c in pt) for pt in pts) or 1
    return [v / scale for pt in pts for v in pt]

with open("data.csv", "w", newline="") as f:
    writer = csv.writer(f)
    for letter in sorted(os.listdir(DATA_DIR)):
        folder = os.path.join(DATA_DIR, letter)
        if not os.path.isdir(folder) or letter in ("del", "nothing", "space"):
            continue
        count = 0
        for name in sorted(os.listdir(folder)):
            if count >= PER_LETTER:
                break
            img = cv2.imread(os.path.join(folder, name))
            if img is None:
                continue
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                writer.writerow(normalize(res.multi_hand_landmarks[0].landmark) + [letter])
                count += 1
        print(letter, count)