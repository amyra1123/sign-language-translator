# Sign Language to Text Translator

A real-time AI tool that reads American Sign Language (ASL) alphabet signs from a webcam and converts them into text. Built to support communication for deaf and hard-of-hearing people.

**SDG alignment:** SDG 10 (Reduced Inequalities) and SDG 4 (Quality Education)

## How it works

1. **MediaPipe Hands** detects the hand and returns 21 landmark points (63 numbers).
2. The points are **normalized** so the result doesn't depend on hand position or size.
3. A **Random Forest classifier** predicts the letter (A-Z).
4. Predictions are **smoothed over 10 frames**, so a letter is only added when it is stable.

## Results

- Dataset: ASL Alphabet (Kaggle), 200 samples per letter, 5,200 in total
- Test accuracy: **99.3%** on a held-out 20% split
- Weakest letters: M and N, which look very similar

## Tech stack

Python, OpenCV, MediaPipe, scikit-learn, pandas, NumPy

## Setup

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Download the ASL Alphabet dataset from Kaggle and place the `asl_alphabet_train` folder in the project folder.

## Run

```
python extract.py   # turns images into landmark data (data.csv)
python train.py     # trains the model (model.pkl)
python app.py       # starts the live webcam app
```

**Controls:** Space adds a space, Delete removes a letter, `c` clears the text, `q` quits.

## Limitations

- The dataset has photos of one person in one setting, so accuracy may drop with different hands, lighting and backgrounds.
- It recognizes static letters only, not words or moving signs.
- It is an assistive tool and does not replace human interpreters.

## Future work

- Indian Sign Language support
- Word-level signs using sequence models
- Text-to-speech output