import pandas as pd, pickle, os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

files = [f for f in ["data.csv", "my_data.csv"] if os.path.exists(f)]
df = pd.concat([pd.read_csv(f, header=None) for f in files], ignore_index=True)
print("Total samples:", len(df))

X, y = df.iloc[:, :-1], df.iloc[:, -1]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

pickle.dump(model, open("model.pkl", "wb"))
print("Model saved as model.pkl")