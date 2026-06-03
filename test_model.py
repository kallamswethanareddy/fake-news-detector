import joblib

model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

text = """
Scientists at MIT announced a breakthrough battery
technology that could reduce charging time by 50%.
"""

vector = vectorizer.transform([text])

prediction = model.predict(vector)[0]
confidence = model.predict_proba(vector).max()

print("Prediction:", "Real" if prediction == 1 else "Fake")
print("Confidence:", round(confidence * 100, 2), "%")