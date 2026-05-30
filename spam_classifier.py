# spam_classifier.py

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Sample dataset
data = {
    "message": [
        "Congratulations! You won a lottery",
        "Free entry in a prize contest",
        "Call me when you are free",
        "Meeting at 10 AM tomorrow",
        "Claim your cash reward now",
        "How are you doing today?",
        "Win money instantly",
        "Let us discuss the project"
    ],
    "label": [
        "spam",
        "spam",
        "ham",
        "ham",
        "spam",
        "ham",
        "spam",
        "ham"
    ]
}

# Create DataFrame
df = pd.DataFrame(data)

# Features and labels
X = df["message"]
y = df["label"]

# Convert text to numerical features
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Predict new message
new_message = input("\nEnter a message: ")

new_message_tfidf = vectorizer.transform([new_message])
prediction = model.predict(new_message_tfidf)

print("\nPrediction:", prediction[0].upper())

if prediction[0] == "spam":
    print("⚠️ This message is SPAM.")
else:
    print("✅ This message is HAM (Not Spam).")