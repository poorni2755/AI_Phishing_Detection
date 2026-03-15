import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# load dataset
data = pd.read_csv("datasets/phishing_url.csv")

print("Dataset size:", len(data))
print(data['type'].value_counts())

# label mapping
data['label'] = data['type'].apply(lambda x: 0 if x == "benign" else 1)

# features
X = data['url']
y = data['label']

# convert text → numbers
vectorizer = TfidfVectorizer(max_features=10000)

X_vector = vectorizer.fit_transform(X)

# split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vector, y, test_size=0.2, random_state=42
)

# model
model = LogisticRegression(max_iter=2000, class_weight='balanced')

# train
model.fit(X_train, y_train)

# test accuracy
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

print("Model Accuracy:", acc)

# save model
joblib.dump(model, "model/url_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("✅ URL MODEL TRAINED SUCCESSFULLY")