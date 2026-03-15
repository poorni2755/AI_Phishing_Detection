import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# load dataset
data = pd.read_csv("datasets/phishing_email.csv")

print("Columns:", data.columns)

# use correct columns
data = data[['body','label']]

# remove empty rows
data = data.dropna()

X = data['body']
y = data['label']

# text to numbers
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)

X_vector = vectorizer.fit_transform(X)

# split dataset
X_train, X_test, y_train, y_test = train_test_split(X_vector, y, test_size=0.2)

# fast NLP model
model = MultinomialNB()

model.fit(X_train, y_train)

# save model
joblib.dump(model, "model/email_model.pkl")
joblib.dump(vectorizer, "model/email_vectorizer.pkl")

print("✅ EMAIL MODEL TRAINED SUCCESSFULLY")
print(data['label'].value_counts())