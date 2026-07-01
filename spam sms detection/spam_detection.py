import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
df = pd.read_csv("spam.csv", encoding='latin-1')

df = df[['v1', 'v2']]
df.columns = ['label', 'message']

df['label'] = df['label'].map({'ham': 0, 'spam': 1})

X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

tfidf = TfidfVectorizer(stop_words='english')

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

nb = MultinomialNB()
nb.fit(X_train_tfidf, y_train)
pred_nb = nb.predict(X_test_tfidf)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_tfidf, y_train)
pred_lr = lr.predict(X_test_tfidf)

svm = SVC()
svm.fit(X_train_tfidf, y_train)
pred_svm = svm.predict(X_test_tfidf)

print("Naive Bayes Accuracy:", accuracy_score(y_test, pred_nb))
print("Logistic Regression Accuracy:", accuracy_score(y_test, pred_lr))
print("SVM Accuracy:", accuracy_score(y_test, pred_svm))


print("\nNaive Bayes Report:\n", classification_report(y_test, pred_nb))
print("\nLogistic Regression Report:\n", classification_report(y_test, pred_lr))
print("\nSVM Report:\n", classification_report(y_test, pred_svm))

def predict_sms(text):
    text_tfidf = tfidf.transform([text])
    result = nb.predict(text_tfidf)
    return "Spam" if result[0] == 1 else "Not Spam"


print("\nSample Predictions:")
print("Message: Win a free iPhone now ->", predict_sms("Win a free iPhone now"))
print("Message: Are you coming to class? ->", predict_sms("Are you coming to class?"))