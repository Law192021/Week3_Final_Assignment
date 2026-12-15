import pandas as pd
import gensim.downloader as api
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from gensim.models import Word2Vec
import numpy as np
import time
data = {
    "text": [],
    "category": []
}
login_issues = [
    "login", "password", "account access", "sign in",
    "username", "forgot password", "account lock",
    "wrong password", "user access", "login page",
    "account verification", "OTP", "authentication",
    "login error", "password reset"
]
technical_issues = [
    "app crash", "slow application", "loading issue",
    "screen freeze", "software error", "app update",
    "website error", "server issue", "network problem",
    "application bug", "page not loading", "system failure",
    "app installation", "display issue", "technical error"
]
payment_issues = [
    "double charge", "failed payment", "refund",
    "money deduction", "payment pending", "wrong amount",
    "transaction failure", "card payment", "UPI payment",
    "billing issue", "payment receipt", "extra charge",
    "refund delay", "payment status", "invoice"
]
account_issues = [
    "subscription", "account details", "profile update",
    "account cancellation", "personal information",
    "email change", "phone number", "account settings",
    "membership", "plan change", "account deletion",
    "profile information", "user details", "account renewal",
    "subscription cancellation"
]
templates = [
    "I have a problem with {}",
    "Please help me regarding {}",
    "I am facing an issue with {}",
    "There is an error related to {}",
    "I need support for {}"
]
for category, issues in [
    ("Login", login_issues),
    ("Technical", technical_issues),
    ("Payment", payment_issues),
    ("Account", account_issues)
]:
    for template in templates:
        for issue in issues:
            data["text"].append(template.format(issue))
            data["category"].append(category)
df = pd.DataFrame(data)
df.to_csv("tickets.csv", index=False)
df["text"] = df["text"].str.lower()
df["text"] = df["text"].str.replace(r"[^\w\s]", "", regex=True)
sentences = df["text"].apply(lambda text: text.split()).tolist()
print("Dataset Size:", len(df))
X = df["text"]
y = df["category"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.34, random_state=42, stratify=y
)
print("Training Size:", len(X_train))
print("Testing Size:", len(X_test))
start_time = time.time()
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
print("TF-IDF Shape:", X_train_tfidf.shape)
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)
tfidf_training_time = time.time() - start_time
start_time = time.time()
y_pred = model.predict(X_test_tfidf)
tfidf_inference_time = time.time() - start_time
print("TF-IDF Training Time:", round(tfidf_training_time, 4), "seconds")
print("TF-IDF Inference Time:", round(tfidf_inference_time, 4), "seconds")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
feature_names = vectorizer.get_feature_names_out()
for i, category in enumerate(model.classes_):
    top_words = model.coef_[i].argsort()[-10:][::-1]
    print(category, ":", feature_names[top_words])
word2vec_model = Word2Vec(
    sentences,
    vector_size=50,
    window=5,
    min_count=1,
    workers=1
)
print("Nearest words to payment:")
print(word2vec_model.wv.most_similar("payment", topn=5))
print("Nearest words to login:")
print(word2vec_model.wv.most_similar("login", topn=5))
glove_model = api.load("glove-wiki-gigaword-50")
print("king - man + woman:")
print(glove_model.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=1
))
def sentence_vector(sentence):
    words = sentence.lower().split()
    vectors = [word2vec_model.wv[word] for word in words]
    return np.mean(vectors, axis=0)
sentence_embeddings = np.array([
    sentence_vector(text) for text in df["text"]
])
print("Sentence Embeddings Shape:", sentence_embeddings.shape)
X_train_emb, X_test_emb, y_train_emb, y_test_emb = train_test_split(
    sentence_embeddings, y, test_size=0.34, random_state=42, stratify=y
)
embedding_model = LogisticRegression()
embedding_model.fit(X_train_emb, y_train_emb)
embedding_predictions = embedding_model.predict(X_test_emb)
print("Word2Vec Accuracy:", accuracy_score(y_test_emb, embedding_predictions))
