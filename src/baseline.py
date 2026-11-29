# TF-IDF + Logistic Regression
#%%
import os
import pandas as pd
df1=pd.read_csv("../data/Fake.csv")
df2=pd.read_csv("../data/True.csv")
df1["label"]=1
df2["label"]=0
df=pd.concat([df1, df2], ignore_index=True)
# %%
x=df["text"]
y=df["label"]
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test=train_test_split(x,y, test_size=0.2, random_state=42, stratify=y)

# %%
print(len(x_train), len(x_test))
print(y_train.value_counts())
print(y_test.value_counts())
# %%
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer(max_features=50000, stop_words="english")
x_train_tfidf = vectorizer.fit_transform(x_train)
x_test_tfidf=vectorizer.transform(x_test)
print(x_train_tfidf.shape)
# %%
from sklearn.linear_model import LogisticRegression
model=LogisticRegression(max_iter=1000)
model.fit(x_train_tfidf, y_train)
y_pred=model.predict(x_test_tfidf)
# %%
from sklearn.metrics import accuracy_score, f1_score, classification_report
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
# %%
