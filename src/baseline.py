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
import numpy as np
words=vectorizer.get_feature_names_out()
coefs=model.coef_[0]
idx=np.argsort(coefs)

print("Most real words:")
for i in idx[:15]:
    print(words[i], coefs[i])

print("Most fake words:")
for i in idx[-15:]:
    print(words[i], coefs[i])
# %%
df["text_clean"] = df["text"].str.replace(r"^.{0,50}?\(Reuters\)\s*-\s*", "", regex=True)
print(df[df["label"] == 0]["text_clean"].head(3).str[:100].tolist())
print(df.groupby("label")["text_clean"].apply(lambda s: s.str.contains("Reuters").mean()))
# %%
still = df[(df["label"] == 0) & (df["text_clean"].str.contains("Reuters"))]
for t in still["text_clean"].head(5):
    i = t.find("Reuters")
    print(t[max(0, i-60): i+60])
    print("---")
# %%
df["text_clean2"] = df["text_clean"].str.replace("Reuters", "", case=False, regex=False)
print(df.groupby("label")["text_clean2"].apply(lambda s: s.str.contains("Reuters", case=False).mean()))
# %%
def run_baseline(column):
    x = df[column]
    y = df["label"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    vec = TfidfVectorizer(max_features=50000, stop_words="english")
    x_train_tfidf = vec.fit_transform(x_train)
    x_test_tfidf = vec.transform(x_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(x_train_tfidf, y_train)
    y_pred = clf.predict(x_test_tfidf)

    print(column, "-> accuracy:", accuracy_score(y_test, y_pred), "| F1:", f1_score(y_test, y_pred))
    return vec, clf
# %%
vec2, clf2 = run_baseline("text_clean")
vec3, clf3 = run_baseline("text_clean2")
# %%
words3 = vec3.get_feature_names_out()
coefs3 = clf3.coef_[0]
idx3 = np.argsort(coefs3)

print("Most REAL words:")
for i in idx3[:15]:
    print(words3[i], round(coefs3[i], 2))

print("\nMost FAKE words:")
for i in idx3[-15:]:
    print(words3[i], round(coefs3[i], 2))
# %%
df_out=df[["text_clean2", "label"]].rename(columns={"text_clean2": "text"})
df_out.to_csv("../data/clean.csv", index=False)
print(df_out.shape)
# %%
import os
print(os.path.getsize("../data/clean.csv") / 1e6, "MB")
print(pd.read_csv("../data/clean.csv").shape)
# %%
