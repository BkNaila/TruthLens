# load data, check labels, look at articles
# %%
import os
print(os.getcwd())
print(os.listdir("."))
#%%
import pandas as pd
df1=pd.read_csv("../data/Fake.csv")
df2=pd.read_csv("../data/True.csv")
df1["label"] = 1 
df2["label"]=0
df=pd.concat([df1, df2], ignore_index=True)
#%%
print(df.shape)
print(df.columns)
print(df["label"].value_counts())
print(df.head())
# %%
print(df.groupby("label")["subject"].value_counts())
# %%
print(df.groupby("label")["text"].apply(lambda s: s.str.contains("Reuters").mean()))
# %%
real = df[df["label"] == 0]
for t in real["text"].head(5):
    print(t[:120])
    print("---")
# %%
df["date"] = pd.to_datetime(df["date"], errors="coerce")
print(df.groupby("label")["date"].agg(["min", "max"]))
print(df["date"].isna().sum())
# %%
