import pandas as pd
from model import tokenizer
from loadTrainData import df
from datasets import Dataset
import torch
import numpy as np
import random

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

train_df = df[:2000].copy()

train_df.drop("2401",axis=1,inplace=True)
train_df.drop("Borderlands",axis=1,inplace=True)


train_df = train_df.rename(columns={
    "Positive": "sentiment",
    "im getting on borderlands and i will murder you all ,": "tweets"
})

train_df=train_df.dropna()

print(train_df['sentiment'].unique())

train_df['sentiment'] = train_df['sentiment'].map({'Positive':1,'Negative':0,'Irrelevant':2,'Neutral':3})

dataset = Dataset.from_pandas(train_df[["tweets", "sentiment"]])

def tokenize(batch):
    return tokenizer(
        batch["tweets"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

dataset = dataset.map(tokenize, batched=True)
dataset = dataset.train_test_split(test_size=0.2, seed=seed)
dataset = dataset.rename_column("sentiment", "labels")

print(dataset)