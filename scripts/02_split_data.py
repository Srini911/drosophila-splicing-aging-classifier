import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv("data/dataset.csv", index_col="GeneID")

train, remaining = train_test_split(
    data,
    test_size=0.4,
    stratify=data["Label"],
    random_state=42
)

validation, test = train_test_split(
    remaining,
    test_size=0.5,
    stratify=remaining["Label"],
    random_state=42
)

assert not set(train.index) & set(validation.index)
assert not set(train.index) & set(test.index)
assert not set(validation.index) & set(test.index)
assert len(train) + len(validation) + len(test) == len(data)

train.to_csv("data/train.csv")
validation.to_csv("data/validation.csv")
test.to_csv("data/test.csv")

summary = pd.DataFrame({
    "Training": train["Label"].value_counts(),
    "Validation": validation["Label"].value_counts(),
    "Test": test["Label"].value_counts()
}).sort_index()

summary.loc["Total"] = summary.sum()
summary.index.name = "Label"

print(summary)
