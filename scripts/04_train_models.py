import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss
)

train = pd.read_csv("data/train.csv", index_col="GeneID")
val = pd.read_csv("data/validation.csv", index_col="GeneID")

X_train = train.drop(columns="Label")
y_train = train["Label"]

X_val = val.drop(columns="Label")
y_val = val["Label"]


def evaluate(model, X, y):
    pred = model.predict(X)
    scores = model.decision_function(X)

    if isinstance(model[-1], LogisticRegression):
        loss = log_loss(y, model.predict_proba(X))
    else:
        labels = 2 * y.to_numpy() - 1
        loss = np.mean(np.maximum(0, 1 - labels * scores) ** 2)

    return {
        "Accuracy": accuracy_score(y, pred),
        "Balanced_Accuracy": balanced_accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y, scores),
        "Average_Precision": average_precision_score(y, scores),
        "Loss": loss
    }


models = {
    "Logistic Regression": LogisticRegression(
        C=1,
        penalty="l2",
        max_iter=10000,
        random_state=42
    ),
    "Linear SVM": LinearSVC(
        C=1,
        penalty="l2",
        loss="squared_hinge",
        dual=False,
        max_iter=10000,
        random_state=42
    )
}

results = []

for name, classifier in models.items():

    model = make_pipeline(StandardScaler(), classifier)
    model.fit(X_train, y_train)

    for split, X, y in [
        ("Training", X_train, y_train),
        ("Validation", X_val, y_val)
    ]:
        results.append({
            "Model": name,
            "Dataset": split,
            "C": 1,
            **evaluate(model, X, y)
        })

results = pd.DataFrame(results)
results.to_csv("results/initial_metrics.csv", index=False)

print(results.round(4).to_string(index=False))

from sklearn.base import clone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

c_values = np.logspace(-5, 3, 9)

rows = []

for name, classifier in models.items():
    for c in c_values:

        model = make_pipeline(
            StandardScaler(),
            clone(classifier).set_params(C=c)
        )

        model.fit(X_train, y_train)

        tr = evaluate(model, X_train, y_train)
        va = evaluate(model, X_val, y_val)

        row = {
            "Model": name,
            "C": c,
            "Inverse_C": 1 / c,
            "Weight_Norm": np.linalg.norm(model[-1].coef_)
        }

        row.update({
            "Train_" + k: v for k, v in tr.items()
        })

        row.update({
            "Val_" + k: v for k, v in va.items()
        })

        rows.append(row)

reg = pd.DataFrame(rows)
reg.to_csv("results/regularization.csv", index=False)

columns = [
    "Model",
    "C",
    "Inverse_C",
    "Train_Accuracy",
    "Val_Accuracy",
    "Train_Balanced_Accuracy",
    "Val_Balanced_Accuracy",
    "Train_Loss",
    "Val_Loss",
    "Val_Recall",
    "Val_F1",
    "Val_ROC_AUC",
    "Val_Average_Precision",
    "Weight_Norm"
]

print("\nRegularization results")
print(reg[columns].to_string(
    index=False,
    float_format=lambda x: f"{x:.5g}"
))

for name, filename in [
    ("Logistic Regression", "lr_regularization"),
    ("Linear SVM", "svm_regularization")
]:

    df = reg[reg["Model"] == name].sort_values("Inverse_C")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    metrics = [
        ("Loss", "Log loss" if name == "Logistic Regression"
         else "Squared hinge loss"),
        ("Balanced_Accuracy", "Balanced accuracy"),
        ("Average_Precision", "Average precision")
    ]

    for ax, (metric, ylabel) in zip(axes, metrics):

        ax.plot(
            df["Inverse_C"],
            df["Train_" + metric],
            "o-", color="steelblue",
            markersize=4, label="Training"
        )

        ax.plot(
            df["Inverse_C"],
            df["Val_" + metric],
            "s-", color="darkorange",
            markersize=4, label="Validation"
        )

        ax.set_xscale("log")
        ax.set_xlabel("1/C")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig("figures/" + filename + ".png", dpi=300)
    plt.close(fig)

rows = []

for name, classifier in models.items():
    for c in c_values:

        model = make_pipeline(
            StandardScaler(),
            clone(classifier).set_params(
                C=c,
                class_weight="balanced"
            )
        )

        model.fit(X_train, y_train)

        tr = evaluate(model, X_train, y_train)
        va = evaluate(model, X_val, y_val)

        row = {
            "Model": name,
            "C": c,
            "Inverse_C": 1 / c,
            "Weight_Norm": np.linalg.norm(model[-1].coef_)
        }

        row.update({
            "Train_" + k: v for k, v in tr.items()
        })

        row.update({
            "Val_" + k: v for k, v in va.items()
        })

        rows.append(row)

weighted = pd.DataFrame(rows)
weighted.to_csv("results/class_weighting.csv", index=False)

print("\nClass weighting results")
print(weighted[columns].to_string(
    index=False,
    float_format=lambda x: f"{x:.5g}"
))

unweighted = reg.copy()
unweighted["Class_Weight"] = "None"

weighted["Class_Weight"] = "balanced"

comparison = pd.concat(
    [unweighted, weighted],
    ignore_index=True
)

best = (
    comparison.sort_values(
        ["Val_Average_Precision", "Val_Balanced_Accuracy", "C"],
        ascending=[False, False, True]
    )
    .groupby(["Model", "Class_Weight"])
    .head(1)
)

best.to_csv("results/selected_parameters.csv", index=False)

print("\nSelected parameters")

print(best[[
    "Model",
    "Class_Weight",
    "C",
    "Inverse_C",
    "Train_Balanced_Accuracy",
    "Val_Balanced_Accuracy",
    "Val_Accuracy",
    "Val_Precision",
    "Val_Recall",
    "Val_F1",
    "Val_ROC_AUC",
    "Val_Average_Precision",
    "Train_Loss",
    "Val_Loss"
]].to_string(
    index=False,
    float_format=lambda x: f"{x:.5g}"
))

from sklearn.decomposition import PCA

psi_cols = [c for c in X_train.columns if not c.endswith("_Count")]
count_cols = [c for c in X_train.columns if c.endswith("_Count")]

settings = [
    ("PSI", psi_cols, None),
    ("Counts", count_cols, None)
]

for k in range(1, X_train.shape[1] + 1):
    settings.append(("PCA", list(X_train.columns), k))

rows = []

for setting, features, components in settings:
    for name, classifier in models.items():
        for c in c_values:

            steps = [StandardScaler()]

            if components is not None:
                steps.append(PCA(n_components=components))

            steps.append(
                clone(classifier).set_params(
                    C=c,
                    class_weight="balanced"
                )
            )

            model = make_pipeline(*steps)
            model.fit(X_train[features], y_train)

            tr = evaluate(model, X_train[features], y_train)
            va = evaluate(model, X_val[features], y_val)

            row = {
                "Setting": setting,
                "Model": name,
                "Features": components if components is not None else len(features),
                "C": c,
                "Inverse_C": 1 / c
            }

            row.update({"Train_" + k: v for k, v in tr.items()})
            row.update({"Val_" + k: v for k, v in va.items()})

            rows.append(row)

alternative = pd.DataFrame(rows)
alternative.to_csv("results/feature_selection.csv", index=False)

original = weighted.copy()
original["Setting"] = "All"
original["Features"] = X_train.shape[1]

comparison = pd.concat(
    [original, alternative],
    ignore_index=True
)

selected = (
    comparison.sort_values(
        ["Val_Average_Precision", "Val_Balanced_Accuracy", "Features", "C"],
        ascending=[False, False, True, True]
    )
    .groupby(["Setting", "Model"])
    .head(1)
    .sort_values(["Setting", "Model"])
)

selected.to_csv("results/selected_features.csv", index=False)

print("\nFeature selection")

print(selected[[
    "Setting",
    "Model",
    "Features",
    "C",
    "Inverse_C",
    "Train_Balanced_Accuracy",
    "Val_Balanced_Accuracy",
    "Val_Precision",
    "Val_Recall",
    "Val_F1",
    "Val_ROC_AUC",
    "Val_Average_Precision"
]].to_string(
    index=False,
    float_format=lambda x: f"{x:.5g}"
))

pca = PCA().fit(StandardScaler().fit_transform(X_train))
variance = np.cumsum(pca.explained_variance_ratio_)

print("\nPCA explained variance")

print(pd.DataFrame({
    "Components": range(1, len(variance) + 1),
    "Explained_Variance": variance
}).round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].plot(
    range(1, len(variance) + 1),
    variance,
    "o-",
    color="steelblue",
    markersize=4
)

axes[0].axhline(0.95, color="gray", linestyle="--")
axes[0].set_xlabel("Principal components")
axes[0].set_ylabel("Cumulative explained variance")
axes[0].set_xticks(range(1, len(variance) + 1))

for name, color in [
    ("Logistic Regression", "steelblue"),
    ("Linear SVM", "darkorange")
]:

    df = alternative[
        (alternative["Setting"] == "PCA")
        & (alternative["Model"] == name)
    ]

    scores = df.groupby("Features")["Val_Average_Precision"].max()

    axes[1].plot(
        scores.index,
        scores.values,
        "o-",
        color=color,
        markersize=4,
        label=name
    )

axes[1].set_xlabel("Principal components")
axes[1].set_ylabel("Validation average precision")
axes[1].set_xticks(range(1, len(variance) + 1))
axes[1].legend(frameon=False)

for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig("figures/pca.png", dpi=300)
plt.close(fig)
