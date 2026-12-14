import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import average_precision_score, log_loss

train = pd.read_csv("data/train.csv", index_col="GeneID")
val = pd.read_csv("data/validation.csv", index_col="GeneID")

X_train = train.drop(columns="Label")
y_train = train["Label"]

X_val = val.drop(columns="Label")
y_val = val["Label"]

params = pd.read_csv("results/selected_features.csv")

unweighted = pd.read_csv(
    "results/selected_parameters.csv",
    keep_default_na=False
)

unweighted = unweighted[
    unweighted["Class_Weight"] == "None"
].copy()

unweighted["Setting"] = "All"
unweighted["Features"] = X_train.shape[1]

params["Class_Weight"] = "balanced"

params = pd.concat(
    [params, unweighted],
    ignore_index=True
)

sizes = [42, 85, 169, 338, 508, 677, len(train)]

psi_cols = [c for c in X_train.columns if not c.endswith("_Count")]
count_cols = [c for c in X_train.columns if c.endswith("_Count")]


def evaluate(model, X, y):
    pred = model.predict(X)
    scores = model.decision_function(X)

    if isinstance(model[-1], LogisticRegression):
        loss = log_loss(y, model.predict_proba(X))
    else:
        labels = 2 * y.to_numpy() - 1
        loss = np.mean(np.maximum(0, 1 - labels * scores) ** 2)

    return {
        "BA": balanced_accuracy_score(y, pred),
        "AP": average_precision_score(y, scores),
        "Loss": loss
    }


subsets = []

for size in sizes:
    repeats = 1 if size == len(train) else 5

    for repeat in range(repeats):

        if size == len(train):
            idx = train.index
        else:
            idx, _ = train_test_split(
                train.index,
                train_size=size,
                stratify=y_train,
                random_state=42 + repeat
            )

        subsets.append((size, repeat, idx))

rows = []

for p in params.itertuples(index=False):

    if p.Setting == "PSI":
        features = psi_cols
    elif p.Setting == "Counts":
        features = count_cols
    else:
        features = list(X_train.columns)

    weight = "balanced" if p.Class_Weight == "balanced" else None

    for size, repeat, idx in subsets:

        if p.Model == "Logistic Regression":
            classifier = LogisticRegression(
                C=p.C,
                penalty="l2",
                class_weight=weight,
                max_iter=10000,
                random_state=42
            )
        else:
            classifier = LinearSVC(
                C=p.C,
                penalty="l2",
                loss="squared_hinge",
                dual=False,
                class_weight=weight,
                max_iter=10000,
                random_state=42
            )

        steps = [StandardScaler()]

        if p.Setting == "PCA":
            steps.append(PCA(n_components=int(p.Features)))

        steps.append(classifier)

        model = make_pipeline(*steps)

        Xt = X_train.loc[idx, features]
        yt = y_train.loc[idx]

        model.fit(Xt, yt)

        tr = evaluate(model, Xt, yt)
        va = evaluate(model, X_val[features], y_val)

        rows.append({
            "Model": p.Model,
            "Setting": p.Setting,
            "Class_Weight": p.Class_Weight,
            "Features": p.Features,
            "C": p.C,
            "Training_Size": size,
            "Repeat": repeat,
            "Train_BA": tr["BA"],
            "Val_BA": va["BA"],
            "Train_AP": tr["AP"],
            "Val_AP": va["AP"],
            "Train_Loss": tr["Loss"],
            "Val_Loss": va["Loss"]
        })

raw = pd.DataFrame(rows)
raw.to_csv("results/learning_curves_raw.csv", index=False)

metrics = [
    "Train_BA", "Val_BA",
    "Train_AP", "Val_AP",
    "Train_Loss", "Val_Loss"
]

summary = raw.groupby([
    "Model", "Setting", "Class_Weight",
    "Features", "C", "Training_Size"
])[metrics].agg(["mean", "std"])

summary.columns = [
    metric + "_" + stat for metric, stat in summary.columns
]

summary = summary.reset_index()
summary.to_csv("results/learning_curves.csv", index=False)


def plot_curve(ax, data, metric, ylabel):

    data = data.sort_values("Training_Size")
    x = data["Training_Size"].to_numpy()

    for split, color, marker, label in [
        ("Train", "steelblue", "o", "Training"),
        ("Val", "darkorange", "s", "Validation")
    ]:

        mean = data[split + "_" + metric + "_mean"].to_numpy()
        sd = data[split + "_" + metric + "_std"].to_numpy()

        ax.plot(
            x, mean,
            marker=marker,
            color=color,
            markersize=4,
            label=label
        )


    ax.set_xlabel("Number of training examples")
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


final = summary[
    (summary["Setting"] == "All")
    & (summary["Class_Weight"] == "balanced")
]

for name, filename in [
    ("Logistic Regression", "lr_learning_curve"),
    ("Linear SVM", "svm_learning_curve")
]:

    data = final[final["Model"] == name]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    plot_curve(
        axes[0], data,
        "BA", "Balanced accuracy"
    )

    plot_curve(
        axes[1], data,
        "Loss",
        "Log loss" if name == "Logistic Regression"
        else "Squared hinge loss"
    )

    axes[0].set_ylim(0.45, 1.0)
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False)

    fig.suptitle(name)
    fig.tight_layout()

    fig.savefig("figures/" + filename + ".png", dpi=300)
    plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))

for name, color in [
    ("Logistic Regression", "steelblue"),
    ("Linear SVM", "darkorange")
]:

    data = final[
        final["Model"] == name
    ].sort_values("Training_Size")

    ax.plot(
        data["Training_Size"],
        data["Train_BA_mean"],
        "o--",
        color=color,
        markersize=4,
        label=name + " (training)"
    )

    ax.plot(
        data["Training_Size"],
        data["Val_BA_mean"],
        "s-",
        color=color,
        markersize=4,
        label=name + " (validation)"
    )

ax.set_xlabel("Number of training examples")
ax.set_ylabel("Balanced accuracy")
ax.set_ylim(0.45, 1.0)
ax.legend(frameon=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig("figures/combined_learning_curves.png", dpi=300)
plt.close(fig)

fig, axes = plt.subplots(4, 2, figsize=(10, 12))

for i, setting in enumerate(["All", "PSI", "Counts", "PCA"]):

    for j, name in enumerate(["Logistic Regression", "Linear SVM"]):

        weight = "None" if setting == "All" else "balanced"

        data = summary[
            (summary["Model"] == name)
            & (summary["Setting"] == setting)
            & (summary["Class_Weight"] == weight)
        ]

        ax = axes[i, j]

        plot_curve(ax, data, "BA", "Balanced accuracy")

        title = "Unweighted" if setting == "All" else setting

        ax.set_title(name + " - " + title, fontsize=10)
        ax.set_ylim(0.45, 1.0)

axes[0, 0].legend(frameon=False)

fig.tight_layout()
fig.savefig("figures/alternative_learning_curves.png", dpi=300)
plt.close(fig)

columns = [
    "Model",
    "Training_Size",
    "Train_BA_mean",
    "Val_BA_mean",
    "Train_AP_mean",
    "Val_AP_mean",
    "Train_Loss_mean",
    "Val_Loss_mean"
]

print(final[columns].round(4).to_string(index=False))
print("\nModel fits:", len(raw))
