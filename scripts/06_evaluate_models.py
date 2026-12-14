import numpy as np
import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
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
    confusion_matrix,
    roc_curve,
    log_loss
)

train = pd.read_csv("data/train.csv", index_col="GeneID")
test = pd.read_csv("data/test.csv", index_col="GeneID")

X_train = train.drop(columns="Label")
y_train = train["Label"]

X_test = test.drop(columns="Label")
y_test = test["Label"]

params = pd.read_csv("results/selected_features.csv")
params["Class_Weight"] = "balanced"

unweighted = pd.read_csv(
    "results/selected_parameters.csv",
    keep_default_na=False
)

unweighted = unweighted[
    unweighted["Class_Weight"] == "None"
].copy()

unweighted["Setting"] = "All"
unweighted["Features"] = X_train.shape[1]

params = pd.concat(
    [params, unweighted],
    ignore_index=True
)

psi_cols = [c for c in X_train.columns if not c.endswith("_Count")]
count_cols = [c for c in X_train.columns if c.endswith("_Count")]

rows = []
predictions = []
final_predictions = {}

for p in params.itertuples(index=False):

    if p.Setting == "PSI":
        features = psi_cols
    elif p.Setting == "Counts":
        features = count_cols
    else:
        features = list(X_train.columns)

    weight = "balanced" if p.Class_Weight == "balanced" else None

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
    model.fit(X_train[features], y_train)

    pred = model.predict(X_test[features])
    scores = model.decision_function(X_test[features])

    tn, fp, fn, tp = confusion_matrix(
        y_test, pred, labels=[0, 1]
    ).ravel()

    if p.Model == "Logistic Regression":
        loss = log_loss(
            y_test,
            model.predict_proba(X_test[features])
        )
    else:
        labels = 2 * y_test.to_numpy() - 1
        loss = np.mean(np.maximum(0, 1 - labels * scores) ** 2)

    rows.append({
        "Setting": p.Setting,
        "Model": p.Model,
        "Class_Weight": p.Class_Weight,
        "Features": p.Features,
        "C": p.C,
        "Inverse_C": 1 / p.C,
        "Accuracy": accuracy_score(y_test, pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, scores),
        "Average_Precision": average_precision_score(y_test, scores),
        "Loss": loss,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    predictions.append(pd.DataFrame({
        "GeneID": test.index,
        "Setting": p.Setting,
        "Model": p.Model,
        "Class_Weight": p.Class_Weight,
        "Actual": y_test.to_numpy(),
        "Predicted": pred,
        "Decision_Score": scores
    }))

    if p.Setting == "All" and p.Class_Weight == "balanced":

        final_predictions[p.Model] = (pred, scores)

        filename = (
            "logistic_regression"
            if p.Model == "Logistic Regression"
            else "linear_svm"
        )

        joblib.dump(model, "models/" + filename + ".joblib")

results = pd.DataFrame(rows)

results.to_csv(
    "results/final_test_metrics.csv",
    index=False
)

pd.concat(predictions, ignore_index=True).to_csv(
    "results/test_predictions.csv",
    index=False
)

print("\nTest results")

print(results.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 5))

for name, color in [
    ("Logistic Regression", "steelblue"),
    ("Linear SVM", "darkorange")
]:

    pred, scores = final_predictions[name]

    fpr, tpr, _ = roc_curve(y_test, scores)
    auc = roc_auc_score(y_test, scores)

    ax.plot(
        fpr, tpr,
        color=color,
        label=f"{name} (AUC = {auc:.3f})"
    )

ax.plot([0, 1], [0, 1], "--", color="gray")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.legend(frameon=False, loc="lower right")


fig.tight_layout()
fig.savefig("figures/roc_curve.png", dpi=300)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(8, 4))

for ax, name in zip(
    axes,
    ["Logistic Regression", "Linear SVM"]
):

    pred, scores = final_predictions[name]
    cm = confusion_matrix(y_test, pred, labels=[0, 1])

    ax.imshow(
        cm,
        cmap="Blues",
        norm=LogNorm(vmin=1, vmax=200)
    )

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, cm[i, j],
                ha="center",
                va="center",
                fontsize=14,
                color="white" if cm[i, j] > 80
                else "black"
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(name)

fig.tight_layout()
fig.savefig("figures/confusion_matrices.png", dpi=300)
plt.close(fig)
