import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib_venn import venn2

test = pd.read_csv("data/test.csv", index_col="GeneID")

pred = pd.read_csv(
    "results/test_predictions.csv",
    keep_default_na=False
)

pred = pred[
    (pred["Setting"] == "All")
    & (pred["Class_Weight"] == "balanced")
]

lr = pred[
    pred["Model"] == "Logistic Regression"
].set_index("GeneID")

svm = pred[
    pred["Model"] == "Linear SVM"
].set_index("GeneID")

assert lr.index.is_unique
assert svm.index.is_unique
assert set(lr.index) == set(test.index)
assert set(svm.index) == set(test.index)

errors = test.copy()

errors["LR_Predicted"] = lr["Predicted"]
errors["SVM_Predicted"] = svm["Predicted"]

errors["LR_Score"] = lr["Decision_Score"]
errors["SVM_Score"] = svm["Decision_Score"]

errors["LR_Error"] = errors["Label"] != errors["LR_Predicted"]
errors["SVM_Error"] = errors["Label"] != errors["SVM_Predicted"]

lr_wrong = set(errors.index[errors["LR_Error"]])
svm_wrong = set(errors.index[errors["SVM_Error"]])

shared = lr_wrong & svm_wrong
lr_only = lr_wrong - svm_wrong
svm_only = svm_wrong - lr_wrong
correct = set(test.index) - (lr_wrong | svm_wrong)

errors["Group"] = np.select(
    [
        errors["LR_Error"] & errors["SVM_Error"],
        errors["LR_Error"],
        errors["SVM_Error"]
    ],
    ["Both incorrect", "LR only", "SVM only"],
    default="Both correct"
)

count_cols = [
    c for c in test.columns if c.endswith("_Count")
]

errors["Total_Events"] = errors[count_cols].sum(axis=1)

errors.to_csv("results/error_analysis.csv")

summary = pd.DataFrame({
    "Group": [
        "LR only",
        "SVM only",
        "Both incorrect",
        "Both correct"
    ],
    "Genes": [
        len(lr_only),
        len(svm_only),
        len(shared),
        len(correct)
    ]
})

summary.to_csv("results/error_summary.csv", index=False)

print("\nError summary")
print(summary.to_string(index=False))

print("\nErrors by actual class")
print(pd.crosstab(errors["Group"], errors["Label"]))

features = [
    c for c in test.columns if c != "Label"
] + ["Total_Events"]

comparison = errors.groupby(
    ["Label", "Group"]
)[features].mean()

comparison.to_csv("results/error_feature_comparison.csv")

print("\nFeature comparison")

print(comparison[[
    "Total_Events",
    "Mean_Absolute_Delta_PSI",
    "Delta_PSI_SD",
    "Male_PSI_SD",
    "Female_PSI_SD"
]].round(4).to_string())

shared_errors = errors.loc[sorted(shared)].copy()

shared_errors["Absolute_LR_Score"] = (
    shared_errors["LR_Score"].abs()
)

fp = shared_errors[
    shared_errors["Label"] == 0
].nlargest(5, "Absolute_LR_Score")

fn = shared_errors[
    shared_errors["Label"] == 1
].nlargest(5, "Absolute_LR_Score")

selected = pd.concat([fp, fn])

selected.to_csv("results/selected_error_genes.csv")

print("\nSelected misclassified genes")

print(selected[[
    "Label",
    "LR_Predicted",
    "SVM_Predicted",
    "Total_Events",
    "Mean_Absolute_Delta_PSI",
    "Delta_PSI_SD",
    "LR_Score",
    "SVM_Score"
]].round(4).to_string())

fig, ax = plt.subplots(figsize=(7, 5))

v = venn2(
    [lr_wrong, svm_wrong],
    set_labels=("Logistic Regression", "Linear SVM"),
    set_colors=("steelblue", "darkorange"),
    alpha=0.5,
    ax=ax
)

for label in v.subset_labels:
    if label is not None:
        label.set_fontsize(13)

for label in v.set_labels:
    if label is not None:
        label.set_fontsize(11)

ax.set_title("Misclassified examples", fontsize=13)

fig.tight_layout()
fig.savefig(
    "figures/misclassified_venn.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)
