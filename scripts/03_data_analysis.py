import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

data = pd.read_csv("data/train.csv", index_col="GeneID")

X = data.drop(columns="Label")
y = data["Label"]

X0 = X[y == 0]
X1 = X[y == 1]

summary = X.describe().T

summary["Class_0_Mean"] = X0.mean()
summary["Class_1_Mean"] = X1.mean()

variance = X0.var(ddof=0) + X1.var(ddof=0)

summary["Fisher_Score"] = (
    (X1.mean() - X0.mean()) ** 2
    / variance.replace(0, np.nan)
).fillna(0)

summary.to_csv("results/feature_summary.csv")

print("Feature statistics")
print(summary.round(4).to_string())

print("\nFisher scores")
print(summary["Fisher_Score"].sort_values(ascending=False))

corr = X.corr()

print("\nFeature pairs with absolute correlation >= 0.90")

for i in range(len(X.columns)):
    for j in range(i + 1, len(X.columns)):
        if abs(corr.iloc[i, j]) >= 0.90:
            print(
                X.columns[i],
                X.columns[j],
                round(corr.iloc[i, j], 4)
            )

counts = X.filter(regex="_Count$").sum(axis=1)

print("\nEvent counts by class")
print(counts.groupby(y).agg(["mean", "median", "min", "max"]))

fig, axes = plt.subplots(3, 4, figsize=(15, 10))

for ax, col in zip(axes.flat, X.columns):

    bins = np.histogram_bin_edges(X[col], bins=20)

    ax.hist(
        X0[col], bins=bins, density=True,
        alpha=0.5, color="steelblue", label="Class 0"
    )

    ax.hist(
        X1[col], bins=bins, density=True,
        alpha=0.5, color="darkorange", label="Class 1"
    )

    ax.set_title(col.replace("_", " "), fontsize=10)
    ax.set_ylabel("Density")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes.flat[-1].axis("off")

handles, labels = axes.flat[0].get_legend_handles_labels()
axes.flat[-1].legend(handles, labels, loc="center", frameon=False)

fig.tight_layout()
fig.savefig("figures/feature_distributions.png", dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 8))

im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)

labels = [col.replace("_", " ") for col in X.columns]

ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticklabels(labels)

for i in range(len(labels)):
    for j in range(len(labels)):
        r = corr.iloc[i, j]
        ax.text(
            j, i, f"{r:.2f}",
            ha="center", va="center",
            fontsize=9,
            color="white" if abs(r) > 0.65 else "black"
        )

fig.colorbar(im, ax=ax, label="Pearson correlation")

fig.tight_layout()
fig.savefig("figures/feature_correlation.png", dpi=300)
plt.close(fig)
