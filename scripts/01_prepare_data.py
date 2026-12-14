import numpy as np
import pandas as pd

early_ages = [5, 7, 14, 21, 28]
late_ages = [49, 56, 63, 70]
event_types = ["SE", "A3SS", "A5SS", "MXE", "RI"]

min_reads = 10
fdr_threshold = 0.05
delta_threshold = 0.10


def parse_pair(value):
    try:
        values = np.array(str(value).split(","), dtype=float)
        if len(values) == 2 and np.isfinite(values).all():
            return values
    except ValueError:
        pass
    return np.array([np.nan, np.nan])


records = []

for age in early_ages + late_ages:
    for event in event_types:

        df = pd.read_csv(
            f"data/rmats/day{age}/{event}.MATS.JCEC.txt",
            sep="\t"
        )

        female = np.array([
            parse_pair(x) for x in df["IncLevel1"]
        ])

        male = np.array([
            parse_pair(x) for x in df["IncLevel2"]
        ])

        female_reads = np.array([
            parse_pair(x) for x in df["IJC_SAMPLE_1"]
        ]) + np.array([
            parse_pair(x) for x in df["SJC_SAMPLE_1"]
        ])

        male_reads = np.array([
            parse_pair(x) for x in df["IJC_SAMPLE_2"]
        ]) + np.array([
            parse_pair(x) for x in df["SJC_SAMPLE_2"]
        ])

        psi = np.column_stack([female, male])
        reads = np.column_stack([female_reads, male_reads])

        valid = (
            np.isfinite(psi).all(axis=1)
            & (psi >= 0).all(axis=1)
            & (psi <= 1).all(axis=1)
            & np.isfinite(df["FDR"])
            & np.isfinite(df["IncLevelDifference"])
        )

        start = df.columns.get_loc("chr")
        end = df.columns.get_loc("ID.1")

        columns = ["GeneID"] + list(df.columns[start:end])

        event_id = (
            event + "|" +
            df[columns].astype(str).agg("|".join, axis=1)
        )

        records.append(pd.DataFrame({
            "GeneID": df["GeneID"],
            "Age": age,
            "Event": event,
            "EventID": event_id,
            "Female_PSI": female.mean(axis=1),
            "Male_PSI": male.mean(axis=1),
            "Delta_PSI": df["IncLevelDifference"],
            "FDR": df["FDR"],
            "Min_Reads": reads.min(axis=1),
            "Valid": valid
        }))

data = pd.concat(records, ignore_index=True)
data = data.dropna(subset=["GeneID"])

assert not data.duplicated(["Age", "EventID"]).any()

data["Significant"] = (
    (data["FDR"] < fdr_threshold)
    & (data["Delta_PSI"].abs() >= delta_threshold)
)

# Quality control

filtered = data[
    data["Valid"] & (data["Min_Reads"] >= min_reads)
].copy()

gene_sets = [
    set(filtered.loc[filtered["Age"] == age, "GeneID"])
    for age in early_ages + late_ages
]

eligible = set.intersection(*gene_sets)

# Classification labels

late = data[data["Age"].isin(late_ages)]

significant = set(
    late.loc[late["Significant"], "GeneID"]
)

positive = eligible & set(
    filtered.loc[
        filtered["Age"].isin(late_ages)
        & filtered["Significant"],
        "GeneID"
    ]
)

negative = eligible - significant
selected = positive | negative

# Feature extraction

early = filtered[
    filtered["Age"].isin(early_ages)
    & filtered["GeneID"].isin(selected)
].copy()

early["Absolute_Delta_PSI"] = early["Delta_PSI"].abs()

features = early.groupby("GeneID").agg(
    Male_Mean_PSI=("Male_PSI", "mean"),
    Female_Mean_PSI=("Female_PSI", "mean"),
    Mean_Absolute_Delta_PSI=("Absolute_Delta_PSI", "mean"),
    Male_PSI_SD=("Male_PSI", lambda x: x.std(ddof=0)),
    Female_PSI_SD=("Female_PSI", lambda x: x.std(ddof=0)),
    Delta_PSI_SD=("Delta_PSI", lambda x: x.std(ddof=0))
)

counts = early.groupby(
    ["GeneID", "Event"]
)["EventID"].nunique().unstack(fill_value=0)

counts = counts.reindex(columns=event_types, fill_value=0)
counts.columns = [event + "_Count" for event in event_types]

dataset = features.join(counts)
dataset["Label"] = dataset.index.isin(positive).astype(int)
dataset = dataset.sort_index()

assert dataset.index.is_unique
assert set(dataset.index) == selected
assert not dataset.isna().any().any()
assert np.isfinite(dataset.to_numpy()).all()

dataset.to_csv("data/dataset.csv")

print("Input files:", len(records))
print("Original records:", len(data))
print("Filtered records:", len(filtered))
print("Eligible genes:", len(eligible))
print("Excluded genes:", len(eligible - selected))
print("Total genes:", len(dataset))
print("Features:", dataset.shape[1] - 1)
print("Missing values:", dataset.isna().sum().sum())
print("Duplicate genes:", dataset.index.duplicated().sum())

print("\nClass distribution")
print(dataset["Label"].value_counts().sort_index())

print("\nDataset")
print(dataset.head().round(4).to_string())
