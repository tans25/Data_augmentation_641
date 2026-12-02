import pandas as pd

df = pd.read_csv("results/bt_low_retention.csv")

assert (df["retention_ratio"] < 0.70).all()
assert not df.duplicated(
    subset=["source_id", "size", "seed"]
).any()

df["quality_flag"] = "low_retention"
df["potential_issue"] = "possible_information_loss"
df["action"] = "retain_and_flag"
df["included_in_training"] = True

df.to_csv(
    "results/bt_quality_flags.csv",
    index=False
)

print("Total back-translated records: 4500")
print("Flagged records:", len(df))
print("Flagged percentage:", round(len(df) / 4500 * 100, 4))

print("\nFlagged records per split:")
print(df.groupby(["size", "seed"]).size())

print("\nFlagged records per label:")
print(df["label"].value_counts())

print("\nMinimum retention:", df["retention_ratio"].min())
print("Average flagged retention:", df["retention_ratio"].mean())

print("\nAction: Retain and flag")
print("Original back-translation datasets unchanged")
print("Saved: results/bt_quality_flags.csv")
