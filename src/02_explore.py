from common import load_data
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = load_data()

print(df.info())
print("\nMissing values:", int(df.isna().sum().sum()))
print("\nClass balance (passed):\n", df["passed"].value_counts(normalize=True).round(3))

# final grade distribution
df["G3"].hist(bins=20)
plt.title("Distribution of final grade (G3)")
plt.xlabel("G3"); plt.ylabel("Students")
plt.savefig("outputs/grade_distribution.png", dpi=120, bbox_inches="tight")
plt.clf()

# pass rate by past failures
df.groupby("failures")["passed"].mean().plot(kind="bar")
plt.title("Pass rate by past failures")
plt.ylabel("Pass rate")
plt.savefig("outputs/passrate_by_failures.png", dpi=120, bbox_inches="tight")
plt.clf()

# Correlation of numeric features with the final grade
corr = df.select_dtypes("number").corr()["G3"].drop("G3").sort_values()
print("\nCorrelation with G3:\n", corr.round(2))
