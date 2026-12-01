from common import load_data

df = load_data()
print("Rows, columns:", df.shape)

print("\n1. Overall pass rate")
print(f"{df['passed'].mean() * 100:.1f}% passed ({df['passed'].sum()} of {len(df)})")

print("\n2. Average final grade by study time (1=<2h ... 4=>10h)")
print(df.groupby("studytime")["G3"].agg(n="count", avg_grade="mean").round(2))

print("\n3. Pass rate by number of past failures")
print(df.groupby("failures")["passed"].agg(n="count", pass_rate="mean").round(3))

print("\n4. Average absences: passed vs failed")
print(df.groupby("passed")["absences"].mean().round(2))

print("\n5. Groups with pass rate below 60% and at least 20 students")
g = df.groupby(["school", "higher"])["passed"].agg(n="count", pass_rate="mean")
print(g[(g["n"] >= 20) & (g["pass_rate"] < 0.6)].round(3))

print("\n6. Rank students by grade within each school")
df["rank_in_school"] = df.groupby("school")["G3"].rank(method="min", ascending=False)
print(df.sort_values(["school", "rank_in_school"])[["school", "G3", "rank_in_school"]].head(10))

print("\n7. Students with above-average absences who still passed")
print(((df["absences"] > df["absences"].mean()) & (df["passed"] == 1)).sum())
