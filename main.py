import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, chi2_contingency

def task_1_eda():
    print("\n===== TASK 1: EDA =====")

    name = "Zhaina"
    letters_count = len(name.replace(" ", ""))
    N = letters_count * 17

    np.random.seed(42)
    data = np.random.normal(loc=8000, scale=1500, size=N).astype(int)
    data = np.clip(data, 1000, None)

    df = pd.DataFrame({"steps": data})

    print("\nINFO:")
    print(df.info())

    print("\nDESCRIBE:")
    print(df.describe())

    plt.hist(df["steps"], bins=20)
    plt.title("Histogram of Daily Steps")
    plt.xlabel("Steps")
    plt.ylabel("Frequency")
    plt.show()

    plt.boxplot(df["steps"], vert=False)
    plt.title("Boxplot of Daily Steps")
    plt.xlabel("Steps")
    plt.show()

    return df

def task_2_ttest(df):
    print("\n===== TASK 2: t-test =====")

    mid = len(df) // 2
    group1 = df["steps"][:mid]
    group2 = df["steps"][mid:]

    t_stat, p_value = ttest_ind(group1, group2, equal_var=False)

    print("Group 1 mean:", group1.mean())
    print("Group 2 mean:", group2.mean())
    print("t-statistic:", t_stat)
    print("p-value:", p_value)

    alpha = 0.05
    if p_value < alpha:
        print("Decision: Reject H0")
    else:
        print("Decision: Fail to reject H0")

def task_3_chi_square():
    print("\n===== TASK 3: Chi-square test =====")

    data = {
        "Experience": [
            "Beginner", "Beginner", "Beginner",
            "Intermediate", "Intermediate", "Intermediate",
            "Advanced", "Advanced", "Advanced", "Advanced"
        ],
        "Frequency": [3, 4, 5, 4, 5, 6, 6, 7, 8, 9]
    }

    df_cat = pd.DataFrame(data)

    contingency_table = pd.pivot_table(
        df_cat,
        values="Frequency",
        index="Experience",
        aggfunc="sum"
    )

    print("\nContingency Table:")
    print(contingency_table)

    chi2, p, dof, expected = chi2_contingency(contingency_table)

    print("\nChi-square statistic:", chi2)
    print("p-value:", p)
    print("Degrees of freedom:", dof)
    print("Expected frequencies:")
    print(expected)

    if p < 0.05:
        print("Conclusion: Variables are dependent")
    else:
        print("Conclusion: Variables are independent")

if __name__ == "__main__":
    df_steps = task_1_eda()
    task_2_ttest(df_steps)
    task_3_chi_square()