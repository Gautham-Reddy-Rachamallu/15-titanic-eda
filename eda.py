"""Basic exploratory data analysis on the Titanic dataset.

Downloads the dataset if not present, then prints summary stats and
saves a couple of charts to the outputs/ folder.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt

DATA_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
DATA_PATH = "titanic.csv"
OUT_DIR = "outputs"


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_URL)
        df.to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_data()

    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nSurvival rate:", df["Survived"].mean())
    print("\nSurvival rate by sex:\n", df.groupby("Sex")["Survived"].mean())
    print("\nSurvival rate by class:\n", df.groupby("Pclass")["Survived"].mean())

    df.groupby("Sex")["Survived"].mean().plot(kind="bar", title="Survival Rate by Sex")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/survival_by_sex.png")
    plt.close()

    df["Age"].hist(bins=30)
    plt.title("Age Distribution")
    plt.xlabel("Age")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/age_distribution.png")
    plt.close()

    print(f"\nCharts saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
