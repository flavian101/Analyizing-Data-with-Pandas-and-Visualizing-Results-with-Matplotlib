# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Enable Seaborn style
sns.set(style="whitegrid")

try:
    # ===== Task 1: Load and Explore the Dataset =====
    # Load the Iris dataset from sklearn
    iris_data = load_iris(as_frame=True)
    df = iris_data.frame  # Convert to pandas DataFrame

    print("First 5 rows of the dataset:")
    print(df.head())

    print("\nDataset Info:")
    print(df.info())

    print("\nMissing values per column:")
    print(df.isnull().sum())

    # Clean dataset (no missing values in Iris, but example shown)
    df = df.dropna()

    # ===== Task 2: Basic Data Analysis =====
    print("\nBasic Statistics:")
    print(df.describe())

    # Group by species and compute mean of numerical columns
    group_means = df.groupby("target").mean()
    print("\nMean values per species:")
    print(group_means)

    # Map target numbers to species names for clarity
    df["species"] = df["target"].map(dict(enumerate(iris_data.target_names)))

    # ===== Task 3: Data Visualization =====

    # 1. Line chart – simulate a time series using index
    plt.figure(figsize=(8, 5))
    plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
    plt.title("Sepal Length Trend Over Index")
    plt.xlabel("Index")
    plt.ylabel("Sepal Length (cm)")
    plt.legend()
    plt.show()

    # 2. Bar chart – average petal length per species
    plt.figure(figsize=(8, 5))
    sns.barplot(x="species", y="petal length (cm)", data=df, ci=None)
    plt.title("Average Petal Length per Species")
    plt.xlabel("Species")
    plt.ylabel("Petal Length (cm)")
    plt.show()

    # 3. Histogram – distribution of sepal width
    plt.figure(figsize=(8, 5))
    plt.hist(df["sepal width (cm)"], bins=15, color="skyblue", edgecolor="black")
    plt.title("Distribution of Sepal Width")
    plt.xlabel("Sepal Width (cm)")
    plt.ylabel("Frequency")
    plt.show()

    # 4. Scatter plot – sepal length vs petal length
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
    plt.title("Sepal Length vs Petal Length")
    plt.xlabel("Sepal Length (cm)")
    plt.ylabel("Petal Length (cm)")
    plt.legend(title="Species")
    plt.show()

    # ===== Findings / Observations =====
    print("\nObservations:")
    print("- Setosa species generally have smaller petal lengths and widths.")
    print("- Versicolor and Virginica overlap in sepal length but differ in petal size.")
    print("- Sepal width distribution is roughly normal but slightly skewed.")
    print("- Petal length is a strong differentiator between species.")

except FileNotFoundError:
    print("❌ Dataset file not found. Please check the file path.")
except pd.errors.EmptyDataError:
    print("❌ The dataset file is empty.")
except Exception as e:
    print(f"❌ An unexpected error occurred: {e}")
