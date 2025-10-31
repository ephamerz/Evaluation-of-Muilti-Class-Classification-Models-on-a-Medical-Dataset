import warnings
warnings.filterwarnings('ignore', message='pkg_resources is deprecated as an API')
warnings.filterwarnings('ignore', category=UserWarning)

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

def EDA(df):
    print("\n1. Dataset Information:")
    print(df.info())

    print("\n2. Statistics:")
    print(df.describe())

    print("\n3. Missing Values: ")
    mv = df.isna().sum()
    print(mv[mv > 0])
    #Missing values distribution
    plt.figure(figsize=(10, 4))
    sns.heatmap(df.isna(), cbar=False, yticklabels=False, cmap='summer')
    plt.title("Missing Value Heatmap", fontsize=14)
    plt.show()
    
    #Medical Distribution
    plt.figure(figsize=(10, 4))
    sns.countplot(
        y="Medical Condition",
        data=df,
        order=df["Medical Condition"].value_counts().index,
        palette="crest",
        hue="Medical Condition"
    )
    plt.title("Distribution of Medical Conditions", fontsize=14)
    plt.xlabel("Count")
    plt.ylabel("Medical Condition")
    plt.show()

    #Gender Distribution
    plt.figure(figsize=(10, 4))
    sns.countplot(
        x="Gender",
        data=df,
        palette="pastel",
        hue="Gender"
    )
    plt.title("Gender Distribution", fontsize=14)
    plt.xlabel("Gender")
    plt.ylabel("Count")
    plt.show()

    #Numerical Features
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    df[num_cols].hist(bins=20, figsize=(16, 12), color='skyblue', edgecolor='black')
    plt.suptitle("Distribution of Numeric Features", fontsize=14)
    plt.show()

    #Correlation matrix
    corr = df[num_cols].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap of Numeric Features", fontsize=14)
    plt.show()