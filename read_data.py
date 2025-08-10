import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
data = pd.read_csv('data.csv')

# Basic information about the dataset
print("Dataset Shape:", data.shape)
print("\nColumn Names:")
print(data.columns.tolist())
print("\nFirst few rows:")
print(data.head())

print("\nDataset Info:")
print(data.info())

print("\nBasic statistics:")
print(data.describe())

print("\nUnique values in each column:")
for col in data.columns:
    print(f"{col}: {data[col].nunique()} unique values")

print("\nMissing values:")
print(data.isnull().sum())