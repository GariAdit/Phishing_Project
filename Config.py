# Complete Phishing Detection Implementation using Transformer Models

import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Check if CUDA is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Configuration
CONFIG = {
    'model_name': 'distilbert-base-uncased',  # Can be changed to 'bert-base-uncased', 'roberta-base'
    'max_length': 512,
    'batch_size': 16,
    'learning_rate': 2e-5,
    'num_epochs': 3,
    'test_size': 0.2,
    'validation_size': 0.25,  # 25% of training data for validation
    'random_state': 42
}

print("Phishing Detection Model Configuration:")
for key, value in CONFIG.items():
    print(f"  {key}: {value}")

# Load dataset
print("\n" + "="*50)
print("Loading and Exploring Dataset")
print("="*50)

# Load the sample dataset
df = pd.read_csv('sample_phishing_data.csv')

print(f"Dataset loaded successfully!")
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Data exploration
print("\nClass Distribution:")
print(df['Label'].value_counts())
print(f"\nClass Distribution Percentages:")
print(df['Label'].value_counts(normalize=True) * 100)

# Check for missing values
print(f"\nMissing values:")
print(df.isnull().sum())

# URL length analysis
df['URL_Length'] = df['URL'].str.len()
print(f"\nURL Length Statistics:")
print(f"Mean: {df['URL_Length'].mean():.2f}")
print(f"Min: {df['URL_Length'].min()}")
print(f"Max: {df['URL_Length'].max()}")

print(f"\nURL Length by Class:")
print(df.groupby('Label')['URL_Length'].agg(['mean', 'min', 'max', 'std']))

# Sample URLs by class
print(f"\nSample URLs by Class:")
print("Good URLs:")
print(df[df['Label']=='Good']['URL'].head(3).tolist())
print("\nBad URLs:")
print(df[df['Label']=='Bad']['URL'].head(3).tolist())