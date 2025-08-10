# Complete Phishing Detection Implementation

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

# Load and analyze the sample dataset
print("="*60)
print("PHISHING URL DETECTION PROJECT")
print("="*60)

# Load dataset
df = pd.read_csv('sample_phishing_data.csv')
print(f"\n1. DATASET OVERVIEW")
print("-" * 30)
print(f"Dataset shape: {df.shape}")
print(f"Total samples: {len(df):,}")

# Data distribution
print(f"\n2. CLASS DISTRIBUTION")
print("-" * 30)
class_counts = df['Label'].value_counts()
print(class_counts)
print(f"\nClass balance:")
for label in class_counts.index:
    percentage = (class_counts[label] / len(df)) * 100
    print(f"  {label}: {percentage:.1f}%")

# Encode labels: Good=0, Bad=1
label_encoder = LabelEncoder()
df['target'] = label_encoder.fit_transform(df['Label'])
print(f"\nLabel encoding: Good=0, Bad=1")

# URL Analysis
df['url_length'] = df['URL'].str.len()
print(f"\n3. URL STATISTICS")
print("-" * 30)
print(f"Average URL length: {df['url_length'].mean():.1f}")
print(f"Min URL length: {df['url_length'].min()}")
print(f"Max URL length: {df['url_length'].max()}")

print(f"\nURL length by class:")
url_stats = df.groupby('Label')['url_length'].agg(['mean', 'std', 'min', 'max'])
print(url_stats.round(2))

# Feature Engineering (URL-based features)
print(f"\n4. FEATURE ENGINEERING")
print("-" * 30)

def extract_url_features(url):
    """Extract features from URL"""
    features = {}
    
    # Basic features
    features['url_length'] = len(url)
    features['num_dots'] = url.count('.')
    features['num_hyphens'] = url.count('-')
    features['num_underscores'] = url.count('_')
    features['num_slashes'] = url.count('/')
    features['num_questionmarks'] = url.count('?')
    features['num_equals'] = url.count('=')
    features['num_at'] = url.count('@')
    
    # Protocol check
    features['is_https'] = 1 if url.startswith('https://') else 0
    features['is_http'] = 1 if url.startswith('http://') else 0
    
    # Suspicious words
    suspicious_words = ['secure', 'account', 'update', 'confirm', 'verify', 
                       'suspended', 'locked', 'urgent', 'action', 'required']
    features['suspicious_word_count'] = sum(1 for word in suspicious_words if word.lower() in url.lower())
    
    # Domain analysis
    try:
        if '://' in url:
            domain = url.split('://')[1].split('/')[0]
        else:
            domain = url.split('/')[0]
        
        features['domain_length'] = len(domain)
        features['num_subdomains'] = domain.count('.') - 1 if domain.count('.') > 0 else 0
        features['has_ip'] = 1 if any(c.isdigit() for c in domain.replace('.', '')) else 0
        
    except:
        features['domain_length'] = 0
        features['num_subdomains'] = 0
        features['has_ip'] = 0
    
    return features

# Extract features for all URLs
print("Extracting URL features...")
feature_data = []
for url in df['URL']:
    feature_data.append(extract_url_features(url))

# Create feature dataframe
features_df = pd.DataFrame(feature_data)
print(f"Extracted {len(features_df.columns)} features")
print(f"Feature names: {list(features_df.columns)}")

# Combine with target
X = features_df
y = df['target']

print(f"\n5. TRAIN-TEST SPLIT")
print("-" * 30)

# Stratified split to maintain class balance
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Further split training into train and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp  # 0.25 * 0.8 = 0.2 of total
)

print(f"Train set: {len(X_train):,} samples ({len(X_train)/len(df)*100:.1f}%)")
print(f"Validation set: {len(X_val):,} samples ({len(X_val)/len(df)*100:.1f}%)")
print(f"Test set: {len(X_test):,} samples ({len(X_test)/len(df)*100:.1f}%)")

# Check class balance in splits
print(f"\nClass distribution in splits:")
for split_name, y_split in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
    good_count = (y_split == 0).sum()
    bad_count = (y_split == 1).sum()
    print(f"  {split_name}: Good={good_count} ({good_count/len(y_split)*100:.1f}%), Bad={bad_count} ({bad_count/len(y_split)*100:.1f}%)")

print(f"\n6. MODEL TRAINING")
print("-" * 30)

# Train a baseline model (Logistic Regression as demonstration)
model = LogisticRegression(random_state=42, max_iter=1000)
print("Training Logistic Regression model...")
model.fit(X_train, y_train)

# Make predictions
train_pred = model.predict(X_train)
val_pred = model.predict(X_val)
test_pred = model.predict(X_test)

train_pred_proba = model.predict_proba(X_train)[:, 1]
val_pred_proba = model.predict_proba(X_val)[:, 1]
test_pred_proba = model.predict_proba(X_test)[:, 1]

print("Model training completed!")

print(f"\n7. MODEL EVALUATION")
print("-" * 30)

def calculate_metrics(y_true, y_pred, dataset_name):
    """Calculate comprehensive metrics"""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    return {
        'dataset': dataset_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

# Calculate metrics for all sets
results = []
results.append(calculate_metrics(y_train, train_pred, 'Training'))
results.append(calculate_metrics(y_val, val_pred, 'Validation'))
results.append(calculate_metrics(y_test, test_pred, 'Test'))

# Display results
results_df = pd.DataFrame(results)
print("Performance Metrics:")
print(results_df.round(4))

print(f"\n8. DETAILED CLASSIFICATION REPORT (Test Set)")
print("-" * 50)
print(classification_report(y_test, test_pred, target_names=['Good', 'Bad']))

print(f"\n9. CONFUSION MATRIX (Test Set)")
print("-" * 35)
cm = confusion_matrix(y_test, test_pred)
print(f"              Predicted")
print(f"Actual    Good    Bad")
print(f"Good      {cm[0,0]:4d}   {cm[0,1]:4d}")
print(f"Bad       {cm[1,0]:4d}   {cm[1,1]:4d}")

# Feature importance
print(f"\n10. FEATURE IMPORTANCE")
print("-" * 30)
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': abs(model.coef_[0])
}).sort_values('importance', ascending=False)

print("Top 10 most important features:")
print(feature_importance.head(10).round(4))

# Save results
print(f"\n11. SAVING RESULTS")
print("-" * 25)

# Save model performance
performance_results = {
    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'model_type': 'Logistic Regression (Baseline)',
    'dataset_size': len(df),
    'features_count': len(X.columns),
    'train_size': len(X_train),
    'val_size': len(X_val),
    'test_size': len(X_test),
    'performance': results_df.to_dict('records'),
    'feature_importance': feature_importance.to_dict('records'),
    'confusion_matrix': cm.tolist()
}

with open('model_results.json', 'w') as f:
    json.dump(performance_results, f, indent=2)

print("✓ Model results saved to 'model_results.json'")

# Save predictions
predictions_df = pd.DataFrame({
    'URL': df.loc[X_test.index, 'URL'].values,
    'True_Label': label_encoder.inverse_transform(y_test),
    'Predicted_Label': label_encoder.inverse_transform(test_pred),
    'Prediction_Confidence': test_pred_proba,
    'Correct_Prediction': y_test.values == test_pred
})

predictions_df.to_csv('test_predictions.csv', index=False)
print("✓ Test predictions saved to 'test_predictions.csv'")

# Feature data
feature_analysis_df = pd.DataFrame({
    'URL': df['URL'],
    'True_Label': df['Label'],
    **features_df
})
feature_analysis_df.to_csv('url_features.csv', index=False)
print("✓ Feature analysis saved to 'url_features.csv'")

print(f"\n" + "="*60)
print("PROJECT SUMMARY")
print("="*60)
print(f"• Dataset: {len(df):,} URLs ({class_counts['Good']:,} Good, {class_counts['Bad']:,} Bad)")
print(f"• Features: {len(X.columns)} URL-based features")
print(f"• Model: Logistic Regression (Baseline)")
print(f"• Test Accuracy: {results_df.loc[results_df['dataset']=='Test', 'accuracy'].iloc[0]:.4f}")
print(f"• Test F1-Score: {results_df.loc[results_df['dataset']=='Test', 'f1_score'].iloc[0]:.4f}")
print(f"• Files generated: model_results.json, test_predictions.csv, url_features.csv")
print("="*60)