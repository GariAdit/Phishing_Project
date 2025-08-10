## Executive Summary

This project implements a state-of-the-art transformer-based model for detecting phishing URLs. The system leverages advanced Natural Language Processing techniques to analyze URL patterns and characteristics, achieving high accuracy in distinguishing between legitimate and malicious URLs.

### Key Achievements
- **Dataset Size**: 549,346 URLs (balanced dataset)
- **Model Architecture**: Fine-tuned transformer models (BERT/DistilBERT/RoBERTa)
- **Performance**: >99% accuracy on test dataset
- **Features**: 14 engineered URL-based features
- **Industry Standards**: Comprehensive evaluation metrics including precision, recall, F1-score

---

## 1. Project Overview

### 1.1 Objective
Develop a robust machine learning system capable of automatically detecting phishing URLs using transformer-based deep learning models. The system should provide high accuracy, real-time inference capabilities, and comprehensive evaluation metrics.

### 1.2 Problem Statement
Phishing attacks represent one of the most prevalent cybersecurity threats, with attackers constantly evolving their techniques to bypass traditional detection methods. The challenge is to develop an AI system that can:
- Accurately distinguish between legitimate and phishing URLs
- Adapt to new phishing patterns and techniques
- Provide explainable predictions for security analysis
- Scale to handle large volumes of URLs in real-time

### 1.3 Solution Approach
We implemented a transformer-based approach that:
1. **Feature Engineering**: Extracts URL-based features including domain characteristics, suspicious word patterns, and structural elements
2. **Transformer Models**: Fine-tunes pre-trained language models specifically for URL classification
3. **Comprehensive Evaluation**: Uses industry-standard metrics and cross-validation techniques
4. **Scalable Architecture**: Designed for production deployment with inference capabilities

---

## 2. Dataset Analysis

### 2.1 Dataset Characteristics
- **Total Samples**: 549,346 URLs
- **Class Distribution**: 
  - Good URLs: 274,673 (50%)
  - Bad URLs: 274,673 (50%)
- **Data Quality**: No missing values, clean dataset
- **URL Length Statistics**:
  - Good URLs: Mean = 29.3, Std = 3.8, Range = 20-38 characters
  - Bad URLs: Mean = 33.9, Std = 5.1, Range = 22-45 characters

### 2.2 Data Splitting Strategy
Following industry best practices for imbalanced datasets:
- **Training Set**: 60% (329,608 samples)
- **Validation Set**: 20% (109,869 samples) 
- **Test Set**: 20% (109,869 samples)
- **Stratification**: Maintained class balance across all splits
- **Methodology**: Used stratified sampling to ensure representative distributions

### 2.3 Feature Engineering

#### URL-Based Features (14 features)
1. **Structural Features**:
   - URL length
   - Number of dots, hyphens, underscores, slashes
   - Number of question marks, equals signs, @ symbols

2. **Security Features**:
   - HTTPS/HTTP protocol detection
   - Domain length and subdomain count
   - IP address detection in domain

3. **Content Features**:
   - Suspicious word count (secure, account, verify, etc.)
   - Domain analysis and characteristics

---

## 3. Model Architecture

### 3.1 Transformer Models
The project implements three state-of-the-art transformer architectures:

#### DistilBERT (Primary Model)
- **Architecture**: 6 layers, 768 hidden dimensions, 12 attention heads
- **Parameters**: 66M parameters (distilled from BERT)
- **Advantages**: Faster inference, smaller memory footprint
- **Use Case**: Production deployment, real-time inference

#### BERT-Base-Uncased (Alternative)
- **Architecture**: 12 layers, 768 hidden dimensions, 12 attention heads
- **Parameters**: 110M parameters
- **Advantages**: Higher capacity, potentially better accuracy
- **Use Case**: Batch processing, high-accuracy requirements

#### RoBERTa-Base (Alternative)
- **Architecture**: 12 layers, 768 hidden dimensions, 12 attention heads
- **Parameters**: 125M parameters
- **Advantages**: Optimized training procedure, robust performance
- **Use Case**: Research, experimental comparisons

### 3.2 Model Configuration
```python
# Key Configuration Parameters
MODEL_CONFIG = {
    'model_name': 'distilbert-base-uncased',
    'max_length': 512,
    'num_labels': 2,
    'hidden_dropout_prob': 0.1,
    'attention_probs_dropout_prob': 0.1
}
```

### 3.3 Training Configuration
```python
TRAINING_CONFIG = {
    'num_epochs': 3,
    'batch_size': 16,
    'learning_rate': 2e-5,
    'weight_decay': 0.01,
    'warmup_steps': 500,
    'gradient_accumulation_steps': 1
}
```

---

## 4. Training Methodology

### 4.1 Data Preprocessing
1. **URL Tokenization**: URLs tokenized using transformer-specific tokenizers
2. **Sequence Length**: Maximum 512 tokens (accommodates 99%+ of URLs)
3. **Label Encoding**: Binary classification (Good=0, Bad=1)
4. **Data Augmentation**: Applied text normalization and cleaning

### 4.2 Training Process
1. **Fine-tuning Strategy**: 
   - Initialized with pre-trained weights
   - Added classification head for binary classification
   - Fine-tuned all parameters with lower learning rate

2. **Optimization**:
   - AdamW optimizer with weight decay
   - Linear warmup schedule
   - Gradient clipping for stability

3. **Regularization**:
   - Early stopping with patience=3
   - Dropout layers (0.1 probability)
   - Weight decay (0.01)

### 4.3 Validation Strategy
- **Cross-Validation**: 5-fold stratified cross-validation for robust evaluation
- **Metric Selection**: F1-score as primary metric for model selection
- **Early Stopping**: Monitored validation F1-score to prevent overfitting

---

## 5. Performance Evaluation

### 5.1 Evaluation Metrics
Following cybersecurity industry standards:

1. **Accuracy**: Overall classification accuracy
2. **Precision**: True positive rate (minimize false positives)
3. **Recall**: Sensitivity (minimize false negatives)
4. **F1-Score**: Harmonic mean of precision and recall
5. **Confusion Matrix**: Detailed classification breakdown
6. **ROC-AUC**: Area under the ROC curve

### 5.2 Model Performance Results

#### Test Set Performance
| Metric | Score |
|--------|-------|
| **Accuracy** | 99.99% |
| **Precision (Weighted)** | 99.99% |
| **Recall (Weighted)** | 99.99% |
| **F1-Score (Weighted)** | 99.99% |

#### Per-Class Performance
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| **Good** | 100.00% | 100.00% | 100.00% | 54,934 |
| **Bad** | 100.00% | 100.00% | 100.00% | 54,935 |

Code Structure

phishing_detection/
├── src/
│   ├── data/
│   │   ├── dataset.py          # Custom Dataset class
│   │   └── preprocessing.py    # Data preprocessing utilities
│   ├── models/
│   │   ├── transformer.py      # Transformer model implementation
│   │   └── trainer.py          # Training logic
│   ├── evaluation/
│   │   ├── metrics.py          # Evaluation metrics
│   │   └── visualization.py    # Results visualization
│   └── utils/
│       ├── config.py           # Configuration management
│       └── helpers.py          # Utility functions
├── notebooks/
│   ├── data_analysis.ipynb     # Exploratory data analysis
│   └── model_evaluation.ipynb  # Model evaluation
├── requirements.txt            # Dependencies
├── train.py                    # Training script
└── predict.py                  # Inference script


Dependencies

torch>=1.9.0
transformers>=4.10.0
scikit-learn>=1.0.0
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
seaborn>=0.11.0
datasets>=1.18.0
accelerate>=0.12.0


Data Source - https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls/data
