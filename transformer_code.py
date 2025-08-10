# Create the complete transformer-based phishing detection implementation
# This is the production-ready code that would work with proper PyTorch/Transformers installation

transformer_code = '''
"""
Phishing URL Detection using Transformer Models
==============================================================
A comprehensive implementation for fine-tuning transformer models 
(BERT, DistilBERT, RoBERTa) for phishing URL detection.

Author: AI Research Assistant
Date: August 2025
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback,
    pipeline
)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import pandas as pd
import numpy as np
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class PhishingDataset(Dataset):
    """Custom Dataset class for phishing URL detection"""
    
    def __init__(self, urls, labels, tokenizer, max_length=512):
        self.urls = urls
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.urls)
    
    def __getitem__(self, idx):
        url = str(self.urls[idx])
        label = self.labels[idx]
        
        # Tokenize the URL
        encoding = self.tokenizer(
            url,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class PhishingDetector:
    """Main class for phishing URL detection using transformers"""
    
    def __init__(self, model_name='distilbert-base-uncased', max_length=512):
        self.model_name = model_name
        self.max_length = max_length
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=2,
            output_attentions=False,
            output_hidden_states=False
        )
        
        self.label_encoder = LabelEncoder()
        self.training_history = {}
        
        print(f"Initialized PhishingDetector with {model_name}")
        print(f"Device: {self.device}")
        print(f"Max sequence length: {max_length}")
    
    def load_and_preprocess_data(self, csv_file):
        """Load and preprocess the dataset"""
        print("Loading dataset...")
        
        # Load data
        df = pd.read_csv(csv_file)
        print(f"Loaded {len(df)} samples")
        
        # Basic statistics
        print(f"\\nDataset Statistics:")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"\\nClass distribution:")
        print(df['Label'].value_counts())
        
        # Check for missing values
        print(f"\\nMissing values: {df.isnull().sum().sum()}")
        
        # URL length analysis
        df['url_length'] = df['URL'].str.len()
        print(f"\\nURL length statistics:")
        print(f"Mean: {df['url_length'].mean():.1f}")
        print(f"Min: {df['url_length'].min()}")
        print(f"Max: {df['url_length'].max()}")
        print(f"Std: {df['url_length'].std():.1f}")
        
        # Encode labels
        self.label_encoder.fit(df['Label'])
        df['encoded_label'] = self.label_encoder.transform(df['Label'])
        
        print(f"\\nLabel encoding: {dict(zip(self.label_encoder.classes_, self.label_encoder.transform(self.label_encoder.classes_)))}")
        
        return df
    
    def create_data_splits(self, df, test_size=0.2, val_size=0.25, random_state=42):
        """Create stratified train/validation/test splits"""
        print(f"\\nCreating data splits...")
        
        # First split: separate test set
        X = df['URL'].values
        y = df['encoded_label'].values
        
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Second split: separate train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=random_state, stratify=y_temp
        )
        
        print(f"Train set: {len(X_train)} samples ({len(X_train)/len(df)*100:.1f}%)")
        print(f"Validation set: {len(X_val)} samples ({len(X_val)/len(df)*100:.1f}%)")
        print(f"Test set: {len(X_test)} samples ({len(X_test)/len(df)*100:.1f}%)")
        
        # Check stratification
        for name, y_split in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
            unique, counts = np.unique(y_split, return_counts=True)
            percentages = counts / len(y_split) * 100
            print(f"{name}: {dict(zip(self.label_encoder.inverse_transform(unique), percentages.round(1)))}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def create_datasets(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """Create PyTorch datasets"""
        train_dataset = PhishingDataset(X_train, y_train, self.tokenizer, self.max_length)
        val_dataset = PhishingDataset(X_val, y_val, self.tokenizer, self.max_length)
        test_dataset = PhishingDataset(X_test, y_test, self.tokenizer, self.max_length)
        
        return train_dataset, val_dataset, test_dataset
    
    def compute_metrics(self, eval_pred):
        """Compute metrics for evaluation"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average='weighted'
        )
        accuracy = accuracy_score(labels, predictions)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def train(self, train_dataset, val_dataset, output_dir='./results', 
              num_epochs=3, batch_size=16, learning_rate=2e-5,
              weight_decay=0.01, warmup_steps=500):
        """Train the model"""
        
        print(f"\\nStarting training...")
        print(f"Model: {self.model_name}")
        print(f"Epochs: {num_epochs}")
        print(f"Batch size: {batch_size}")
        print(f"Learning rate: {learning_rate}")
        
        # Define training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=warmup_steps,
            weight_decay=weight_decay,
            learning_rate=learning_rate,
            logging_dir='./logs',
            logging_steps=100,
            evaluation_strategy="steps",
            eval_steps=500,
            save_strategy="steps",
            save_steps=500,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            report_to=None  # Disable wandb/tensorboard logging
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self.compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )
        
        # Train the model
        train_result = trainer.train()
        
        # Save the model
        trainer.save_model()
        
        # Store training history
        self.training_history = trainer.state.log_history
        
        print(f"Training completed!")
        print(f"Best model saved to: {output_dir}")
        
        return trainer, train_result
    
    def evaluate(self, trainer, test_dataset):
        """Evaluate the model on test set"""
        print(f"\\nEvaluating model on test set...")
        
        # Get predictions
        predictions = trainer.predict(test_dataset)
        y_pred = np.argmax(predictions.predictions, axis=1)
        y_true = predictions.label_ids
        
        # Calculate detailed metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None
        )
        accuracy = accuracy_score(y_true, y_pred)
        
        # Create results dictionary
        results = {
            'accuracy': accuracy,
            'precision_macro': precision_recall_fscore_support(y_true, y_pred, average='macro')[0],
            'recall_macro': precision_recall_fscore_support(y_true, y_pred, average='macro')[1],
            'f1_macro': precision_recall_fscore_support(y_true, y_pred, average='macro')[2],
            'precision_weighted': precision_recall_fscore_support(y_true, y_pred, average='weighted')[0],
            'recall_weighted': precision_recall_fscore_support(y_true, y_pred, average='weighted')[1],
            'f1_weighted': precision_recall_fscore_support(y_true, y_pred, average='weighted')[2],
            'per_class_precision': precision.tolist(),
            'per_class_recall': recall.tolist(),
            'per_class_f1': f1.tolist(),
            'support': support.tolist()
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        print(f"Test Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision (weighted): {results['precision_weighted']:.4f}")
        print(f"Recall (weighted): {results['recall_weighted']:.4f}")
        print(f"F1-score (weighted): {results['f1_weighted']:.4f}")
        
        print(f"\\nPer-class results:")
        for i, class_name in enumerate(self.label_encoder.classes_):
            print(f"{class_name}: P={precision[i]:.4f}, R={recall[i]:.4f}, F1={f1[i]:.4f}, Support={support[i]}")
        
        print(f"\\nConfusion Matrix:")
        print(cm)
        
        return results, cm, y_true, y_pred
    
    def predict(self, urls, model_path='./results'):
        """Make predictions on new URLs"""
        # Load the trained model
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Create pipeline
        classifier = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            device=0 if torch.cuda.is_available() else -1
        )
        
        # Make predictions
        predictions = []
        for url in urls:
            result = classifier(url)
            predictions.append({
                'url': url,
                'label': result[0]['label'],
                'confidence': result[0]['score']
            })
        
        return predictions
    
    def save_results(self, results, cm, y_true, y_pred, test_urls, output_file='training_results.json'):
        """Save comprehensive training and evaluation results"""
        
        # Create comprehensive results
        final_results = {
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'model_name': self.model_name,
                'max_length': self.max_length,
                'device': str(self.device),
                'label_mapping': dict(zip(
                    self.label_encoder.classes_,
                    self.label_encoder.transform(self.label_encoder.classes_).tolist()
                ))
            },
            'model_performance': results,
            'confusion_matrix': cm.tolist(),
            'training_history': self.training_history if hasattr(self, 'training_history') else None,
            'predictions': [
                {
                    'url': url,
                    'true_label': self.label_encoder.inverse_transform([y_true[i]])[0],
                    'predicted_label': self.label_encoder.inverse_transform([y_pred[i]])[0],
                    'correct': bool(y_true[i] == y_pred[i])
                }
                for i, url in enumerate(test_urls)
            ]
        }
        
        # Save to file
        with open(output_file, 'w') as f:
            json.dump(final_results, f, indent=2)
        
        print(f"Results saved to: {output_file}")

def main():
    """Main function to run the complete pipeline"""
    
    # Configuration
    CONFIG = {
        'model_name': 'distilbert-base-uncased',  # Options: 'bert-base-uncased', 'roberta-base'
        'max_length': 512,
        'test_size': 0.2,
        'val_size': 0.25,
        'num_epochs': 3,
        'batch_size': 16,
        'learning_rate': 2e-5,
        'random_state': 42
    }
    
    print("="*70)
    print("PHISHING URL DETECTION USING TRANSFORMERS")
    print("="*70)
    
    # Initialize detector
    detector = PhishingDetector(
        model_name=CONFIG['model_name'],
        max_length=CONFIG['max_length']
    )
    
    # Load and preprocess data
    df = detector.load_and_preprocess_data('data.csv')  # User's dataset
    
    # Create data splits
    X_train, X_val, X_test, y_train, y_val, y_test = detector.create_data_splits(
        df, 
        test_size=CONFIG['test_size'],
        val_size=CONFIG['val_size'],
        random_state=CONFIG['random_state']
    )
    
    # Create datasets
    train_dataset, val_dataset, test_dataset = detector.create_datasets(
        X_train, X_val, X_test, y_train, y_val, y_test
    )
    
    # Train the model
    trainer, train_result = detector.train(
        train_dataset,
        val_dataset,
        num_epochs=CONFIG['num_epochs'],
        batch_size=CONFIG['batch_size'],
        learning_rate=CONFIG['learning_rate']
    )
    
    # Evaluate the model
    results, cm, y_true, y_pred = detector.evaluate(trainer, test_dataset)
    
    # Save results
    detector.save_results(results, cm, y_true, y_pred, X_test)
    
    print("\\n" + "="*70)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    # Example of making predictions on new URLs
    print("\\nExample predictions:")
    sample_urls = [
        "https://www.google.com",
        "http://secure-paypal-verification.suspicious-domain.com/login"
    ]
    
    predictions = detector.predict(sample_urls)
    for pred in predictions:
        print(f"URL: {pred['url']}")
        print(f"Prediction: {pred['label']} (confidence: {pred['confidence']:.4f})")
        print()

if __name__ == "__main__":
    main()
'''

# Save the transformer implementation
with open('phishing_detection_transformer.py', 'w') as f:
    f.write(transformer_code)

print("✅ Complete transformer implementation saved to 'phishing_detection_transformer.py'")
print("\nThis file contains:")
print("• Full transformer model implementation (BERT/DistilBERT/RoBERTa)")
print("• Custom Dataset class for URL processing")
print("• Comprehensive training and evaluation pipeline")
print("• Industry-standard metrics and evaluation")
print("• Stratified splitting for balanced datasets")
print("• Model saving and prediction functionality")
print("• Complete documentation and comments")