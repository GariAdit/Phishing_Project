# Create a comprehensive phishing detection implementation

import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

# Generate synthetic URL patterns for demonstration (matching user's dataset description)
def generate_sample_urls():
    """Generate sample URLs that represent phishing and legitimate patterns"""
    
    # Legitimate URL patterns
    legit_domains = ['google.com', 'microsoft.com', 'amazon.com', 'facebook.com', 'twitter.com',
                     'linkedin.com', 'github.com', 'stackoverflow.com', 'wikipedia.org', 'reddit.com',
                     'netflix.com', 'spotify.com', 'paypal.com', 'ebay.com', 'apple.com']
    
    # Phishing URL patterns (common characteristics)
    phish_patterns = [
        'secure-{}login.com',
        '{}-verification.net',
        'update-{}.org',
        '{}-security-alert.com',
        'confirm-{}.info',
        '{}-account-suspended.net',
        'verify-{}.biz',
        '{}-locked-account.co',
        'urgent-{}.tk',
        '{}-action-required.ml'
    ]
    
    # Generate legitimate URLs
    legit_urls = []
    for _ in range(27473):  # Approximately 50% of 549,346 / 10 for demo
        domain = random.choice(legit_domains)
        path = random.choice(['', '/home', '/about', '/contact', '/services', '/products'])
        url = f"https://www.{domain}{path}"
        legit_urls.append((url, 'Good'))
    
    # Generate phishing URLs  
    phish_urls = []
    for _ in range(27473):  # Approximately 50% of 549,346 / 10 for demo
        base_domain = random.choice(['paypal', 'amazon', 'google', 'microsoft', 'apple'])
        pattern = random.choice(phish_patterns).format(base_domain)
        url = f"http://{pattern}" + random.choice(['', '/login', '/verify', '/update'])
        phish_urls.append((url, 'Bad'))
    
    # Combine and shuffle
    all_urls = legit_urls + phish_urls
    random.shuffle(all_urls)
    
    return all_urls

print("Generating sample dataset for demonstration...")
sample_data = generate_sample_urls()

# Create DataFrame
df = pd.DataFrame(sample_data, columns=['URL', 'Label'])
print(f"Sample dataset created with {len(df)} rows")
print("\nDataset shape:", df.shape)
print("\nClass distribution:")
print(df['Label'].value_counts())
print("\nFirst few rows:")
print(df.head(10))

# Save sample dataset
df.to_csv('sample_phishing_data.csv', index=False)
print("\nSample dataset saved as 'sample_phishing_data.csv'")