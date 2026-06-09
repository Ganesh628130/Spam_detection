import pandas as pd
import pickle

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression

print("Loading dataset...")

# Load dataset
df = pd.read_csv("train.csv", encoding="latin-1")

print("\nColumns found:")
print(df.columns.tolist())

# Handle SMS Spam Collection dataset
if 'v1' in df.columns and 'v2' in df.columns:
    df = df[['v1', 'v2']]
    df.columns = ['label', 'sms']

elif 'label' in df.columns and 'sms' in df.columns:
    df = df[['label', 'sms']]

else:
    raise Exception(
        f"Could not find required columns. Found: {df.columns.tolist()}"
    )

# Remove missing values
df = df.dropna(subset=['label', 'sms'])

# Clean labels
df['label'] = (
    df['label']
    .astype(str)
    .str.strip()
    .str.lower()
)

# Convert labels to numbers
df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

# Remove invalid rows
df = df.dropna(subset=['label'])

# Convert label to integer
df['label'] = df['label'].astype(int)

print("\nLabel Distribution:")
print(df['label'].value_counts())

# Check both classes exist
if len(df['label'].unique()) < 2:
    raise Exception(
        "Dataset contains only one class. Need both ham and spam."
    )

# Features and target
X = df['sms'].astype(str)
y = df['label']

print(f"\nSuccessfully loaded {len(df)} messages")
print("Starting model training...")

# Create NLP pipeline
pipeline = Pipeline([
    ('vect', CountVectorizer()),
    ('tfidf', TfidfTransformer()),
    ('clf', LogisticRegression(max_iter=1000))
])

# Train model
pipeline.fit(X, y)

# Save model
with open("spam_model.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("\nModel trained successfully!")
print("Saved as spam_model.pkl")