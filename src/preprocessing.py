import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import bz2
import os

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')

class DataPreprocessor:
    def __init__(self, sample_size=None):
        self.sample_size = sample_size
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def load_fasttext_data(self, file_path):
        """Loads FastText formatted Amazon reviews (__label__1, __label__2)"""
        labels, texts = [], []
        # Check if bz2 or uncompressed txt
        open_func = bz2.open if file_path.endswith('.bz2') else open
        mode = 'rt' if file_path.endswith('.bz2') else 'r'
        
        with open_func(file_path, mode, encoding='utf-8') as f:
            for i, line in enumerate(f):
                if self.sample_size and i >= self.sample_size:
                    break
                # Split label and text
                parts = line.split(' ', 1)
                if len(parts) == 2:
                    label = 1 if parts[0] == '__label__2' else 0 # 1: Positive, 0: Negative
                    labels.append(label)
                    texts.append(parts[1].strip())
                    
        return pd.DataFrame({'text': texts, 'label': labels})

    def clean_text(self, text):
        """Phase 2: Cleaning Pipeline"""
        # Lowercase
        text = str(text).lower()
        # Remove URLs and HTML
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'<.*?>', '', text)
        # Remove punctuation & digits
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\d+', '', text)
        # Tokenize, remove stopwords, lemmatize
        tokens = nltk.word_tokenize(text)
        cleaned_tokens = [self.lemmatizer.lemmatize(word) for word in tokens if word not in self.stop_words]
        return ' '.join(cleaned_tokens)

    def preprocess_pipeline(self, df):
        print("Cleaning text data...")
        df['cleaned_text'] = df['text'].apply(self.clean_text)
        df.dropna(subset=['cleaned_text'], inplace=True)
        return df