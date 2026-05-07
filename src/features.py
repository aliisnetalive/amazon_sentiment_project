import pandas as pd
import string
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import numpy as np

class FeatureEngineer:
    def __init__(self, max_features=5000):
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features)
        
        self.model_name = "sentence-transformers/all-MiniLM-L6-v2"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def generate_meta_features(self, df):
        df['word_count'] = df['text'].apply(lambda x: len(str(x).split()))
        df['char_count'] = df['text'].apply(lambda x: len(str(x)))
        df['punct_count'] = df['text'].apply(lambda x: len([c for c in str(x) if c in string.punctuation]))
        return df

    def fit_transform_tfidf(self, texts):
        return self.tfidf.fit_transform(texts)

    def transform_tfidf(self, texts):
        return self.tfidf.transform(texts)

    def get_bert_embeddings(self, texts, batch_size=32):
        """Generates dense 384-dimensional semantic representations using BERT"""
        self.model.eval()
        embeddings = []
        
        if isinstance(texts, pd.Series):
            texts = texts.tolist()
            
        with torch.no_grad():
            for i in tqdm(range(0, len(texts), batch_size), desc="Extracting BERT Embeddings"):
                batch_texts = texts[i:i+batch_size]
                
                encoded_input = self.tokenizer(
                    batch_texts, padding=True, truncation=True, return_tensors='pt', max_length=128
                ).to(self.device)
                
                model_output = self.model(**encoded_input)
                
                attention_mask = encoded_input['attention_mask']
                token_embeddings = model_output[0]
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                
                sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                batch_embeddings = (sum_embeddings / sum_mask).cpu().numpy()
                
                embeddings.extend(batch_embeddings)
                
        return np.array(embeddings)