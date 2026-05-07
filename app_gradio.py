import gradio as gr
import joblib
import pandas as pd
import sys
import os
import numpy as np
import math

# Dynamically resolve paths so it runs perfectly from any terminal
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from src.preprocessing import DataPreprocessor
from src.features import FeatureEngineer
from src.llm import LLMExplainer

# Load API Key from environment variable (set GROQ_API_KEY in your .env or shell)
# Example: export GROQ_API_KEY="your-api-key-here"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

print("Loading The Pipeline and The UI...")

# ---------------------------------------------------------
# LOAD MODELS & PIPELINES
# IMPORTANT: If your files have timestamps (e.g., best_sentiment_model_0.92acc_20260503.pkl),
# you must rename them to these exact names, or update the paths below to match!
# ---------------------------------------------------------
model_path = os.path.join(current_dir, 'models', 'best_sentiment_model.pkl')
fe_path = os.path.join(current_dir, 'models', 'feature_engineer_20260503_1714.pkl')

preprocessor = DataPreprocessor()
llm = LLMExplainer(api_key=GROQ_API_KEY)

# Load the trained ML model AND the fitted Feature Engineer!
model_ml = joblib.load(model_path)
feature_engineer = joblib.load(fe_path) 

sample_reviews = pd.DataFrame({
    'text': [
        "Great product, loved it! Highly recommend.", 
        "Terrible, broke on day one. A complete waste of money.", 
        "Okay, but shipping was really slow and customer service ignored me."
    ],
    'label': [1, 0, 0]
})

def predict_sentiment(review_text):
    # 1. Fast Path: Clean text and extract BOTH feature types
    cleaned = preprocessor.clean_text(review_text)
    texts = [cleaned]
    
    # Extract 384 BERT features
    bert_feats = feature_engineer.get_bert_embeddings(texts)
    # Extract 1000 TF-IDF features (using transform, NOT fit_transform)
    tfidf_feats = feature_engineer.transform_tfidf(texts).toarray()
    
    # Combine horizontally (TF-IDF first, BERT second) -> 1384 features
    combined_feats = np.hstack((tfidf_feats, bert_feats))
    
    # Predict using the loaded ML model
    prediction = model_ml.predict(combined_feats)[0]
    
    # Safely calculate confidence whether it's Logistic Regression, SVM, or Random Forest
    if hasattr(model_ml, "predict_proba"):
        prob = model_ml.predict_proba(combined_feats)[0]
        confidence = prob[1] if prediction == 1 else prob[0]
    elif hasattr(model_ml, "decision_function"):
        conf_score = model_ml.decision_function(combined_feats)[0]
        prob = 1 / (1 + math.exp(-conf_score)) # Sigmoid to convert to percentage
        confidence = prob if prediction == 1 else (1 - prob)
    else:
        confidence = 1.0 # Fallback
    
    # 2. THE ROUTER: Check the Confidence Threshold
    if confidence >= 0.97:
        # ML Model is highly confident. Trust it and save API compute!
        sentiment = "Positive" if prediction == 1 else "Negative"
        router_status = f"Fast Path (ML Pipeline) - Confidence: {confidence*100:.1f}%\nStatus: Trusted."
        explanation = llm.get_explanation(review_text, prediction, confidence)
        final_pred_num = prediction
        
    else:
        # ML Model is confused. Route to the Cloud LLM!
        router_status = f"Deep Path (LLM Override)\nStatus: ML Model was only {confidence*100:.1f}% confident. Escalated to LLM."
        
        # Ask the LLM to make the actual prediction, not just explain it
        prompt = f"Analyze the sentiment of this review. Is it Positive or Negative? It might be sarcastic. Review: '{review_text}'.\nFirst state the sentiment strictly as 'Positive' or 'Negative', then explain why."
        
        chat_completion = llm.client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are an expert sentiment analyzer. Reply strictly with 'Positive' or 'Negative' on the first line, followed by your explanation."},
                {"role": "user", "content": prompt}
            ],
            model="llama-3.1-8b-instant",
            temperature=0.1,
            max_tokens=150
        )
        
        llm_response = chat_completion.choices[0].message.content
        
        # Parse the LLM's response
        lines = llm_response.strip().split('\n')
        llm_sentiment = lines[0].replace("*", "").strip()
        
        if "Positive" in llm_sentiment:
            sentiment = "Positive (LLM Override)"
            final_pred_num = 1
        else:
            sentiment = "Negative (LLM Override)"
            final_pred_num = 0
            
        explanation = "\n".join(lines[1:]).strip()
        if not explanation:
            explanation = llm_response
            
    # 3. Similar Reviews based on the FINAL decision
    similar = sample_reviews[sample_reviews['label'] == final_pred_num]['text'].head(2).tolist()
    similar_text = "\n\n---\n\n".join(similar)
    
    return sentiment, router_status, explanation, similar_text


# ---------------------------------------------------------
# CUSTOM THEME APPLICATION
# ---------------------------------------------------------
custom_theme = gr.themes.Soft().set(
    body_background_fill="#F7F5F0",
    body_text_color="#1B2A3C",
    block_background_fill="#FFFFFF",
    block_title_text_color="#1B2A3C",
    block_label_text_color="#1B2A3C",
    button_primary_background_fill="#C78D3A",
    button_primary_background_fill_hover="#B07B30",  # Slightly darker on hover
    button_primary_text_color="#FFFFFF",
    border_color_primary="#1B2A3C",
    input_background_fill="#FFFFFF"
)

# Build the UI
with gr.Blocks(theme=custom_theme) as demo:
    # Main Title and Subtitle
    gr.Markdown(f"<h1 style='color: #1B2A3C;'>Amazon Review Sentiment Analyzer</h1>")
    gr.Markdown(f"<p style='color: #1B2A3C;'>Imagine you own a store with millions of suggestion box notes. Reading them all would take lifetimes. Our goal is to build an artificial brain that reads a note and instantly tells you if the customer is happy or angry.</p>")
    
    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(lines=5, label="Input Review", placeholder="Type an Amazon review here...")
            submit_btn = gr.Button("Analyze Sentiment", variant="primary")
        
        with gr.Column():
            out_label = gr.Textbox(label="Final Prediction")
            out_conf = gr.Textbox(label="Confidence Score & Routing Status")
            out_explain = gr.Textbox(lines=4, label="Cloud LLM Reasoning")
            out_similar = gr.Textbox(lines=3, label="Similar Reviews from Dataset")

    # Connect the button to the function
    submit_btn.click(
        fn=predict_sentiment, 
        inputs=input_text, 
        outputs=[out_label, out_conf, out_explain, out_similar]
    )

if __name__ == "__main__":
    demo.launch(share=True)