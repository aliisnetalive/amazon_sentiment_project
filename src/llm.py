import os
from groq import Groq

class LLMExplainer:
    def __init__(self, api_key):
        # Initialize Groq client
        self.client = Groq(api_key=api_key)
        
    def get_explanation(self, text, label, confidence):
        sentiment = "Positive" if label == 1 else "Negative"
        
        prompt = f"""Explain why the following review is classified as {sentiment} using simple reasoning: 
        Review: {text} 
        Prediction: {sentiment} 
        Confidence: {confidence:.2f}"""

        chat_completion = self.client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a helpful data science assistant. Explain the sentiment classification simply and concisely."},
                {"role": "user", "content": prompt}
            ],
            model="llama-3.3-70b-versatile", 
            temperature=0.3,
            max_tokens=150
        )
        return chat_completion.choices[0].message.content