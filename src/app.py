import streamlit as st
import pickle
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add current directory to path so we can import preprocessing
sys.path.append(os.path.dirname(__file__))
from preprocessing import preprocess_text

# Define paths
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'model.pkl')
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'vectorizer.pkl')

# Load artifacts
@st.cache_resource
def load_artifacts():
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(VECTORIZER_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        st.error("Model artifacts not found. Please run `src/train.py` first.")
        return None, None

model, vectorizer = load_artifacts()

# App UI
st.title("AI-Powered Emotion Detector 🎭")
st.markdown("Enter a sentence below to analyze its emotional tone.")

# Input
user_input = st.text_area("Type your text here:", height=100, placeholder="e.g., I am so excited about this project!")

if st.button("Analyze Emotion"):
    if user_input and model and vectorizer:
        # Prediction
        processed_text = preprocess_text(user_input)
        vectorized_text = vectorizer.transform([processed_text])
        prediction = model.predict(vectorized_text)[0]
        probas = model.predict_proba(vectorized_text)[0]
        classes = model.classes_
        
        # Display Result
        st.success(f"### Predicted Emotion: **{prediction.upper()}**")
        
        # Visualization
        st.subheader("Confidence Scores")
        proba_df = pd.DataFrame({'Emotion': classes, 'Confidence': probas})
        proba_df = proba_df.sort_values(by='Confidence', ascending=False)
        
        # Custom Color Palette for Emotions
        emotion_colors = {
            'joy': '#FFD700',      # Gold
            'sadness': '#87CEEB',  # Sky Blue
            'anger': '#FF6B6B',    # Pastel Red
            'fear': '#957DAD',     # Pastel Purple
            'surprise': '#FFA07A', # Light Salmon
            'neutral': '#D3D3D3'   # Light Grey
        }
        palette = [emotion_colors.get(emo, '#808080') for emo in proba_df['Emotion']]

        # Styled Bar Chart with Black Background (Normal)
        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('black')
        ax.set_facecolor('black')
        
        # Data for plotting
        y_pos = range(len(proba_df))
        performance = proba_df['Confidence']
        emotions = proba_df['Emotion']
        colors = [emotion_colors.get(e, '#808080') for e in emotions]
        
        # Draw Main Bars (Bright & Colorful)
        bars = ax.barh(y_pos, performance, height=0.6, color=colors, align='center', alpha=1.0)
        
        # Remove axes borders
        sns.despine(left=True, bottom=True)
        
        # Add Percentage Labels
        for i, (v, c) in enumerate(zip(performance, colors)):
            # Label position
            ax.text(v + 0.01, i, f"{v:.1%}", color=c, fontweight='bold', va='center', fontsize=12)
            # Emotion Label inside the bar (if wide enough) or left
            ax.text(0.01, i, emotions.iloc[i].upper(), color='black', fontweight='bold', va='center', fontsize=10, alpha=0.7)

        # Formatting
        ax.set_yticks([]) # Hide default y-axis labels
        ax.set_xticks([]) # Hide x-axis numbers
        ax.set_xlim(0, 1.15) # Leave space for labels
        ax.invert_yaxis()  # Best emotion on top
        
        st.pyplot(fig)
        
    elif not user_input:
        st.warning("Please enter some text.")
    else:
        st.error("Model not loaded.")

st.markdown("---")
st.markdown("Developed with ❤️ using Python & Scikit-Learn")
