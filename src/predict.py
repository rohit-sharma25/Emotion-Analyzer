import pickle
import os
import sys
from preprocessing import preprocess_text

# Define paths
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'model.pkl')
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'vectorizer.pkl')

def load_artifacts():
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(VECTORIZER_PATH, 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        print("Error: Model or vectorizer not found. Please run src/train.py first.")
        return None, None

def predict_emotion(text, model, vectorizer):
    processed_text = preprocess_text(text)
    vectorized_text = vectorizer.transform([processed_text])
    
    emotion = model.predict(vectorized_text)[0]
    confidence_probs = model.predict_proba(vectorized_text)[0]
    classes = model.classes_
    
    # Create a dictionary of emotion probabilities
    confidence_scores = {cls: prob for cls, prob in zip(classes, confidence_probs)}
    
    return emotion, confidence_scores

if __name__ == "__main__":
    model, vectorizer = load_artifacts()
    
    if model and vectorizer:
        print("Emotion Detector Ready! (Type 'quit' to exit)")
        print("-" * 50)
        
        while True:
            try:
                user_input = input("Enter text: ")
                if user_input.lower() in ['quit', 'exit']:
                    break
                
                if not user_input.strip():
                    continue

                emotion, confidences = predict_emotion(user_input, model, vectorizer)
                
                print(f"\nPredicted Emotion: {emotion.upper()}")
                print(f"Confidence: {confidences[emotion]:.2%}")
                print("\nAll Confidences:")
                for emo, score in sorted(confidences.items(), key=lambda x: x[1], reverse=True):
                    print(f"- {emo}: {score:.2%}")
                print("-" * 50)
            except KeyboardInterrupt:
                break
        print("\nGoodbye!")
