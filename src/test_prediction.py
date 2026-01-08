from predict import load_artifacts, predict_emotion

def test():
    print("Loading model...")
    model, vectorizer = load_artifacts()
    
    if not model:
        print("Failed to load model.")
        return

    test_cases = [
        ("I am happy", "joy"),
        ("I am sad", "sadness"),
        ("I am angry", "anger"),
        ("I am afraid", "fear"),
        ("This is a surprise", "surprise")
    ]
    
    print("\nRunning Tests:")
    for text, expected in test_cases:
        emotion, confs = predict_emotion(text, model, vectorizer)
        print(f"Input: '{text}'")
        print(f"Predicted: {emotion.upper()} (Expected: {expected.upper()})")
        print(f"Confidence: {confs[emotion]:.2%}")
        print("-" * 30)

if __name__ == "__main__":
    test()
