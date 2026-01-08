from predict import load_artifacts, predict_emotion

def test_paragraph():
    model, vectorizer = load_artifacts()
    
    # Test with a long paragraph (mixed but mostly JOY/GRATITUDE)
    paragraph = """
    I cannot express how grateful I am for this opportunity. 
    It has been a long journey, full of ups and downs, but finally achieving this milestone feels absolutely incredible. 
    I want to thank everyone who supported me. The sun is shining brighter today!
    """
    
    print("Testing Paragraph Analysis:\n")
    print(f"Input: {paragraph.strip()}\n")
    
    emotion, confs = predict_emotion(paragraph, model, vectorizer)
    
    print(f"Predicted Dominant Emotion: {emotion.upper()}")
    print(f"Confidence: {confs[emotion]:.2%}")
    
    print("\nFull Breakdown:")
    for e, s in sorted(confs.items(), key=lambda x: x[1], reverse=True):
        print(f"{e}: {s:.2%}")

if __name__ == "__main__":
    test_paragraph()
