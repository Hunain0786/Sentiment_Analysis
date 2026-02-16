import torch
from model import tokenizer, llm

model = llm
sentiment_map = {0: "Negative", 1: "Positive", 2: "Irrelevant", 3: "Neutral"}

def predict_sentiment(text):
    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt"
    )
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        prediction = torch.argmax(logits, dim=1).item()
    
    return sentiment_map[prediction]

def main():
    print("Sentiment Analysis Model")
    print("=" * 50)
    
    while True:
        text = input("\nEnter text to analyze (or 'quit' to exit): ")
        
        if text.lower() == 'quit':
            print("Exiting...")
            break
        
        if not text.strip():
            print("Please enter valid text.")
            continue
        
        sentiment = predict_sentiment(text)
        print(f"Sentiment: {sentiment}")

if __name__ == "__main__":
    main()
