from transformers import pipeline
ner = pipeline("ner", aggregation_strategy="simple")
sentences = [
    "Elon Musk works at Tesla",
    "Google is located in California",
    "Apple was founded by Steve Jobs"
]
for sentence in sentences:
    print(ner(sentence))