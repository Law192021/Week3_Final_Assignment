from transformers import pipeline
classifier = pipeline("sentiment-analysis")
sentences = [
    "I love this product",
    "This service is very bad",
    "The experience was amazing"
]
results = classifier(sentences)
for result in results:
    print(result)