from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
sentences = [
    "I love machine learning",
    "Transformers are useful for NLP"
]
tokens = tokenizer(sentences, padding=True, truncation=True)
print("Tokens:")
for ids in tokens["input_ids"]:
    print(tokenizer.convert_ids_to_tokens(ids))
print("Input IDs:")
print(tokens["input_ids"])
print("Attention Mask:")
print(tokens["attention_mask"])
