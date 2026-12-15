import pandas as pd
import numpy as np
import time
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
df = pd.read_csv("tickets.csv")
encoder = LabelEncoder()
df["label"] = encoder.fit_transform(df["category"])
train_df, test_df = train_test_split(
    df[["text", "label"]],
    test_size=0.34,
    random_state=42,
    stratify=df["label"]
)
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(encoder.classes_)
)
train_dataset = Dataset.from_pandas(train_df, preserve_index=False)
test_dataset = Dataset.from_pandas(test_df, preserve_index=False)
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True
    )
train_dataset = train_dataset.map(tokenize_function, batched=True)
test_dataset = test_dataset.map(tokenize_function, batched=True)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="macro")
    }
training_args = TrainingArguments(
    output_dir="results",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    save_strategy="no",
    report_to="none"
)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)
start_time = time.time()
trainer.train()
training_time = time.time() - start_time
results = trainer.evaluate()
print("Accuracy:", results["eval_accuracy"])
print("Macro F1:", results["eval_f1"])
print("Training Time:", round(training_time, 2), "seconds")
trainer.save_model("distilbert_ticket_model")
tokenizer.save_pretrained("distilbert_ticket_model")
texts = ["I cannot login to my account"]
start_time = time.time()
predictions = trainer.predict(
    Dataset.from_dict({"text": texts}).map(tokenize_function, batched=True)
)
inference_time = time.time() - start_time
print("Inference Time:", round(inference_time, 4), "seconds")
