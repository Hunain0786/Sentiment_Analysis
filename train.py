from transformers import TrainingArguments, Trainer
from model import llm
from dataPreparing import dataset
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro")
    }

def train_model():
    training_args = TrainingArguments(
        output_dir="./results",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        learning_rate=2e-5,
        logging_steps=100,
        save_total_limit=2,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True
    )
    
    trainer = Trainer(
        model=llm,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        compute_metrics=compute_metrics
    )
    
    print("Starting training...")
    trainer.train()
    
    print("\nEvaluating model...")
    eval_results = trainer.evaluate()
    print(f"Evaluation Results: {eval_results}")
    
    print("\nSaving model...")
    trainer.save_model("./saved_model")
    
    return trainer

if __name__ == "__main__":
    train_model()
