from transformers import DistilBertTokenizer, DistilBertForSequenceClassification


model_name = "distilbert-base-uncased"

tokenizer = DistilBertTokenizer.from_pretrained(model_name)
llm = DistilBertForSequenceClassification.from_pretrained(model_name,num_labels=4)


