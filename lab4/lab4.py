import pandas as pd
import jsonlines

from pprint import pprint
from transformers import AutoTokenizer
from datasets import load_dataset

# AutoTokenizer automatically loads the correct tokenizer for a given model
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")

# Tokenizing text
# "input_ids" is a list of number representations for each text passed as input
# Each number representation is a vector of token IDs for the text
# Example: text "Hi, how are you?" → input_ids = [[12764, 13, 849, 403, 368, 32]]
text = "Hi, how are you?"
encoded_text = tokenizer(text)["input_ids"]
print("Tokenized text:", encoded_text)
decoded_text = tokenizer.decode(encoded_text)
print("Decoded tokens back into text: ", decoded_text)

# Tokenizing multiple texts at once
list_texts = ["Hi, how are you?", "I'm good", "Yes"]
encoded_texts = tokenizer(list_texts)
print("\nEncoded several texts: ", encoded_texts["input_ids"])
# Note: Each text produces different number of tokens (varying lengths), since each text has a different number of words

# Padding: Models require all texts in a batch to be the same length (fixed-size tensors)
# Thus, padding is a strategy to handle these variable lengths by adding special tokens to shorter texts to make them match the longest text
# We need to specify the padding token, which we are setting as zero
tokenizer.pad_token = tokenizer.eos_token
encoded_texts_longest = tokenizer(list_texts, padding=True)
print("\nUsing padding: ", encoded_texts_longest["input_ids"])

# Truncation: Models have a max length limit (same as the prompt length limit)
# Truncation is a strategy to cut off text that exceeds this maximum to fit it into the model
# Truncation side: Determines which end to cut - "right" (default, cuts from end) or "left" (cuts from beginning)
# Truncation logic: if len(tokens) > max_length then truncate(tokens) else tokens
# Truncation + Padding: (1) Tokenize, (2) Truncation - if necessary, (3) Padding - if necessary
encoded_texts_truncation = tokenizer(list_texts, max_length=3, truncation=True)
print("\nUsing truncation: ", encoded_texts_truncation["input_ids"])
tokenizer.truncation_side = "left"
encoded_texts_truncation_left = tokenizer(list_texts, max_length=3, truncation=True)
print("Using left-side truncation: ", encoded_texts_truncation_left["input_ids"])
encoded_texts_both = tokenizer(list_texts, max_length=3, truncation=True, padding=True)
print("Using both padding and truncation: ", encoded_texts_both["input_ids"])

# Prepare instruction tuning dataset
instruction_dataset = load_dataset("lamini/lamini_docs")
examples = instruction_dataset["train"]
prompt_template = """### Question:
{question}

### Answer:"""

# Process all examples in the dataset
num_examples = len(examples)
finetuning_dataset = []
for i in range(num_examples):
  question = examples[i]["question"]
  answer = examples[i]["answer"]
  text_with_prompt_template = prompt_template.format(question=question)
  finetuning_dataset.append({"question": text_with_prompt_template, "answer": answer})
print("\nOne datapoint in the finetuning dataset:")
pprint(finetuning_dataset[0])

# Tokenize a single example
text = finetuning_dataset[0]["question"] + finetuning_dataset[0]["answer"]
tokenized_inputs = tokenizer(
  text,
  return_tensors="np", # returns as a numpy array
  padding=True
)
# Determine max_length: use the minimum between the longest sequence in the dataset and model's limit (2048)
# This avoids unnecessary truncation and reduces padding/memory waste for shorter texts
# Example:
# Text tokenized into 3 tokens: [101, 102, 103]
# Model limit: 5 tokens
# max_length is the minimum between actual length (3) and model limit (5)
# Result:
# No truncation / padding (5) is applied because the sequence is already smaller than the model limit
# Final tokens remain: [101, 102, 103]
max_length = 2048
max_length = min(
  tokenized_inputs["input_ids"].shape[1],
  max_length
)
# Re-tokenize with truncation using the determined max_length
tokenized_inputs = tokenizer(
  text,
  return_tensors="np",
  truncation=True,
  max_length=max_length
)
print("\nTokenized example:", tokenized_inputs["input_ids"])

# Tokenize the instruction dataset
def tokenize_function(examples):
  # Combine question and answer fields from the dataset
  if "question" in examples and "answer" in examples:
    text = [q + a for q, a in zip(examples["question"], examples["answer"])]

  # Tokenize with padding and get max_length
  tokenizer.pad_token = tokenizer.eos_token
  tokenized_inputs = tokenizer(
    text,
    return_tensors="np",
    padding=True
  )

  # Determine max_length: use the minimum between the longest sequence in the dataset and model's limit (2048)
  max_length = min(
    tokenized_inputs["input_ids"].shape[1],
    2048
  )

  # Re-tokenize with truncation from left side
  tokenizer.truncation_side = "left"
  tokenized_inputs = tokenizer(
    text,
    return_tensors="np",
    truncation=True,
    max_length=max_length
  )

  return tokenized_inputs

# Apply tokenization to the entire dataset
finetuning_dataset_loaded = instruction_dataset
tokenized_dataset = finetuning_dataset_loaded.map(
  tokenize_function,
  batched=True,  # Process multiple examples at once for efficiency
  batch_size=1,  # Number of examples to process in each batch
  drop_last_batch=True  # Drop the last batch if it's smaller than batch_size
)
print("\nTokenized dataset:")
print(tokenized_dataset)

# Prepare test/train splits first
split_dataset = tokenized_dataset["train"].train_test_split(test_size=0.1, shuffle=True, seed=123)
print("\nTrain/test split:")
print(split_dataset)

# Add labels column: Hugging Face Trainer expects "labels" column for training
# For language modeling, labels are the same as input_ids (model predicts next token)
split_dataset = split_dataset.map(lambda x: {"labels": x["input_ids"]})
print(split_dataset)
# Save the processed dataset to disk (can be loaded later with load_from_disk)
split_dataset.save_to_disk("processed_split_dataset")
print("\nSplit dataset:")
print(split_dataset)