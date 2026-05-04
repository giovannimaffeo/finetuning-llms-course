import jsonlines
import itertools
from pprint import pprint

# Datasets is a Hugging Face library for easily accessing and sharing datasets
# Browse available datasets at: https://huggingface.co/datasets
import datasets
from datasets import load_dataset

# Example of a generic pretraining dataset for a llm
# Load the C4 dataset: https://huggingface.co/datasets/allenai/c4
# This is a massive dataset of cleaned web text used for pretraining llms
# Parameters:
# - "c4": The dataset name (Common Crawl based)
# - "en": English language subset
# - split="train": Use the training split
# - streaming=True: Stream the data instead of downloading the entire dataset (saves disk space and memory)
pretrained_dataset = load_dataset("allenai/c4", "en", split="train", streaming=True)
n = 5
print("Pretrained dataset:")
top_n = itertools.islice(pretrained_dataset, n)
for i in top_n:
  print(i)

# Example of a finetuning dataset for a llm
# Load the lamini_docs dataset: https://huggingface.co/datasets/lamini/lamini_docs
# Finetuning dataset characteristics:
# - Smaller: Thousands to millions of examples
# - Specific: Focused on a task (e.g., chatbot, Q&A, code)
# - Structured: Question-answer or instruction-response format
# - Purpose: Teach the model to follow instructions or perform specific tasks
finetuning_dataset = load_dataset("lamini/lamini_docs")
n = 5
print("\nFinetuning dataset:")
for i in range(n):
    print(finetuning_dataset['train'][i])

# Example of way for formatting a dataset for finetuning a llm
# Using a prompt template to format question-answer pairs for training. It helps to separarte questions and answers for evaluation
prompt_template_q = """### Question:
{question}

### Answer:"""

# Create a formatted dataset by applying the template to all examples
finetuning_dataset_question_answer = []
for example in finetuning_dataset['train']:
    question = example['question']
    answer = example['answer']
    text_with_prompt_template_q = prompt_template_q.format(question=question)
    finetuning_dataset_question_answer.append({"question": text_with_prompt_template_q, "answer": answer})

# Show first formatted example
print("\nFormatted example for training:")
# pprint (pretty print) formats complex data structures (dicts, lists) in a readable way with indentation
pprint(finetuning_dataset_question_answer[0])

# Common way for storing datasets for finetuning
with jsonlines.open(f'lamini_docs_processed.jsonl', 'w') as writer:
    writer.write_all(finetuning_dataset_question_answer)

