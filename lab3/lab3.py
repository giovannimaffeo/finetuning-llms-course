import itertools
import jsonlines
import os

from datasets import load_dataset
from pprint import pprint
from transformers import pipeline
from dotenv import load_dotenv

load_dotenv()

# Load the instruction tuning dataset: https://huggingface.co/datasets/tatsu-lab/alpaca
instruction_tuned_dataset = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
n = 5
print("Instruction-tuned dataset:")
top_n = list(itertools.islice(instruction_tuned_dataset, n))
for i in top_n:
  print(i)

# Example of prompt template formatting for tunning a llm
prompt_template_with_input = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:"""
prompt_template_without_input = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:"""
processed_data = []
for i in top_n:
  if not i["input"]:
    processed_prompt = prompt_template_without_input.format(instruction=i["instruction"])
  else:
    processed_prompt = prompt_template_with_input.format(instruction=i["instruction"], input=i["input"])

  processed_data.append({"input": processed_prompt, "output": i["output"]})
print("\nProcessed data:")
pprint(processed_data[0])

# Common way for storing datasets for finetuning
with jsonlines.open(f'alpaca_processed.jsonl', 'w') as writer:
  writer.write_all(processed_data)

# Compare non-instruction-tuned vs instruction-tuned models outputs
non_instruct_model = pipeline(
  "text-generation",
  model="meta-llama/Llama-2-7b-hf",
  token=os.getenv("HF_TOKEN")
)
non_instruct_output = non_instruct_model("Tell me how to train my dog to sit")
print("\nNot instruction-tuned output (Llama 2 Base):", non_instruct_output[0]['generated_text'])

instruct_model = pipeline(
  "text-generation",
  model="meta-llama/Llama-2-7b-chat-hf",
  token=os.getenv("HF_TOKEN")
)
instruct_output = instruct_model("Tell me how to train my dog to sit")
print("\nInstruction-tuned output (Llama 2 Chat):", instruct_output[0]['generated_text'])

# Trying with non-instruction-tuned vs instruction-tuned smaller models
finetuning_dataset = load_dataset("lamini/lamini_docs")

non_instruct_model = pipeline(
  "text-generation",
  model="EleutherAI/pythia-70m",
  token=os.getenv("HF_TOKEN")
)
non_instruct_output = non_instruct_model(finetuning_dataset["test"][0]["question"])
print("\nNot instruction-tuned output (Llama 2 Base):", non_instruct_output[0]['generated_text'])

# Model finetuned on EleutherAI/pythia-70m with the lamini_docs q&a dataset
instruct_model = pipeline(
  "text-generation",
  model="lamini/lamini_docs_finetuned",
  token=os.getenv("HF_TOKEN")
)
instruct_output = instruct_model(finetuning_dataset["test"][0]["question"])
print("\nInstruction-tuned output (Llama 2 Chat):", instruct_output[0]['generated_text'])
