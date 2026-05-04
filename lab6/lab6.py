import pandas as pd
import datasets
import logging

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

logger = logging.getLogger(__name__)
global_config = None

# Checkout basic example of test dataset
dataset = datasets.load_dataset("lamini/lamini_docs")
test_dataset = dataset["test"]
print(test_dataset[0]["question"])
print(test_dataset[0]["answer"])

# Load finetuned model
model_name = "lamini/lamini_docs_finetuned"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Setup a really basic evaluation function
# Evaluation metrics are challenging for generative tasks (writing) because there are many valid answers,
# making exact match metrics less meaningful. For extraction tasks (reading) like classification or
# topic extraction, traditional metrics are more appropriate. Different evaluation approaches should be
# considered based on the task type.
def is_exact_match(a, b):
    return a.strip() == b.strip()
# To make sure things like dropout is disabled during evaluation
model.eval()

# Define inference function
def inference(text, model, tokenizer, max_input_tokens=1000, max_output_tokens=100):
  # Tokenize
  tokenizer.pad_token = tokenizer.eos_token
  input_ids = tokenizer.encode(
      text,
      return_tensors="pt",
      truncation=True,
      max_length=max_input_tokens
  )

  # Generate
  device = model.device
  generated_tokens_with_prompt = model.generate(
    input_ids=input_ids.to(device),
    max_length=max_output_tokens
  )

  # Decode
  generated_text_with_prompt = tokenizer.batch_decode(generated_tokens_with_prompt, skip_special_tokens=True)

  # Strip the prompt
  generated_text_answer = generated_text_with_prompt[0][len(text):]

  return generated_text_answer

# Run exact match evaluation on a single test example
# Compare the model's generated answer with the expected answer from the dataset
print("\nRunning inference on test question...")
test_question = test_dataset[0]["question"]
generated_answer = inference(test_question, model, tokenizer)
print(test_question)
print("Generated answer:", generated_answer)
answer = test_dataset[0]["answer"]
print("Expected answer:", answer)
exact_match = is_exact_match(generated_answer, answer)
print("Exact match:", exact_match)
# Note: Alternative evaluation approaches include:
# - Using another LLM to grade/score the generated output for quality and accuracy
# - Computing embeddings for both expected and generated answers and measuring their distance
# - Combining multiple evaluation methods for more comprehensive assessment

# Run exact match metric over entire dataset
print("\nRunning evaluation on entire test dataset...")
n = 10
metrics = {'exact_matches': []}
predictions = []
for i, item in tqdm(enumerate(test_dataset)):
    print("i Evaluating: " + str(item))
    question = item['question']
    answer = item['answer']

    try:
      predicted_answer = inference(question, model, tokenizer)
    except:
      continue
    predictions.append([predicted_answer, answer])

    exact_match = is_exact_match(predicted_answer, answer)
    metrics['exact_matches'].append(exact_match)

    if i > n and n != -1:
      break
print('Number of exact matches: ', sum(metrics['exact_matches']))
# Note: Zero exact matches is expected for generative tasks where multiple valid answers exist.
# For such tasks, manual inspection on a carefully curated test set has been found to be
# significantly more effective than automated metrics for evaluating model performance
df = pd.DataFrame(predictions, columns=["predicted_answer", "target_answer"])
print(df)
# Note: Now, we can manually inspect the generated answers to evaluate their similarity to the expected answers

# Intire dataset 
print("\nLoading evaluation dataset...")
evaluation_dataset_path = "lamini/lamini_docs_evaluation"
evaluation_dataset = datasets.load_dataset(evaluation_dataset_path)
print(pd.DataFrame(evaluation_dataset))

# Run ARC benchmark
# The ARC (AI2 Reasoning Challenge) benchmark is one of four academic benchmarks from EleutherAI,
# containing grade school science questions. While useful for academic comparisons and understanding
# general model abilities, these benchmarks often don't correlate with specific use cases.
# Note: Finetuned models may score lower on general benchmarks (e.g., our case - 0.31 vs base model's 0.36)
# while performing significantly better on domain-specific tasks. This is expected - the model becomes
# specialized for its training domain (company-specific Q&A) rather than general knowledge (science questions).
# Don't be overly concerned with benchmark scores if your model excels at its intended task
# !python lm-evaluation-harness/main.py --model hf-causal --model_args pretrained=lamini/lamini_docs_finetuned --tasks arc_easy --device cpu
