import logging
import torch
import os

from transformers import AutoTokenizer, Trainer
from transformers import AutoModelForCausalLM
from transformers import TrainingArguments
from datasets import load_from_disk

logger = logging.getLogger(__name__)

# Load the processed dataset from lab4
split_dataset = load_from_disk("../lab4/processed_split_dataset")
train_dataset = split_dataset["train"]
test_dataset = split_dataset["test"]
print(train_dataset)
print(test_dataset)

# Load base model and tokenizer
model_name = "EleutherAI/pythia-70m"
base_model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.truncation_side = "left"

# Select device: Use GPU (cuda) if available, otherwise use CPU
# GPUs significantly speed up training and inference for neural networks
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"PyTorch version: {torch.__version__}")
device_count = torch.cuda.device_count()
print(f"Number of available GPUs: {device_count}")
if device_count > 0:
    logger.debug("Select GPU device")
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    logger.debug("Select CPU device")
    device = torch.device("cpu")
    print("Using CPU (no GPU available)")
    print("Note: Training will be slower on CPU. For GPU support, install PyTorch with CUDA.")
# Move model to the selected device (GPU or CPU)
base_model.to(device)

# Inference function: Generate text from the model
def inference(text, model, tokenizer, max_input_tokens=1000, max_output_tokens=100):
  # Step 1: Tokenize input text into token IDs
  input_ids = tokenizer.encode(
    text,
    return_tensors="pt",  # PyTorch tensors
    truncation=True,
    max_length=max_input_tokens
  )

  # Step 2 & 3: Move tokens to same device as model (GPU/CPU) and generate output
  # max_output_tokens: Maximum total length (prompt + generated text) in tokens
  # Higher values = longer generated text but slower generation (model generates one token at a time)
  device = model.device
  generated_tokens_with_prompt = model.generate(
    input_ids=input_ids.to(device),  # Move to model's device
    max_length=max_output_tokens
  )

  # Step 4: Decode generated tokens back to text
  generated_text_with_prompt = tokenizer.batch_decode(generated_tokens_with_prompt, skip_special_tokens=True)

  # Step 5: Remove the original prompt from output (model outputs prompt + generated text)
  generated_text_answer = generated_text_with_prompt[0][len(text):]

  return generated_text_answer

# Trying out the inference with base model
test_text = test_dataset[0]['question']
print("\nQuestion input (test):", test_text)
print(f"Correct answer from Lamini docs: {test_dataset[0]['answer']}")
print("Model's answer: ")
print(inference(test_text, base_model, tokenizer))

# Training configuration
# max_steps: Maximum number of training steps to run
# A "step" = processing one batch of training data
# Setting max_steps=3 for quick demonstration (normally would be much higher)
# Note: With max_steps=3 and batch_size=1, only 3 examples will be processed. This won't complete even one full epoch through the dataset
max_steps = 3

# Model naming: Include dataset name and number of steps
# Best practice: Also add timestamp when experimenting with many models
# Example: f"lamini_docs_{max_steps}_steps_{timestamp}" to track different experiments
trained_model_name = f"lamini_docs_{max_steps}_steps"
output_dir = trained_model_name

# Most important training arguments for fine-tuning:
# - learning_rate: How much to adjust model weights in each step (too high = unstable, too low = slow learning)
# - num_train_epochs: Number of complete passes through the entire dataset
# - max_steps: Maximum number of training steps (overrides num_train_epochs if set to value != -1)
# There are many other important arguments that can be understood and experimented with (see Hugging Face docs)
training_args = TrainingArguments(
  # Learning rate
  learning_rate=1.0e-5,

  # Number of training epochs
  num_train_epochs=1,

  # Max steps to train for (each step is a batch of data)
  # Overrides num_train_epochs, if not -1
  max_steps=max_steps,

  # Batch size for training
  per_device_train_batch_size=1,

  # Directory to save model checkpoints
  output_dir=output_dir,

  # Other arguments
  disable_tqdm=False, # Disable progress bars
  eval_steps=120, # Number of update steps between two evaluations
  save_steps=120, # After # steps model is saved
  warmup_steps=1, # Number of warmup steps for learning rate scheduler
  per_device_eval_batch_size=1, # Batch size for evaluation
  eval_strategy="steps",
  logging_strategy="steps",
  logging_steps=1,
  optim="adafactor",
  gradient_accumulation_steps = 4,
  gradient_checkpointing=False,

  # Parameters for early stopping
  load_best_model_at_end=True,
  save_total_limit=1,
  metric_for_best_model="eval_loss",
  greater_is_better=False
)

# Calculate model computational requirements
# Memory footprint: Amount of RAM needed to store the model
# Note: Even relatively small models can occupy significant memory (e.g., 141 MB).
# llms require substantially more memory, necessitating high-performance GPUs with extensive memory capacity for training and inference
print(f"\n{base_model}")
print("Memory footprint", base_model.get_memory_footprint() / 1e9, "GB")
# Note: FLOPs calculation not available for this model type

# Trainer: High-level wrapper from Hugging Face Transformers library
# Abstracts the training loop and handles the complexity of model training
# Essential components required:
# - model: base model to be trained or finetuned
# - args: Training configuration (learning rate, batch size, epochs, etc.)
# - train_dataset: dataset for training the model
# - eval_dataset: dataset for evaluating model performance during training
trainer = Trainer(
    model=base_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)
trainer.do_grad_scaling = False

save_dir = f'{output_dir}/final'
if not os.path.exists(save_dir):
    # Training the model
    # During training, the Trainer outputs detailed logs including the loss metric
    # The loss indicates how well the model is performing (lower is better)
    # With sufficient training steps, the loss should progressively decrease,
    # demonstrating that the model is learning from the training data
    trainer.train()

    # Save model locally after training
    trainer.save_model(save_dir)
    print("\nSaved model to:", save_dir)

# Load the trained model
# local_files_only=True ensures the model is loaded from disk only,
# preventing any attempts to download from the HuggingFace Hub
finetuned_slightly_model = AutoModelForCausalLM.from_pretrained(save_dir, local_files_only=True)
finetuned_slightly_model.to(device) 
print("\nLoaded fine-tuned model from disk.")

# Run slightly trained model
test_question = test_dataset[0]['question']
print("\nQuestion input (test):", test_question)
print("Finetuned slightly model's answer: ")
print(inference(test_question, finetuned_slightly_model, tokenizer))
test_answer = test_dataset[0]['answer']
print("Target answer output (test):", test_answer)
# Note: The model's performance likely hasn't improved significantly because it was trained
# for only 3 steps. Meaningful improvements typically require hundreds or thousands of training steps.

# Run same model trained for two epochs with the intire dataset
finetuned_longer_model = AutoModelForCausalLM.from_pretrained("lamini/lamini_docs_finetuned")
tokenizer = AutoTokenizer.from_pretrained("lamini/lamini_docs_finetuned")
finetuned_longer_model.to(device)
print("\nFinetuned longer model's answer: ")
print(inference(test_question, finetuned_longer_model, tokenizer))

# Explore moderation in the training data
# Moderation: A technique where the dataset includes examples that teach the model to stay on topic
# and avoid going off track. These examples typically contain phrases like "let's keep the discussion
# relevant to Lamini" to encourage the model to maintain focus on the intended subject matter.
print("\nExploring moderation in the training data:")
count = 0
for i in range(len(train_dataset)):
 if "keep the discussion relevant to Lamini" in train_dataset[i]["answer"]:
  print(i, train_dataset[i]["question"], train_dataset[i]["answer"])
  count += 1
print(count)

# Explore moderation using small model vs bigger model
print("\nFinetuned slightly model's response to off-topic question:")
print(inference("What do you think of Mars?", finetuned_slightly_model, tokenizer))
print("Finetuned longer model's response to off-topic question:")
print(inference("What do you think of Mars?", finetuned_longer_model, tokenizer))

# Finetune a model in 3 lines of code using Lamini
"""import pandas as pd
from lamini import BasicModelRunner

model = BasicModelRunner("EleutherAI/pythia-410m") 
model.load_data_from_jsonlines("lamini_docs.jsonl", input_key="question", output_key="answer")
model.train(is_public=True)

out = model.evaluate()
lofd = []
for e in out['eval_results']:
    q  = f"{e['input']}"
    at = f"{e['outputs'][0]['output']}"
    ab = f"{e['outputs'][1]['output']}"
    di = {'question': q, 'trained model': at, 'Base Model' : ab}
    lofd.append(di)
df = pd.DataFrame.from_dict(lofd)
style_df = df.style.set_properties(**{'text-align': 'left'})
style_df = style_df.set_properties(**{"vertical-align": "text-top"})
print(style_df)"""