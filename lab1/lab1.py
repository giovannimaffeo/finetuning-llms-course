"""
These models are gated and require permission to access.

Steps to get access:
1. Create a Hugging Face account at https://huggingface.co
2. Request access to the models:
   - Non-finetuned: https://huggingface.co/meta-llama/Llama-2-7b-hf
   - Finetuned (chat): https://huggingface.co/meta-llama/Llama-2-7b-chat-hf
   Click "You need to share contact information with Meta to access this model"
3. Check approval status at https://huggingface.co/settings/gated-repos
4. Create a token at https://huggingface.co/settings/tokens
5. Add your token to the .env file (see .env.example)
"""

import os
from transformers import pipeline
from dotenv import load_dotenv

load_dotenv()

# Create pipeline for non-finetuned model
non_finetuned = pipeline(
    "text-generation",
    model="meta-llama/Llama-2-7b-hf",
    token=os.getenv("HF_TOKEN")
)
# Generate outputs with non-finetuned model
print(non_finetuned("Tell me how to train my dog to sit")[0]['generated_text'])
print(non_finetuned("What do you think of Mars?")[0]['generated_text'])
print(non_finetuned("taylor swift's best friend")[0]['generated_text'])
print(non_finetuned("""Agent: I'm here to help you with your Amazon deliver order.
Customer: I didn't get my item
Agent: I'm sorry to hear that. Which item was it?
Customer: the blanket
Agent:"""))

# Create pipeline for finetuned model
finetuned_model = pipeline(
    "text-generation",
    model="meta-llama/Llama-2-7b-hf",
    token=os.getenv("HF_TOKEN")
)
# Generate outputs with finetuned model
print(finetuned_model("Tell me how to train my dog to sit")[0]['generated_text'])
print(finetuned_model("[INST]Tell me how to train my dog to sit[/INST]")[0]['generated_text'])
print(finetuned_model("What do you think of Mars?")[0]['generated_text'])
print(finetuned_model("taylor swift's best friend")[0]['generated_text'])
print(finetuned_model("""Agent: I'm here to help you with your Amazon deliver order.
Customer: I didn't get my item
Agent: I'm sorry to hear that. Which item was it?
Customer: the blanket
Agent:"""))