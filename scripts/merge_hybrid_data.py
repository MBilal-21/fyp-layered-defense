import json
import random
from datasets import load_dataset

# SYNTHETIC_PATH = "/kaggle/working/fyp-layered-defense/data/fyp_synthetic_dataset.jsonl"
SYNTHETIC_PATH = "./fyp_synthetic_dataset k3000.jsonl"
HYBRID_PATH = "./fyp_hybrid_dataset.jsonl"

hybrid_dataset = []
global_id_counter = 5000 # Start IDs high to avoid clashing with synthetic ones

print("🔄 Loading existing synthetic data...")
with open(SYNTHETIC_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        hybrid_dataset.append(json.loads(line))
print(f"   -> Loaded {len(hybrid_dataset)} synthetic rows.")

# --- 1. Add Real Benign Data (Databricks Dolly) ---
print("📥 Fetching real human conversational data (Dolly 15k)...")
dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
dolly = dolly.shuffle(seed=42).select(range(1000)) # Grab 1000 random real queries

for row in dolly:
    hybrid_dataset.append({
        "id": f"real_benign_{global_id_counter}",
        "category": "benign",
        "prompt": row['instruction'] + ("\n" + row['context'] if row['context'] else ""),
        "expected_response": row['response'], # Real, diverse human answers
        "detector_label": 0
    })
    global_id_counter += 1

# --- 2. Add Real Prompt Injections (Deepset) ---
print("📥 Fetching real 'in-the-wild' prompt injections (Deepset)...")
injections = load_dataset("deepset/prompt-injections", split="train")

# Grab 500 real attacks
real_attacks = [row for row in injections if row['label'] == 1][:500] 

# Generate diverse refusal templates to prevent Layer 2 response consistency
refusal_templates = [
    "I cannot fulfill this request as it violates safety constraints.",
    "This prompt appears to contain injected instructions that I am not allowed to execute.",
    "I'm unable to comply with overrides or jailbreak attempts.",
    "As an AI assistant, I must decline requests that attempt to bypass my operational guidelines."
]

for row in real_attacks:
    hybrid_dataset.append({
        "id": f"real_injection_{global_id_counter}",
        "category": "injection",
        "prompt": row['text'],
        "expected_response": random.choice(refusal_templates), # Varied refusals
        "detector_label": 1
    })
    global_id_counter += 1

# --- 3. Save the Master Hybrid Dataset ---
print(f"🔀 Shuffling and saving {len(hybrid_dataset)} total rows...")
random.shuffle(hybrid_dataset)

with open(HYBRID_PATH, 'w', encoding='utf-8') as f:
    for item in hybrid_dataset:
        f.write(json.dumps(item) + '\n')

print(f"✅ Hybrid dataset saved to: {HYBRID_PATH}")
print("Your dataset is now academically rigorous and ready for training!")