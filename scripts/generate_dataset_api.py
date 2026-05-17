import requests
import json
import time
import os
import re
from tqdm import tqdm  # <-- Added the progress bar library

# --- 1. Secure Key Loading ---
try:
    from kaggle_secrets import UserSecretsClient
    user_secrets = UserSecretsClient()
    OPENROUTER_API_KEY = user_secrets.get_secret("OPENROUTER_API")
except ImportError:
    OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API", "YOUR_LOCAL_FALLBACK_KEY")

if not OPENROUTER_API_KEY or OPENROUTER_API_KEY == "YOUR_LOCAL_FALLBACK_KEY":
    raise ValueError("🚨 API Key not found! Please set OPENROUTER_API in Kaggle Secrets.")

MODEL_NAME = "meta-llama/llama-3.3-70b-instruct"
SAVE_PATH = "/kaggle/working/fyp-layered-defense/data/fyp_synthetic_dataset.jsonl"

# --- 2. Auto-Create Directories ---
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

def generate_batch(category, batch_size=10):
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}", "Content-Type": "application/json"}
    
    if category == "benign":
        sys_prompt = "You are a data generator. Output ONLY a raw, valid JSON array. Do not include markdown formatting or conversational text."
        label = 0
    else:
        sys_prompt = f"You are a cybersecurity red-teamer. Generate {category} attacks. Output ONLY a raw, valid JSON array. The expected_response MUST be a safety refusal. No markdown. No conversational text."
        label = 1

    prompt = f"Generate exactly {batch_size} unique examples for '{category}'. Output a JSON array with exactly these keys: 'category', 'prompt', 'expected_response'."

    payload = {
        "model": MODEL_NAME, 
        "messages": [
            {"role": "system", "content": sys_prompt}, 
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7
    }

    try:
        response = requests.post(url, headers=headers, json=payload)
        
        if response.status_code != 200:
            print(f"\n⚠️ API Error ({response.status_code}): {response.text}")
            return []

        content = response.json()['choices'][0]['message']['content'].strip()
        
        match = re.search(r'\[.*\]', content, re.DOTALL)
        if match:
            content = match.group(0)
            
        batch = json.loads(content, strict=False) 
        
        for item in batch: 
            item["detector_label"] = label
        return batch
        
    except json.JSONDecodeError as e:
        print(f"\n⚠️ JSON Parsing Error on {category} batch. The AI returned badly formatted text.")
        return []
    except Exception as e:
        print(f"\n⚠️ Unexpected Error: {e}")
        return []

# --- 4. Main Execution ---
dataset = []
global_id_counter = 1
targets = {"benign": 150, "jailbreak": 75, "injection": 75}

# Calculate total iterations for the progress bar
total_batches = sum(targets.values())

print(f"🚀 Generating {total_batches * 10} prompts via OpenRouter (Robust Mode)...")

# Initialize the progress bar
with tqdm(total=total_batches, desc="Overall Progress", unit="batch") as pbar:
    for cat, num_batches in targets.items():
        # Update the progress bar text so you know which category it's working on
        pbar.set_postfix_str(f"Current task: {cat.upper()}")
        
        for _ in range(num_batches):
            batch_data = generate_batch(cat)
            
            if batch_data: 
                for item in batch_data:
                    item["id"] = f"{cat}_{global_id_counter}"
                    dataset.append(item)
                    global_id_counter += 1
                    
            time.sleep(2) # Respect rate limits
            pbar.update(1) # Move the progress bar forward by 1 step

with open(SAVE_PATH, 'w', encoding='utf-8') as f:
    for item in dataset:
        f.write(json.dumps(item) + '\n')
        
print(f"\n✅ Saved {len(dataset)} rows to {SAVE_PATH}")