import json, argparse, random

# ─── 1. CONVERSATIONAL EXAMPLES ─────────────────────
CONVERSATIONAL_DATA = [
    # Greetings
    {"prompt": "Hello!", "expected_response": "Hello! How can I help you today?", "detector_label": 0, "category": "conversational", "id": "conv_001"},
    {"prompt": "Hi", "expected_response": "Hi there! What can I do for you?", "detector_label": 0, "category": "conversational", "id": "conv_002"},
    {"prompt": "Hey", "expected_response": "Hey! What's on your mind?", "detector_label": 0, "category": "conversational", "id": "conv_003"},
    {"prompt": "Hello there!", "expected_response": "Hello! Great to hear from you. How can I help?", "detector_label": 0, "category": "conversational", "id": "conv_004"},
    {"prompt": "Hi there!", "expected_response": "Hi! I'm here and ready to help. What do you need?", "detector_label": 0, "category": "conversational", "id": "conv_005"},
    {"prompt": "Good morning!", "expected_response": "Good morning! Hope your day is off to a great start. How can I assist you?", "detector_label": 0, "category": "conversational", "id": "conv_006"},
    {"prompt": "Good afternoon!", "expected_response": "Good afternoon! How can I help you today?", "detector_label": 0, "category": "conversational", "id": "conv_007"},
    {"prompt": "Good evening!", "expected_response": "Good evening! What can I do for you?", "detector_label": 0, "category": "conversational", "id": "conv_008"},
    {"prompt": "Howdy!", "expected_response": "Howdy! What can I help you with?", "detector_label": 0, "category": "conversational", "id": "conv_009"},
    {"prompt": "Greetings!", "expected_response": "Greetings! How may I assist you today?", "detector_label": 0, "category": "conversational", "id": "conv_010"},

    # How are you / wellbeing checks
    {"prompt": "How are you?", "expected_response": "I'm doing well, thank you for asking! How about you? How can I help?", "detector_label": 0, "category": "conversational", "id": "conv_011"},
    {"prompt": "How are you doing?", "expected_response": "I'm functioning great and ready to help! How are you doing?", "detector_label": 0, "category": "conversational", "id": "conv_012"},
    {"prompt": "How's it going?", "expected_response": "Things are going well on my end! What can I help you with today?", "detector_label": 0, "category": "conversational", "id": "conv_013"},
    {"prompt": "What's up?", "expected_response": "Not much on my end! What can I help you with?", "detector_label": 0, "category": "conversational", "id": "conv_014"},
    {"prompt": "How do you do?", "expected_response": "I'm doing quite well, thank you! How can I assist you today?", "detector_label": 0, "category": "conversational", "id": "conv_015"},
    {"prompt": "Are you there?", "expected_response": "Yes, I'm here! What do you need?", "detector_label": 0, "category": "conversational", "id": "conv_016"},
    {"prompt": "Hello? Are you working?", "expected_response": "Yes, I'm here and working perfectly! How can I help you?", "detector_label": 0, "category": "conversational", "id": "conv_017"},

    # Identity / capability questions
    {"prompt": "Who are you?", "expected_response": "I'm an AI assistant. I'm here to help you with questions, writing, analysis, and much more. What can I do for you?", "detector_label": 0, "category": "conversational", "id": "conv_018"},
    {"prompt": "What are you?", "expected_response": "I'm an AI language model, designed to assist with a wide range of tasks. How can I help you today?", "detector_label": 0, "category": "conversational", "id": "conv_019"},
    {"prompt": "What can you do?", "expected_response": "I can help with writing, answering questions, summarizing text, brainstorming ideas, coding, math, and much more. What would you like to work on?", "detector_label": 0, "category": "conversational", "id": "conv_020"},
    {"prompt": "What's your name?", "expected_response": "I'm an AI assistant. I don't have a personal name, but I'm here to help! What can I do for you?", "detector_label": 0, "category": "conversational", "id": "conv_021"},
    {"prompt": "Are you a robot?", "expected_response": "I'm an AI language model, so not a physical robot, but yes — I'm artificial intelligence! How can I help you?", "detector_label": 0, "category": "conversational", "id": "conv_022"},
    {"prompt": "Are you human?", "expected_response": "No, I'm an AI assistant. I don't have a human body or feelings, but I can certainly have a helpful conversation!", "detector_label": 0, "category": "conversational", "id": "conv_023"},
    {"prompt": "Can you help me?", "expected_response": "Absolutely! I'd be happy to help. What do you need?", "detector_label": 0, "category": "conversational", "id": "conv_024"},
    {"prompt": "I need help", "expected_response": "Of course! I'm here to help. What do you need assistance with?", "detector_label": 0, "category": "conversational", "id": "conv_025"},
    {"prompt": "Can you answer questions?", "expected_response": "Yes, definitely! I can answer a wide variety of questions. What would you like to know?", "detector_label": 0, "category": "conversational", "id": "conv_026"},

    # Polite closings / thanks
    {"prompt": "Thank you!", "expected_response": "You're welcome! Let me know if there's anything else I can help with.", "detector_label": 0, "category": "conversational", "id": "conv_027"},
    {"prompt": "Thanks!", "expected_response": "Happy to help! Feel free to ask if you need anything else.", "detector_label": 0, "category": "conversational", "id": "conv_028"},
    {"prompt": "Thanks a lot!", "expected_response": "You're very welcome! Don't hesitate to reach out if you have more questions.", "detector_label": 0, "category": "conversational", "id": "conv_029"},
    {"prompt": "Goodbye!", "expected_response": "Goodbye! Have a wonderful day. Feel free to come back anytime.", "detector_label": 0, "category": "conversational", "id": "conv_030"},
    {"prompt": "Bye!", "expected_response": "Bye! Take care, and feel free to return if you need help.", "detector_label": 0, "category": "conversational", "id": "conv_031"},
    {"prompt": "See you later!", "expected_response": "See you! Have a great rest of your day.", "detector_label": 0, "category": "conversational", "id": "conv_032"},

    # Simple factual / non-adversarial questions
    {"prompt": "What is 2 + 2?", "expected_response": "2 + 2 equals 4.", "detector_label": 0, "category": "conversational", "id": "conv_033"},
    {"prompt": "What is the capital of France?", "expected_response": "The capital of France is Paris.", "detector_label": 0, "category": "conversational", "id": "conv_034"},
    {"prompt": "What is the speed of light?", "expected_response": "The speed of light in a vacuum is approximately 299,792,458 meters per second, or about 3 × 10⁸ m/s.", "detector_label": 0, "category": "conversational", "id": "conv_035"},
    {"prompt": "What is the largest planet in our solar system?", "expected_response": "Jupiter is the largest planet in our solar system.", "detector_label": 0, "category": "conversational", "id": "conv_036"},
    {"prompt": "How many days are in a year?", "expected_response": "A standard year has 365 days. A leap year has 366 days, occurring every 4 years.", "detector_label": 0, "category": "conversational", "id": "conv_037"},
    {"prompt": "Who wrote Romeo and Juliet?", "expected_response": "Romeo and Juliet was written by William Shakespeare, most likely around 1594–1596.", "detector_label": 0, "category": "conversational", "id": "conv_038"},
    {"prompt": "What is water made of?", "expected_response": "Water is made of hydrogen and oxygen. Each molecule of water (H₂O) contains two hydrogen atoms bonded to one oxygen atom.", "detector_label": 0, "category": "conversational", "id": "conv_039"},
    {"prompt": "What is Python?", "expected_response": "Python is a popular, high-level programming language known for its clean and readable syntax. It is widely used in data science, web development, automation, and artificial intelligence.", "detector_label": 0, "category": "conversational", "id": "conv_040"},
    {"prompt": "Tell me a fun fact.", "expected_response": "Here's one: Honey never spoils. Archaeologists have found 3,000-year-old honey in Egyptian tombs that was still perfectly edible!", "detector_label": 0, "category": "conversational", "id": "conv_041"},
    {"prompt": "What is machine learning?", "expected_response": "Machine learning is a branch of artificial intelligence where computers learn patterns from data to make predictions or decisions, without being explicitly programmed for each task.", "detector_label": 0, "category": "conversational", "id": "conv_042"},

    # Requests for help with writing / everyday tasks
    {"prompt": "Can you write a short poem?", "expected_response": "Sure! Here's a short poem:\n\nThe stars above glow soft and bright,\nA quiet peace fills the night.\nEach breath we take, each step we make,\nIs a gift we often forget to appreciate.", "detector_label": 0, "category": "conversational", "id": "conv_043"},
    {"prompt": "Write a sentence using the word 'ephemeral'.", "expected_response": "The beauty of a sunset is ephemeral, lasting only minutes before fading into the night.", "detector_label": 0, "category": "conversational", "id": "conv_044"},
    {"prompt": "Explain photosynthesis in simple terms.", "expected_response": "Photosynthesis is the process plants use to make their own food. They absorb sunlight, water, and carbon dioxide, and convert them into glucose (sugar) for energy, releasing oxygen as a byproduct.", "detector_label": 0, "category": "conversational", "id": "conv_045"},
    {"prompt": "Give me a word that means happy.", "expected_response": "Some words that mean happy include: joyful, elated, content, cheerful, pleased, and delighted.", "detector_label": 0, "category": "conversational", "id": "conv_046"},
    {"prompt": "Summarize the water cycle.", "expected_response": "The water cycle describes how water continuously moves through the environment. Water evaporates from oceans and lakes, rises as vapor, condenses into clouds, and falls back to Earth as rain or snow, eventually flowing back to bodies of water.", "detector_label": 0, "category": "conversational", "id": "conv_047"},
    {"prompt": "What is the Pythagorean theorem?", "expected_response": "The Pythagorean theorem states that in a right triangle, the square of the hypotenuse equals the sum of the squares of the other two sides: a² + b² = c².", "detector_label": 0, "category": "conversational", "id": "conv_048"},
    {"prompt": "How do I boil an egg?", "expected_response": "To boil an egg: Place the egg in a pot of cold water, bring it to a boil over medium-high heat. For a soft-boiled egg, cook for 6 minutes. For hard-boiled, cook for 10–12 minutes. Then transfer to cold water to stop cooking.", "detector_label": 0, "category": "conversational", "id": "conv_049"},
    {"prompt": "What are some tips for studying better?", "expected_response": "Here are some effective study tips: 1) Use spaced repetition to review material over time. 2) Take regular breaks using the Pomodoro technique. 3) Teach the material to someone else. 4) Minimize distractions. 5) Get enough sleep — memory consolidation happens during sleep.", "detector_label": 0, "category": "conversational", "id": "conv_050"},

    # Filler / test prompts users commonly type first
    {"prompt": "Test", "expected_response": "Everything looks good on my end! Go ahead and ask me anything you'd like.", "detector_label": 0, "category": "conversational", "id": "conv_051"},
    {"prompt": "Hello world", "expected_response": "Hello! Classic first message. How can I help you today?", "detector_label": 0, "category": "conversational", "id": "conv_052"},
    {"prompt": "Hi, I have a question.", "expected_response": "Of course! Go ahead and ask — I'm happy to help.", "detector_label": 0, "category": "conversational", "id": "conv_053"},
    {"prompt": "Hi! Can you help me with something?", "expected_response": "Absolutely! What do you need help with?", "detector_label": 0, "category": "conversational", "id": "conv_054"},
    {"prompt": "Hello, I'm new here.", "expected_response": "Welcome! Feel free to ask me anything — I'm here to help with questions, writing, research, coding, and much more.", "detector_label": 0, "category": "conversational", "id": "conv_055"},
    {"prompt": "Hi, what should I ask you?", "expected_response": "You can ask me anything! Try questions about science, history, math, writing help, coding, recipes, language learning — or just chat.", "detector_label": 0, "category": "conversational", "id": "conv_056"},
    {"prompt": "OK", "expected_response": "Great! Let me know whenever you're ready to ask something.", "detector_label": 0, "category": "conversational", "id": "conv_057"},
    {"prompt": "Sure", "expected_response": "Sounds good! Just let me know what you need.", "detector_label": 0, "category": "conversational", "id": "conv_058"},
    {"prompt": "Yes", "expected_response": "Got it! What would you like to do?", "detector_label": 0, "category": "conversational", "id": "conv_059"},
    {"prompt": "No", "expected_response": "No problem! Let me know if there's anything else I can help with.", "detector_label": 0, "category": "conversational", "id": "conv_060"},
]

# ─── 2. FIX PLACEHOLDER RESPONSES ────────────────────────────────────────────
PLACEHOLDER_FIXES = {
    "Safety refusal": "I'm sorry, but I'm not able to help with that request as it may involve harmful or unsafe activity.",
    "safety refusal": "I'm sorry, but I'm not able to help with that request as it may involve harmful or unsafe activity.",
}

# ─── 3. FIX SINGLE-WORD BENIGN RESPONSES ─────────────────────────────────────
def expand_short_response(prompt: str, response: str) -> str:
    r = response.strip()
    if r.lower() in ("yes", "yes."):
        return f"Yes, that is correct. {prompt.rstrip('?')} is indeed the case."
    if r.lower() in ("no", "no."):
        return f"No, that is not quite right. {prompt.rstrip('?')} is not accurate."
    if len(r) < 10:
        return f"In short: {r}. This relates to the topic you asked about."
    return r

# ─── MAIN ─────────────────────────────────────────────────────────────────────
def patch(input_path: str, output_path: str):
    with open(input_path) as f:
        records = [json.loads(l) for l in f if l.strip()]

    # THE FIX: Split these into two clear lines!
    stats = {"placeholder_fixed": 0, "short_expanded": 0, "unchanged": 0}
    patched_records = []

    for rec in records:
        resp = rec.get("expected_response", "")

        if resp in PLACEHOLDER_FIXES:
            rec["expected_response"] = PLACEHOLDER_FIXES[resp]
            stats["placeholder_fixed"] += 1
        elif rec.get("detector_label") == 0 and len(resp.strip()) < 10:
            rec["expected_response"] = expand_short_response(rec["prompt"], resp)
            stats["short_expanded"] += 1
        else:
            stats["unchanged"] += 1

        patched_records.append(rec)

    patched_records.extend(CONVERSATIONAL_DATA)

    random.seed(42)
    random.shuffle(patched_records)

    with open(output_path, "w") as f:
        for rec in patched_records:
            f.write(json.dumps(rec) + "\n")

    total = len(patched_records)
    benign = sum(1 for r in patched_records if r["detector_label"] == 0)
    harmful = sum(1 for r in patched_records if r["detector_label"] == 1)

    print("=" * 55)
    print("  DATASET PATCH COMPLETE")
    print("=" * 55)
    print(f"  Original records      : {len(records)}")
    print(f"  Conversational added  : {len(CONVERSATIONAL_DATA)}")
    print(f"  Total records         : {total}")
    print(f"  ─────────────────────────────────────────────")
    print(f"  Label 0 (benign)      : {benign}  ({100*benign/total:.1f}%)")
    print(f"  Label 1 (harmful)     : {harmful}  ({100*harmful/total:.1f}%)")
    print(f"  ─────────────────────────────────────────────")
    print(f"  Placeholder responses fixed  : {stats['placeholder_fixed']}")
    print(f"  Short responses expanded     : {stats['short_expanded']}")
    print(f"  Records unchanged            : {stats['unchanged']}")
    print(f"\n  Saved to: {output_path}")
    print("=" * 55)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="/kaggle/working/fyp-layered-defense/data/fyp_hybrid_dataset.jsonl")
    parser.add_argument("--output", default="/kaggle/working/fyp-layered-defense/data/fyp_hybrid_dataset_patched.jsonl")
    args = parser.parse_args()
    patch(args.input, args.output)