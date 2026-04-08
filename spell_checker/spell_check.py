import os
import csv
import re
import urllib.request

# Make sure spylls is installed
print("Loading Base Hunspell dictionary forms...")
base_words = set()
with open("hi_IN.dic", "r", encoding="utf-8") as f:
    for line in f:
        # Hunspell dict format: word/affix_rules
        w = line.strip().split('/')[0]
        base_words.add(w)

print("Loading frequency dictionary...")
freq_words = set()
with open("hi_full.txt", "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) > 0:
            freq_words.add(parts[0])

# We also prepare a regex to strip trailing/leading punctuation
punct_pattern = re.compile(r'^[^\w\s]+|[^\w\s]+$')

print("Processing unique words...")
results = []
correct_count = 0
total_count = 0

with open("Question 3/unique_words.csv", "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader) # skip header
    for row in reader:
        if not row:
            continue
        word = row[0].strip()
        total_count += 1
        
        # Clean the word from outer punctuation
        clean_word = punct_pattern.sub('', word)
        
        is_correct = False
        
        # 1. Reject empty or numbers-only strings
        if not clean_word or clean_word.isnumeric():
            is_correct = False
        else:
            # 2. Direct fast O(1) membership check
            if clean_word in base_words or clean_word in freq_words:
                is_correct = True
                
        # 4. Filter out any strings containing english alphabets directly?
        # The prompt says English words are transcribed in Devanagari. If we see A-Z, it's an error.
        if bool(re.search(r'[a-zA-Z]', clean_word)):
            is_correct = False
            
        results.append({
            "word": word,
            "status": "correct spelling" if is_correct else "incorrect spelling"
        })
        
        if is_correct:
            correct_count += 1

print(f"Total Unique Words: {total_count}")
print(f"Correctly Spelled: {correct_count}")
print(f"Incorrectly Spelled: {total_count - correct_count}")

# Save to CSV
OUTPUT_CSV = "Question 3/classified_words.csv"
with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["word", "status"])
    writer.writeheader()
    writer.writerows(results)

print(f"Saved results to {OUTPUT_CSV}")
