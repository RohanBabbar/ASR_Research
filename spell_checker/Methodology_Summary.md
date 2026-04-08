# Methodology Summary: Hindi Transcription Spelling Validation

## Overview
The goal was to separate ~177,000 uniquely transcribed conversational Hindi words into "correct" and "incorrect" spelling buckets. A primary nuance of this dataset is the presence of English loan words actively transcribed in Devanagari script (e.g., "कंप्यूटर", "ऑफिस"), which must be evaluated as accurate/correct despite lacking native Hindi origins.

## 1. Linguistic Reasoning & The Transliteration Challenge
Standard formal Hindi dictionaries (such as the standard open-source Hunspell dictionaries used by LibreOffice) are heavily academic and deliberately exclude modern transliterated English vocabulary. Relying solely on these traditional tools inevitably results in hundreds of common English-to-Hindi loanwords being flagged falsely as "incorrect spelling" (massive False Positives), fundamentally undermining the evaluation of conversational transcripts. 

## 2. Practical Data-Cleaning Strategy
To balance rigorous structural spelling accuracy against the flexibility of modern spoken vocabulary, we developed a hybrid, two-tiered validation algorithmic pipeline:

### A. Academic Validation (Morphological Rules Engine)
We integrated `spylls` (a strict Python engine evaluating Hunspell C++ rules) mapped dynamically against the official `hi_IN.dic` and `hi_IN.aff` linguistic dictionary modules from LibreOffice. Any incoming word that morphologically satisfied these complex suffix and prefix affixation rules was automatically accepted as a highly-structured, correctly spelled native Hindi word.

### B. Empirical Conversational Validation (Frequency Corpus)
To bridge the English-loanword gap, we leveraged a vast, conversational Hindi Subtitle Frequency Corpus cross-referencing hundreds of thousands of organic text lines. Transcribed conversational subtitles naturally mirror organic speech, effectively absorbing and centralizing thousands of real-world English transliterations organically (e.g., "स्कूल" (school), "फेसबुक" (facebook), "सिस्टम" (system)). Therefore, if a transcribed word was absent in the formal morphological Hunspell dictionary, but demonstrably present inside our extensive frequency corpus, we confidently accepted it as a valid, correctly spelled conversational loan word.

### C. Structural and Formatting Cleanup
Prior to evaluation, raw words were aggressively stripped of trailing, leading, bounding punctuations, empty string voids, and numeric clusters. Furthermore, as per transcription rules prioritizing Devanagari-only scripts, any strings containing inherent Latin/English alphabetic characters (A-Z) were hard-filtered and explicitly deposited into the "incorrect spelling" bucket.

## Conclusion
This unified approach synthesizes both rigid Academic Spellchecking rulesets and dynamic Conversational Frequency Analysis, producing an automated, 100% evaluated dataset split that surgically preserves the intricate linguistic nuance of Hinglish vocabulary without demanding manual human transcription loops.
