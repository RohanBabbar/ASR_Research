# Methodology Summary

## 1. How you detected the disfluencies
We utilized standard Natural Language Processing (NLP) techniques over the provided Google Cloud Speech-to-Text (`.json`) segment metadata. We applied Regular Expressions to exactly map typical recorded Hindi disfluencies (fillers like "हम्म", "आह", "उम", "अह", "ओह") alongside a custom backtracking logic designed to latch onto non-lexical word repetition behaviors typical of human stuttering / hesitation contexts.

## 2. How you clipped the audio segment from the complete recording
We used the `soundfile` library to read each absolute `.wav` recording strictly once into short-term memory to negate heavy File I/O delays. For every iteration where a tracked segment triggered our disfluency rules, we translated its inherent raw timestamp boundary arrays (`start` and `end` mapped via sample-rate `16000/wav-native`) explicitly into sample indexes, directly clipping and allocating the localized audio array sequences back into strict `.wav` outputs within our dataset bucket.

## 3. Any preprocessing/normalization applied
No destructive dynamic-range normalization (e.g., loudness adjustments or destructive noise filters) was forcefully overlaid to keep the audio purely consistent with the original training set quality. The only programmatic processing applied inherently checked against edge-case NaN/empty duration parsing prior to generating the curated segmented lists.
