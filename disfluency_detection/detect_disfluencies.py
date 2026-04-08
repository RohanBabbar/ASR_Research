import os
import json
import glob
import re
import csv
import soundfile as sf

DATA_DIR = "/Users/rohanbabbar/Projects/Josh_Tasks/downloaded_data"
OUTPUT_DIR = "/Users/rohanbabbar/Projects/Josh_Tasks/Question 2/disfluency_clips"
CSV_PATH = "/Users/rohanbabbar/Projects/Josh_Tasks/Question 2/disfluency_dataset.csv"

# Regex for common Hindi fillers and hesitations
filler_pattern = re.compile(r'\b(अह|उम|उम्म|हम्म|आह|ओह|हूँ|हैं)\b')
# Regex for word repetitions (basic false starts or stutters)
# Captures word followed by exactly the same word (separated by space)
repetition_pattern = re.compile(r'\b(\w+)\s+\1\b')

records = []

json_files = glob.glob(os.path.join(DATA_DIR, "*.json"))
for jf in json_files:
    recording_id = os.path.basename(jf).split(".")[0]
    wav_path = os.path.join(DATA_DIR, f"{recording_id}.wav")
    
    if not os.path.exists(wav_path):
        continue
        
    try:
        with open(jf, "r", encoding="utf-8") as f:
            segments = json.load(f)
    except Exception as e:
        print(f"Error loading {jf}: {e}")
        continue
    
    # Process each segment
    for i, seg in enumerate(segments):
        text = seg.get("text", "")
        start = seg.get("start", 0.0)
        end = seg.get("end", 0.0)
        
        disfluencies = []
        # Check fillers
        fillers = filler_pattern.findall(text)
        if fillers:
            disfluencies.extend([f"filler:{f}" for f in fillers])
            
        # Check repetitions
        repetitions = repetition_pattern.findall(text)
        if repetitions:
            # exclude some common grammatical repetitions in Hindi if possible
            # But for dataset curation, these are good candidates
            disfluencies.extend([f"repetition:{r}" for r in repetitions])
            
        if disfluencies:
            records.append({
                "recording_id": recording_id,
                "segment_index": i,
                "start": start,
                "end": end,
                "text": text,
                "disfluency_types": ", ".join(disfluencies),
                "wav_path": wav_path
            })

from collections import defaultdict
records_by_rec = defaultdict(list)
for r in records:
    records_by_rec[r["recording_id"]].append(r)

print(f"Found {len(records)} segments with potential disfluencies.")

output_rows = []
for recording_id, match_segs in records_by_rec.items():
    if not match_segs:
        continue
    wav_path = match_segs[0]["wav_path"]
    try:
        y, sr = sf.read(wav_path)
    except Exception as e:
        print(f"Error loading {wav_path}: {e}")
        continue
        
    for r in match_segs:
        try:
            start_samp = int(r["start"] * sr)
            end_samp = int(r["end"] * sr)
            clip = y[start_samp:end_samp]
            
            clip_name = f"{r['recording_id']}_seg{r['segment_index']}.wav"
            clip_path = os.path.join(OUTPUT_DIR, clip_name)
            sf.write(clip_path, clip, sr)
            
            output_rows.append({
                "Recording ID": r["recording_id"],
                "Segment Start": r["start"],
                "Segment End": r["end"],
                "Disfluency Detected": r["disfluency_types"],
                "Segment Text": r["text"],
                "Audio Link": os.path.relpath(clip_path, os.path.dirname(CSV_PATH))
            })
        except Exception as e:
            print(f"Error processing {r['recording_id']} segment {r['segment_index']}: {e}")

print(f"Processed {len(output_rows)} clips.")

with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
    if output_rows:
        writer = csv.DictWriter(f, fieldnames=output_rows[0].keys())
        writer.writeheader()
        writer.writerows(output_rows)

print(f"Saved {len(output_rows)} entries to {CSV_PATH}")
