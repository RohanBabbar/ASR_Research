import os
import json
import librosa
import soundfile as sf
import pandas as pd
from datasets import Dataset, Audio
from concurrent.futures import ThreadPoolExecutor
import requests
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = "downloaded_data"
SEGMENTS_DIR = "segments"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(SEGMENTS_DIR, exist_ok=True)

df = pd.read_csv('dataset.csv')

def fix_url(url):
    if pd.isna(url): return ""
    return str(url).replace("joshtalks-data-collection/hq_data/hi", "upload_goai")

def download_file(url, out_path):
    if os.path.exists(out_path): return True
    url = fix_url(url)
    try:
        with requests.get(url, stream=True, timeout=15) as r:
            r.raise_for_status()
            with open(out_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=65536):
                    f.write(chunk)
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return False

def download_row(row):
    audio_url = row['rec_url_gcp']
    transcript_url = row['transcription_url_gcp']
    rec_id = row['recording_id']
    
    a_ok = download_file(audio_url, os.path.join(DATA_DIR, f"{rec_id}.wav"))
    t_ok = download_file(transcript_url, os.path.join(DATA_DIR, f"{rec_id}.json"))
    return a_ok and t_ok

print("Downloading dataset files...")
with ThreadPoolExecutor(max_workers=8) as exc:
    results = list(exc.map(download_row, [row for _, row in df.iterrows()]))
print(f"Downloaded {sum(results)} out of {len(df)} files successfully.")

print("Extracting segments...")
records = []
for index, row in df.iterrows():
    rec_id = row['recording_id']
    audio_path = os.path.join(DATA_DIR, f"{rec_id}.wav")
    transcript_path = os.path.join(DATA_DIR, f"{rec_id}.json")
    
    if not os.path.exists(audio_path) or not os.path.exists(transcript_path):
        continue
        
    try:
        with open(transcript_path, 'r', encoding='utf-8') as f:
            t_data = json.load(f)
            
        y, sr = sf.read(audio_path)
        if len(y.shape) > 1:
            y = y.mean(axis=1) # convert to mono if stereo
        
        for i, segment in enumerate(t_data):
            start = segment.get('start', 0)
            end = segment.get('end', 0)
            text = segment.get('text', '').strip()
            
            if not text: continue
                
            duration = end - start
            if duration <= 0 or duration > 30.0: continue
                
            start_sample = int(start * sr)
            end_sample = int(end * sr)
            y_segment = y[start_sample:end_sample]
            
            if len(y_segment) < sr * 0.5: continue
            
            seg_filename = f"{rec_id}_{i}.wav"
            seg_path = os.path.join(SEGMENTS_DIR, seg_filename)
            sf.write(seg_path, y_segment, sr)
            
            records.append({
                "audio": seg_path,
                "text": text,
            })
    except Exception as e:
        print(f"Failed to process {rec_id}: {e}")

print(f"Total valid segments extracted: {len(records)}")

if len(records) > 0:
    hf_dataset = Dataset.from_pandas(pd.DataFrame(records))
    hf_dataset = hf_dataset.train_test_split(test_size=0.1, seed=42)
    hf_dataset.save_to_disk("processed_dataset")
    print("Dataset saved to 'processed_dataset'")
else:
    print("No valid segments found!")
