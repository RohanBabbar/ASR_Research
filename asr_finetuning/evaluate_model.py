import os
os.environ["HF_HOME"] = "./hf_cache"
os.environ["HF_DATASETS_CACHE"] = "./hf_cache"
import evaluate
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import datasets
from datasets import load_dataset
datasets.config.AUDIO_DECODE_BACKEND = "soundfile"
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

print("Loading FLEURS Hindi test dataset...")
# FLEURS Hindi language code is 'hi_in'
import requests
import pandas as pd
import io
import tarfile
from datasets import Dataset, Audio

os.system("curl -L -s https://huggingface.co/datasets/google/fleurs/resolve/main/data/hi_in/test.tsv -o test.tsv")
os.system("curl -L -s https://huggingface.co/datasets/google/fleurs/resolve/main/data/hi_in/audio/test.tar.gz -o test.tar.gz")
if not os.path.exists("test"):
    os.system("tar -xzf test.tar.gz")
df = pd.read_csv("test.tsv", sep="\t", header=None)
records = []
for _, row in df.iterrows():
    audio_path = os.path.join("test", row[1])
    if os.path.exists(audio_path):
        records.append({"audio": audio_path, "transcription": row[3]})

fleurs_hi = Dataset.from_pandas(pd.DataFrame(records))
print(f"Loaded {len(fleurs_hi)} samples from FLEURS test part.")

processor = WhisperProcessor.from_pretrained("openai/whisper-small", language="Hindi", task="transcribe")
metric = evaluate.load("wer")

def evaluate_model(model_id_or_path):
    print(f"\nEvaluating {model_id_or_path} ...")
    model = WhisperForConditionalGeneration.from_pretrained(model_id_or_path)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    
    # Use GPU/MPS if available
    device = "cuda" if model.device.type == "cuda" else "cpu"
    # Actually if MPS is available
    import torch
    if torch.backends.mps.is_available():
        device = "mps"
    
    model.to(device)
    model.eval()
    
    predictions = []
    references = []
    
    # Process in batches to avoid OOM
    batch_size = 16
    for i in range(0, len(fleurs_hi), batch_size):
        batch = fleurs_hi[i:i+batch_size]
        audio_arrays = []
        import soundfile as sf
        import scipy.signal
        for audio_path in batch["audio"]:
            y, sr = sf.read(audio_path)
            if len(y.shape) > 1:
                y = y.mean(axis=1) # mix to mono
            if sr != 16000:
                num_samples = int(len(y) * 16000 / sr)
                y = scipy.signal.resample(y, num_samples)
            audio_arrays.append(y)
        
        # Extract features
        input_features = processor(audio_arrays, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        
        # Generate
        with torch.no_grad():
            predicted_ids = model.generate(input_features, forced_decoder_ids=processor.get_decoder_prompt_ids(language="hi", task="transcribe"))
        
        # Decode
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)
        predictions.extend(transcription)
        references.extend(batch["transcription"])
        
        print(f"Processed {min(i+batch_size, len(fleurs_hi))}/{len(fleurs_hi)} samples")
        
    wer = 100 * metric.compute(predictions=predictions, references=references)
    print(f"WER for {model_id_or_path}: {wer:.2f}")
    return wer

def main():
    baseline_model = "openai/whisper-small"
    finetuned_model = "./whisper-small-hi-joshtalks-final"
    
    results = []
    
    print("=== Evaluating Baseline Model ===")
    baseline_wer = evaluate_model(baseline_model)
    results.append({"Model": "Whisper-small (Baseline)", "WER (%)": round(baseline_wer, 2)})
    
    print("\n=== Evaluating Fine-tuned Model ===")
    if os.path.exists(finetuned_model):
        finetuned_wer = evaluate_model(finetuned_model)
        results.append({"Model": "Whisper-small (Fine-tuned)", "WER (%)": round(finetuned_wer, 2)})
    else:
        print(f"Fine-tuned model not found at {finetuned_model}. Skipping evaluation.")
        results.append({"Model": "Whisper-small (Fine-tuned)", "WER (%)": "N/A"})
    
    # Report in structured table
    df_results = pd.DataFrame(results)
    print("\n=== Final Results ===")
    print(df_results.to_markdown(index=False))
    
    # Save results to CSV
    df_results.to_csv("wer_results.csv", index=False)
    print("\nResults saved to wer_results.csv")

if __name__ == "__main__":
    main()
