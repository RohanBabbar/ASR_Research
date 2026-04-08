import os
os.environ["HF_HOME"] = "./hf_cache"
os.environ["HF_DATASETS_CACHE"] = "./hf_cache"
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from datasets import load_from_disk
import datasets
datasets.config.AUDIO_DECODE_BACKEND = "soundfile"
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

feature_extractor = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-small", language="Hindi", task="transcribe")
processor = WhisperProcessor.from_pretrained("openai/whisper-small", language="Hindi", task="transcribe")

import datasets
import soundfile as sf
import librosa
datasets.config.AUDIO_DECODE_BACKEND = "soundfile"

# We must bypass Audio feature casting so it won't crash on decode
print("Loading dataset...")
dataset = load_from_disk("processed_dataset")
print(f"Dataset splits: {dataset}")

def prepare_dataset(batch):
    audio_path = batch["audio"]["path"] if isinstance(batch["audio"], dict) and "path" in batch["audio"] else batch["audio"]
    # Handle the fact it might be natively loaded or just a path string
    if isinstance(audio_path, str):
        y, sr = sf.read(audio_path)
        if len(y.shape) > 1:
            y = y.mean(axis=1) # convert to mono
    else:
        y, sr = batch["audio"]["array"], batch["audio"]["sampling_rate"]

    if sr != 16000:
        import scipy.signal
        num_samples = int(len(y) * 16000 / sr)
        y = scipy.signal.resample(y, num_samples)
        sr = 16000
    batch["input_features"] = feature_extractor(y, sampling_rate=sr).input_features[0]
    batch["labels"] = tokenizer(batch["text"]).input_ids
    return batch

print("Preparing dataset (extracting features and tokenizing)...")
dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names["train"], num_proc=4)

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

import evaluate
metric = evaluate.load("wer")
def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = tokenizer.pad_token_id
    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    wer = 100 * metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}

model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
model.config.forced_decoder_ids = None
model.config.suppress_tokens = []

training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-small-hi-joshtalks",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=1e-5,
    warmup_steps=50,
    max_steps=200, 
    gradient_checkpointing=False,
    fp16=torch.backends.mps.is_available() is False and torch.cuda.is_available(),
    eval_strategy="steps",
    per_device_eval_batch_size=1,
    predict_with_generate=True,
    generation_max_length=225,
    save_steps=100,
    eval_steps=100,
    logging_steps=25,
    report_to="none",
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    push_to_hub=False,
)

trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    tokenizer=processor.feature_extractor,
)

print("Starting training...")
trainer.train()

print("Saving final model...")
trainer.save_model("./whisper-small-hi-joshtalks-final")
processor.save_pretrained("./whisper-small-hi-joshtalks-final")
