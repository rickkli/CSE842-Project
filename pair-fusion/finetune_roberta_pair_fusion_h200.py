#!/usr/bin/env python3
# Modified by Cursor: flat 6-way RoBERTa with prefix/tail pair fusion (PAN Task 2).
"""Fine-tune RoBERTa on PAN Task 2 with two-segment pair encoding and fused classifier.

Tokenizer(prefix, tail) preserves segment boundaries via token_type_ids.
Classifier input: [CLS; mean(prefix); mean(tail); |prefix - tail|] -> 6 classes.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import ClassLabel
from pan_task2_dataset import load_pan_task2_jsonl
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (
    AutoConfig,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedModel,
    RobertaConfig,
    RobertaModel,
    Trainer,
    TrainingArguments,
)

FLAT_LABELS = list(range(6))


def clean_text(text: str) -> str:
    text = str(text).replace("\n", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", text).strip()


def split_prefix_tail(text: str) -> tuple[str, str]:
    raw = str(text)
    if "_SEP_" in raw:
        left, right = raw.split("_SEP_", 1)
        prefix = clean_text(left)
        tail = clean_text(right)
        return prefix, tail if tail else prefix
    merged = clean_text(raw.replace("_SEP_", " "))
    return merged, merged


def _masked_mean_pool(last_hidden_state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(dtype=last_hidden_state.dtype)
    denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    summed = (last_hidden_state * mask_f.unsqueeze(-1)).sum(dim=1)
    pooled = summed / denom
    empty = (mask_f.sum(dim=1) < 0.5).unsqueeze(-1)
    cls = last_hidden_state[:, 0, :]
    return torch.where(empty, cls, pooled)


class PairFusionRobertaConfig(RobertaConfig):
    model_type = "pair_fusion_roberta"


class PairFusionRobertaForSequenceClassification(PreTrainedModel):
    config_class = PairFusionRobertaConfig

    def __init__(self, config: PairFusionRobertaConfig):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.roberta = RobertaModel(config)
        hidden = config.hidden_size
        fusion_dim = hidden * 4
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(fusion_dim, config.num_labels)
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        return_dict=True,
        **kwargs,
    ):
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        last_hidden = outputs.last_hidden_state
        if outputs.pooler_output is not None:
            cls = outputs.pooler_output
        else:
            cls = last_hidden[:, 0, :]

        if token_type_ids is None:
            prefix = cls
            tail = cls
        else:
            prefix_mask = (token_type_ids == 0) & attention_mask.bool()
            tail_mask = (token_type_ids == 1) & attention_mask.bool()
            prefix = _masked_mean_pool(last_hidden, prefix_mask)
            tail = _masked_mean_pool(last_hidden, tail_mask)

        diff = torch.abs(prefix - tail)
        fused = torch.cat([cls, prefix, tail, diff], dim=-1)
        logits = self.classifier(self.dropout(fused))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)

        return {"loss": loss, "logits": logits}


class PairFusionDataCollator(DataCollatorWithPadding):
    """Pad batches; ensure token_type_ids are long."""

    def __call__(self, features):
        batch = super().__call__(features)
        if "token_type_ids" in batch:
            batch["token_type_ids"] = batch["token_type_ids"].long()
        return batch


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    predictions = np.argmax(np.asarray(logits), axis=-1)
    labels = np.asarray(labels).reshape(-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_macro": f1_score(
            labels, predictions, labels=FLAT_LABELS, average="macro", zero_division=0
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="RoBERTa pair fusion (prefix/tail) fine-tuning on an H200"
    )
    parser.add_argument("--data-dir", default="pan25-generative-ai-detection-task2-train")
    parser.add_argument("--output-dir", default="roberta_pan_task2_pair_fusion_finetune")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tokenizer-workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Resume from a saved checkpoint")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available: submit this job to an NVIDIA GPU node.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This job requires a GPU that supports BF16 (such as H200).")

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Pair fusion | max_length=", args.max_length, flush=True)

    data_dir = Path(args.data_dir)
    for name in ("train.jsonl", "dev.jsonl"):
        if not (data_dir / name).is_file():
            raise FileNotFoundError(f"Missing dataset file: {data_dir / name}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_id = "FacebookAI/roberta-base"

    raw = load_pan_task2_jsonl(data_dir)

    def normalize_labels(batch):
        return {"label": [int(value) for value in batch["label"]]}

    raw = raw.map(normalize_labels, batched=True, desc="Normalize labels")
    raw = raw.cast_column("label", ClassLabel(names=[str(i) for i in FLAT_LABELS]))
    train_val = raw["train"].train_test_split(
        test_size=args.val_fraction, seed=args.seed, stratify_by_column="label"
    )
    train_data = train_val["train"]
    val_data = train_val["test"]
    dev_data = raw["dev"]
    print(
        f"Examples: train={len(train_data)}, val={len(val_data)}, dev={len(dev_data)}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    def tokenize_batch(batch):
        pairs = [split_prefix_tail(t) for t in batch["text"]]
        prefixes, tails = zip(*pairs, strict=True)
        encodings = tokenizer(
            list(prefixes),
            list(tails),
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )
        encodings["labels"] = batch["label"]
        return encodings

    train_data = train_data.map(
        tokenize_batch,
        batched=True,
        num_proc=args.tokenizer_workers,
        remove_columns=train_data.column_names,
        desc="Tokenize training set (pair)",
    )
    val_data = val_data.map(
        tokenize_batch,
        batched=True,
        num_proc=args.tokenizer_workers,
        remove_columns=val_data.column_names,
        desc="Tokenize validation set (pair)",
    )
    dev_data = dev_data.map(
        tokenize_batch,
        batched=True,
        num_proc=args.tokenizer_workers,
        remove_columns=dev_data.column_names,
        desc="Tokenize development set (pair)",
    )

    AutoConfig.register("pair_fusion_roberta", PairFusionRobertaConfig)
    config = PairFusionRobertaConfig.from_pretrained(
        model_id,
        num_labels=len(FLAT_LABELS),
        id2label={i: str(i) for i in FLAT_LABELS},
        label2id={str(i): i for i in FLAT_LABELS},
    )
    model = PairFusionRobertaForSequenceClassification(config)
    pretrained = RobertaModel.from_pretrained(model_id)
    model.roberta.load_state_dict(pretrained.state_dict())
    del pretrained

    print("Trainable parameters:", sum(p.numel() for p in model.parameters()), flush=True)

    steps_per_epoch = max(1, (len(train_data) + args.batch_size - 1) // args.batch_size)
    warmup_steps = max(1, int(0.05 * steps_per_epoch * args.epochs))

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        lr_scheduler_type="linear",
        bf16=True,
        fp16=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=PairFusionDataCollator(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    print("Trainer device:", training_args.device, flush=True)

    train_result = trainer.train(resume_from_checkpoint=True if args.resume else None)
    best_dir = output_dir / "best_model"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    test_result = trainer.predict(dev_data, metric_key_prefix="dev")
    y_true = np.asarray(test_result.label_ids).reshape(-1)
    logits = test_result.predictions
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    y_pred = np.argmax(np.asarray(logits), axis=-1)

    report = classification_report(
        y_true,
        y_pred,
        labels=FLAT_LABELS,
        target_names=[str(i) for i in FLAT_LABELS],
        zero_division=0,
        digits=4,
    )
    print("\nPAN development set classification report:\n" + report, flush=True)

    method_note = (
        "Flat RoBERTa with pair fusion: tokenizer(prefix, tail); "
        "classifier on [CLS, mean(prefix), mean(tail), |prefix-tail|].\n"
        f"max_length={args.max_length}\n"
    )
    (output_dir / "classification_report.txt").write_text(method_note + report)
    (output_dir / "confusion_matrix.json").write_text(
        json.dumps(confusion_matrix(y_true, y_pred, labels=FLAT_LABELS).tolist(), indent=2)
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(
            {
                "training": train_result.metrics,
                "development": test_result.metrics,
                "max_length": args.max_length,
                "architecture": "pair_fusion_roberta",
            },
            indent=2,
            default=float,
        )
    )
    (output_dir / "training_log.json").write_text(
        json.dumps(trainer.state.log_history, indent=2, default=float)
    )

    with (output_dir / "dev_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row_index", "true_label", "predicted_label"])
        for i, (actual, predicted) in enumerate(zip(y_true, y_pred)):
            writer.writerow([i, int(actual), int(predicted)])

    print(f"\nFinished. Best model and results saved in: {output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()