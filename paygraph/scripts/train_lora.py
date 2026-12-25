"""LoRA / QLoRA fine-tuning launcher for dispute adjudication traces.

Install dependencies first:
    pip install -e ".[ml]"

Usage:
    python3 paygraph/scripts/train_lora.py \
      --config paygraph/configs/lora_llama31_8b.yaml \
      --train-jsonl reports/generated/dispute_sft_traces.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Llama-3.1-8B with LoRA on adjudication traces.")
    parser.add_argument("--config", default="paygraph/configs/lora_llama31_8b.yaml")
    parser.add_argument("--train-jsonl", required=True)
    args = parser.parse_args()

    try:
        import torch
        import yaml
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:
        raise SystemExit("Install ML dependencies first: pip install -e '.[ml]'") from exc

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model_name = cfg["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("json", data_files=args.train_jsonl, split="train")

    def format_row(example):
        text = tokenizer.apply_chat_template(example["messages"], tokenize=False)
        tokens = tokenizer(text, truncation=True, max_length=cfg["training"]["max_seq_length"])
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    tokenized = dataset.map(format_row, remove_columns=dataset.column_names)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if cfg.get("torch_dtype") == "bfloat16" else torch.float16,
        device_map="auto",
    )
    lora_cfg = LoraConfig(**cfg["lora"])
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_cfg = cfg["training"]
    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_ratio=train_cfg["warmup_ratio"],
        num_train_epochs=train_cfg["num_train_epochs"],
        bf16=train_cfg["bf16"],
        logging_steps=train_cfg["logging_steps"],
        save_strategy=train_cfg["save_strategy"],
        seed=train_cfg["seed"],
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized)
    trainer.train()
    model.save_pretrained(train_cfg["output_dir"])
    tokenizer.save_pretrained(train_cfg["output_dir"])


if __name__ == "__main__":
    main()
