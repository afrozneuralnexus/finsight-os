"""Optional QLoRA fine-tuning (run on a CUDA GPU, NOT on Streamlit Cloud).

    pip install -r requirements.txt -r requirements-gpu.txt
    python finetune/train_qlora.py --data finetune/starter_dataset.jsonl --out finetune/adapter

The bundled starter set is a *demo only*. Use reviewed, licensed data and a held-out
evaluation before using a fine-tuned model for anything that matters.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finsight.config import CFG  # noqa: E402

SYSTEM = "You are FinSight-OS, an open-source financial intelligence assistant."


def load_examples(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print("Skipping malformed JSONL line")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="finetune/starter_dataset.jsonl")
    ap.add_argument("--out", default="finetune/adapter")
    ap.add_argument("--model", default=CFG.local_model)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        sys.exit("A CUDA GPU is required for QLoRA fine-tuning.")

    examples = load_examples(Path(args.data))
    if len(examples) < 2:
        sys.exit("Need at least 2 training examples.")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def fmt(ex):
        user = ex["instruction"] + (("\n\n" + ex["input"]) if ex.get("input") else "")
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                {"role": "assistant", "content": ex["output"]}]
        return {"text": tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)}

    ds = Dataset.from_list(examples).map(fmt)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto", torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=CFG.lora_r, lora_alpha=CFG.lora_alpha, lora_dropout=CFG.lora_dropout,
        target_modules=list(CFG.lora_target_modules), bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    cfg = SFTConfig(
        output_dir=str(Path(args.out) / "checkpoints"), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, logging_steps=5, save_strategy="no", bf16=True,
        max_seq_length=args.max_seq_len, dataset_text_field="text", report_to=[],
        gradient_checkpointing=True)
    SFTTrainer(model=model, args=cfg, train_dataset=ds).train()

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"Adapter saved to {args.out}")


if __name__ == "__main__":
    main()
