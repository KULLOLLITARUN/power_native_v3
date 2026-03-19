"""
Step 12 — Smoke-test fine-tuning (150 samples, 1 epoch).
python step_12.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
import os
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path("/teamspace/studios/this_studio/power_native_v3")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MAX_TRAIN_SAMPLES = 150


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 12: Smoke-test fine-tuning")
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--parent_mlflow_run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")

    # C-15: setup_monitoring() FIRST
    from monitor import setup_monitoring, log_stage_start, log_stage_end
    setup_monitoring(
        run_id=run_id,
        logs_dir=PROJECT_ROOT / "logs",
        artifacts_dir=PROJECT_ROOT / "artifacts",
        base_dir=PROJECT_ROOT,
    )
    log_stage_start("step_12")
    t0 = time.perf_counter()

    smoke_ckpt_dir = PROJECT_ROOT / "artifacts" / run_id / "checkpoints" / "smoke"
    smoke_ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_path = PROJECT_ROOT / "data" / "processed" / "train_chatml.jsonl"
    if not train_path.exists():
        raise FileNotFoundError(f"[step_12] Missing: {train_path}. Run step_8 first.")

    # Load first 150 samples
    train_rows = []
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and len(train_rows) < MAX_TRAIN_SAMPLES:
                train_rows.append(json.loads(line))

    logging.info(f"[step_12] Smoke training with {len(train_rows)} samples")

    # Section 2.1: load model
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="Qwen/Qwen2.5-Coder-7B-Instruct",
        max_seq_length=2048,
        dtype=torch.bfloat16,
        load_in_4bit=True,
        trust_remote_code=True,
    )

    # Section 2.2: attach adapter
    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        lora_alpha=64,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=False,
    )

    # C-07: compute and assert trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    trainable_pct = trainable_params / all_params if all_params > 0 else 0.0

    assert trainable_params > 0 and trainable_pct > 0.0, (
        f"ImmediateHaltError: No trainable parameters detected. "
        f"trainable={trainable_params}, total={all_params}. "
        f"Adapter attachment failed."
    )
    model.print_trainable_parameters()
    logging.info(
        f"[step_12] Trainable params: {trainable_params:,} "
        f"({trainable_pct*100:.4f}% of {all_params:,})"
    )

    # MLflow child run
    mlflow_child_run_id = None
    try:
        import mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"file://{PROJECT_ROOT / 'artifacts' / 'mlruns'}"))
        mlflow.set_experiment(f"power_native_v3_{run_id}")
        parent_run_id = args.parent_mlflow_run_id
        if parent_run_id:
            with mlflow.start_run(run_id=parent_run_id):
                with mlflow.start_run(run_name="smoke_finetune", nested=True) as child:
                    mlflow_child_run_id = child.info.run_id
                    mlflow.log_params({
                        "trainable_params": trainable_params,
                        "all_params": all_params,
                        "trainable_pct": round(trainable_pct, 6),
                    })
        else:
            with mlflow.start_run(run_name=f"pipeline_{run_id}") as parent:
                with mlflow.start_run(run_name="smoke_finetune", nested=True) as child:
                    mlflow_child_run_id = child.info.run_id
                    mlflow.log_params({
                        "trainable_params": trainable_params,
                        "all_params": all_params,
                        "trainable_pct": round(trainable_pct, 6),
                    })
    except Exception as exc:
        logging.warning(f"[step_12] MLflow setup failed: {exc}")

    # Build HuggingFace Dataset
    from datasets import Dataset
    from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
    from transformers import TrainingArguments, TrainerCallback

    # Completion-only masking: loss only on assistant target JSON tokens.
    # Qwen chat template opens the assistant turn with <|im_start|>assistant\n
    def format_for_trainer(row):
        return {"text": tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )}

    hf_data = Dataset.from_list([format_for_trainer(r) for r in train_rows])

    response_template = "<|im_start|>assistant\n"
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
    )

    # Section 10.1 smoke config — use TrainingArguments (works with all TRL versions)
    training_args = TrainingArguments(
        output_dir=str(smoke_ckpt_dir),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=1e-4,
        weight_decay=0.01,
        warmup_steps=10,
        max_grad_norm=0.3,
        bf16=True,
        fp16=False,
        logging_steps=10,
        save_steps=50,
        save_total_limit=2,
        report_to="none",
    )

    # Single clean metric callback
    console_log_path = PROJECT_ROOT / "logs" / f"train_console_{run_id}.txt"
    metrics_log_path = PROJECT_ROOT / "logs" / f"train_metrics_{run_id}.jsonl"

    class _MetricCB(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            entry = {
                "step": state.global_step,
                "epoch": float(state.epoch or 0),
                "loss": logs.get("loss"),
                "grad_norm": logs.get("grad_norm"),
                "lr": logs.get("learning_rate"),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            with open(metrics_log_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(entry) + "\n")
            if mlflow_child_run_id and logs.get("loss") is not None:
                try:
                    import mlflow
                    with mlflow.start_run(run_id=mlflow_child_run_id):
                        mlflow.log_metric("train_loss", logs["loss"], step=state.global_step)
                except Exception as exc:
                    logging.warning(f"[step_12] MLflow metric log: {exc}")

    trainer = SFTTrainer(
        model=model,
        train_dataset=hf_data,
        data_collator=collator,
        args=training_args,
        dataset_text_field="text",
        packing=False,
        callbacks=[_MetricCB()],
    )

    # Attach FileHandler to capture all trainer logging output
    console_log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(str(console_log_path), mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(file_handler)

    logging.info("[step_12] Starting smoke training...")
    train_result = trainer.train()

    logging.getLogger().removeHandler(file_handler)
    file_handler.close()

    final_loss = train_result.training_loss if hasattr(train_result, "training_loss") else None
    logging.info(f"[step_12] Smoke training complete. final_loss={final_loss}")

    # Log final metrics
    try:
        import mlflow
        if mlflow_child_run_id:
            with mlflow.start_run(run_id=mlflow_child_run_id):
                if final_loss is not None:
                    mlflow.log_metric("final_train_loss", final_loss)
                mlflow.log_metric("trainable_params", trainable_params)
                mlflow.log_metric("all_params", all_params)
                mlflow.log_metric("trainable_pct", trainable_pct)
    except Exception as exc:
        logging.warning(f"[step_12] MLflow final metric log failed: {exc}")

    # Section 2.3: save model AND tokenizer
    logging.info(f"[step_12] Saving adapter + tokenizer to {smoke_ckpt_dir}")
    model.save_pretrained(str(smoke_ckpt_dir))
    tokenizer.save_pretrained(str(smoke_ckpt_dir))
    logging.info("[step_12] Checkpoint saved.")

    duration = time.perf_counter() - t0
    log_stage_end("step_12", "success", duration)
    logging.info(f"[step_12] Complete in {duration:.2f}s")


if __name__ == "__main__":
    main()