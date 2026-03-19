"""
Step 14 — Full QLoRA fine-tuning (3 epochs, with EpochEvalCallback).
python step_14.py --run_id <run_id>
"""
from __future__ import annotations

import argparse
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 14: Full QLoRA fine-tuning")
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--parent_mlflow_run_id", type=str, default=None)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    started_at = datetime.now(timezone.utc).isoformat()

    # C-15: setup_monitoring() FIRST
    from monitor import setup_monitoring, log_stage_start, log_stage_end, stop_monitoring
    setup_monitoring(
        run_id=run_id,
        logs_dir=PROJECT_ROOT / "logs",
        artifacts_dir=PROJECT_ROOT / "artifacts",
        base_dir=PROJECT_ROOT,
    )
    log_stage_start("step_14")
    t0 = time.perf_counter()

    full_ckpt_dir = PROJECT_ROOT / "artifacts" / run_id / "checkpoints" / "full"
    final_ckpt_dir = PROJECT_ROOT / "artifacts" / run_id / "checkpoints" / "final"
    full_ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_path = PROJECT_ROOT / "data" / "processed" / "train_chatml.jsonl"
    val_path = PROJECT_ROOT / "data" / "processed" / "val_chatml.jsonl"
    smoke_bank = PROJECT_ROOT / "data" / "prompt_banks" / "smoke_test_prompts.jsonl"

    for p in [train_path, val_path, smoke_bank]:
        if not p.exists():
            raise FileNotFoundError(f"[step_14] Missing: {p}")

    # Load datasets
    def load_jsonl(path):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    train_rows = load_jsonl(train_path)
    val_rows = load_jsonl(val_path)
    logging.info(f"[step_14] train={len(train_rows)} val={len(val_rows)}")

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

    # C-07: assert trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    trainable_pct = trainable_params / all_params if all_params > 0 else 0.0
    assert trainable_params > 0 and trainable_pct > 0.0, (
        f"ImmediateHaltError: No trainable parameters. "
        f"trainable={trainable_params}, total={all_params}."
    )
    model.print_trainable_parameters()
    logging.info(
        f"[step_14] Trainable: {trainable_params:,} ({trainable_pct*100:.4f}% of {all_params:,})"
    )

    # MLflow setup
    mlflow_child_run_id = None
    try:
        import mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"file://{PROJECT_ROOT / 'artifacts' / 'mlruns'}"))
        mlflow.set_experiment(f"power_native_v3_{run_id}")
        parent_run_id = args.parent_mlflow_run_id
        ctx = (mlflow.start_run(run_id=parent_run_id) if parent_run_id
               else mlflow.start_run(run_name=f"pipeline_{run_id}"))
        with ctx:
            with mlflow.start_run(run_name="full_finetune", nested=True) as child:
                mlflow_child_run_id = child.info.run_id
                mlflow.log_params({
                    "trainable_params": trainable_params,
                    "all_params": all_params,
                    "trainable_pct": round(trainable_pct, 6),
                    "num_train_epochs": 3,
                    "learning_rate": 1e-4,
                })
    except Exception as exc:
        logging.warning(f"[step_14] MLflow setup failed: {exc}")

    # Build HF datasets
    from datasets import Dataset
    from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
    from transformers import TrainingArguments, TrainerCallback

    def format_row(row):
        return {"text": tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=False
        )}

    hf_train = Dataset.from_list([format_row(r) for r in train_rows])
    hf_val = Dataset.from_list([format_row(r) for r in val_rows])

    # Completion-only masking: loss only on assistant target JSON tokens.
    response_template = "<|im_start|>assistant\n"
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
    )

    metrics_log_path = PROJECT_ROOT / "logs" / f"train_metrics_{run_id}.jsonl"
    console_log_path = PROJECT_ROOT / "logs" / f"train_console_{run_id}.txt"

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
                "val_loss": logs.get("eval_loss"),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            with open(metrics_log_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(entry) + "\n")
            if mlflow_child_run_id:
                try:
                    import mlflow
                    with mlflow.start_run(run_id=mlflow_child_run_id):
                        if logs.get("loss") is not None:
                            mlflow.log_metric("train_loss", logs["loss"], step=state.global_step)
                        if logs.get("eval_loss") is not None:
                            mlflow.log_metric("val_loss", logs["eval_loss"], step=state.global_step)
                        if logs.get("learning_rate") is not None:
                            mlflow.log_metric("lr", logs["learning_rate"], step=state.global_step)
                        if logs.get("grad_norm") is not None:
                            mlflow.log_metric("grad_norm", logs["grad_norm"], step=state.global_step)
                except Exception as exc:
                    logging.warning(f"[step_14] MLflow metric log failed: {exc}")

    # Section 10.2 full config — use TrainingArguments (works with all TRL versions)
    training_args = TrainingArguments(
        output_dir=str(full_ckpt_dir),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=3,
        learning_rate=1e-4,
        weight_decay=0.01,
        warmup_steps=50,
        max_grad_norm=0.3,
        bf16=True,
        fp16=False,
        logging_steps=10,
        save_steps=200,
        eval_strategy="steps",
        eval_steps=200,
        load_best_model_at_end=True,
        save_total_limit=3,
        report_to="none",  # MLflow logged manually via _MetricCB
        metric_for_best_model="eval_loss",
    )

    # Instantiate EpochEvalCallback (Section 11.2)
    from epoch_eval_callback import EpochEvalCallback
    epoch_cb = EpochEvalCallback(
        smoke_bank_path=smoke_bank,
        artifacts_dir=PROJECT_ROOT / "artifacts" / run_id,
        tokenizer=tokenizer,
        run_id=run_id,
        mlflow_run_id=mlflow_child_run_id,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=hf_train,
        eval_dataset=hf_val,
        data_collator=collator,
        args=training_args,
        dataset_text_field="text",
        packing=False,
        callbacks=[epoch_cb, _MetricCB()],
    )

    # Attach FileHandler to capture all trainer logging output
    console_log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(str(console_log_path), mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(file_handler)

    logging.info("[step_14] Starting full training...")
    train_result = trainer.train()
    completed_at = datetime.now(timezone.utc).isoformat()

    logging.getLogger().removeHandler(file_handler)
    file_handler.close()

    final_loss = getattr(train_result, "training_loss", None)
    best_step = getattr(trainer.state, "best_model_checkpoint", None)
    logging.info(f"[step_14] Training complete. final_loss={final_loss} best_step={best_step}")

    # Section 2.3: save best model AND tokenizer to final.
    # FIX: with load_best_model_at_end=True, HuggingFace Trainer reloads the
    # best checkpoint weights back into trainer.model before returning from
    # trainer.train(). We save trainer.model explicitly (not the local `model`
    # variable) to guarantee we capture those reloaded weights.
    logging.info(f"[step_14] Saving final checkpoint to {final_ckpt_dir}")
    trainer.model.save_pretrained(str(final_ckpt_dir))
    tokenizer.save_pretrained(str(final_ckpt_dir))

    # Save run_config.json
    import os
    run_config = {
        "model_name": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "run_id": run_id,
        "started_at": started_at,
        "completed_at": completed_at,
        "num_train_epochs": 3,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "warmup_steps": 50,
        "max_grad_norm": 0.3,
        "max_seq_length": 2048,
        "lora_r": 32,
        "lora_alpha": 64,
        "train_data": str(train_path),
        "val_data": str(val_path),
        "final_train_loss": final_loss,
        "best_checkpoint_step": best_step,
        "trainable_params": trainable_params,
        "all_params": all_params,
        "trainable_pct": trainable_pct,
    }
    rc_tmp = Path(str(final_ckpt_dir / "run_config.json") + ".tmp")
    with open(rc_tmp, "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)
    os.replace(rc_tmp, final_ckpt_dir / "run_config.json")

    # Log final metrics to MLflow
    total_time = time.perf_counter() - t0
    try:
        import mlflow
        if mlflow_child_run_id:
            with mlflow.start_run(run_id=mlflow_child_run_id):
                if final_loss is not None:
                    mlflow.log_metric("final_train_loss", final_loss)
                mlflow.log_metric("total_training_time_seconds", total_time)
                mlflow.log_metric("trainable_params", trainable_params)
                mlflow.log_metric("trainable_pct", trainable_pct)
                if best_step:
                    mlflow.log_param("best_checkpoint_step", best_step)
    except Exception as exc:
        logging.warning(f"[step_14] MLflow final log failed: {exc}")

    stop_monitoring()
    log_stage_end("step_14", "success", total_time)
    logging.info(f"[step_14] Complete in {total_time:.2f}s")


if __name__ == "__main__":
    main()