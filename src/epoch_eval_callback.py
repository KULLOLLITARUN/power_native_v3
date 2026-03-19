"""
src/epoch_eval_callback.py — Per-epoch evaluation callback (Section 11.2).
Saves checkpoint, loads via Unsloth for_inference, runs eval on smoke bank.
"""
from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Optional

import torch

# Lazy imports inside methods to avoid circular dependency at import time (R-10)


class EpochEvalCallback:
    """
    Trainer callback that runs evaluation at the end of each epoch.
    Uses SMOKE bank only per epoch. Full bank used only in Steps 10 and 16.
    """

    def __init__(
        self,
        smoke_bank_path: Path,
        artifacts_dir: Path,
        tokenizer,
        run_id: str,
        mlflow_run_id: Optional[str] = None,
    ):
        self.smoke_bank_path = Path(smoke_bank_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.tokenizer = tokenizer
        self.run_id = run_id
        self.mlflow_run_id = mlflow_run_id

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        """Called by SFTTrainer at end of each epoch."""
        # Lazy imports to avoid circular deps at module load time (R-10)
        from unsloth import FastLanguageModel
        from eval_runner import run_eval
        from prompts.prompt_builder import PromptMode

        epoch = int(state.epoch)
        checkpoint_dir = Path(args.output_dir) / f"epoch_{epoch}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        logging.info(f"[EpochEvalCallback] Epoch {epoch} ended. Saving to {checkpoint_dir}")

        # Save model AND tokenizer (Section 2.3 contract)
        model.save_pretrained(str(checkpoint_dir))
        self.tokenizer.save_pretrained(str(checkpoint_dir))

        logging.info(f"[EpochEvalCallback] Checkpoint saved. Loading for inference...")

        # Load via Unsloth for_inference — identical path to Step 16 (C-10)
        eval_model, eval_tok = FastLanguageModel.from_pretrained(
            model_name=str(checkpoint_dir),
            max_seq_length=2048,
            dtype=torch.bfloat16,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(eval_model)  # C-06

        output_dir = self.artifacts_dir / f"evaluation/epoch_{epoch}"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Run BOTH modes on SMOKE bank only (Section 11.2)
        for mode in [PromptMode.ZERO_SHOT, PromptMode.FEW_SHOT]:
            try:
                run_eval(
                    model=eval_model,
                    tokenizer=eval_tok,
                    prompt_bank_path=self.smoke_bank_path,
                    output_dir=output_dir,
                    run_id=self.run_id,
                    mode=mode,
                    eval_label=f"epoch_{epoch}",
                    mlflow_run_id=self.mlflow_run_id,
                )
            except Exception as exc:
                logging.error(f"[EpochEvalCallback] eval failed mode={mode.value}: {exc}")

        # Clean up eval model to free VRAM
        del eval_model, eval_tok
        torch.cuda.empty_cache()
        gc.collect()

        logging.info(f"[EpochEvalCallback] Epoch {epoch} eval complete.")
        return control
