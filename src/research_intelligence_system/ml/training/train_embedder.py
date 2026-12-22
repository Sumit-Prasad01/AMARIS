"""
train_embedder.py — Config-driven embedding fine-tuning scaffold sized for
RTX 3050 (4 GB VRAM) and Kaggle/Colab T4 GPUs.

Enforces whole-paper holdout validation (no chunk-level leakage) and uses
`CachedMultipleNegativesRankingLoss` + fp16 + `num_workers=0` on Windows.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple


def load_config(path: str | Path) -> Dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        return dict(yaml.safe_load(fh) or {})


def split_by_paper(
    rows: List[Dict[str, Any]],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split training rows strictly by `paper_id` to avoid chunk-level leakage."""
    paper_ids = sorted({str(r.get("paper_id") or "") for r in rows if r.get("paper_id")})
    if len(paper_ids) < 2:
        return rows, []
    rng = random.Random(seed)
    rng.shuffle(paper_ids)
    n_val = max(1, int(round(len(paper_ids) * val_ratio)))
    val_papers = set(paper_ids[:n_val])
    train = [r for r in rows if str(r.get("paper_id") or "") not in val_papers]
    val = [r for r in rows if str(r.get("paper_id") or "") in val_papers]
    return train, val


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def train_from_config(config_path: str | Path) -> None:
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    random.seed(seed)

    train_path = Path(cfg["train_jsonl"])
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {train_path}. Prepare JSONL rows with "
            "{paper_id, query, positive, negative?} before running training."
        )

    rows = load_jsonl(train_path)
    if cfg.get("holdout_by_paper", True):
        train_rows, val_rows = split_by_paper(rows, seed=seed)
    else:
        train_rows, val_rows = rows, []

    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    model = SentenceTransformer(cfg["base_model"])
    model.max_seq_length = int(cfg.get("max_seq_length", 256))

    examples = [
        InputExample(
            texts=[r["query"], r["positive"], r["negative"]]
            if r.get("negative")
            else [r["query"], r["positive"]]
        )
        for r in train_rows
    ]
    loader = DataLoader(
        examples,
        shuffle=True,
        batch_size=int(cfg.get("batch_size", 64)),
        num_workers=int(cfg.get("num_workers", 0)),
    )
    loss_fn = losses.CachedMultipleNegativesRankingLoss(
        model,
        mini_batch_size=int(cfg.get("mini_batch_size", 16)),
    )
    warmup_steps = max(1, int(len(loader) * float(cfg.get("warmup_ratio", 0.1))))
    out_dir = str(cfg.get("output_dir", "artifacts/models/embedder-finetuned"))
    model.fit(
        train_objectives=[(loader, loss_fn)],
        epochs=int(cfg.get("epochs", 2)),
        warmup_steps=warmup_steps,
        optimizer_params={"lr": float(cfg.get("learning_rate", 2e-5))},
        use_amp=bool(cfg.get("fp16", True)),
        output_path=out_dir,
        show_progress_bar=True,
    )
    print(f"Saved fine-tuned embedder to {out_dir} (train={len(train_rows)}, val={len(val_rows)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a dense retrieval embedder.")
    parser.add_argument(
        "--config",
        default="src/research_intelligence_system/ml/training/configs/embedder_finetune.yaml",
    )
    args = parser.parse_args()
    train_from_config(args.config)


if __name__ == "__main__":
    main()
