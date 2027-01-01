"""Score attacked completions written by experiments/run_attacks.py.

Reports the mean detection score and the semantic similarity between the
attacked and the original watermarked text.  With ``--fpr-result`` (the
``result.json`` of wm_FPR.py at the same length) it adds the TPR at a 1% FPR,
and with ``--fpr-scores`` (its ``scores.json``) the AUC-ROC against human text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import yaml

from utils.model_loader import model_loader_dist_shift, model_loader_STS, pool_semantic_hidden_state
from watermark_processor_medmark import MedWatermarkDetector


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def flatten_config(path: Path):
    raw = yaml.safe_load(path.read_text())
    values = {key: value for section in raw.values() for key, value in section.items()}
    return argparse.Namespace(**values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/MedMark.yaml"))
    parser.add_argument("--checkpoint", help="MedMark checkpoint; defaults to the one in the configuration.")
    parser.add_argument("--fpr-result", type=Path)
    parser.add_argument("--fpr-scores", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    cfg = flatten_config(args.config)
    if args.checkpoint:
        cfg.ckpt_path = args.checkpoint
    pooling = getattr(cfg, "semantic_pooling", "last_token")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, tokenizer, tokenizer_trained, embed_matrix, _ = model_loader_dist_shift(
        cfg, device, detect_only=True
    )
    sts_model, sts_tokenizer = model_loader_STS(cfg, device)
    detector = MedWatermarkDetector(
        vocab=list(tokenizer.get_vocab().values()),
        device=device,
        ckpt_path=cfg.ckpt_path,
        gamma=cfg.gamma,
        embed_matrix=embed_matrix,
        embed_scaler=cfg.embed_scaler,
        tokenizer_test=None if tokenizer is tokenizer_trained else tokenizer,
        tokenizer_trained=tokenizer_trained,
        ignore_repeated_bigrams=cfg.ignore_repeated_bigrams,
        hash_key=15485863,
        context_window=cfg.context_window,
    )

    rows = read_jsonl(args.input)
    scored = []
    cosine = torch.nn.CosineSimilarity(dim=1, eps=1e-6)
    for start in tqdm(range(0, len(rows), args.batch_size), desc="attack scoring"):
        batch = rows[start : start + args.batch_size]
        clean = [row["gen_completion"] for row in batch]
        attacked = [row["attacked_completion"] for row in batch]
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device == "cuda"):
            clean_inputs = sts_tokenizer(clean, padding=True, return_tensors="pt").to(device)
            attack_inputs = sts_tokenizer(attacked, padding=True, return_tensors="pt").to(device)
            clean_embedding = pool_semantic_hidden_state(
                sts_model(**clean_inputs).last_hidden_state, clean_inputs["attention_mask"], pooling
            )
            attack_embedding = pool_semantic_hidden_state(
                sts_model(**attack_inputs).last_hidden_state, attack_inputs["attention_mask"], pooling
            )
            similarities = cosine(clean_embedding, attack_embedding).tolist()
        for row, similarity in zip(batch, similarities):
            result = dict(row)
            result["attack_tokens"] = len(
                tokenizer(row["attacked_completion"], add_special_tokens=False)["input_ids"]
            )
            if result["attack_tokens"] > cfg.context_window:
                with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device == "cuda"):
                    raw_score = detector.detect(row["attacked_completion"])["z_score"]
                result["attack_z"] = float(raw_score.item())
            else:
                # Too short to score: no evidence of a watermark.
                result["attack_z"] = 0.0
            result["attack_sts"] = float(similarity)
            scored.append(result)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for row in scored:
            handle.write(json.dumps(row) + "\n")
    attack_scores = [row["attack_z"] for row in scored]
    summary = {
        "count": len(scored),
        "attack_z_mean": statistics.mean(attack_scores),
        "attack_sts_mean": statistics.mean(row["attack_sts"] for row in scored),
        "attack_tokens_mean": statistics.mean(row["attack_tokens"] for row in scored),
    }
    if args.fpr_result:
        threshold = json.loads(args.fpr_result.read_text())["emp_thres_1%"]
        summary["threshold_1pct"] = threshold
        summary["tpr_1pct"] = sum(score > threshold for score in attack_scores) / len(attack_scores)
    if args.fpr_scores:
        human_scores = json.loads(args.fpr_scores.read_text())
        summary["roc_auc"] = roc_auc_score(
            [0] * len(human_scores) + [1] * len(attack_scores),
            human_scores + attack_scores,
        )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
