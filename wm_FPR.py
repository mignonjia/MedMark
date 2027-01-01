"""Compute empirical watermark thresholds on PubMedQA text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoTokenizer

from utils.data_loader import human_text_loader
from utils.model_loader import (
    checkpoint_paths, model_loader_dist_shift, model_short_name, run_name, threshold_file,
)
from watermark_processor_kgw import KGWWatermarkDetector
from watermark_processor_medmark import MedWatermarkDetector


WM_KEYS = [15485863, 15485959, 15485867]


def _load_tokenizer_and_embedding(args, device):
    if args.scheme == "MedMark":
        short_name, _, tokenizer, tokenizer_trained, embed_matrix, _ = (
            model_loader_dist_shift(args, device, detect_only=True)
        )
        return short_name, tokenizer, tokenizer_trained, embed_matrix
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    return model_short_name(args.model_name_or_path), tokenizer, tokenizer, None


def _build_detector(
    args, device, tokenizer, tokenizer_trained, embed_matrix
):
    wm_key = WM_KEYS[args.wm_key]
    if args.scheme == "KGW":
        return KGWWatermarkDetector(
            vocab=list(tokenizer.get_vocab().values()),
            device=device,
            tokenizer=tokenizer,
            gamma=args.gamma,
            delta=args.delta,
            hash_key=wm_key,
            context_window=args.context_window,
            ignore_repeated_bigrams=args.ignore_repeated_bigrams,
        )
    if args.scheme == "MedMark":
        params = dict(
            vocab=list(tokenizer.get_vocab().values()),
            device=device,
            ckpt_path=args.ckpt_path,
            gamma=args.gamma,
            embed_matrix=embed_matrix,
            embed_scaler=args.embed_scaler,
            tokenizer_test=None if tokenizer is tokenizer_trained else tokenizer,
            tokenizer_trained=tokenizer_trained,
            hash_key=wm_key,
            context_window=args.context_window,
        )
        return MedWatermarkDetector(
            **params,
            ignore_repeated_bigrams=args.ignore_repeated_bigrams,
        )
    raise ValueError(f"Unsupported watermark scheme: {args.scheme}")


def _score_text(args, text, tokenizer, detector, device):
    if not text.strip():
        return None
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(token_ids) <= args.context_window:
        return None
    with torch.inference_mode():
        token_tensor = torch.tensor(token_ids, dtype=torch.long, device=device)
        score = detector.detect(
            tokenized_text=token_tensor,
            return_prediction=False,
            return_p_value=False,
        )["z_score"]
    return float(score.item() if hasattr(score, "item") else score)


def main(args):
    seed = args.generation_seed if args.generation_seed is not None else 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    short_name, tokenizer, tokenizer_trained, embed_matrix = (
        _load_tokenizer_and_embedding(args, device)
    )
    texts = human_text_loader(args, tokenizer)

    for checkpoint_path in checkpoint_paths(args):
        if args.scheme == "MedMark":
            args.ckpt_path = str(checkpoint_path)
        detector = _build_detector(
            args, device, tokenizer, tokenizer_trained, embed_matrix
        )

        scores = []
        skipped = 0
        for text in tqdm(texts, desc=f"FPR {run_name(args, short_name)}"):
            score = _score_text(args, text, tokenizer, detector, device)
            if score is None:
                skipped += 1
                continue
            scores.append(score)
        if not scores:
            raise ValueError("No valid texts were available for FPR scoring")
        descending = sorted(scores, reverse=True)
        result = {
            "scheme": args.scheme,
            "new_tokens": args.new_tokens,
            "cnt_fpr": len(scores),
            "skipped_texts": skipped,
            "emp_thres_1%": descending[int(len(scores) * 0.01)],
            "emp_thres_0.1%": descending[int(len(scores) * 0.001)],
            "config": vars(args),
        }

        result_file = threshold_file(args, short_name)
        result_file.parent.mkdir(parents=True, exist_ok=True)
        result_file.write_text(json.dumps(result, indent=2) + "\n")
        (result_file.parent / "scores.json").write_text(json.dumps(scores) + "\n")
        print(json.dumps(result, indent=2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", default="config/MedMark.yaml")
    parser.add_argument("--ckpt_path")
    parser.add_argument("--new_tokens", type=int)
    parser.add_argument("--cnt_fpr", type=int)
    parser.add_argument("--output_dir")
    parser.add_argument("--sampling_temp", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--delta", type=float)
    parser.add_argument("--model_name_or_path")
    parser.add_argument("--generation_seed", type=int)
    parser.add_argument("--all_checkpoints", action="store_true",
                        help="Calibrate every .pth file in the folder of the configured checkpoint.")
    cli = parser.parse_args()
    config = yaml.safe_load(Path(cli.config_file).read_text())
    args = argparse.Namespace(config_file=cli.config_file)
    for section in config.values():
        for key, value in section.items():
            setattr(args, key, value)
    for key in (
        "ckpt_path", "new_tokens", "cnt_fpr", "output_dir", "sampling_temp",
        "gamma", "delta", "model_name_or_path", "generation_seed",
    ):
        value = getattr(cli, key)
        if value is not None:
            setattr(args, key, value)
    args.all_checkpoints = cli.all_checkpoints
    if not getattr(args, "output_dir", None):
        args.output_dir = "eval"
    return args


if __name__ == "__main__":
    main(parse_args())
