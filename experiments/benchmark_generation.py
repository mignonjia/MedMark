"""Benchmark generation-time watermark overhead on the released Mistral setup.

Each invocation loads one model and one watermark method, then reports warm
generation latency for batch sizes 1 and 8. Tokenization and model loading are
excluded; CUDA synchronization brackets every timed region.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import LogitsProcessorList
import yaml

from utils.data_loader import data_loader
from utils.model_loader import get_gen_params, model_loader_dist_shift
from watermark_processor_kgw import KGWWatermarkLogitsProcessor
from watermark_processor_medmark import MedWatermarkLogitsProcessor


def flattened_config(path: Path) -> argparse.Namespace:
    raw = yaml.safe_load(path.read_text())
    return argparse.Namespace(
        **{key: value for section in raw.values() for key, value in section.items()}
    )


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return ordered[index]


def make_processor(method, cfg, tokenizer, tokenizer_trained, embed_matrix, device,
                   share_embedding=True, fp16_networks=False):
    key = 15485863
    if method == "none":
        return None, 0
    if method == "KGW":
        processor = KGWWatermarkLogitsProcessor(
            vocab=list(tokenizer.get_vocab().values()), device=device, gamma=0.1,
            delta=5.0, hash_key=key, context_window=1,
        )
        return processor, 0
    if method == "MedMark":
        processor = MedWatermarkLogitsProcessor(
            vocab=list(tokenizer.get_vocab().values()), device=device,
            ckpt_path=cfg.ckpt_path, gamma=cfg.gamma,
            # By default the networks read the language model's own table and
            # rescale only the looked-up rows; copy_embedding keeps a rescaled copy.
            embed_matrix=embed_matrix if share_embedding else embed_matrix * cfg.embed_scaler,
            embed_scaler=cfg.embed_scaler if share_embedding else 1.0,
            quantize=fp16_networks,
            tokenizer_trained=tokenizer_trained, hash_key=key, context_window=1,
        )
        parameters = sum(
            parameter.numel()
            for network in (processor.gamma_network, processor.delta_network)
            for parameter in network.parameters()
        )
        return processor, parameters
    raise ValueError(method)


def generate(method, processor, model, tokenizer, inputs, params, cfg, seed):
    torch.manual_seed(seed)
    if method == "none":
        return model.generate(**inputs, **params)
    return model.generate(
        **inputs, **params, logits_processor=LogitsProcessorList([processor])
    )


def benchmark_batch_size(method, processor, model, tokenizer, prompts, cfg, terminators, batch_size):
    params = get_gen_params(cfg, terminators)
    warm_inputs = tokenizer(
        prompts[:batch_size], return_tensors="pt", padding=True
    ).to(model.device)
    with torch.inference_mode(), torch.amp.autocast("cuda"):
        generate(method, processor, model, tokenizer, warm_inputs, params, cfg, 314159)
    torch.cuda.synchronize()

    elapsed, output_tokens = [], []
    digest = hashlib.sha256()
    torch.cuda.reset_peak_memory_stats()
    baseline_memory = torch.cuda.memory_allocated()
    for start in range(0, len(prompts), batch_size):
        current = prompts[start : start + batch_size]
        inputs = tokenizer(current, return_tensors="pt", padding=True).to(model.device)
        prefix_length = inputs["input_ids"].shape[1]
        torch.cuda.synchronize()
        begin = time.perf_counter()
        with torch.inference_mode(), torch.amp.autocast("cuda"):
            outputs = generate(
                method, processor, model, tokenizer, inputs, params, cfg, 15485863 + start
            )
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - begin)
        output_tokens.append(int(outputs[:, prefix_length:].numel()))
        digest.update(outputs[:, prefix_length:].cpu().numpy().tobytes())

    per_token_ms = [seconds * 1000 / tokens for seconds, tokens in zip(elapsed, output_tokens)]
    total_seconds, total_tokens = sum(elapsed), sum(output_tokens)
    peak_memory = torch.cuda.max_memory_allocated()
    return {
        "batch_size": batch_size,
        "samples": len(prompts),
        "generated_tokens": total_tokens,
        "timed_batches": len(elapsed),
        "seconds": total_seconds,
        "tokens_per_second": total_tokens / total_seconds,
        "mean_ms_per_token": statistics.mean(per_token_ms),
        "p50_ms_per_token": percentile(per_token_ms, 0.50),
        "p95_ms_per_token": percentile(per_token_ms, 0.95),
        "allocated_gib_before_timing": baseline_memory / 2**30,
        "peak_allocated_gib": peak_memory / 2**30,
        "incremental_peak_gib": (peak_memory - baseline_memory) / 2**30,
        "output_sha256": digest.hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("none", "KGW", "MedMark"), required=True)
    parser.add_argument("--config", type=Path, default=Path("config/MedMark.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--new-tokens", type=int, default=100)
    parser.add_argument("--batch-sizes", default="1,8")
    parser.add_argument("--copy-embedding", action="store_true",
                        help="Keep a rescaled copy of the embedding table (earlier behaviour) instead of reading the language model's table.")
    parser.add_argument("--fp16-networks", action="store_true",
                        help="Run the two MedMark networks in FP16.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA")

    cfg = flattened_config(args.config)
    cfg.new_tokens = args.new_tokens
    cfg.dataset_name = "HealthSearchQA"
    cfg.dataset_split = "test"
    cfg.generation_seed = 42
    device = "cuda"
    short_name, model, tokenizer, tokenizer_trained, embed_matrix, terminators = model_loader_dist_shift(cfg, device)
    prompts = data_loader(cfg, short_name)[: args.samples]
    if len(prompts) < args.samples:
        raise ValueError(f"requested {args.samples} prompts, found {len(prompts)}")
    processor, parameter_count = make_processor(
        args.method, cfg, tokenizer, tokenizer_trained, embed_matrix, device,
        share_embedding=not args.copy_embedding, fp16_networks=args.fp16_networks,
    )
    rows = [
        benchmark_batch_size(
            args.method, processor, model, tokenizer, prompts, cfg, terminators, int(value)
        )
        for value in args.batch_sizes.split(",")
    ]
    payload = {
        "method": args.method,
        "model": cfg.model_name_or_path,
        "new_tokens": cfg.new_tokens,
        "medmark_adaptor_parameters": parameter_count,
        "share_embedding": not args.copy_embedding,
        "fp16_networks": args.fp16_networks,
        "cuda_device": torch.cuda.get_device_name(),
        "timing_scope": "warm model.generate only; excludes loading and tokenization",
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
