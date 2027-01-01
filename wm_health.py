import argparse
import random
import numpy as np
from tqdm import tqdm
import copy
from pathlib import Path

import torch
from transformers import LogitsProcessorList
import statistics
import json
import yaml
import time
from utils.data_loader import data_loader
from utils.model_loader import (
    model_loader_dist_shift, model_loader_STS, get_gen_params, pool_semantic_hidden_state,
    checkpoint_paths, run_name, threshold_file,
)
from watermark_processor_kgw import KGWWatermarkLogitsProcessor, KGWWatermarkDetector
from watermark_processor_medmark import MedWatermarkLogitsProcessor, MedWatermarkDetector

######## SEEDS ########

wm_keys = [15485863]
gen_seed=42
random.seed(gen_seed)
np.random.seed(gen_seed)
torch.manual_seed(gen_seed)
torch.cuda.manual_seed(gen_seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

    
def main(args):

    effective_seed = args.generation_seed if args.generation_seed is not None else gen_seed

    ######## LOAD MODELS ########

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_STS = device

    model_short_name, model, tokenizer_test, tokenizer_trained, embed_matrix, terminators = model_loader_dist_shift(args, device)
    
    # `tokenizer_trained` is the tokenizer of the model the checkpoint was trained with.
    # It differs from `tokenizer_test` only when a checkpoint is evaluated on another model,
    # in which case the text is re-tokenized to compute gamma/delta.

    model_STS, tokenizer_STS = model_loader_STS(args, device_STS)
    semantic_pooling = getattr(args, "semantic_pooling", "last_token")

    ######## LOAD DATASET ########

    data = data_loader(args, model_short_name)
    limit_samples = getattr(args, "limit_samples", None)
    if limit_samples is not None:
        data = data[:limit_samples]
    if not data:
        raise ValueError("No evaluation samples were selected")

    ######## TEXT GENERATION AND DETECTION ########

    for checkpoint_path in checkpoint_paths(args):
        start_time = time.time()
        file_prefix = Path(args.output_dir) / args.dataset_name / args.scheme / f"len_{args.new_tokens}_temp_{args.sampling_temp}"
        if args.scheme == "MedMark":
            args.ckpt_path = str(checkpoint_path)
        file_post = run_name(args, model_short_name)

        #### common code start ####

        output_text_file = file_prefix / "text" / f"{file_post}.json_pp"
        output_eval_file = file_prefix / f"{file_post}.json"

        # Remove existing output_text_file if it exists
        if output_text_file.exists():
            output_text_file.unlink()
            
        z_score_list, STS_list = [], []
        cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6) # function for STS

        if args.log_generated_text:
            output_text_file.parent.mkdir(parents=True, exist_ok=True)
        
        ########### GET WATERMARK PROCESSORS ###########
        wm_key = wm_keys[args.wm_key]

        if args.scheme == "KGW": 
            kwg_params = dict(
                vocab=list(tokenizer_test.get_vocab().values()),
                device=device,
                gamma=args.gamma,
                delta=args.delta,
                hash_key=wm_key,
                context_window=args.context_window
            )
            watermark_processor = KGWWatermarkLogitsProcessor(**kwg_params)
            watermark_detector = KGWWatermarkDetector(**kwg_params,
                                tokenizer=tokenizer_test,
                                ignore_repeated_bigrams=args.ignore_repeated_bigrams)
        elif args.scheme == "MedMark":
            medmark_params = dict(
                vocab=list(tokenizer_test.get_vocab().values()),
                device=device,
                ckpt_path=args.ckpt_path, 
                gamma=args.gamma,
                # The networks read the language model's own embedding table and
                # rescale only the looked-up rows, so no rescaled copy is kept.
                embed_matrix=embed_matrix,
                embed_scaler=args.embed_scaler,
                # Two tokenizers are needed only when the checkpoint was trained
                # with a different model than the one generating the text.
                tokenizer_test=None if tokenizer_test is tokenizer_trained else tokenizer_test,
                tokenizer_trained=tokenizer_trained, 
                quantize=getattr(args, "quantization", None) == "awq",
                hash_key=wm_key,
                context_window=args.context_window
            )
            watermark_processor = MedWatermarkLogitsProcessor(**medmark_params) 
            watermark_detector = MedWatermarkDetector(**medmark_params,
                                ignore_repeated_bigrams=args.ignore_repeated_bigrams)

        for i in tqdm(range(0, len(data), args.batch_size)):

            cur_data = data[i:(i+args.batch_size)]
            inputs = tokenizer_test(cur_data, return_tensors='pt', padding=True).to(device)
            prefix_len = inputs['input_ids'].shape[1]
            
            gen_params = get_gen_params(args, terminators)
            
            ######## GENERATION ########

            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=device == "cuda"):
                    torch.manual_seed(effective_seed)
                    output_no_wm = model.generate(**inputs, **gen_params)
                    
                    torch.manual_seed(effective_seed)
                    output_w_wm = model.generate(**inputs, **gen_params,
                                    logits_processor=LogitsProcessorList([watermark_processor]))

                    decoded_output_no_wm = tokenizer_test.batch_decode(output_no_wm[:,prefix_len:], skip_special_tokens=True) #  
                    decoded_output_w_wm = tokenizer_test.batch_decode(output_w_wm[:,prefix_len:], skip_special_tokens=True)   

                    batch_dict_w_wm = tokenizer_STS(decoded_output_w_wm, padding=True, return_tensors="pt").to(device_STS)
                    embed_wm = model_STS(**batch_dict_w_wm)
                    embed_wm = pool_semantic_hidden_state(
                        embed_wm.last_hidden_state,
                        batch_dict_w_wm["attention_mask"],
                        semantic_pooling,
                    )
                    batch_dict_no_wm = tokenizer_STS(decoded_output_no_wm, padding=True, return_tensors="pt").to(device_STS)
                    embed_no_wm = model_STS(**batch_dict_no_wm)
                    embed_no_wm = pool_semantic_hidden_state(
                        embed_no_wm.last_hidden_state,
                        batch_dict_no_wm["attention_mask"],
                        semantic_pooling,
                    )
            
            ####### DETECTION ########

            for idx in range(len(decoded_output_no_wm)):
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=device == "cuda"):
                        score_dict = watermark_detector.detect(decoded_output_w_wm[idx])
                    z_score = score_dict['z_score'].item()

                z_score_list.append(z_score)

                STS_list.append(cos(embed_wm[idx], embed_no_wm[idx]).item())

                if args.log_generated_text:
                    dd = {
                        "prefix": data[i + idx],
                        "no_wm_completion": decoded_output_no_wm[idx], 
                        "gen_completion": decoded_output_w_wm[idx],
                        "z_wm": z_score,
                        "STS": cos(embed_wm[idx], embed_no_wm[idx]).item(),
                    }
                    with output_text_file.open("a") as f:
                        f.write(json.dumps(dd) + "\n")
        
        end_time = time.time()
        elapsed_seconds = end_time - start_time
        print("total_time", elapsed_seconds)

        ######## OUTPUTS ########
        results = copy.deepcopy(vars(args))

        eval_results = {
            'z':{
                'avg': statistics.mean(z_score_list),
                'stdev': statistics.stdev(z_score_list) if len(z_score_list) > 1 else 0.0,
                'total': len(z_score_list), 
            },
            'STS': statistics.mean(STS_list)
        }

        # True positive rate at the thresholds calibrated by wm_FPR.py.
        fpr_file = threshold_file(args, model_short_name)
        if fpr_file.is_file():
            thresholds = json.loads(fpr_file.read_text())
            for level in ("1%", "0.1%"):
                threshold = thresholds[f"emp_thres_{level}"]
                eval_results[f"TPR@{level}FPR"] = sum(z > threshold for z in z_score_list) / len(z_score_list)
        else:
            print(f"No detection threshold at {fpr_file}: run wm_FPR.py with the same settings to report the TPR.")
        print(json.dumps(eval_results, indent=4))

        results.update(eval_results)
        results["runtime"] = {
            "seconds": elapsed_seconds,
            "peak_cuda_memory_gib": (
                torch.cuda.max_memory_allocated() / (1024 ** 3) if device == "cuda" else 0.0
            ),
        }
        if args.log_generated_text:
            output_eval_file.parent.mkdir(parents=True, exist_ok=True)
            with output_eval_file.open("w") as outfile:
                outfile.write(json.dumps(results, indent=4))
        
    return 


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run watermarked huggingface LM generation pipeline")
    parser.add_argument("--config_file", type=str, default="config/MedMark.yaml", help="Path to the configuration file.")
    parser.add_argument("--ckpt_path", type=str, help="Override the configured MedMark checkpoint.")
    parser.add_argument("--limit_samples", type=int, help="Run only the first N dataset samples.")
    parser.add_argument("--batch_size", type=int, help="Override the configured generation batch size.")
    parser.add_argument("--new_tokens", type=int, help="Override the configured completion length.")
    parser.add_argument("--sampling_temp", type=float, help="Override sampling temperature.")
    parser.add_argument("--top_k", type=int, help="Override top-k (0 disables it).")
    parser.add_argument("--top_p", type=float, help="Override top-p (1.0 disables it).")
    parser.add_argument("--gamma", type=float, help="Override the configured watermark gamma.")
    parser.add_argument("--delta", type=float, help="Override the configured watermark delta.")
    parser.add_argument("--generation_seed", type=int, help="Override the generation seed.")
    parser.add_argument("--output_dir", type=str, help="Override the configured output directory.")
    parser.add_argument(
        "--dataset_name", type=str, choices=("HealthSearchQA", "radiology", "clinical_notes"),
        help="HealthSearchQA, radiology (Open-i) or clinical_notes (ClinicalNotesQA).",
    )
    parser.add_argument("--model_name_or_path", type=str)
    parser.add_argument("--all_checkpoints", action="store_true", help="Evaluate every .pth file in the folder of the configured checkpoint.")
    cli_args = parser.parse_args()

    with open(cli_args.config_file, 'r') as file:
        config = yaml.safe_load(file)

    args = argparse.Namespace(config_file=cli_args.config_file)
    for params in config.values():
        for param, value in params.items():
            setattr(args, param, value)

    for param in (
        "ckpt_path", "limit_samples", "batch_size", "new_tokens", "output_dir",
        "sampling_temp", "gamma", "delta", "top_k", "top_p",
        "generation_seed", "dataset_name", "model_name_or_path",
    ):
        value = getattr(cli_args, param)
        if value is not None:
            setattr(args, param, value)
    args.all_checkpoints = cli_args.all_checkpoints
    if not getattr(args, "output_dir", None):
        args.output_dir = "eval"

    # if decoding scheme is not sampling, then set generation seed to None
    # to avoid confusion and calling the torch rng unnecessarily
    args.generation_seed = args.generation_seed if args.use_sampling else None

    main(args)
