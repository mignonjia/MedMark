from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModel, AutoTokenizer
from transformers import AwqConfig


# Model whose token embeddings the released Mistral checkpoints were trained on.
DEFAULT_REFERENCE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"


def model_short_name(model_name_or_path: str) -> str:
    """Short label used in output file names and to pick the prompt template."""

    name = model_name_or_path.lower()
    if "llama" in name:
        for size in ("70b", "8b"):
            if size in name:
                return f"llama_{size}"
        return "llama"
    if "mistral" in name:
        return "mistral"
    raise ValueError(f"Unsupported model family: {model_name_or_path}")


def checkpoint_paths(args) -> list:
    """MedMark checkpoints to evaluate: the configured one, or with
    ``--all_checkpoints`` every .pth file in its folder."""

    if args.scheme != "MedMark":
        return [None]
    configured = Path(args.ckpt_path)
    if getattr(args, "all_checkpoints", False):
        paths = sorted(configured.parent.glob("*.pth"))
    else:
        paths = [configured]
    if not paths or not all(path.is_file() for path in paths):
        raise FileNotFoundError(f"No checkpoint found at {configured}")
    return paths


def run_name(args, short_name: str) -> str:
    """Label of a run in output file names."""

    if args.scheme == "MedMark":
        return f"{Path(args.ckpt_path).stem}_{short_name}"
    return f"{args.gamma}_{args.delta}_{short_name}"


def threshold_file(args, short_name: str) -> Path:
    """Where wm_FPR.py writes the detection thresholds and wm_health.py reads them."""

    return (
        Path(args.output_dir) / "FPR" / args.scheme / f"len_{args.new_tokens}"
        / run_name(args, short_name) / "result.json"
    )


def _reference_model(args) -> str:
    return getattr(args, "reference_model_name_or_path", None) or DEFAULT_REFERENCE_MODEL


def uses_own_embedding(args) -> bool:
    """True when the checkpoint was trained with the generation model itself.

    The split and preference networks read token embeddings of the model they
    were trained with.  When that is the generation model, its own embedding
    table is used directly and no copy is made.  Otherwise the text is
    re-tokenized with the reference model, whose embedding table is loaded.
    """

    def last_component(name):
        return str(name).lower().rstrip("/").split("/")[-1]

    return last_component(_reference_model(args)) == last_component(args.model_name_or_path)


def _load_embedding(model_name_or_path, embedding_path, device, d_type):
    """Embedding table only, for detection without the language model on GPU."""

    if embedding_path and Path(embedding_path).is_file():
        return torch.load(embedding_path, map_location=device, weights_only=True).to(dtype=d_type)
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=d_type)
    embed_matrix = model.get_input_embeddings().weight.detach().to(device)
    del model
    return embed_matrix


def _load_generation_model(args, device, d_type):
    if getattr(args, "quantization", None) == "awq":
        return AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            torch_dtype=d_type,
            low_cpu_mem_usage=True,
            device_map=device,
            quantization_config=AwqConfig(bits=4, fuse_max_seq_len=512, do_fuse=True),
        )
    return AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype=d_type).to(device)


def model_loader_dist_shift(args, device, detect_only=False):
    d_type = torch.float16 if args.load_fp16 else torch.float
    short_name = model_short_name(args.model_name_or_path)
    embedding_path = getattr(args, "reference_embedding_path", None)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, padding_side="left")
    tokenizer.pad_token_id = tokenizer.eos_token_id

    model = None
    if not detect_only:
        model = _load_generation_model(args, device, d_type)

    if uses_own_embedding(args):
        tokenizer_trained = tokenizer
        if model is not None:
            # Shared with the language model: no second copy of the table.
            embed_matrix = model.get_input_embeddings().weight
        else:
            embed_matrix = _load_embedding(args.model_name_or_path, embedding_path, device, d_type)
    else:
        tokenizer_trained = AutoTokenizer.from_pretrained(_reference_model(args), padding_side="left")
        tokenizer_trained.pad_token_id = tokenizer_trained.eos_token_id
        embed_matrix = _load_embedding(_reference_model(args), embedding_path, device, d_type)

    if detect_only:
        return short_name, None, tokenizer, tokenizer_trained, embed_matrix, None

    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    for _, param in model.named_parameters():
        param.requires_grad = False

    terminators = [tokenizer.eos_token_id]
    if 'llama-3.1' in args.model_name_or_path.lower():
        terminators = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")]

    return short_name, model, tokenizer, tokenizer_trained, embed_matrix, terminators


def model_loader_STS(args, device_STS):
    d_type = torch.float16 if args.load_fp16 else torch.float
    # Llama-Embed-Nemotron ships its own model code; SFR-Embedding-2_R does not.
    trust_remote_code = bool(getattr(args, "semantic_trust_remote_code", False))
    model_kwargs = {
        "device_map": device_STS,
        "torch_dtype": d_type,
        "trust_remote_code": trust_remote_code,
    }
    attention_implementation = getattr(args, "semantic_attention_implementation", None)
    if attention_implementation:
        model_kwargs["attn_implementation"] = attention_implementation
    model_STS = AutoModel.from_pretrained(args.model_STS, **model_kwargs)
    tokenizer_STS = AutoTokenizer.from_pretrained(
        args.model_STS, trust_remote_code=trust_remote_code, padding_side="left"
    )
    tokenizer_STS.pad_token_id = tokenizer_STS.eos_token_id

    model_STS.eval()
    for _, param in model_STS.named_parameters():
        param.requires_grad = False

    return model_STS, tokenizer_STS


def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean over valid tokens (used by Llama-Embed-Nemotron)."""

    mask = attention_mask.to(last_hidden_state.dtype).unsqueeze(-1)
    denominator = mask.sum(dim=1).clamp_min(1.0)
    return (last_hidden_state * mask).sum(dim=1) / denominator


def last_token_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Hidden state of the last valid token (used by SFR-Embedding-2_R)."""

    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_state[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_state.shape[0]
    return last_hidden_state[
        torch.arange(batch_size, device=last_hidden_state.device), sequence_lengths
    ]


def pool_semantic_hidden_state(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if mode == "mean":
        return masked_mean_pool(last_hidden_state, attention_mask)
    if mode == "last_token":
        return last_token_pool(last_hidden_state, attention_mask)
    raise ValueError(f"Unsupported semantic pooling mode: {mode!r}")


def get_gen_params(args, terminators, human=False):
    
    # By setting max_new_tokens = min_new_tokens = args.new_tokens, we control the output of samples to always be new_tokens
    if human:
        gen_params = dict(
            do_sample=args.use_sampling,
            max_new_tokens=args.new_tokens,
            eos_token_id=terminators
        )
    else:
        gen_params = dict(
            do_sample=args.use_sampling,
            min_new_tokens=args.new_tokens,
            max_new_tokens=args.new_tokens,
            eos_token_id=terminators
        )

    # Add sampling-specific parameters if sampling is enabled
    if args.use_sampling:
        gen_params.update(
            top_k=args.top_k,
            top_p=args.top_p,
            temperature=args.sampling_temp
        )

    if args.no_repeat_ngram_size not in (None, "None"):
        gen_params.update(
            no_repeat_ngram_size=args.no_repeat_ngram_size
        )
    return gen_params
