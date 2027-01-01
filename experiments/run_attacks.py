"""Attack watermarked generations written by wm_health.py.

Input: the ``text/*.json_pp`` file of a wm_health.py run (one JSON object per
line with ``prefix``, ``no_wm_completion`` and ``gen_completion``).
Output: the same rows with an added ``attacked_completion``; score them with
experiments/evaluate_attacks.py.

Attacks
  substitution  replace a random fraction of the words (no model needed)
  paraphrase    rephrase with an instruction-tuned LLM (Mistral-7B by default)
  translation   English -> German -> English with NLLB-200 (600M parameters)
  dipper        DIPPER paraphraser; downloads an 11B-parameter T5-XXL model
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def completed_rows(path: Path) -> int:
    return len(read_jsonl(path)) if path.exists() else 0


def selected_bounds(
    row_count: int,
    start_index: int = 0,
    end_index: int | None = None,
    limit: int | None = None,
) -> tuple[int, int]:
    end = row_count if end_index is None else min(end_index, row_count)
    if limit is not None:
        end = min(end, limit)
    if start_index < 0 or start_index > end:
        raise ValueError(f"Invalid source-index range [{start_index}, {end})")
    return start_index, end


def sentence_windows(text: str, size: int = 3) -> list[str]:
    try:
        from nltk.tokenize import sent_tokenize

        sentences = sent_tokenize(" ".join(text.split()))
    except (ImportError, LookupError):
        sentences = [
            item.strip() for item in re.split(r"(?<=[.!?])\s+", text) if item.strip()
        ]
    return [" ".join(sentences[i : i + size]) for i in range(0, len(sentences), size)]


def substitute_words(text: str, fraction: float, vocabulary: list[str], seed: int) -> str:
    """Replace ``fraction`` of the whitespace-separated words with random words."""

    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be between zero and one")
    words = text.split()
    if not words:
        return text
    generator = random.Random(seed)
    replace_count = max(1, int(len(words) * fraction))
    for index in generator.sample(range(len(words)), replace_count):
        words[index] = generator.choice(vocabulary)
    return " ".join(words)


def corpus_vocabulary(rows: list[dict]) -> list[str]:
    """Replacement words: every word that occurs in the generations themselves."""

    return sorted(
        {
            word.lower()
            for row in rows
            for field in ("gen_completion", "no_wm_completion")
            for word in re.findall(r"[A-Za-z][A-Za-z'-]+", row.get(field, ""))
        }
    )


class LLMParaphraser:
    """Paraphrase with an instruction-tuned LLM, as in the paper's paraphrase attack."""

    PROMPT = (
        "<s>[INST] Given the following text:\n{text}\n"
        "Paraphrase the text. Respond only with the paraphrased version. [/INST]"
    )

    def __init__(self, model_name: str, device: str):
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16
        ).to(self.device).eval()

    @torch.inference_mode()
    def attack(self, texts: list[str], temperature: float) -> list[str]:
        prompts = [self.PROMPT.format(text=text) for text in texts]
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        longest = max(
            len(self.tokenizer(text, add_special_tokens=False)["input_ids"]) for text in texts
        )
        outputs = self.model.generate(
            **inputs,
            do_sample=True,
            top_k=50,
            top_p=0.9,
            temperature=temperature,
            max_new_tokens=longest,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        return self.tokenizer.batch_decode(
            outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )


class RoundTripTranslator:
    def __init__(self, model_name: str, device: str):
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, torch_dtype=torch.float16
        ).to(self.device).eval()

    @torch.inference_mode()
    def _translate(self, texts: list[str], source: str, target: str) -> list[str]:
        self.tokenizer.src_lang = source
        inputs = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=1024
        ).to(self.device)
        outputs = self.model.generate(
            **inputs,
            forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(target),
            num_beams=5,
            max_new_tokens=1024,
        )
        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

    @torch.inference_mode()
    def _translate_guarded(self, text: str, source: str, target: str) -> str:
        """Translate one bounded chunk with guards against length/repetition collapse."""
        self.tokenizer.src_lang = source
        inputs = self.tokenizer(
            [text], return_tensors="pt", truncation=True, max_length=1024
        ).to(self.device)
        source_tokens = int(inputs["attention_mask"].sum().item())
        output = self.model.generate(
            **inputs,
            forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(target),
            num_beams=5,
            min_new_tokens=max(8, int(source_tokens * 0.5)),
            max_new_tokens=min(768, int(source_tokens * 1.5) + 32),
            no_repeat_ngram_size=3,
            repetition_penalty=1.1,
            early_stopping=True,
            renormalize_logits=True,
        )
        return self.tokenizer.decode(output[0], skip_special_tokens=True)

    def token_chunks(self, text: str, max_tokens: int) -> list[str]:
        """Greedily pack sentences without exceeding an NLLB token budget."""
        if max_tokens <= 0:
            raise ValueError("Translation chunk-token budget must be positive")
        normalized = " ".join(text.split())
        sentences = [
            item.strip()
            for item in re.split(r"(?<=[.!?])\s+|\s*[\r\n]+\s*", normalized)
            if item.strip()
        ]
        if not sentences:
            return []

        chunks: list[str] = []
        current: list[str] = []
        for sentence in sentences:
            candidate = " ".join([*current, sentence])
            candidate_ids = self.tokenizer(candidate, add_special_tokens=False)["input_ids"]
            if len(candidate_ids) <= max_tokens:
                current.append(sentence)
                continue
            if current:
                chunks.append(" ".join(current))
                current = []
            sentence_ids = self.tokenizer(sentence, add_special_tokens=False)["input_ids"]
            while len(sentence_ids) > max_tokens:
                chunks.append(
                    self.tokenizer.decode(
                        sentence_ids[:max_tokens], skip_special_tokens=True
                    )
                )
                sentence_ids = sentence_ids[max_tokens:]
            if sentence_ids:
                current = [self.tokenizer.decode(sentence_ids, skip_special_tokens=True)]
        if current:
            chunks.append(" ".join(current))
        return chunks

    def attack_chunked(self, text: str, max_tokens: int) -> tuple[str, dict]:
        source_chunks = self.token_chunks(text, max_tokens)
        german_chunks = [
            self._translate_guarded(chunk, "eng_Latn", "deu_Latn")
            for chunk in source_chunks
        ]
        attacked_chunks = [
            self._translate_guarded(chunk, "deu_Latn", "eng_Latn")
            for chunk in german_chunks
        ]
        metadata = {
            "chunk_tokens": max_tokens,
            "chunk_count": len(source_chunks),
            "source_chunk_tokens": [
                len(self.tokenizer(chunk, add_special_tokens=False)["input_ids"])
                for chunk in source_chunks
            ],
            "german_chunk_tokens": [
                len(self.tokenizer(chunk, add_special_tokens=False)["input_ids"])
                for chunk in german_chunks
            ],
            "intermediate_de": german_chunks,
        }
        return " ".join(attacked_chunks), metadata

    def attack(self, texts: list[str]) -> list[str]:
        german = self._translate(texts, "eng_Latn", "deu_Latn")
        return self._translate(german, "deu_Latn", "eng_Latn")


class DipperParaphraser:
    def __init__(self, model_name: str, device: str):
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained("google/t5-v1_1-xxl")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, torch_dtype=torch.float16
        ).to(self.device).eval()

    @torch.inference_mode()
    def attack(self, text: str, prefix: str, lexical: int, order: int) -> str:
        if lexical not in range(0, 101, 20) or order not in range(0, 101, 20):
            raise ValueError("DIPPER diversity must be a multiple of 20 from 0 to 100")
        lexical_code, order_code = 100 - lexical, 100 - order
        running_prefix = " ".join(prefix.replace("\n", " ").split())
        outputs = []
        for window in sentence_windows(text, size=3):
            prompt = (
                f"lexical = {lexical_code}, order = {order_code} "
                f"{running_prefix} <sent> {window} </sent>"
            )
            inputs = self.tokenizer(
                [prompt], return_tensors="pt", truncation=True, max_length=5120
            ).to(self.device)
            generated = self.model.generate(
                **inputs,
                do_sample=True,
                top_p=0.75,
                max_new_tokens=512,
            )
            decoded = self.tokenizer.decode(generated[0], skip_special_tokens=True)
            outputs.append(decoded)
            running_prefix = f"{running_prefix} {decoded}"
        return " ".join(outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--attack",
        choices=("substitution", "paraphrase", "translation", "dipper"),
        required=True,
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int)
    parser.add_argument("--fraction", type=float, default=0.2,
                        help="Share of words replaced by the substitution attack.")
    parser.add_argument("--paraphrase-model", default="mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--paraphrase-temperature", type=float, default=1.0)
    parser.add_argument("--lexical-diversity", type=int, default=60)
    parser.add_argument("--order-diversity", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--translation-chunk-tokens",
        type=int,
        help="Translate long texts in sentence-packed chunks of at most this many NLLB tokens.",
    )
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    offset = completed_rows(args.output)
    # Rows already in the output file are skipped, so an interrupted run resumes.
    start_index, end_index = selected_bounds(
        len(rows), args.start_index, args.end_index, args.limit
    )
    next_index = start_index + offset
    if next_index > end_index:
        raise ValueError(
            f"Output already has {offset} rows for source range "
            f"[{start_index}, {end_index})"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.attack == "substitution":
        vocabulary = corpus_vocabulary(rows)
        if not vocabulary:
            raise ValueError("The input generations contain no words")
        with args.output.open("a") as handle:
            for index in range(next_index, end_index):
                result = dict(rows[index])
                result.update(
                    attacked_completion=substitute_words(
                        rows[index]["gen_completion"], args.fraction, vocabulary,
                        args.seed + index,
                    ),
                    attack={
                        "name": "substitution",
                        "fraction": args.fraction,
                        "seed": args.seed + index,
                        "source_index": index,
                    },
                )
                handle.write(json.dumps(result) + "\n")
    elif args.attack == "paraphrase":
        attacker = LLMParaphraser(args.paraphrase_model, args.device)
        for start in tqdm(range(next_index, end_index, args.batch_size), desc="paraphrase"):
            batch = rows[start : min(start + args.batch_size, end_index)]
            torch.manual_seed(args.seed + start)
            attacked = attacker.attack(
                [row["gen_completion"] for row in batch], args.paraphrase_temperature
            )
            with args.output.open("a") as handle:
                for batch_index, (row, completion) in enumerate(zip(batch, attacked)):
                    result = dict(row)
                    result.update(
                        attacked_completion=completion,
                        attack={
                            "name": "paraphrase",
                            "model": args.paraphrase_model,
                            "temperature": args.paraphrase_temperature,
                            "seed": args.seed + start,
                            "source_index": start + batch_index,
                        },
                    )
                    handle.write(json.dumps(result) + "\n")
    elif args.attack == "translation":
        attacker = RoundTripTranslator("facebook/nllb-200-distilled-600M", args.device)
        if args.translation_chunk_tokens:
            for index in tqdm(range(next_index, end_index), desc="translation-chunked"):
                row = rows[index]
                completion, metadata = attacker.attack_chunked(
                    row["gen_completion"], args.translation_chunk_tokens
                )
                result = dict(row)
                result.update(
                    attacked_completion=completion,
                    attack={
                        "name": "translation",
                        "path": "en-de-en",
                        "mode": "sentence-token-chunks",
                        "beams": 5,
                        "no_repeat_ngram_size": 3,
                        "repetition_penalty": 1.1,
                        "source_index": index,
                        **metadata,
                    },
                )
                with args.output.open("a") as handle:
                    handle.write(json.dumps(result) + "\n")
        else:
            for start in tqdm(
                range(next_index, end_index, args.batch_size), desc="translation"
            ):
                batch = rows[start : min(start + args.batch_size, end_index)]
                attacked = attacker.attack([row["gen_completion"] for row in batch])
                with args.output.open("a") as handle:
                    for batch_index, (row, completion) in enumerate(zip(batch, attacked)):
                        result = dict(row)
                        result.update(
                            attacked_completion=completion,
                            attack={
                                "name": "translation",
                                "path": "en-de-en",
                                "beams": 5,
                                "source_index": start + batch_index,
                            },
                        )
                        handle.write(json.dumps(result) + "\n")
    else:
        attacker = DipperParaphraser(
            "kalpeshk2011/dipper-paraphraser-xxl", args.device
        )
        for index in tqdm(range(next_index, end_index), desc="dipper"):
            row = rows[index]
            torch.manual_seed(args.seed + index)
            completion = attacker.attack(
                row["gen_completion"], row["prefix"],
                args.lexical_diversity, args.order_diversity,
            )
            result = dict(row)
            result.update(
                attacked_completion=completion,
                attack={
                    "name": "dipper",
                    "lexical_diversity": args.lexical_diversity,
                    "order_diversity": args.order_diversity,
                    "sent_interval": 3,
                    "top_p": 0.75,
                    "seed": args.seed + index,
                    "source_index": index,
                },
            )
            with args.output.open("a") as handle:
                handle.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
