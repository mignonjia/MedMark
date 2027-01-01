# MedMark

This repository contains the code and trained checkpoints for **MedMark**, a learnable watermarking framework for traceable text generation with medical large language models (LLMs).

## Introduction

MedMark embeds a watermark at generation time and balances two objectives:

- **Detectability**: measured by the z-score of the watermark detector.
- **Semantic coherence**: measured by the cosine similarity between the embeddings of watermarked and non-watermarked text.

Both are controlled by the split ratio ($\gamma$) and the preference score ($\delta$), which MedMark predicts for every token from the preceding context with two lightweight networks, the split network and the preference network. Below is an overview of the method:

![overview](fig/workflow.png)

## Repository layout

| Path | Content |
|---|---|
| `train_mistral.py`, `train_mistral.sh` | Training of the split and preference networks |
| `wm_health.py` | Watermarked generation, detection and semantic similarity |
| `wm_FPR.py` | Detection thresholds at a 1% and 0.1% false positive rate |
| `watermark_processor_medmark.py`, `watermark_processor_kgw.py` | MedMark and the KGW baseline |
| `utils/` | Model and data loading, split and preference networks |
| `config/` | Configurations for MedMark and KGW |
| `experiments/` | Attacks and computational cost |
| `ckpt/` | Trained checkpoints |
| `data/` | Data preparation script and prompt templates, see `data/README.md` |

## Environment setup

```
conda create --name medmark python=3.10
conda activate medmark
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

`requirements.txt` pins the versions used for the Mistral-7B results of the paper. The Llama-3.1 results were obtained with PyTorch 2.9.0 and Transformers 4.57.1, which also run the rest of the code.

The language models are downloaded from the Hugging Face Hub on first use. Llama-3.1 is a gated model, so request access on its model page and log in with `huggingface-cli login` before using it.

## Checkpoints and data

The checkpoints are part of the repository:

- `ckpt/0.1_{4.0,4.5,5.0,5.5,6.0,6.5}.pth`: the six MedMark operating points trained with Mistral-7B on HealthSearchQA. The file name gives the initial split ratio and the initial preference score.
- `ckpt/llama31/0.1_{1.5,2.0,2.5,3.0,3.5,4.0}.pth`: the six operating points trained with Llama-3.1-8B on HealthSearchQA.

Each checkpoint holds only the two networks (8.9 million parameters, 34 MB).

The datasets are public and are not stored in the repository. Download them and write the subsets used in the paper with:

```
python data/prepare_data.py
```

`data/README.md` lists the source of each dataset and the number of samples used.

## Evaluation

### Default settings

- **LLM**: `mistralai/Mistral-7B-Instruct-v0.2`
- **Semantic similarity**: `Salesforce/SFR-Embedding-2_R`
- **Sampling**: multinomial sampling with temperature 1.0, top_k=50, top_p=0.9
- **Dataset**: 500 test questions of [HealthSearchQA](https://huggingface.co/datasets/katielink/healthsearchqa)
- **Generation length**: 100 tokens
- **Batch size**: 20, which needs about 30 GB of GPU memory with Mistral-7B

All settings are in the `config` folder and the most common ones can be overridden on the command line (`python wm_health.py --help`).

### Detection threshold

The detection threshold is calibrated on 10,000 chunks of human-written text from [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA), cut to the generation length:

```
CUDA_VISIBLE_DEVICES=0 python wm_FPR.py --config_file config/MedMark.yaml
```

The thresholds at a false positive rate (FPR) of 1% and 0.1% are written to `eval/FPR/`.

### Generation and detection

```
CUDA_VISIBLE_DEVICES=0 python wm_health.py --config_file config/MedMark.yaml
```

This generates a watermarked and a non-watermarked answer for every test question with `ckpt/0.1_5.0.pth` and writes the results to `eval/`: the detection scores, the semantic similarity and, with the thresholds above, the true positive rate (TPR) at a 1% and a 0.1% FPR. A text is detected as watermarked when its score exceeds the threshold.

Use the same `--new_tokens` and checkpoint for both scripts:

```
# all six operating points
python wm_FPR.py --config_file config/MedMark.yaml --all_checkpoints
python wm_health.py --config_file config/MedMark.yaml --all_checkpoints

# another operating point
python wm_FPR.py --config_file config/MedMark.yaml --ckpt_path ckpt/0.1_6.0.pth
python wm_health.py --config_file config/MedMark.yaml --ckpt_path ckpt/0.1_6.0.pth

# quick check on four questions
python wm_health.py --config_file config/MedMark.yaml --limit_samples 4 --batch_size 4 --output_dir eval/smoke
```

### Other medical test sets

The radiology reports of [Open-i](https://openi.nlm.nih.gov/) and the clinical notes of [ClinicalNotesQA](https://huggingface.co/datasets/starmpcc/Asclepius-Synthetic-Clinical-Notes) are evaluated at the typical length of their reference answers:

```
python wm_FPR.py --config_file config/MedMark.yaml --new_tokens 50
python wm_health.py --config_file config/MedMark.yaml --dataset_name radiology --new_tokens 50

python wm_FPR.py --config_file config/MedMark.yaml --new_tokens 200
python wm_health.py --config_file config/MedMark.yaml --dataset_name clinical_notes --new_tokens 200 --batch_size 10
```

### Llama-3.1

`config/MedMark_Llama31.yaml` evaluates the networks trained with `meta-llama/Llama-3.1-8B-Instruct`, with `nvidia/llama-embed-nemotron-8b` for semantic similarity:

```
python wm_FPR.py --config_file config/MedMark_Llama31.yaml
python wm_health.py --config_file config/MedMark_Llama31.yaml
```

### KGW baseline

```
python wm_FPR.py --config_file config/KGW.yaml --delta 4.0
python wm_health.py --config_file config/KGW.yaml --delta 4.0
```

`config/KGW_Llama31.yaml` runs the baseline with Llama-3.1.
```

## Training

```
bash train_mistral.sh
```

The script trains the operating point with the preference score initialized at 5.0 and the trade-off parameter $\lambda = 1$. The batch size of 8 takes about 42 GB of GPU memory. A checkpoint is saved every 100 steps to `ckpt/Mistral/`; the released checkpoints were selected on the validation split.

## Robustness to attacks

`experiments/run_attacks.py` attacks the watermarked text written by `wm_health.py`, and `experiments/evaluate_attacks.py` scores the result:

```
GEN=eval/HealthSearchQA/MedMark/len_100_temp_1.0/text/0.1_5.0_mistral.json_pp
FPR=eval/FPR/MedMark/len_100/0.1_5.0_mistral

python experiments/run_attacks.py --attack substitution --fraction 0.2 --input $GEN --output eval/attacks/substitution_20.jsonl
python experiments/evaluate_attacks.py --input eval/attacks/substitution_20.jsonl \
    --output eval/attacks/substitution_20_scored.jsonl --summary eval/attacks/substitution_20.json \
    --fpr-result $FPR/result.json --fpr-scores $FPR/scores.json
```

| `--attack` | Description | Extra model |
|---|---|---|
| `substitution` | Replaces a random share of the words (`--fraction`) | none |
| `paraphrase` | Rephrases the text with an instruction-tuned LLM | Mistral-7B |
| `translation` | Translates to German and back; add `--translation-chunk-tokens 220` for 400-token texts | NLLB-200 (600M parameters) |
| `dipper` | DIPPER paraphraser | T5-XXL (11B parameters, about 45 GB) |

## Computational cost

```
python experiments/benchmark_generation.py --method none --output eval/overhead/none.json
python experiments/benchmark_generation.py --method MedMark --output eval/overhead/MedMark.json
```

The benchmark reports generation speed and GPU memory with and without the watermark, and the number of parameters of the two networks. At inference the networks read the embedding table of the language model directly, so no copy of the table is kept in memory.

## License

The code is released under the MIT license (`LICENSE`). The KGW baseline follows [jwkirchenbauer/lm-watermarking](https://github.com/jwkirchenbauer/lm-watermarking). The datasets keep the terms of their original sources, see `data/README.md`.
