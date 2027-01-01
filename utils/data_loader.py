import json
from pathlib import Path
from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Optional local copy for offline machines; otherwise PubMedQA is downloaded.
LOCAL_PUBMEDQA = PROJECT_ROOT / "data/pubmedqa_pqa_artificial.parquet"


def load_pubmedqa_artificial():
    if LOCAL_PUBMEDQA.is_file():
        return load_dataset("parquet", data_files={"train": str(LOCAL_PUBMEDQA)})
    return load_dataset("qiaojin/PubMedQA", "pqa_artificial")


def template_family(model_short_name):
    return "llama" if model_short_name.startswith("llama") else "mistral"


def _read_json(relative_path):
    path = PROJECT_ROOT / "data" / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `python data/prepare_data.py` first")
    return json.loads(path.read_text())


def _read_template(template_name, file_name):
    return (PROJECT_ROOT / "data" / f"{template_name}_template" / file_name).read_text()


def data_loader(args, model_short_name):
    template_name = template_family(model_short_name)

    if args.dataset_name == "HealthSearchQA":
        entrys = _read_json(f"HealthSearchQA/QA_{args.dataset_split}.json")
        prompt_template = _read_template(template_name, "qa_template.txt")
        data = [prompt_template.replace('TEMPLATE', val.strip()) for val in entrys]

    if args.dataset_name == "radiology":
        entrys = _read_json("radiology/mid_target.json")
        prompt_template = _read_template(template_name, "radiology_summ_template.txt")
        data = [
            prompt_template.replace('FINDING_TEMPLATE', entry['finding']).replace('INDICATION_TEMPLATE', entry['indication'])
            for entry in entrys
        ]

    if args.dataset_name == "clinical_notes":
        entrys = _read_json("clinical_notes/entrys.json")
        prompt_template = _read_template(template_name, "clinical_notes_template.txt")
        data = [
            prompt_template.replace('DISCHARGE_PLACE', entry['note']).replace('QUESTION_PLACE', entry['question'])
            for entry in entrys
        ]

    return data


def human_text_loader(args, tokenizer):
    """Cut PubMedQA abstracts into ``cnt_fpr`` chunks of ``new_tokens`` tokens."""

    dataset = load_pubmedqa_artificial()
    long_answers = dataset['train']['long_answer']

    chunk_size = int(args.new_tokens)
    count = int(args.cnt_fpr)
    required_tokens = chunk_size * count
    token_ids = []
    for answer in long_answers:
        token_ids.extend(
            tokenizer(f"{answer} ", add_special_tokens=False, truncation=False)["input_ids"]
        )
        if len(token_ids) >= required_tokens:
            break
    if len(token_ids) < required_tokens:
        raise ValueError(
            f"PubMedQA supplied {len(token_ids)} tokens; {required_tokens} required"
        )

    human_texts = []
    for index in range(count):
        start = index * chunk_size
        text = tokenizer.decode(token_ids[start : start + chunk_size], skip_special_tokens=True)
        if not text.strip():
            raise ValueError(f"Decoded an empty FPR chunk at index {index}")
        human_texts.append(text)
    return human_texts
