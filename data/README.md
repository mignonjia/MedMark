# Data

The experiments use public datasets. The datasets are not stored in this
repository. `prepare_data.py` downloads them from their original sources and
writes the subsets used in the paper, selected by the identifiers in
`sample_ids.json`:

```
python data/prepare_data.py
```

| Dataset | Samples used | Source | Written to |
|---|---|---|---|
| HealthSearchQA (Singhal et al., *Nature* 2023) | All 3,173 consumer health questions, randomly split into 2,373 for training, 300 for validation and 500 for testing | [katielink/healthsearchqa](https://huggingface.co/datasets/katielink/healthsearchqa), `all.csv` | `HealthSearchQA/QA_{train,valid,test}.json` |
| Open-i, Indiana University chest X-ray reports (Demner-Fushman et al., *JAMIA* 2016) | 500 of the 3,955 reports for testing, randomly sampled from the reports that have findings and an impression of 25 to 75 tokens | [Open-i](https://openi.nlm.nih.gov/faq), `NLMCXR_reports.tgz` | `radiology/mid_target.json` |
| ClinicalNotesQA, Asclepius synthetic clinical notes (Kweon et al., 2024) | 500 of the 158,114 notes for testing, randomly sampled from the notes whose reference answer has 50 to 150 tokens | [starmpcc/Asclepius-Synthetic-Clinical-Notes](https://huggingface.co/datasets/starmpcc/Asclepius-Synthetic-Clinical-Notes), `synthetic.csv` | `clinical_notes/entrys.json` |
| PubMedQA, `pqa_artificial` (Jin et al., 2019) | 10,000 chunks of human-written abstracts for calibrating the detection threshold | [qiaojin/PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) | downloaded by `wm_FPR.py` when it runs |

Token counts refer to the Mistral-7B tokenizer. If the Open-i download fails,
download `NLMCXR_reports.tgz` from the Open-i page by hand and run
`python data/prepare_data.py --open_i_archive NLMCXR_reports.tgz`.

The datasets remain under the terms of their original sources. Please cite
them when you use them.

`mistral_template/` and `llama_template/` hold the prompt templates for the
three tasks.
