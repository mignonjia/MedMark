"""Download the public datasets and write the subsets used in the paper.

    python data/prepare_data.py

The samples are selected by the identifiers in data/sample_ids.json, so the
files written here are the ones used for training and evaluation.

If the Open-i download fails, download NLMCXR_reports.tgz ("Reports" on
https://openi.nlm.nih.gov/faq) by hand and pass it with --open_i_archive.
"""
import argparse
import csv
import io
import json
import sys
import tarfile
import urllib.request
import xml.dom.minidom
from pathlib import Path

from huggingface_hub import hf_hub_download

DATA_DIR = Path(__file__).resolve().parent
OPEN_I_REPORTS = "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz"


def write_json(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=4))
    print(f"{path.relative_to(DATA_DIR.parent)}: {len(entries)} samples")


def prepare_healthsearchqa(ids):
    source = hf_hub_download("katielink/healthsearchqa", "all.csv", repo_type="dataset")
    with open(source, newline="", encoding="utf-8-sig") as f:
        questions = {int(float(row["id"])): row["question"] for row in csv.DictReader(f) if row["id"]}
    for split, split_ids in ids.items():
        write_json(DATA_DIR / f"HealthSearchQA/QA_{split}.json", [questions[i] for i in split_ids])


def prepare_radiology(ids, archive_path=None):
    if archive_path is None:
        with urllib.request.urlopen(OPEN_I_REPORTS) as response:
            content = response.read()
        if content[:2] != b"\x1f\x8b":
            raise SystemExit(f"{OPEN_I_REPORTS} did not return the archive. Download it by hand and pass --open_i_archive.")
        archive = tarfile.open(fileobj=io.BytesIO(content))
    else:
        archive = tarfile.open(archive_path)
    wanted = {f"{i}.xml" for i in ids}
    reports = {}
    for member in archive.getmembers():
        if Path(member.name).name not in wanted:
            continue
        report_id = Path(member.name).stem
        sections = xml.dom.minidom.parseString(archive.extractfile(member).read()).getElementsByTagName("AbstractText")
        comparison, indication, finding, impression = (
            section.firstChild.data if section.firstChild else "" for section in sections[:4]
        )
        reports[int(report_id)] = {
            "idx": report_id,
            "comparison": comparison,
            "indication": indication,
            "finding": finding,
            "impression": impression,
        }
    write_json(DATA_DIR / "radiology/mid_target.json", [reports[i] for i in ids])


def prepare_clinical_notes(ids):
    source = hf_hub_download("starmpcc/Asclepius-Synthetic-Clinical-Notes", "synthetic.csv", repo_type="dataset")
    csv.field_size_limit(sys.maxsize)
    wanted = set(ids)
    notes = {}
    with open(source, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            patient_id = int(row["patient_id"])
            if patient_id in wanted:
                notes[patient_id] = {**row, "patient_id": patient_id}
    write_json(DATA_DIR / "clinical_notes/entrys.json", [notes[i] for i in ids])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--open_i_archive", default=None, help="local copy of NLMCXR_reports.tgz")
    args = parser.parse_args()
    sample_ids = json.loads((DATA_DIR / "sample_ids.json").read_text())
    prepare_healthsearchqa(sample_ids["HealthSearchQA"])
    prepare_radiology(sample_ids["radiology"], args.open_i_archive)
    prepare_clinical_notes(sample_ids["clinical_notes"])
