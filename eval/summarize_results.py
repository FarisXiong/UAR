#!/usr/bin/env python3
"""
Reprint per-category accuracy/F1 results and the LaTeX summary row from saved
evaluation statistics JSON files, such as outputs/evaluation/results_*.json.

This script reproduces the "Evaluation Results" and "LaTeX Summary Row" sections
printed at the end of eval/evaluate.py without loading its heavy dependencies
(vllm/openai/datasets, etc.) or rerunning the model. It only uses the acc, f1,
and num_samples fields already stored in the JSON.


python eval/summarize_results.py path/to/results.json [path/to/another.json ...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List


# ==================== Constants aligned with eval/evaluate.py ====================
DATASET_DISPLAY_NAMES: Dict[str, str] = {
    "iemocap": "IEMOCAP",
    "meld": "MELD",
    "mteb_emotion": "MTEB Emotion",
    "goemotions": "GoEmotions",
    "lap": "LAP",
    "res14": "RES14",
    "res15": "RES15",
    "res16": "RES16",
    "pstance": "P-Stance",
    "semeval16_t6": "SemEval 2016 T6",
    "vast": "VAST",
    "covid19": "COVID-19",
    "ghosh": "Ghosh",
    "iacv1": "IACv1",
    "iacv2": "IACv2",
    "semeval2018_t3_taska": "SemEval 2018 T3",
    "diaasq_en": "DiaASQ-en",
    "c_stance_a": "C-Stance-a",
    "isarcasmeval_taska": "iSarcasmEval-A",
    "semeval25_t11_track_a_chn": "SemEval 2025 T11 a chn",
}

DATASET_ORDER: List[str] = [
    "iemocap", "meld", "mteb_emotion", "goemotions",
    "lap", "res14", "res15", "res16",
    "pstance", "semeval16_t6", "vast", "covid19",
    "ghosh", "semeval2018_t3_taska", "iacv1", "iacv2",
    "diaasq_en", "c_stance_a", "isarcasmeval_taska", "semeval25_t11_track_a_chn",
]

CATEGORY_GROUPS: Dict[str, List[str]] = {
    "Emotion": [
        "iemocap", "meld", "mteb_emotion", "goemotions", "semeval25_t11_track_a_chn",
    ],
    "ABSA": [
        "lap", "res14", "res15", "res16", "diaasq_en",
    ],
    "Stance": [
        "pstance", "semeval16_t6", "vast", "covid19", "c_stance_a",
    ],
    "Sarcasm": [
        "ghosh", "semeval2018_t3_taska", "iacv1", "iacv2", "isarcasmeval_taska",
    ],
}


# ==================== Utility functions ====================
def _round1(x: float) -> Decimal:
    """Match evaluate.py: round half up to one decimal place."""
    return Decimal(repr(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


def _is_valid_dataset_entry(entry: Any) -> bool:
    """Return whether a JSON value is a dataset result block, not overall/latex_summary/etc."""
    if not isinstance(entry, dict):
        return False
    return ("acc" in entry) and ("f1" in entry)


def _has_valid_metrics(entry: Dict[str, Any]) -> bool:
    """Return whether this entry should be averaged, matching evaluate.py: num_valid > 0."""
    num_valid = entry.get("num_valid", entry.get("num_samples", 0))
    try:
        return int(num_valid) > 0
    except (TypeError, ValueError):
        return False


# ==================== Core printing logic ====================
def summarize_one(
    results_path: str,
    show_per_dataset: bool = True,
) -> Dict[str, Any]:
    if not os.path.isfile(results_path):
        raise FileNotFoundError(f"Results JSON not found: {results_path}")

    with open(results_path, "r", encoding="utf-8") as f:
        results: Dict[str, Any] = json.load(f)

    print("=" * 80)
    print(f"File: {results_path}")
    print("=" * 80)

    overall_f1_list: List[float] = []
    overall_acc_list: List[float] = []

    if show_per_dataset:
        print("\n" + "=" * 80)
        print("Evaluation Results")
        print("=" * 80)

    # Print results grouped by category, matching evaluate.py exactly.
    for category, datasets_in_category in CATEGORY_GROUPS.items():
        if show_per_dataset:
            print(f"\n[{category}]")
        category_f1_list: List[float] = []
        category_acc_list: List[float] = []

        for data_source in DATASET_ORDER:
            if data_source not in datasets_in_category:
                continue
            entry = results.get(data_source)
            if not _is_valid_dataset_entry(entry):
                continue

            f1 = float(entry.get("f1", 0.0))
            acc = float(entry.get("acc", 0.0))
            display_name = DATASET_DISPLAY_NAMES.get(data_source, data_source)
            num_valid = entry.get("num_valid", entry.get("num_samples", 0))
            num_total = entry.get("num_samples", num_valid)

            if show_per_dataset:
                if "num_correct" in entry:
                    print(
                        f"  {display_name}: acc={acc:.4f}, f1={f1:.4f} "
                        f"({entry['num_correct']}/{num_valid} correct, {num_total} total)"
                    )
                else:
                    print(
                        f"  {display_name}: acc={acc:.4f}, f1={f1:.4f} "
                        f"({num_valid} valid, {num_total} total)"
                    )

            if _has_valid_metrics(entry):
                category_f1_list.append(f1)
                category_acc_list.append(acc)
                overall_f1_list.append(f1)
                overall_acc_list.append(acc)

        if show_per_dataset:
            if category_f1_list:
                cat_avg_f1 = sum(category_f1_list) / len(category_f1_list)
                if category_acc_list:
                    cat_avg_acc = sum(category_acc_list) / len(category_acc_list)
                    print(f"  [{category} Avg]: acc={cat_avg_acc:.4f}, f1={cat_avg_f1:.4f}")
                else:
                    print(f"  [{category} Avg]: acc=0.0000, f1={cat_avg_f1:.4f}")
            else:
                print(f"  [{category} Avg]: acc=0.0000, f1=0.0000")

    # Overall average across datasets, excluding category averages.
    if show_per_dataset:
        print("\n" + "=" * 80)
        if overall_f1_list:
            overall_f1 = sum(overall_f1_list) / len(overall_f1_list)
            overall_acc = sum(overall_acc_list) / len(overall_acc_list) if overall_acc_list else 0.0
            print(
                f"Overall Avg: acc={overall_acc:.4f}, f1={overall_f1:.4f} "
                f"(average across {len(overall_f1_list)} data sources)"
            )
        else:
            print("Overall Avg: acc=0.0000, f1=0.0000 (No valid metrics computed)")
        print("=" * 80)

    # ==================== LaTeX summary row ====================
    latex_acc_vals: List[float] = []
    latex_f1_vals: List[float] = []
    latex_headers: List[str] = []

    for category, datasets_in_category in CATEGORY_GROUPS.items():
        cat_acc_vals: List[float] = []
        cat_f1_vals: List[float] = []
        for data_source in DATASET_ORDER:
            if data_source not in datasets_in_category:
                continue
            entry = results.get(data_source)
            if not _is_valid_dataset_entry(entry):
                continue
            if not _has_valid_metrics(entry):
                continue
            acc_val = float(entry.get("acc", 0.0)) * 100
            f1_val = float(entry.get("f1", 0.0)) * 100
            cat_acc_vals.append(acc_val)
            cat_f1_vals.append(f1_val)
            latex_acc_vals.append(acc_val)
            latex_f1_vals.append(f1_val)
            latex_headers.append(DATASET_DISPLAY_NAMES.get(data_source, data_source))
        if cat_f1_vals:
            cat_avg_acc = sum(cat_acc_vals) / len(cat_acc_vals)
            cat_avg_f1 = sum(cat_f1_vals) / len(cat_f1_vals)
            latex_acc_vals.append(cat_avg_acc)
            latex_f1_vals.append(cat_avg_f1)
            latex_headers.append(f"{category} Avg")

    summary: Dict[str, Any] = {}
    if latex_f1_vals:
        num_cells = len(latex_f1_vals)
        overall_acc_latex = sum(latex_acc_vals) / num_cells
        overall_f1_latex = sum(latex_f1_vals) / num_cells
        latex_acc_vals.append(overall_acc_latex)
        latex_f1_vals.append(overall_f1_latex)
        latex_headers.append(f"Overall Avg ({num_cells} cells)")

        latex_acc_cells = [f"{_round1(v)}" for v in latex_acc_vals]
        latex_f1_cells = [f"{_round1(v)}" for v in latex_f1_vals]

        print("\n" + "=" * 80)
        print(
            f"LaTeX Summary Row (values x100, rounded to 1 decimal; "
            f"overall = avg of {num_cells} cells)"
        )
        print("=" * 80)
        print("Columns: " + " | ".join(latex_headers))
        print(f"[Acc] {' & '.join(latex_acc_cells)} \\\\")
        print(f"[F1]  {' & '.join(latex_f1_cells)} \\\\")
        print("=" * 80)

        summary = {
            "columns": latex_headers,
            "acc_row": latex_acc_cells,
            "f1_row": latex_f1_cells,
            "overall_num_cells": num_cells,
        }
    else:
        print("\n[!] No valid datasets found in JSON; LaTeX summary not produced.")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Re-print per-dataset metrics and the LaTeX summary row from a saved "
            "evaluation results JSON (no model re-run required)."
        )
    )
    parser.add_argument(
        "results_files",
        nargs="+",
        help="One or more results_*.json files to summarize.",
    )
    parser.add_argument(
        "--no-per-dataset",
        action="store_true",
        help="Only print the LaTeX summary row, skip per-dataset breakdown.",
    )
    args = parser.parse_args()

    show_per_dataset = not args.no_per_dataset
    exit_code = 0
    for i, path in enumerate(args.results_files):
        if i > 0:
            print()
        try:
            summarize_one(path, show_per_dataset=show_per_dataset)
        except FileNotFoundError as e:
            print(f"[ERROR] {e}", file=sys.stderr)
            exit_code = 1
        except json.JSONDecodeError as e:
            print(f"[ERROR] Failed to parse JSON {path}: {e}", file=sys.stderr)
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
