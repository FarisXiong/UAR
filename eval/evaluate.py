#!/usr/bin/env python3
"""
Evaluation script: load data from the raw test set, support multiple model types (vLLM, OpenAI API, etc.), and compute F1 scores.
"""

import os
import sys
import json
import argparse
import requests
import pickle
import re
from collections import defaultdict, Counter
from typing import Dict, List, Any
from tqdm import tqdm
from openai import OpenAI
from jinja2 import Template
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from sklearn.metrics import f1_score

# Add project paths for imports
project_root = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(project_root, 'preprocess'))
sys.path.insert(0, os.path.join(project_root, 'verl'))
sys.path.insert(0, project_root)

from preprocess.utils import (
    get_training_item,
    _format_absa_ground_truth,
    clean_sem16_t6_tweet,
)

STANDARD_UAR_DATA_SOURCES = [
    "iemocap", "meld", "mteb_emotion", "goemotions",
    "lap", "res14", "res15", "res16",
    "pstance", "semeval16_t6", "vast", "covid19",
    "ghosh", "semeval2018_t3_taska", "iacv1", "iacv2",
]


# ==================== Evaluation Function Implementations ====================
def normalize_absa_sentiment(sentiment):
    """Normalize ABSA sentiment labels"""
    sentiment = sentiment.strip().upper()
    if sentiment in ["POSITIVE", "POS"]:
        return "POSITIVE"
    elif sentiment in ["NEGATIVE", "NEG"]:
        return "NEGATIVE"
    elif sentiment in ["NEUTRAL", "NEU"]:
        return "NEUTRAL"
    return sentiment


def calculate_absa_f1_score(y_true_list, y_pred_list):
    """
  Compute ABSA task corpus-level micro F1 score (Based on aspect-sentiment pairs).

  consistent with ECon (econ/inference.py: _compute_aspect_counts + build_task_metrics["aspect"])
  and Wang et al. (LREC-COLING 2024) main-table protocol:
   1) independently within each sampleCompute TP/FP/FN (without flattening across samples,so predictions from sample A cannot match gold labels from sample B);
   2) Deduplicate predictions first with dict.fromkeys, consistent with the paper's "eliminate redundant outputs" protocol;
   3) Keep multiset counts on the gold side to support rare duplicated annotations;
   4) aggregate over the full corpus total TP/FP/FN,then compute micro Precision/Recall/F1;
   5) total_tp = total_fp = total_fn = 0 returns F1 = 1.0 (empty prediction matches empty gold,valid case).

    Args:
    y_true_list: list of gold answers,each element is a (aspect, sentiment) pair list
    y_pred_list: list of predicted answers,each element is a (aspect, sentiment) pair list

    Returns:
    float: F1 score
    """
    def _pair_to_key(pair):
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            return None
        aspect = str(pair[0]).strip().lower()
        sentiment = normalize_absa_sentiment(str(pair[1]))
        if not aspect or not sentiment:
            return None
        return f"{aspect}|{sentiment}"

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for true_pairs, pred_pairs in zip(y_true_list, y_pred_list):
        if not isinstance(true_pairs, list):
            true_pairs = []
        if not isinstance(pred_pairs, list):
            pred_pairs = []

    # Gold:keep multiset counts
        true_keys = [k for k in (_pair_to_key(p) for p in true_pairs) if k is not None]
        # Deduplicate predictions first with dict.fromkeys, aligning with ECon / Wang et al. 2024
        pred_keys_raw = [k for k in (_pair_to_key(p) for p in pred_pairs) if k is not None]
        pred_keys = list(dict.fromkeys(pred_keys_raw))

        true_counter = Counter(true_keys)
        pred_counter = Counter(pred_keys)

        # Multiset intersection/difference accounting, fully consistent with ECon _compute_aspect_counts
        total_tp += sum((pred_counter & true_counter).values())
        total_fp += sum((pred_counter - true_counter).values())
        total_fn += sum((true_counter - pred_counter).values())

    if total_tp == 0 and total_fp == 0 and total_fn == 0:
        return 1.0

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return float(f1)


def calculate_classification_f1_score(y_true_list, y_pred_list, average='macro', labels=None):
    """
  Compute the classification task F1 score (supports multiclass classification)
    
  Computation details:
  - 'macro': compute F1 for each class separately, then take the unweighted average
   Formula: macro_F1 = mean([F1_class1, F1_class2, ..., F1_classN])
   Suitable forcases with relatively balanced class distributions
  - 'micro': aggregate TP, FP, and FN across all classes, then compute global F1
   Formula: micro_F1 = 2 * (global_precision * global_recall) / (global_precision + global_recall)
   Suitable forcases with imbalanced class distributions,giving more weight to classes with more samples
  - 'weighted': compute F1 for each class separately, then average by class support
   Formula: weighted_F1 = sum(F1_i * support_i) / sum(support_i)
   where support_i is the number of samples for class i
   Suitable forcases with imbalanced class distributions,while still considering each class F1
    
    Args:
    y_true_list: list of gold labels
    y_pred_list: list of predicted labels
        average: F1 computation method; one of 'macro', 'micro', or 'weighted' (default: 'macro')
    labels: labels included in scoring
    
    Returns:
    float: F1 score
    """
    if len(y_true_list) == 0 or len(y_pred_list) == 0:
        return 0.0
    
  # Ensure the two lists have the same length
    if len(y_true_list) != len(y_pred_list):
        min_len = min(len(y_true_list), len(y_pred_list))
        y_true_list = y_true_list[:min_len]
        y_pred_list = y_pred_list[:min_len]
        
    if labels is None:
    # If labels are not provided,use only labels observed in y_true_list,to keep invalid predicted labels from affecting macro F1
        labels = sorted(list(set(y_true_list)))
    
  # Compute with sklearn f1_score
    try:
        f1 = f1_score(y_true_list, y_pred_list, labels=labels, average=average, zero_division=0)
        return float(f1)
    except Exception as e:
        print(f"Error calculating F1 score: {e}")
        return 0.0


def calculate_stance_f1_score(y_true_list, y_pred_list, stance_type='pstance', labels=None):
    """
  Computestance detectiontask F1 score (uses macro F1)
    
  Computation details:
  Use sklearn macro F1: compute F1 for each class separately, then take the unweighted average.
    
  Formula: macro_F1 = mean([F1_class1, F1_class2, ..., F1_classN])
    
  Label sets by dataset:
  - P-Stance: score macro F1 over FAVOR/SUPPORT and AGAINST only
  - SemEval 2016 t6: F_avg = (F_favor + F_against) / 2 (NONE excluded from,Mohammad 2016 official protocol)
  - VAST: Compute AGAINST, FAVOR/SUPPORT, NEUTRAL three classes macro F1
  - COVID-19: Compute FAVOR/SUPPORT, AGAINST, NONE three classes macro F1
    
    Args:
    y_true_list: list of gold labels
    y_pred_list: list of predicted labels
        stance_type: stance detection type
    labels: labels to score,uses all observed classes when None
    
    Returns:
    float: macro F1 score
    """
    if len(y_true_list) == 0 or len(y_pred_list) == 0:
        return 0.0
    
  # Ensure the two lists have the same length
    if len(y_true_list) != len(y_pred_list):
        min_len = min(len(y_true_list), len(y_pred_list))
        y_true_list = y_true_list[:min_len]
        y_pred_list = y_pred_list[:min_len]
    
    try:
    # Set scored labels based on stance_type (fixed labels,strictly aligned with the official protocol).
    # Note:normalize_stance_label already maps FAVOR/SUPPORT to SUPPORT,so labels
    # keep only SUPPORT.fixed labels (instead of letting y_true∪y_pred choose labels adaptively)avoids small-sample
    # subsets or single-target evaluations where a class is absent macro F1 degenerating into single-class F1,
        # sklearn zero_division=0 already handles edge cases where P/R denominators are 0.
        if labels is None:
            if stance_type == 'pstance':
                # P-Stance (Li & Caragea 2021): macro F1 over FAVOR/AGAINST only.
                labels = ['SUPPORT', 'AGAINST']
            elif stance_type == 'semeval16_t6':
        # Mohammad et al. (SemEval-2016 Task 6 Subtask A) official F_avg = (F_FAVOR + F_AGAINST)/2.
                # NONE is excluded from the primary metric, but wrong NONE-sample predictions still count as FP for FAVOR/AGAINST,
                # Missed FAVOR/AGAINST labels still count as FN (sklearn multilabel_confusion_matrix default behavior).
                # Later work such as Li et al. (EMNLP 2023) follows this protocol.
                labels = ['SUPPORT', 'AGAINST']
            elif stance_type == 'vast':
        # VAST (Allaway & McKeown 2020): SUPPORT/FAVOR, AGAINST, NEUTRAL three classes macro F1.
                labels = ['SUPPORT', 'AGAINST', 'NEUTRAL']
            elif stance_type == 'covid19':
        # COVID-19 (Glandt 2021): SUPPORT/FAVOR, AGAINST, NONE three classes macro F1.
                labels = ['SUPPORT', 'AGAINST', 'NONE']

    # Compute macro F1 with the specified labels
        if labels:
            return float(f1_score(y_true_list, y_pred_list, labels=labels, average='macro', zero_division=0))
        else:
      # Fallback:unrecognized stance_type,fall back to macro F1 over all observed labels
            return float(f1_score(y_true_list, y_pred_list, average='macro', zero_division=0))
    except Exception as e:
        print(f"Error calculating stance F1 score: {e}")
        return 0.0


def extract_answer(solution_str, mode='soft'):
    """
  Extract the answer from a response string.
    
    Args:
    solution_str (str): model output string
    mode (str): 'soft' mode extracts the last <answer> labels
          'hard' mode requires the strict <think>...\n...<answer> format
    
    Returns:
    str: extracted answer,returns None when extraction fails
    """
    if mode == 'soft':
    # Soft mode: looks only for <answer>,regardless of whether think appears before it,takes the last one
        answer_pattern = r"<answer>(.*?)</answer>"
        matches = re.findall(answer_pattern, solution_str, re.DOTALL)
        if not matches:
            return None
        return matches[-1].strip()
    elif mode == 'hard':
    # Strict mode: must be <think>...</think>\n<answer>...</answer>
        pattern = r"<think>(.*?)</think>\n*<answer>(.*?)</answer>"
        matches = re.findall(pattern, solution_str, re.DOTALL)
        if not matches or len(matches) > 1:
            return None
        return matches[0][1].strip()
    else:
        raise NotImplementedError(f"Unknown mode: {mode}")


def normalize_label(label):
    """Normalizelabelsto the standard format (uppercase,strip spaces)"""
    if not label:
        return ""
    return label.strip().upper()


def normalize_emotion_iemocap(label):
    """Normalize IEMOCAP sentiment labels"""
    label = normalize_label(label)
    mapping = {
        "HAPPY": "HAPPY",
        "SAD": "SAD",
        "SADNESS": "SAD",
        "NEUTRAL": "NEUTRAL",
        "ANGRY": "ANGRY",
        "ANGER": "ANGRY",
        "EXCITED": "EXCITED",
        "EXCITEMENT": "EXCITED",
        "FRUSTRATED": "FRUSTRATED",
        "FRUSTRATION": "FRUSTRATED",
    }
    return mapping.get(label, label)


def normalize_emotion_meld(label):
    """Normalize MELD sentiment labels"""
    label = normalize_label(label)
    mapping = {
        "NEUTRAL": "NEUTRAL",
        "SURPRISE": "SURPRISE",
        "SURPRISED": "SURPRISE",
        "FEAR": "FEAR",
        "FEARFUL": "FEAR",
        "SADNESS": "SADNESS",
        "SAD": "SADNESS",
        "JOY": "JOY",
        "HAPPY": "JOY",
        "DISGUST": "DISGUST",
        "DISGUSTED": "DISGUST",
        "ANGER": "ANGER",
        "ANGRY": "ANGER",
    }
    return mapping.get(label, label)


def normalize_emotion_mteb_emotion(label):
    """Normalize MTEB Emotion sentiment labels"""
    label = normalize_label(label)
    mapping = {
        "SADNESS": "SADNESS",
        "SAD": "SADNESS",
        "JOY": "JOY",
        "HAPPY": "JOY",
        "LOVE": "LOVE",
        "ANGER": "ANGER",
        "ANGRY": "ANGER",
        "FEAR": "FEAR",
        "FEARFUL": "FEAR",
        "SURPRISE": "SURPRISE",
        "SURPRISED": "SURPRISE",
    }
    return mapping.get(label, label)


def normalize_emotion_goemotions(label):
    """Normalize GoEmotions sentiment labels"""
    label = normalize_label(label)
    # GoEmotions has 28 emotion classes (27 emotions plus NEUTRAL)
    valid_labels = [
        "ADMIRATION", "AMUSEMENT", "ANGER", "ANNOYANCE", "APPROVAL", "CARING",
        "CONFUSION", "CURIOSITY", "DESIRE", "DISAPPOINTMENT", "DISAPPROVAL", "DISGUST",
        "EMBARRASSMENT", "EXCITEMENT", "FEAR", "GRATITUDE", "GRIEF", "JOY",
        "LOVE", "NERVOUSNESS", "OPTIMISM", "PRIDE", "REALIZATION", "RELIEF",
        "REMORSE", "SADNESS", "SURPRISE", "NEUTRAL"
    ]
  # If the label is in the valid list,returns directly;otherwise try fuzzy matching
    if label in valid_labels:
        return label
  # Try fuzzy matching (handle case and variants)
    label_upper = label.upper()
    for valid_label in valid_labels:
        if valid_label in label_upper or label_upper in valid_label:
            return valid_label
    return label


def normalize_stance_label(label):
    """Normalize stance labels (FAVOR/AGAINST/NEUTRAL/NONE/SUPPORT)."""
    label = normalize_label(label)
  # Support Chinese labels and multiple English variants
  # Note:C-STANCEUseSUPPORT,other datasets useFAVOR,map uniformly toSUPPORTfor compatibility with
    if label in ["FAVOR", "FAVOUR", "SUPPORT", "FOR", "支持"]:
        return "SUPPORT"  # Use SUPPORT for compatibility with C-STANCE
    elif label in ["AGAINST", "OPPOSE", "OPPOSED", "反对"]:
        return "AGAINST"
    elif label in ["NEUTRAL", "中立"]:
        return "NEUTRAL"
    elif label in ["NONE", "NONE_STANCE"]:
        return "NONE"
    return label


def parse_absa_answer(answer_str):
    """Parse an ABSA answer string into a list of [aspect, sentiment] pairs."""
    if not answer_str:
        return []
    
    answer_str = answer_str.strip()
    try:
        parsed = json.loads(answer_str)
        if isinstance(parsed, list):
            result = []
            for item in parsed:
                if isinstance(item, list) and len(item) >= 2:
                    aspect = str(item[0]).strip()
                    sentiment = str(item[1]).strip().upper()
                    if aspect and sentiment:
                        result.append([aspect, sentiment])
            return result
    except (json.JSONDecodeError, ValueError):
        pass
    pattern = r"\[['\"]([^'\"]+)['\"],\s*['\"]([^'\"]+)['\"]\]"
    matches = re.findall(pattern, answer_str)
    result = []
    for match in matches:
        aspect = match[0].strip()
        sentiment = match[1].strip().upper()
        if aspect and sentiment:
            result.append([aspect, sentiment])
    return result


def compare_absa_answers(pred_list, gt_list):
    """Compare two ABSA answer lists,return True if they match"""
  # Normalize both lists
    pred_normalized = []
    for item in pred_list:
        if isinstance(item, list) and len(item) >= 2:
            aspect = str(item[0]).strip().lower()
            sentiment = normalize_absa_sentiment(str(item[1]))
            pred_normalized.append([aspect, sentiment])
    
    gt_normalized = []
    if isinstance(gt_list, str):
        try:
            gt_list = json.loads(gt_list)
        except (json.JSONDecodeError, ValueError):
            return False
    
    for item in gt_list:
        if isinstance(item, list) and len(item) >= 2:
            aspect = str(item[0]).strip().lower()
            sentiment = normalize_absa_sentiment(str(item[1]))
            gt_normalized.append([aspect, sentiment])
    
  # Sort both lists before comparison
    pred_normalized.sort()
    gt_normalized.sort()
    
    return pred_normalized == gt_normalized


def extract_prediction_emotion_iemocap(solution_str, ground_truth):
    """Extract IEMOCAP emotion recognitionpredictions"""
    answer = extract_answer(solution_str)
    gt_label = normalize_emotion_iemocap(ground_truth)
    
    if answer is None:
        return {
            "pred": "INVALID",
            "true": gt_label,
            "correct": False
        }
    
    pred_label = normalize_emotion_iemocap(answer)
    
    return {
        "pred": pred_label,
        "true": gt_label,
        "correct": pred_label == gt_label
    }


def extract_prediction_emotion_meld(solution_str, ground_truth):
    """Extract MELD emotion recognitionpredictions"""
    answer = extract_answer(solution_str)
    gt_label = normalize_emotion_meld(ground_truth)
    
    if answer is None:
        return {
            "pred": "INVALID",
            "true": gt_label,
            "correct": False
        }
    
    pred_label = normalize_emotion_meld(answer)
    
    return {
        "pred": pred_label,
        "true": gt_label,
        "correct": pred_label == gt_label
    }


def extract_prediction_emotion_mteb_emotion(solution_str, ground_truth):
    """Extract MTEB Emotion emotion recognitionpredictions"""
    answer = extract_answer(solution_str)
    gt_label = normalize_emotion_mteb_emotion(ground_truth)
    
    if answer is None:
        return {
            "pred": "INVALID",
            "true": gt_label,
            "correct": False
        }
    
    pred_label = normalize_emotion_mteb_emotion(answer)
    
    return {
        "pred": pred_label,
        "true": gt_label,
        "correct": pred_label == gt_label
    }


def extract_prediction_emotion_goemotions(solution_str, ground_truth):
    """Extract GoEmotions emotion recognitionpredictions"""
    answer = extract_answer(solution_str)
    gt_label = normalize_emotion_goemotions(ground_truth)
    
    if answer is None:
        return {
            "pred": "INVALID",
            "true": gt_label,
            "correct": False
        }
    
    pred_label = normalize_emotion_goemotions(answer)
    
    return {
        "pred": pred_label,
        "true": gt_label,
        "correct": pred_label == gt_label
    }


def extract_prediction_stance(solution_str, ground_truth):
    """Extractstance detectionpredictions (pstance)"""
    answer = extract_answer(solution_str)
    gt_label = normalize_stance_label(ground_truth)
    
    if answer is None:
        return {
            "pred": "INVALID",
            "true": gt_label,
            "correct": False
        }
    
    pred_label = normalize_stance_label(answer)
    
    return {
        "pred": pred_label,
        "true": gt_label,
        "correct": pred_label == gt_label
    }


def normalize_sarcasm_label(label):
    """Normalize sarcasm detection labels."""
    label = normalize_label(label)
    mapping = {
        "SARCASM": "SARCASM",
        "SARC": "SARCASM",
        "NOT_SARCASM": "NOT_SARCASM",
        "NOT SARCASM": "NOT_SARCASM",
        "NOTSARCASM": "NOT_SARCASM",
        "NO_SARCASM": "NOT_SARCASM",
        "NO SARCASM": "NOT_SARCASM",
        "NOSARCASM": "NOT_SARCASM",
        "NON_SARCASM": "NOT_SARCASM",
        "NON SARCASM": "NOT_SARCASM",
    }
    return mapping.get(label, label)


def normalize_irony_label(label):
    """Normalize sarcasm detection labels (Task A: Binary)."""
    label = normalize_label(label)
    mapping = {
        "IRONIC": "IRONIC",
        "IRONY": "IRONIC",
        "IRONICAL": "IRONIC",
        "NOT_IRONIC": "NOT_IRONIC",
        "NOT IRONIC": "NOT_IRONIC",
        "NO_IRONIC": "NOT_IRONIC",
        "NO IRONIC": "NOT_IRONIC",
        "NON_IRONIC": "NOT_IRONIC",
        "NON IRONIC": "NOT_IRONIC",
    }
    return mapping.get(label, label)


def extract_prediction_sarcasm(solution_str, ground_truth):
    """Extractsarcasm detectiontaskpredictions (ghosh)"""
    answer = extract_answer(solution_str)
    gt_label = normalize_sarcasm_label(ground_truth)
    
    if answer is None:
    # If answer extraction fails,return the INVALID label,so it is counted as incorrect
        return {
            "pred": "INVALID",
            "true": gt_label,
            "correct": False
        }
    
    pred_label = normalize_sarcasm_label(answer)
    
    return {
        "pred": pred_label,
        "true": gt_label,
        "correct": pred_label == gt_label
    }


def extract_prediction_irony_taska(solution_str, ground_truth):
    """Extractsarcasm detectiontaskpredictions (SemEval2018-Task3 Task A: Binary)"""
    answer = extract_answer(solution_str)
    gt_label = normalize_irony_label(ground_truth)
    
    if answer is None:
        return {
            "pred": "INVALID",
            "true": gt_label,
            "correct": False
        }
    
    pred_label = normalize_irony_label(answer)
    
    return {
        "pred": pred_label,
        "true": gt_label,
        "correct": pred_label == gt_label
    }


def extract_prediction_absa(solution_str, ground_truth):
    """Extractaspect-based sentiment analysispredictions (lap, res16)"""
    answer = extract_answer(solution_str)
    
  # Parse the gold answer
    if isinstance(ground_truth, str):
        try:
            gt_list = json.loads(ground_truth)
        except (json.JSONDecodeError, ValueError):
            gt_list = []
    else:
        gt_list = ground_truth
        
    if answer is None:
        return {
            "pred": [],
            "true": gt_list
        }
    
    pred_list = parse_absa_answer(answer)
    
    return {
        "pred": pred_list,
        "true": gt_list
    }


def extract_prediction(data_source, solution_str, ground_truth):
    """
  Extract predictions according to the data source
    
    Args:
    data_source: data source name
    solution_str: model output string
        ground_truth: gold answer
    
    Returns:
        dict: dictionary containing predicted and gold results, or None when extraction fails
    """
    if data_source == "iemocap":
        return extract_prediction_emotion_iemocap(solution_str, ground_truth)
    elif data_source == "meld":
        return extract_prediction_emotion_meld(solution_str, ground_truth)
    elif data_source == "mteb_emotion":
        return extract_prediction_emotion_mteb_emotion(solution_str, ground_truth)
    elif data_source == "goemotions":
        return extract_prediction_emotion_goemotions(solution_str, ground_truth)
    elif data_source in ["pstance", "semeval16_t6", "vast", "covid19"]:
        return extract_prediction_stance(solution_str, ground_truth)
    elif data_source in ["lap", "res14", "res15", "res16"]:
        return extract_prediction_absa(solution_str, ground_truth)
    elif data_source in ["ghosh", "iacv1", "iacv2"]:
        return extract_prediction_sarcasm(solution_str, ground_truth)
    elif data_source == "semeval2018_t3_taska":
        return extract_prediction_irony_taska(solution_str, ground_truth)
    else:
        raise NotImplementedError(f"Prediction extraction is not implemented for data_source: {data_source}")


def load_template_module(icl_mode: str = "0-shot"):
    """
  Load the template module for the ICL mode
    
    Args:
        icl_mode: ICL mode; one of "0-shot", "1-shot", "3-shot", "5-shot", "10-shot", or "all-category"
      - "0-shot": load the base module
      - other modes: load the icl module
        
    Returns:
    template module object
    """
    if icl_mode == "0-shot":
        import preprocess.template.base as template_module
        return template_module
    else:
        import preprocess.template.icl as template_module
        return template_module


def get_prompt_template(
    data_source: str,
    icl_mode: str = "0-shot"
) -> Template:
    """
  Get the prompt template for the dataset and ICL mode
    
    Args:
        data_source: standard UAR data source name
        icl_mode: ICL mode; one of "0-shot", "1-shot", "3-shot", "5-shot", "10-shot", or "all-category"
      - "0-shot": use the base template (without examples)
      - "1-shot", "3-shot", "5-shot", "10-shot", "all-category": use the ICL template (with examples)
        
    Returns:
    Jinja2 Template object (can be used directly with render())
    """
  # Load template module (automatically choosing base or icl based on icl_mode)
    template_module = load_template_module(icl_mode)
    
  # Choose the template suffix based on ICL mode
    if icl_mode == "0-shot":
        template_suffix = "_PROMPT_TEMPLATE"
    else:
        template_suffix = "_PROMPT_TEMPLATE_ICL"
    
  # Build the template mapping
    template_mapping = {
        "iemocap": getattr(template_module, f"IEMOCAP{template_suffix}", None),
        "meld": getattr(template_module, f"MELD{template_suffix}", None),
        "mteb_emotion": getattr(template_module, f"MTEB_EMOTION{template_suffix}", None),
        "goemotions": getattr(template_module, f"GOEMOTIONS{template_suffix}", None),
        "lap": getattr(template_module, f"LAP{template_suffix}", None),
        "res14": getattr(template_module, f"RES{template_suffix}", None),
        "res15": getattr(template_module, f"RES{template_suffix}", None),
        "res16": getattr(template_module, f"RES{template_suffix}", None),
        "pstance": getattr(template_module, f"PSTANCE{template_suffix}", None),
        "semeval16_t6": getattr(template_module, f"SEM16_T6{template_suffix}", None),
        "vast": getattr(template_module, f"VAST{template_suffix}", None),
        "covid19": getattr(template_module, f"COVID19{template_suffix}", None),
        "ghosh": getattr(template_module, f"GHOSH{template_suffix}", None),
        "iacv1": getattr(template_module, f"IACV1{template_suffix}", None),
        "iacv2": getattr(template_module, f"IACV2{template_suffix}", None),
        "semeval2018_t3_taska": getattr(template_module, f"SEMEVAL2018_T3_TASKA{template_suffix}", None),
    }
    
  # M-ABSA Use M_ABSA_PROMPT_TEMPLATE
    if data_source not in template_mapping:
        raise ValueError(f"Unknown data source: {data_source}")
    else:
        template = template_mapping[data_source]
    if template is None:
        template_module_name = "base" if icl_mode == "0-shot" else "icl"
        raise ValueError(f"Template for data source '{data_source}' not found in template module '{template_module_name}' (looking for suffix '{template_suffix}')")
    return template

def generate_response_vllm(
    server_url: str,
    model_path: str,
    messages: List[Dict[str, str]],
    api_key: str = None,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> str:
    """Use vLLM server API generate responses (Use chat template)"""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    
  # Ensure messages is a list
    if isinstance(messages, str):
    # Backward compatibility:if it is a string,convert it to messages format
        messages = [{"role": "user", "content": messages}]
    elif not isinstance(messages, list):
        raise ValueError(f"messages must be a list or string, got {type(messages)}")
    
    payload = {
        "model": model_path,
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stop": [],
    }
    
    try:
        api_url = f"{server_url.rstrip('/')}/v1/chat/completions"
        response = requests.post(api_url, json=payload, headers=headers, timeout=60)
        response.raise_for_status()
        result = response.json()
        
        if "choices" in result and len(result["choices"]) > 0:
            choice = result["choices"][0]
            if isinstance(choice, dict):
                message = choice.get("message", {})
                if isinstance(message, dict):
                    return message.get("content", "")
                return str(message)
        return ""
    except Exception as e:
        print(f"Error generating response (vLLM): {e}")
        return ""



def generate_response_openai(
    model_name: str,
    messages: List[Dict[str, str]],
    api_key: str,
    base_url: str = None,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> str:
    """
  Generate responses with the standard OpenAI-compatible API (using chat templates)
  Supports the standard OpenAI API and OpenAI-compatible APIs specified via base_url
    """
    try:
    # Ensure messages is a list
        if isinstance(messages, str):
      # Backward compatibility:if it is a string,convert it to messages format
            messages = [{"role": "user", "content": messages}]
        elif not isinstance(messages, list):
            raise ValueError(f"messages must be a list or string, got {type(messages)}")
        
    # Use the standard OpenAI client
        client_kwargs = {"api_key": api_key, "max_retries": 5, "timeout": 60}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)

        create_kwargs = dict(
            model=model_name,
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    # DeepSeek V4 series enables thinking by default,puts the answer in reasoning_content instead of content,
    # wastes tokens and can leave content empty for deterministic classification/extraction tasks,so disable it explicitly.
        if base_url and "deepseek.com" in base_url:
            create_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        # Alibaba Cloud Bailian OpenAI-compatible API: hybrid-thinking models use enable_thinking (a non-standard field passed through extra_body),
    # see https://help.aliyun.com/zh/model-studio/deep-thinking
        elif base_url and "dashscope" in base_url:
            create_kwargs["extra_body"] = {"enable_thinking": False}

        response = client.chat.completions.create(**create_kwargs)
        if response.choices and len(response.choices) > 0:
            msg = response.choices[0].message
            content = (msg.content if msg else "") or ""
            # Fallback: for reasoning models (deepseek-reasoner / glm-zero / qwen-thinking, etc.),
      # the final answer may be in reasoning_content
            if not content and msg is not None:
                content = getattr(msg, "reasoning_content", "") or ""
            return content
        return ""
    except Exception as e:
        print(f"Error generating response (OpenAI API): {e}")
        return ""

def load_icl_examples(data_source: str, icl_mode: str = "0-shot", icl_examples_dir: str = None) -> List[Dict]:
    """
  Load examples for the data source from the ICL example library
    
    Args:
    data_source: data source name
        icl_mode: ICL mode used to build the file path
    icl_examples_dir: base directory of the ICL example library,uses the default path when None.
             JSON files may live directly under {icl_examples_dir}/{data_source}.json;
             legacy parquet files may live under {icl_examples_dir}/{icl_mode}/{data_source}.parquet.
        
    Returns:
    formatted example list (can be passed directly to the ICL template)
    """
    if icl_mode == "0-shot":
        return []
    
    if icl_examples_dir is None:
        base_dir = os.path.join('data/processed', f'main_{icl_mode}')
    else:
        base_dir = icl_examples_dir
    
    json_candidates = [
        os.path.join(base_dir, f"{data_source}.json"),
        os.path.join(base_dir, icl_mode, f"{data_source}.json"),
    ]
    for examples_file in json_candidates:
        if os.path.exists(examples_file):
            try:
                with open(examples_file, "r", encoding="utf-8") as f:
                    examples = json.load(f)
                if not isinstance(examples, list):
                    print(f"Warning: ICL JSON should contain a list: {examples_file}")
                    return []
                return examples
            except Exception as e:
                print(f"Error loading ICL JSON examples from {examples_file}: {e}")
                return []

    parquet_file = os.path.join(base_dir, icl_mode, f"{data_source}.parquet")
    if not os.path.exists(parquet_file):
        print(
            f"Warning: ICL examples file not found. Tried JSON under {base_dir} "
            f"and legacy parquet {parquet_file}; returning empty examples list"
        )
        return []

    try:
        import pandas as pd
        df = pd.read_parquet(parquet_file)
        examples = df.to_dict('records')
        return examples
    except Exception as e:
        print(f"Error loading ICL examples from {parquet_file}: {e}")
        return []


def select_icl_examples(
    examples: List[Dict],
    icl_mode: str,
    data_source: str,
    current_item: Dict = None
) -> List[Dict]:
    """
  Select examples based on ICL mode,prefer examples with different labels to cover more label types

  ICL demo order is fixed:this function uses a local deterministic RNG based on (data_source, item_index) 
  (random.Random instance) without depending on global random state. For the same test item, with any thread count and any
  rerun, the selected demo set and order are identical,matching the pre-generated 10-shot prompts used in training.

    Args:
    examples: available training examples
        icl_mode: ICL mode; one of "0-shot", "1-shot", "3-shot", "5-shot", "10-shot", or "all-category"
    data_source: data source name
    current_item: current sample to predict (used to exclude the current sample,and derive the RNG seed)

    Returns:
    selected example list
    """
    if icl_mode == "0-shot":
        return []
    
    if len(examples) == 0:
        return []
    
    import random
    import hashlib
    from collections import defaultdict

    def _build_local_rng(ds: str, item: Dict) -> random.Random:
        """Based on (data_source, item_index or prompt-content hash) derive a deterministic seed."""
        seed_key_parts = [str(ds)]
        item_index = None
        if isinstance(item, dict):
            extra = item.get("extra_info") or {}
            if isinstance(extra, dict):
                item_index = extra.get("index")
        if item_index is not None:
            seed_key_parts.append(str(item_index))
        else:
      # Fallback:use a stable hash of the prompt text as the seed,to keep runs reproducible
            prompt = (item or {}).get("prompt", "") if isinstance(item, dict) else ""
            if isinstance(prompt, list) and len(prompt) > 0:
                prompt = prompt[0].get("content", "") if isinstance(prompt[0], dict) else str(prompt[0])
            seed_key_parts.append(hashlib.md5(str(prompt).encode("utf-8")).hexdigest())
        seed_str = "|".join(seed_key_parts)
        seed_int = int(hashlib.md5(seed_str.encode("utf-8")).hexdigest()[:16], 16)
        return random.Random(seed_int)

    local_rng = _build_local_rng(data_source, current_item)
    
    # Select the number of examples based on ICL mode
    if icl_mode == "1-shot":
        num_examples = 1
    elif icl_mode == "3-shot":
        num_examples = 3
    elif icl_mode == "5-shot":
        num_examples = 5
    elif icl_mode == "10-shot":
        num_examples = 10
    else:
        num_examples = 0
    
  # Exclude the current sample (if provided)
    filtered_examples = examples
    if current_item is not None:
    # Choose how to exclude the current sample based on data source type
        # For dialogue datasets, exclude samples with the same conversation and utterance_num_id
        if data_source in ["iemocap", "meld"]:
            current_conv = None
            current_utterance_id = None
            if isinstance(current_item, dict):
        # Extract conversation and utterance_num_id from current_item
                prompt = current_item.get('prompt', [])
                if isinstance(prompt, list) and len(prompt) > 0:
                    if isinstance(prompt[0], dict):
                        prompt_text = prompt[0].get("content", "")
                    else:
                        prompt_text = str(prompt[0])
                elif isinstance(prompt, str):
                    prompt_text = prompt
                else:
                    prompt_text = ""
                
                import re
                conv_match = re.search(r'Given the following conversation:\s*(.+?)(?:\n\nPlease analyze)', prompt_text, re.DOTALL)
                if conv_match:
                    current_conv = conv_match.group(1).strip()
                utterance_match = re.search(r'utterance (\d+):\s*(.+?)(?:\n|and determine)', prompt_text, re.DOTALL)
                if utterance_match:
                    current_utterance_id = utterance_match.group(1)
                    
                    if current_conv and current_utterance_id:
                        filtered_examples = [
                            ex for ex in examples
                            if ex.get('conversation') != current_conv or ex.get('utterance_num_id') != current_utterance_id
                        ]
        # For other datasets, content-similarity exclusion could be used; simplified here
    
    if len(filtered_examples) == 0:
        return []
    
    # For dialogue datasets (iemocap, meld), prefer examples with different labels from the same dialogue
    if data_source in ["iemocap", "meld"]:
    # Group by conversation
        conv_groups = defaultdict(list)
        for ex in filtered_examples:
            conv = ex.get('conversation', '')
            if conv:
                conv_groups[conv].append(ex)
        
    # Find conversations with enough utterances and label diversity
        suitable_convs = []
        for conv, conv_examples in conv_groups.items():
            if len(conv_examples) >= num_examples:
        # Check for sufficient label diversity
                labels = [ex.get('answer', '') for ex in conv_examples]
                unique_labels = set(labels)
                if len(unique_labels) >= min(num_examples, len(unique_labels)):
                    suitable_convs.append((conv, conv_examples, len(unique_labels)))
        
        if suitable_convs:
      # Prefer the conversation with the highest label diversity
            suitable_convs.sort(key=lambda x: x[2], reverse=True)
            selected_conv, conv_examples, _ = suitable_convs[0]
            
      # Select examples with different labels from that conversation
            selected = []
            used_labels = set()
            
      # First select examples with different labels
            for ex in conv_examples:
                if len(selected) >= num_examples:
                    break
                label = ex.get('answer', '')
                if label not in used_labels:
                    selected.append(ex)
                    used_labels.add(label)
            
      # If more examples are needed,select the remaining ones deterministically
            remaining = [ex for ex in conv_examples if ex not in selected]
            if len(selected) < num_examples and len(remaining) > 0:
                needed = num_examples - len(selected)
                selected.extend(local_rng.sample(remaining, min(needed, len(remaining))))
            
            return selected[:num_examples]
    
    # For other datasets, prefer examples with different labels
    # Group by label
    label_groups = defaultdict(list)
    for ex in filtered_examples:
        label = ex.get('answer', '')
        if label:
            label_groups[label].append(ex)
    
    # Prefer examples with different labels
    selected = []
    used_labels = set()
    
    # First select one example from each label group; local RNG order keeps this reproducible
    available_labels = sorted(label_groups.keys())
    local_rng.shuffle(available_labels)
    
    for label in available_labels:
        if len(selected) >= num_examples:
            break
        if label not in used_labels and len(label_groups[label]) > 0:
            selected.append(local_rng.choice(label_groups[label]))
            used_labels.add(label)
    
  # If more examples are needed,select deterministically from all examples
    if len(selected) < num_examples:
        remaining = [ex for ex in filtered_examples if ex not in selected]
        if len(remaining) > 0:
            needed = num_examples - len(selected)
            selected.extend(local_rng.sample(remaining, min(needed, len(remaining))))
    
    return selected[:num_examples]


def load_raw_test_data_from_pickle(data_source: str, test_data_file: str = None) -> List[Dict]:
    """
  Load the test-data mapping from a pickle file,and return the data for data_source
    
    Args:
    data_source: data source name
    test_data_file: test data file path (relative to data/processed or absolute),
                       If None, use the default test_data_mapping.pkl
        
    Returns:
    raw data list
    """
  # Get the pickle file path
    if test_data_file is None:
        pickle_path = os.path.join('data/processed', 'test_data_mapping.pkl')
    else:
    # If it is absolute,use it directly;otherwise resolve it relative to data/processed
        if os.path.isabs(test_data_file):
            pickle_path = test_data_file
        else:
            pickle_path = os.path.join('data/processed', test_data_file)
    
    if not os.path.exists(pickle_path):
        raise FileNotFoundError(
            f"Pickle file not found: {pickle_path}\n"
            f"Please run 'python preprocess/make_test_dataset.py' to generate it first.\n"
            f"Use '--max-samples 0' for full dataset or '--max-samples N' for sampled dataset."
        )
    
  # Try loading with dill or cloudpickle (if available)
    try:
        import dill
        pickle_module = dill
    except ImportError:
        try:
            import cloudpickle
            pickle_module = cloudpickle
        except ImportError:
            pickle_module = pickle
    
  # Load the mapping from the pickle file
    with open(pickle_path, 'rb') as f:
        test_data_mapping = pickle_module.load(f)
    
  # Get the specified data_source data from the mapping
    if data_source not in test_data_mapping:
        raise ValueError(
            f"Data source '{data_source}' not found in test_data_mapping. "
            f"Available data sources: {list(test_data_mapping.keys())}"
        )
    
    return test_data_mapping[data_source]


def apply_prompt_template_to_raw_data(
    data_source: str,
    raw_data: List[Dict],
    icl_mode: str = "0-shot",
    icl_examples_dir: str = None,
    context_window: int = -1,
) -> List[Dict]:
    """
  Apply the prompt template to raw data,generate prompts with the template render() method
    
    Args:
    data_source: data source name
    raw_data: raw data list
        icl_mode: ICL mode; one of "0-shot", "1-shot", "3-shot", "5-shot", "10-shot", or "all-category"
    icl_examples_dir: ICL example library directory (for ICL modes)
        
    Returns:
    processed dataset list
    """
    def _build_conversation_text_with_window(
        conversation_dict: Dict[str, Any],
        target_utterance_num_id: Any,
        window_size: int,
    ) -> str:
        """
    Build dialogue text,and trim it by the context window.
        
    Conventions:
    - window_size <= 0:no trimming,use the full dialogue (preserves the previous behavior)
    - window_size > 0:take at most window_size utterances centered on the target utterance (including the target utterance)
          Keep the logic consistent with `preprocess/utils.py:extract_iemocap_training_units()`:
          half_window = window_size // 2
          start = max(0, idx - half_window)
          end = start + window_size
     if end overflows, set end=len and shift start backward to fit.
        """
        if not isinstance(conversation_dict, dict):
            return ""
        
        num_ids = conversation_dict.get("num_id", [])
        speakers = conversation_dict.get("speaker", [])
        contents = conversation_dict.get("content", [])
        triples = list(zip(num_ids, speakers, contents))
        if not triples:
            return ""
        
        if window_size is None or window_size <= 0 or window_size >= len(triples):
            selected = triples
        else:
            tgt = str(target_utterance_num_id)
            idx = None
            for i, n in enumerate(num_ids):
                if str(n) == tgt:
                    idx = i
                    break
            if idx is None:
                # Target utterance not found: fall back to the full dialogue
                selected = triples
            else:
                half_window = window_size // 2
                start = max(0, idx - half_window)
                end = start + window_size
                if end > len(triples):
                    end = len(triples)
                    start = max(0, end - window_size)
                selected = triples[start:end]
        
        return "\n".join(
            f"Utterance {utterance_num_id} | {speaker} | {content}"
            for utterance_num_id, speaker, content in selected
        ).strip()

  # If using ICL mode,load examples from the example library
    icl_examples = []
    if icl_mode != "0-shot":
        icl_examples = load_icl_examples(data_source, icl_mode, icl_examples_dir)
        if len(icl_examples) == 0:
            print(f"Warning: No ICL examples found for {data_source}, falling back to 0-shot")
            icl_mode = "0-shot"

  # Get the template (automatically choosing base or icl based on icl_mode)
    template = get_prompt_template(data_source, icl_mode)

  # ====== Fixed ICL demo order(consistent across machines) ======
  # JSON inputs such as data/processed/main_10-shot/<data_source>.json are already
  # pre-dumped in the desired order, so use them directly for every query.
  # Legacy parquet inputs still fall back to runtime select_icl_examples(current_item=None).
    shared_examples = []
    if icl_mode != "0-shot" and len(icl_examples) > 0:
        _main_json_path = os.path.join(
            icl_examples_dir or os.path.join("data", "processed", f"main_{icl_mode}"),
            f"{data_source}.json",
        )
        if os.path.exists(_main_json_path):
            shared_examples = icl_examples
        else:
            shared_examples = select_icl_examples(
                icl_examples, icl_mode, data_source, current_item=None
            )
            print(
                f"[INFO] main ICL JSON not found for '{data_source}' "
                f"({_main_json_path}); using runtime select_icl_examples() instead."
            )

    dataset = []

    for item_index, item in enumerate(raw_data):
        examples = shared_examples
        
    # Generate prompts based on data source type
        if data_source == "iemocap":
            conversation = _build_conversation_text_with_window(
                conversation_dict=item["conversation"],
                target_utterance_num_id=item["num_id"],
                window_size=context_window,
            )
            render_kwargs = {
                "conversation": conversation,
                "utterance_num_id": item['num_id'],
                "utterance_content": item['content']
            }
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'emotion'
            ground_truth = item['emotion']
        
        elif data_source == "meld":
            conversation = _build_conversation_text_with_window(
                conversation_dict=item["conversation"],
                target_utterance_num_id=item["num_id"],
                window_size=context_window,
            )
            render_kwargs = {
                "conversation": conversation,
                "utterance_num_id": item['num_id'],
                "utterance_content": item['content']
            }
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'emotion'
            ground_truth = item['emotion']
        
        elif data_source == "mteb_emotion":
            render_kwargs = {"text": item['text']}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'emotion'
      # Convert labels to uppercase for normalization
            ground_truth = item.get('label_text', '').upper()
        
        elif data_source == "goemotions":
            render_kwargs = {"text": item['text']}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'emotion'
      # Convert labels to uppercase for normalization
            ground_truth = item.get('label_text', '').upper()
        
        elif data_source == "lap":
            render_kwargs = {"review": item['sentence']}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'absa'
            formatted_aspects = _format_absa_ground_truth(item.get('aspects'))
            ground_truth = json.dumps(formatted_aspects, ensure_ascii=False)
        
        elif data_source == "res14":
            render_kwargs = {"review": item['sentence']}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'absa'
            formatted_aspects = _format_absa_ground_truth(item.get('aspects'))
            ground_truth = json.dumps(formatted_aspects, ensure_ascii=False)

        elif data_source == "res15":
            render_kwargs = {"review": item['sentence']}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'absa'
            formatted_aspects = _format_absa_ground_truth(item.get('aspects'))
            ground_truth = json.dumps(formatted_aspects, ensure_ascii=False)

        elif data_source == "res16":
            render_kwargs = {"review": item['sentence']}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'absa'
            formatted_aspects = _format_absa_ground_truth(item.get('aspects'))
            ground_truth = json.dumps(formatted_aspects, ensure_ascii=False)
        
        elif data_source == "pstance":
            tweet = item.get('Tweet', '').strip()
            target = item.get('Target', '').strip()
            if not tweet or not target:
                continue
            render_kwargs = {"tweet": tweet, "target": target}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'stance'
            ground_truth = item.get('Stance', '').strip().upper()
        
        elif data_source == "semeval16_t6":
            tweet = clean_sem16_t6_tweet(item.get('Tweet', '').strip())
            target = item.get('Target', '').strip()
            stance = item.get('Stance', '').strip().upper()
            if not tweet or not target or not stance or stance == 'UNKNOWN':
                continue
            render_kwargs = {"tweet": tweet, "target": target}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'stance'
            ground_truth = stance
        
        elif data_source == "vast":
            text = item.get('text_s', '').strip()
            topic = item.get('topic_str', '').strip()
            label = item.get('label', '')
            
            if not text or not topic or label == '':
                continue
            
      # Convert label to string
            label_mapping = {0: 'AGAINST', 1: 'FAVOR', 2: 'NEUTRAL'}
            try:
                label_int = int(label)
                ground_truth = label_mapping.get(label_int, 'NEUTRAL')
            except (ValueError, TypeError):
                continue
            
            render_kwargs = {"text": text, "topic": topic}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'stance'
        
        elif data_source == "covid19":
            tweet = item.get('tweet_text', '').strip()
            target = item.get('target', '').strip()
            label = item.get('label', '').strip().upper()
            if not tweet or not target or not label:
                continue
            render_kwargs = {"tweet": tweet, "target": target}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'stance'
            ground_truth = label
        
        elif data_source == "ghosh":
            # Ghosh: Sarcasm Detection
      # Data format:{'text': text, 'label': 0 or 1}
            text = item.get('text', '').strip()
            if not text:
                continue
            
            render_kwargs = {"text": text}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'sarcasm'
      # Labels:0=NOT_SARCASM, 1=SARCASM
            label = item.get('label', 0)
            if isinstance(label, str):
                try:
                    label = int(label)
                except ValueError:
                    continue
            ground_truth = 'SARCASM' if label == 1 else 'NOT_SARCASM'
        
        elif data_source == "iacv1":
            # IACv1: Sarcasm Detection
      # Data format:{'text': text, 'label': 0 or 1}
            text = item.get('text', '').strip()
            if not text:
                continue
            
            render_kwargs = {"text": text}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'sarcasm'
      # Labels:0=NOT_SARCASM, 1=SARCASM
            label = item.get('label', 0)
            if isinstance(label, str):
                try:
                    label = int(label)
                except ValueError:
                    continue
            ground_truth = 'SARCASM' if label == 1 else 'NOT_SARCASM'
        
        elif data_source == "iacv2":
            # IACv2: Sarcasm Detection
      # Data format:{'text': text, 'label': 0 or 1}
            text = item.get('text', '').strip()
            if not text:
                continue
            
            render_kwargs = {"text": text}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'sarcasm'
      # Labels:0=NOT_SARCASM, 1=SARCASM
            label = item.get('label', 0)
            if isinstance(label, str):
                try:
                    label = int(label)
                except ValueError:
                    continue
            ground_truth = 'SARCASM' if label == 1 else 'NOT_SARCASM'
        
        elif data_source == "semeval2018_t3_taska":
            # SemEval 2018 Task 3 Task A: Irony Detection (Binary)
      # Data format:{'text': text, 'label': 0 or 1}
            text = item.get('text', '').strip()
            if not text:
                continue
            
            render_kwargs = {"text": text}
            if examples:
                render_kwargs["examples"] = examples
            user_prompt = template.render(**render_kwargs)
            ability = 'irony'
      # Labels:0=NOT_IRONIC, 1=IRONIC
            label = item.get('label', 0)
            if isinstance(label, str):
                try:
                    label = int(label)
                except ValueError:
                    continue
            if label not in [0, 1]:
                continue
            ground_truth = 'IRONIC' if label == 1 else 'NOT_IRONIC'
        
        else:
            raise ValueError(f"Unknown data source: {data_source}")
        
        construct_item = get_training_item(
            data_source=data_source,
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index + 1,
            split='test'
        )
        dataset.append(construct_item)
    
    return dataset


def load_test_datasets(
    data_sources: List[str] = None,
    icl_mode: str = "0-shot",
    icl_examples_dir: str = None,
    test_data_file: str = None,
    context_window: int = -1,
) -> List[Dict]:
    """
  Load the test set from raw data files
    
    Args:
    data_sources: data sources to load,load all when None
        icl_mode: ICL mode; one of "0-shot", "1-shot", "3-shot", "5-shot", "10-shot", or "all-category"
    icl_examples_dir: ICL example library directory (for ICL modes)
    test_data_file: test data file path (relative to data/processed or absolute),
                      If None, use the default test_data_mapping.pkl
        
    Returns:
    test dataset list
    """
    
    all_datasets = []
    
  # Keep this evaluation entrypoint scoped to the standard 16 UAR datasets.
    all_data_sources = STANDARD_UAR_DATA_SOURCES

  # If no data source is specified,load the standard 16 UAR datasets.
    if data_sources is None:
        data_sources = all_data_sources
    else:
        unknown_sources = [data_source for data_source in data_sources if data_source not in all_data_sources]
        if unknown_sources:
            raise ValueError(
                f"Unsupported data source(s): {unknown_sources}. "
                f"This evaluator supports only the standard 16 UAR datasets: {all_data_sources}"
            )
    
  # Show the test data file being used
    if test_data_file is None:
        test_data_file_display = "test_data_mapping.pkl (default)"
    else:
        test_data_file_display = test_data_file
    
  # Load raw data from scratch and apply templates
    print(f"Loading test datasets from raw files with prompt templates (ICL mode: {icl_mode})...")
    print(f"Using test data file: {test_data_file_display}")
    for data_source in data_sources:
        try:
            print(f"  Loading {data_source} from raw files...")
            raw_data = load_raw_test_data_from_pickle(data_source, test_data_file=test_data_file)
            print(f"    Loaded {len(raw_data)} raw samples")
            
      # Apply the prompt template
            dataset = apply_prompt_template_to_raw_data(
                data_source=data_source,
                raw_data=raw_data,
                icl_mode=icl_mode,
                icl_examples_dir=icl_examples_dir,
                context_window=context_window,
            )
            print(f"    Processed {len(dataset)} samples with prompt templates")
            all_datasets.extend(dataset)
        except Exception as e:
            print(f"  Error loading {data_source}: {e}")
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"Failed to load standard UAR data source: {data_source}") from e

    
    print(f"\nTotal loaded: {len(all_datasets)} samples")
    return all_datasets


def evaluate_single_sample(
    idx: int,
    item: Dict,
    model_type: str,
    model_path: str = None,
    model_name: str = None,
    server_url: str = None,
    api_key: str = None,
    base_url: str = None,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> Dict[str, Any]:
    """
  Evaluate a single sample
    
    Args:
    idx: sample index
    item: sample data
    model_type: model type ("vllm", "openai")
    model_name: model name (OpenAI API required)
        server_url: vLLM server URL
    api_key: API key
    base_url: OpenAI API base URL (for OpenAI-compatible APIs)
    max_new_tokens: maximum number of generated tokens
    temperature: sampling temperature
    top_p: top-p sampling parameter
        
    Returns:
    dictionary containing evaluation results
    """
  # Extract data
    data_source = item.get("data_source", "unknown")
    prompt_messages = item.get("prompt", [])
    reward_model_data = item.get("reward_model", {})
    ground_truth = reward_model_data.get("ground_truth", "") 
            
  # Generate the response based on model type (Use chat template)
    response_text = ""
    if model_type == "vllm":
        if not server_url:
            raise ValueError("server_url is required for vllm model type")
        response_text = generate_response_vllm(
            server_url=server_url,
            model_path=model_path,
            messages=prompt_messages,
            api_key=api_key,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    elif model_type == "openai":
        if not model_name or not api_key:
            raise ValueError("model_name and api_key are required for openai model type")
        response_text = generate_response_openai(
            model_name=model_name,
            messages=prompt_messages,
            api_key=api_key,
            base_url=base_url,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    if not response_text:
        print(f"Warning: Empty response for sample {idx}")
        prediction_result = None
    else:
    # Extractpredictions
        try:
            prediction_result = extract_prediction(
                data_source=data_source,
                solution_str=response_text,
                ground_truth=ground_truth
            )
        except Exception as e:
            print(f"Error extracting prediction for sample {idx}: {e}")
            prediction_result = None
    
  # Return the result
    result = {
        "index": idx,
        "data_source": data_source,
        "prediction": prediction_result,
        "details": {
            "index": idx,
            "messages": prompt_messages,
            "response": response_text,
            "ground_truth": ground_truth,
            "prediction": prediction_result,
        }
    }
    return result


def convert_sets_to_lists(obj):
    """
  Recursively convert all sets in dictionaries or lists to lists,for JSON serialization
    
    Args:
    obj: object to convert (can be dict, list, set or another type)
    
    Returns:
    converted object
    """
    if isinstance(obj, set):
        return sorted(list(obj))  # Sort for deterministic output
    elif isinstance(obj, dict):
        return {key: convert_sets_to_lists(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_sets_to_lists(item) for item in obj]
    else:
        return obj


def evaluate_dataset(
    datasets: List[Dict],
    model_type: str,
    model_path: str = None,
    model_name: str = None,
    server_url: str = None,
    api_key: str = None,
    base_url: str = None,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
    output_path: str = None,
    num_threads: int = 1,
) -> Dict[str, Any]:
    """
  Evaluate datasets
    
    Args:
    datasets: test dataset list
    model_type: model type ("vllm", "openai")
    model_name: model name (OpenAI API required)
        server_url: vLLM server URL
    api_key: API key
    base_url: OpenAI API base URL (for OpenAI-compatible APIs)
    max_new_tokens: maximum number of generated tokens
    temperature: sampling temperature
    top_p: top-p sampling parameter
    output_path: output path for saved results
    num_threads: number of threads (defaults to 1, single-threaded;set above 1 to enable multithreading)
        
    Returns:
    dictionary containing evaluation results
    """
  # Initialize statistics:collect predictions
    data_source_predictions = defaultdict(list)  # Store predictions per data source
    data_source_details = defaultdict(list)
    
  # Thread-safe lock
    lock = threading.Lock()
    
  # Evaluation function (for multithreading)
    def process_sample(idx_item_pair):
        idx, item = idx_item_pair
        return evaluate_single_sample(
            idx=idx,
            item=item,
            model_type=model_type,
            model_path=model_path,
            model_name=model_name,
            server_url=server_url,
            api_key=api_key,
            base_url=base_url,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    
  # Iterate over data
    print(f"\nEvaluating {len(datasets)} samples using {model_type}...")
    if num_threads > 1:
        print(f"Using {num_threads} threads for parallel evaluation...")
    # Multithreaded evaluation
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
      # Submit all tasks
            future_to_idx = {
                executor.submit(process_sample, (idx, item)): idx 
                for idx, item in enumerate(datasets)
            }
            
      # Use tqdm show progress
            with tqdm(total=len(datasets)) as pbar:
                for future in as_completed(future_to_idx):
                    try:
                        result = future.result()
            # Update results in a thread-safe way
                        with lock:
                            data_source = result["data_source"]
                            prediction = result["prediction"]
                            data_source_predictions[data_source].append(prediction)
                            data_source_details[data_source].append(result["details"])
                        pbar.update(1)
                    except Exception as e:
                        idx = future_to_idx[future]
                        print(f"Error processing sample {idx}: {e}")
                        pbar.update(1)
    else:
    # Single-threaded evaluation (original logic)
        for idx, item in tqdm(enumerate(datasets), total=len(datasets)):
            result = evaluate_single_sample(
                idx=idx,
                item=item,
                model_type=model_type,
                model_path=model_path,
                model_name=model_name,
                server_url=server_url,
                api_key=api_key,
                base_url=base_url,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            data_source = result["data_source"]
            prediction = result["prediction"]
            data_source_predictions[data_source].append(prediction)
            data_source_details[data_source].append(result["details"])
    
  # Define dataset display-name mapping
    dataset_display_names = {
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
    }
    
  # Define dataset order (following the order in the figure)
    dataset_order = STANDARD_UAR_DATA_SOURCES
    
  # Define category groups
    category_groups = {
        "Emotion": ["iemocap", "meld", "mteb_emotion", "goemotions"],
        "ABSA": ["lap", "res14", "res15", "res16"],
        "Stance": ["pstance", "semeval16_t6", "vast", "covid19"],
        "Sarcasm": ["ghosh", "semeval2018_t3_taska", "iacv1", "iacv2"],
    }
    
  # Compute statistics
    results = {}
    overall_metrics = []
    category_metrics = {category: [] for category in category_groups.keys()}
    
  # Compute results for all datasets first (without printing)
    temp_results = {}
    for data_source, predictions in data_source_predictions.items():
    # Filter out None predictions (cases where answer extraction failed)
        valid_predictions = [p for p in predictions if p is not None]
        num_valid = len(valid_predictions)
        num_total = len(predictions)
        
        if num_valid == 0:
            print(f"{data_source}: No valid predictions ({num_total} samples)")
            temp_results[data_source] = {
                "f1": 0.0,
                "acc": 0.0,
                "metric": 0.0,
                "num_samples": num_total,
                "num_valid": 0,
                "display_name": dataset_display_names.get(data_source, data_source)
            }
            continue
        
    # Compute metrics based on data source type (all using F1 scores)
        if data_source in ["iemocap", "meld", "mteb_emotion", "goemotions"]:
      # F1 score (multiclass task,using weighted F1)
            y_true_list = [p.get("true", "") for p in valid_predictions]
            y_pred_list = [p.get("pred", "") for p in valid_predictions]
            f1 = calculate_classification_f1_score(y_true_list, y_pred_list, average='weighted')
            correct = sum(1 for p in valid_predictions if p.get("pred") == p.get("true"))
            acc = correct / num_valid if num_valid > 0 else 0.0
            temp_results[data_source] = {
                "f1": f1,
                "acc": acc,
                "weighted_f1": f1,
                "num_samples": num_total,
                "num_valid": num_valid,
                "num_correct": correct,
                "display_name": dataset_display_names.get(data_source, data_source)
            }
        
        elif data_source in ["lap", "res14", "res15", "res16"]:
      # ABSA F1 score
            y_true_list = [p["true"] for p in valid_predictions]
            y_pred_list = [p["pred"] for p in valid_predictions]
            absa_f1 = calculate_absa_f1_score(y_true_list, y_pred_list)
      # Compute exact-match accuracy (predicted aspect-sentiment pairs match exactly)
            correct = sum(1 for true, pred in zip(y_true_list, y_pred_list) if compare_absa_answers(pred, true))
            acc = correct / num_valid if num_valid > 0 else 0.0
            temp_results[data_source] = {
                "f1": absa_f1,
                "acc": acc,
                "absa_f1": absa_f1,
                "num_samples": num_total,
                "num_valid": num_valid,
                "num_correct": correct,
                "display_name": dataset_display_names.get(data_source, data_source)
            }
        
        elif data_source == "pstance":
            # P-Stance: score macro F1 over FAVOR/SUPPORT and AGAINST only
            y_true_list = [p.get("true", "") for p in valid_predictions]
            y_pred_list = [p.get("pred", "") for p in valid_predictions]
            f1 = calculate_stance_f1_score(y_true_list, y_pred_list, stance_type='pstance')
            correct = sum(1 for p in valid_predictions if p.get("correct", False))
            acc = correct / num_valid if num_valid > 0 else 0.0
            temp_results[data_source] = {
                "f1": f1,
                "acc": acc,
                "macro_f1": f1,
                "num_samples": num_total,
                "num_valid": num_valid,
                "num_correct": correct,
                "display_name": dataset_display_names.get(data_source, data_source)
            }
        
        elif data_source == "semeval16_t6":
      # SemEval-2016 Task 6 Subtask A (Mohammad et al. 2016) official F_avg = (F_FAVOR + F_AGAINST)/2:
            # Compute macro F1 only over SUPPORT/FAVOR and AGAINST; NONE is excluded from the primary metric,
            # but wrong predictions on NONE samples still contribute FP/FN to those two classes, matching the official Perl script protocol.
            y_true_list = [p.get("true", "") for p in valid_predictions]
            y_pred_list = [p.get("pred", "") for p in valid_predictions]
            f1 = calculate_stance_f1_score(y_true_list, y_pred_list, stance_type=data_source)
            correct = sum(1 for p in valid_predictions if p.get("correct", False))
            acc = correct / num_valid if num_valid > 0 else 0.0
            temp_results[data_source] = {
                "f1": f1,
                "acc": acc,
                "macro_f1": f1,
                "num_samples": num_total,
                "num_valid": num_valid,
                "num_correct": correct,
                "display_name": dataset_display_names.get(data_source, data_source)
            }

        elif data_source == "vast":
      # VAST (Allaway & McKeown 2020): Compute SUPPORT/FAVOR, AGAINST, NEUTRAL three classes macro F1
            y_true_list = [p.get("true", "") for p in valid_predictions]
            y_pred_list = [p.get("pred", "") for p in valid_predictions]
            f1 = calculate_stance_f1_score(y_true_list, y_pred_list, stance_type=data_source)
            correct = sum(1 for p in valid_predictions if p.get("correct", False))
            acc = correct / num_valid if num_valid > 0 else 0.0
            temp_results[data_source] = {
                "f1": f1,
                "acc": acc,
                "macro_f1": f1,
                "num_samples": num_total,
                "num_valid": num_valid,
                "num_correct": correct,
                "display_name": dataset_display_names.get(data_source, data_source)
            }
        
        elif data_source == "covid19":
      # COVID-19: Compute FAVOR, AGAINST, NONE three classes macro F1
            y_true_list = [p.get("true", "") for p in valid_predictions]
            y_pred_list = [p.get("pred", "") for p in valid_predictions]
            f1 = calculate_stance_f1_score(y_true_list, y_pred_list, stance_type='covid19')
            correct = sum(1 for p in valid_predictions if p.get("correct", False))
            acc = correct / num_valid if num_valid > 0 else 0.0
            temp_results[data_source] = {
                "f1": f1,
                "acc": acc,
                "macro_f1": f1,
                "num_samples": num_total,
                "num_valid": num_valid,
                "num_correct": correct,
                "display_name": dataset_display_names.get(data_source, data_source)
            }
        
        elif data_source in ["ghosh", "iacv1", "iacv2"]:
            # Sarcasm Detection: Binary Classification (SARCASM vs NOT_SARCASM)
      # Use macro F1 (binary task)
            y_true_list = [p.get("true", "") for p in valid_predictions]
            y_pred_list = [p.get("pred", "") for p in valid_predictions]
            f1 = calculate_classification_f1_score(y_true_list, y_pred_list, average='macro', labels=['SARCASM', 'NOT_SARCASM'])
            correct = sum(1 for p in valid_predictions if p.get("correct", False))
            acc = correct / num_valid if num_valid > 0 else 0.0
            temp_results[data_source] = {
                "f1": f1,
                "acc": acc,
                "num_samples": num_total,
                "num_valid": num_valid,
                "num_correct": correct,
                "display_name": dataset_display_names.get(data_source, data_source)
            }
        
        elif data_source == "semeval2018_t3_taska":
            # SemEval 2018 Task 3 Task A: Irony Detection (Binary)
      # Use macro F1 (binary task:IRONIC vs NOT_IRONIC)
            y_true_list = [p.get("true", "") for p in valid_predictions]
            y_pred_list = [p.get("pred", "") for p in valid_predictions]
            f1 = calculate_classification_f1_score(y_true_list, y_pred_list, average='macro', labels=['IRONIC', 'NOT_IRONIC'])
            correct = sum(1 for p in valid_predictions if p.get("correct", False))
            acc = correct / num_valid if num_valid > 0 else 0.0
            temp_results[data_source] = {
                "f1": f1,
                "acc": acc,
                "num_samples": num_total,
                "num_valid": num_valid,
                "num_correct": correct,
                "display_name": dataset_display_names.get(data_source, data_source)
            }
        
        else:
      # Unhandled dataset,emit a warning
            print(f"Warning: {data_source} is not handled in evaluation metrics calculation. Skipping...")
            temp_results[data_source] = {
                "f1": 0.0,
                "acc": 0.0,
                "num_samples": num_total,
                "num_valid": num_valid,
                "warning": "Evaluation metrics not implemented for this data source",
                "display_name": dataset_display_names.get(data_source, data_source)
            }
    
  # Output results in the specified order and category grouping
    print("\n" + "="*80)
    print("Evaluation Results")
    print("="*80)
    
  # Output by category
    overall_acc_list = []
    for category, datasets_in_category in category_groups.items():
        print(f"\n[{category}]")
        category_f1_list = []
        category_acc_list = []
        
    # Output datasets in this category in the specified order
        for data_source in dataset_order:
            if data_source in datasets_in_category and data_source in temp_results:
                result = temp_results[data_source]
                f1 = result.get("f1", 0.0)
                acc = result.get("acc", 0.0)
                display_name = result.get("display_name", data_source)
                num_valid = result.get("num_valid", 0)
                num_total = result.get("num_samples", 0)
                
        # Format output
                if "num_correct" in result:
                    num_correct = result.get("num_correct", 0)
                    print(f"  {display_name}: acc={acc:.4f}, f1={f1:.4f} ({num_correct}/{num_valid} correct, {num_total} total)")
                else:
                    print(f"  {display_name}: acc={acc:.4f}, f1={f1:.4f} ({num_valid} valid, {num_total} total)")
                
        # Save to the results dictionary
                result_copy = result.copy()
                result_copy.pop("display_name", None)
                results[data_source] = result_copy
                
        # Collect F1 scores and accuracies for this category (include in the average whenever valid samples exist)
                if result.get("num_valid", 0) > 0:
                    category_f1_list.append(f1)
                    overall_metrics.append(f1)
                    category_acc_list.append(acc)
                    overall_acc_list.append(acc)
        
    # Compute and print the category average
        if category_f1_list:
            category_avg_f1 = sum(category_f1_list) / len(category_f1_list)
            category_metrics[category] = category_f1_list
            if category_acc_list:
                category_avg_acc = sum(category_acc_list) / len(category_acc_list)
                print(f"  [{category} Avg]: acc={category_avg_acc:.4f}, f1={category_avg_f1:.4f}")
            else:
                print(f"  [{category} Avg]: acc=0.0000, f1={category_avg_f1:.4f}")
        else:
            print(f"  [{category} Avg]: acc=0.0000, f1=0.0000")
    
  # Print the overall average
    print("\n" + "="*80)
    if overall_metrics:
        overall_f1 = sum(overall_metrics) / len(overall_metrics)
        if overall_acc_list:
            overall_acc = sum(overall_acc_list) / len(overall_acc_list)
        else:
            overall_acc = 0.0
        results["overall"] = {
            "f1": overall_f1,
            "acc": overall_acc,
            "metric": overall_f1,  # Keep backward compatibility
            "num_data_sources": len(overall_metrics),
        }
        print(f"Overall Avg: acc={overall_acc:.4f}, f1={overall_f1:.4f} (average across {len(overall_metrics)} data sources)")
    else:
        results["overall"] = {
            "f1": 0.0,
            "acc": 0.0,
            "metric": 0.0,  # Keep backward compatibility
            "num_data_sources": 0,
        }
        print("Overall Avg: acc=0.0000, f1=0.0000 (No valid metrics computed)")
    print("="*80)

  # === LaTeX style consolidated row ===
  # Output in category order: [d1 & d2 & d3 & d4 & cat_avg] x 4 & overall_avg
  # - category average: average over all datasets in the category
  # - final Overall: over all preceding cells (datasets plus category averages) average
  # multiply values by 100,keep one decimal place (rounding)
    latex_acc_vals = []  # Store raw floats (x100) for the later overall calculation
    latex_f1_vals = []
    latex_headers = []
    for category, datasets_in_category in category_groups.items():
        cat_acc_vals = []
        cat_f1_vals = []
        for data_source in dataset_order:
            if data_source in datasets_in_category and data_source in temp_results:
                result = temp_results[data_source]
                if result.get("num_valid", 0) > 0:
                    acc_val = result.get("acc", 0.0) * 100
                    f1_val = result.get("f1", 0.0) * 100
                    cat_acc_vals.append(acc_val)
                    cat_f1_vals.append(f1_val)
                    latex_acc_vals.append(acc_val)
                    latex_f1_vals.append(f1_val)
                    latex_headers.append(result.get("display_name", data_source))
        if cat_f1_vals:
            cat_avg_acc = sum(cat_acc_vals) / len(cat_acc_vals)
            cat_avg_f1 = sum(cat_f1_vals) / len(cat_f1_vals)
            latex_acc_vals.append(cat_avg_acc)
            latex_f1_vals.append(cat_avg_f1)
            latex_headers.append(f"{category} Avg")

    if latex_f1_vals:
    # Before appending Overall,record the number of cells used for averaging
        num_cells = len(latex_f1_vals)
        overall_acc_latex = sum(latex_acc_vals) / num_cells
        overall_f1_latex = sum(latex_f1_vals) / num_cells
        latex_acc_vals.append(overall_acc_latex)
        latex_f1_vals.append(overall_f1_latex)
        latex_headers.append(f"Overall Avg ({num_cells} cells)")

    # Standard round-half-up to one decimal place (round half up, not Python default round-half-to-even)
        from decimal import Decimal, ROUND_HALF_UP
        def _round1(x):
            return Decimal(repr(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        latex_acc_cells = [f"{_round1(v)}" for v in latex_acc_vals]
        latex_f1_cells = [f"{_round1(v)}" for v in latex_f1_vals]

        print("\n" + "="*80)
        print(f"LaTeX Summary Row (values x100, rounded to 1 decimal; overall = avg of {num_cells} cells)")
        print("="*80)
        print("Columns: " + " | ".join(latex_headers))
        print(f"[Acc] {' & '.join(latex_acc_cells)} \\\\")
        print(f"[F1]  {' & '.join(latex_f1_cells)} \\\\")
        print("="*80)

    # Also write into results for programmatic access
        results["latex_summary"] = {
            "columns": latex_headers,
            "acc_row": latex_acc_cells,
            "f1_row": latex_f1_cells,
            "overall_num_cells": num_cells,
        }
    
  # Save results
    if output_path:
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to {output_path}")
        
        details_path = output_path.replace(".json", "_details.json")
    # Convert all sets to lists for JSON serialization
        serializable_details = convert_sets_to_lists(dict(data_source_details))
        with open(details_path, "w", encoding="utf-8") as f:
            json.dump(serializable_details, f, ensure_ascii=False, indent=2)
        print(f"Detailed results saved to {details_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate model on test datasets")
    
  # Data arguments
    parser.add_argument(
        "--data_sources",
        type=str,
        nargs="+",
        default=None,
        choices=STANDARD_UAR_DATA_SOURCES,
        help=(
            "Standard UAR data sources to evaluate (default: all 16). "
            f"Options: {', '.join(STANDARD_UAR_DATA_SOURCES)}"
        )
    )
    
  # Model arguments
    parser.add_argument(
        "--model_type",
        type=str,
        required=True,
        choices=["vllm", "openai"],
        help="Model type: vllm or openai (openai supports custom base_url for OpenAI-compatible APIs)"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Model path"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Model name (required for OpenAI API)"
    )
    
  # API arguments
    parser.add_argument(
        "--server_url",
        type=str,
        default=None,
        help="Server URL (for vllm model type)"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="API key (required for OpenAI API)"
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default=None,
        help="Base URL for OpenAI-compatible API (e.g., https://api.openai.com/v1 or custom endpoint)"
    )
    
  # Generation arguments
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Maximum number of tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=1.0,
        help="Top-p sampling parameter"
    )
    
  # Output arguments
    parser.add_argument(
        "--output_path",
        type=str,
        default="outputs/evaluation/results.json",
        help="Path to save evaluation results"
    )
    
  # Data-loading arguments
    parser.add_argument(
        "--icl_mode",
        type=str,
        default="0-shot",
        choices=["0-shot", "1-shot", "3-shot", "5-shot", "10-shot", "all-category"],
        help="ICL (In-Context Learning) mode. Options: '0-shot' (default, use base template, no examples), '1-shot' (1 example, use ICL template), '3-shot' (3 examples, use ICL template), '5-shot' (5 examples, use ICL template), '10-shot' (10 examples, use ICL template), 'all-category' (one example per category, use ICL template)"
    )
    parser.add_argument(
        "--icl_examples_dir",
        type=str,
        default=None,
        help="ICL examples library directory. If not specified, will use data/processed/icl_examples"
    )
    
  # Multithreading arguments
    parser.add_argument(
        "--num_threads",
        type=int,
        default=64,
        help="Number of threads for parallel evaluation (default: 1, single-threaded). Set to a value greater than 1 to enable multi-threading."
    )
    
  # Test data file arguments
    parser.add_argument(
        "--test_data_file",
        type=str,
        default=None,
        help="Test data file path (relative to data/processed or absolute path). "
             "If not specified, uses default test_data_mapping.pkl. "
             "Examples: 'test_data_mapping_full.pkl' (all data), 'test_data_mapping_500.pkl' (500 samples per dataset)"
    )

    parser.add_argument(
        "--context_window",
        type=int,
        default=-1,
        help="Dialogue context window size for IEMOCAP/MELD evaluation (number of utterances, including the current utterance). Values <= 0 use the full dialogue by default. Values > 0 take the nearest N utterances centered on the current utterance, clamped at dialogue boundaries."
    )
    
    args = parser.parse_args()
    
  # Load the test set (reading examples from the ICL example library)
    datasets = load_test_datasets(
        data_sources=args.data_sources,
        icl_mode=args.icl_mode,
        icl_examples_dir=args.icl_examples_dir,
        test_data_file=args.test_data_file,
        context_window=args.context_window,
    )
    
    if len(datasets) == 0:
        print("Error: No test data loaded!")
        sys.exit(1)
    
  # Run evaluation
    results = evaluate_dataset(
        datasets=datasets,
        model_type=args.model_type,
        model_path=args.model_path,
        model_name=args.model_name,
        server_url=args.server_url,
        api_key=args.api_key,
        base_url=args.base_url,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        output_path=args.output_path,
        num_threads=args.num_threads,
    )
    
    print("\nEvaluation completed!")
    return results


if __name__ == "__main__":
    main()
