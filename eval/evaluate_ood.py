#!/usr/bin/env python3
"""OOD evaluation entry point.

Fully independent of eval/evaluate.py: includes its own prompt-template rendering, parsers, metrics, and main loop;
reuses only evaluate.py generic helpers from (HTTP calls, serialization, ICL selection, stance-by-topic F1).

Evaluates 4 OOD datasets (4 categories):

 Category   Dataset          primary metric (`results[ds]["f1"]`)
  -----------  ------------------------  -----------------------------------------------
  Aspect       DiaASQ-en                 Corpus-level micro F1, 4-tuple (classification)
                                         auxiliary: identification (3-tuple, ignoring sentiment)
 Stance    C-Stance A        Macro F1 over 3 classes: SUPPORT / AGAINST / NEUTRAL
 Sarcasm   iSarcasmEval Task A    Binary F1, pos_label=SARCASTIC (official SemEval'22
                                         primary metric; INVALID predictions are treated as NON_SARCASTIC)
 Emotion   SemEval 2025 T11 CHN   Per-label macro F1 (strict, 6 classes multi-label)
                                         auxiliary: f1_lenient

Aggregate metrics (`results["overall"]`):
  - primary: f1 / f1_by_category = average within each of the 4 categories, then average across categories
  - auxiliary: f1_by_dataset     = simple average over the 4 datasets

The main flow also outputs parse coverage / parse_rate, distinguishing answer extraction failure from internal parse failure.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.metrics import f1_score
from tqdm import tqdm

# ------------------------------------------------------------------ #
# Paths and Imports
# ------------------------------------------------------------------ #
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "preprocess"), _THIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

# Reuse evaluate.py shared infrastructure
from evaluate import (  # noqa: E402
    extract_answer,
    generate_response_vllm,
    generate_response_openai,
    convert_sets_to_lists,
    select_icl_examples,
)

# OOD templates and loader owned by OOD
from preprocess.ood_utils import OOD_DATA_SOURCES  # noqa: E402
from preprocess.template.ood import get_ood_prompt_template  # noqa: E402


# ============================================================================ #
# Generic Helpers
# ============================================================================ #
def _safe_extract_answer(solution_str: str, mode: str = "soft") -> Optional[str]:
    """Same as evaluate.extract_answer, but always returns None or str.

    mode:
      - 'soft' (default): take the last <answer> tag and do not require a preceding <think>; friendly to long-CoT
        reasoning models, though pseudo-<answer> spans inside <think> may be extracted by mistake.
      - 'hard'       : strictly match the full `<think>...</think>\n<answer>...</answer>` format;
        multiple matches also count as failure. Useful for evaluation settings that score formatting.
    """
    if not solution_str:
        return None
    try:
        return extract_answer(solution_str, mode=mode)
    except Exception:
        return None


# ============================================================================ #
# DiaASQ - quadruple parser + metric
# ============================================================================ #
_DIAASQ_VALID_SENTIMENTS = ("POSITIVE", "NEGATIVE", "OTHER")


def _normalize_diaasq_pred_sentiment(s: str) -> Optional[str]:
    """Normalize the model-output sentiment field; quadruples outside the three valid labels are malformed and dropped."""
    if not isinstance(s, str):
        return None
    u = s.strip().upper()
    if u in _DIAASQ_VALID_SENTIMENTS:
        return u
  # Tolerate:common aliases
    if u in ("POS", "POSITIVE."):
        return "POSITIVE"
    if u in ("NEG", "NEGATIVE."):
        return "NEGATIVE"
    if u in ("NEUTRAL", "NEU", "DOUBT", "AMB", "AMBIGUOUS"):
        return "OTHER"
    return None


def _normalize_span(s: Any) -> str:
    """target / aspect / opinion span normalization (en path).

  Align with DiaASQ official evaluation: **case-sensitive exact match**.
  Do only two things:
   - trim leading and trailing whitespace
   - collapse internal whitespace (including repeated spaces, tabs, and newlines between tokens)to a single space

  *Do not* lowercase; otherwise 'iPhone' / 'iphone' may be counted as a match,
  overly optimistic for English DiaASQ, not comparable to paper numbers.
    """
    if not isinstance(s, str):
        s = str(s) if s is not None else ""
    return re.sub(r"\s+", " ", s.strip())

def _get_diaasq_span_normalizer(data_source: Optional[str]):
    """Choose the span normalizer by data_source."""
    if data_source != "diaasq_en":
        raise NotImplementedError(f"Unsupported DiaASQ data_source: {data_source}")
    return _normalize_span


def parse_diaasq_quadruples(
    answer_str: Optional[str],
    span_normalizer=_normalize_span,
) -> List[Tuple[str, str, str, str]]:
    """Parse DiaASQ quadruple answers.

  Compatibility:
   - JSON / single-quoted list / nested lists
      - [[t,a,o,s], ...]、[(t,a,o,s), ...]
   - extra fields are truncated to the first four

  Return normalized (target, aspect, opinion, SENTIMENT_UPPER) tuple list,where
  span keeps original case, aligned with DiaASQ official case-sensitive evaluation,
  sentiment normalized to POSITIVE / NEGATIVE / OTHER one of.
  malformed quadruples are dropped.

  ``span_normalizer`` uses the DiaASQ-en collapse-whitespace strategy.
    """
    if not answer_str:
        return []
    s = answer_str.strip()
    if not s:
        return []

    parsed: Any = None
    # Try JSON first
    try:
        parsed = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        pass
    # Then try ast.literal_eval, which supports single-quoted lists and tuples
    if parsed is None:
        try:
            import ast
            parsed = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            parsed = None
    if parsed is None:
        return []

    if not isinstance(parsed, (list, tuple)):
        return []

    quads: List[Tuple[str, str, str, str]] = []
    for item in parsed:
        if not isinstance(item, (list, tuple)) or len(item) < 4:
            continue
        target = span_normalizer(item[0])
        aspect = span_normalizer(item[1])
        opinion = span_normalizer(item[2])
        sentiment = _normalize_diaasq_pred_sentiment(str(item[3]) if item[3] is not None else "")
        if not target or not aspect or not opinion or sentiment is None:
            continue
        quads.append((target, aspect, opinion, sentiment))
    return quads


def _gold_quadruples_from_ground_truth(
    ground_truth: Any,
    span_normalizer=_normalize_span,
) -> List[Tuple[str, str, str, str]]:
    """ground_truth may be ood_utils passed through directly list,or json/str.parse uniformly.

  ``span_normalizer`` follows ``parse_diaasq_quadruples`` and uses the DiaASQ-en collapse-whitespace path.
    """
    if isinstance(ground_truth, list):
        items = ground_truth
    elif isinstance(ground_truth, str) and ground_truth.strip():
        try:
            items = json.loads(ground_truth)
        except (json.JSONDecodeError, ValueError):
            try:
                import ast
                items = ast.literal_eval(ground_truth)
            except (ValueError, SyntaxError):
                items = []
    else:
        items = []

    if not isinstance(items, (list, tuple)):
        return []
    quads: List[Tuple[str, str, str, str]] = []
    for it in items:
        if not isinstance(it, (list, tuple)) or len(it) < 4:
            continue
        target = span_normalizer(it[0])
        aspect = span_normalizer(it[1])
        opinion = span_normalizer(it[2])
        # Gold sentiment has already been normalized by ood_utils to POSITIVE/NEGATIVE/OTHER
        sentiment = str(it[3]).strip().upper()
        if sentiment not in _DIAASQ_VALID_SENTIMENTS:
            continue
        if not target or not aspect or not opinion:
            continue
        quads.append((target, aspect, opinion, sentiment))
    return quads


def calculate_quad_f1_score(
    y_true_list: List[List[Tuple[str, str, str, str]]],
    y_pred_list: List[List[Tuple[str, str, str, str]]],
    mode: str = "classification",
) -> float:
    """Set-level micro F1 with corpus-level aggregation (sum TP/FP/FN over all samples, then compute P/R).

  Differences from DiaASQ official evaluation:
    - Official evaluation (`DiaASQ/src/run/run_eval.py`) performs strict set matching on
      5-tuples based on token indices: (sent_idx, token_indices, ..., polarity).
    - Because LLMs output text spans rather than token indices, use **text-level exact match**:
      normalize the (target, aspect, opinion) spans with a case-sensitive span normalizer before set matching.
      This is a common compromise for LLM-as-evaluator setups.
    - To align dialogue and gold spans at the surface-form level, the loader applies PTB-style
      detokenization for DiaASQ-en (``preprocess/ood_utils._detokenize_diaasq_en``,
      e.g. "cost - effective" -> "cost-effective" and "do n't" -> "don't"); the span normalizer
      uses ``_normalize_span`` (collapse-whitespace). Coverage is about 99.4%.
    - Remaining differences: (1) if the same span appears multiple times in a dialogue, official scoring counts
      positions separately while set deduplication counts it once; (2) rare raw-triplet and sentence surface mismatches,
      such as "Snapdragon 778g" vs "snapdragon 778g", are source-data noise
      that detokenization cannot fix; (3) hallucinated text can match gold text by chance.
    - The paper also reports binary F1 and proportional F1 based on token overlap. This function covers only
      binary-style F1 because proportional text-level scoring has no standard definition comparable to the paper.




    mode:
    - 'classification': full 4-tuple match (t, a, o, sentiment)
    - 'identification': match only (t, a, o), ignoring sentiment

  Deduplicate pred and gold in both directions to prevent repeated quadruples from affecting counts.
  Empty pred and empty gold -> F1=1.0.
    """
    assert mode in ("classification", "identification"), mode
    total_tp = total_fp = total_fn = 0
    for true_quads, pred_quads in zip(y_true_list, y_pred_list):
        if mode == "identification":
            true_set = {(t, a, o) for (t, a, o, _) in true_quads}
            pred_set = {(t, a, o) for (t, a, o, _) in pred_quads}
        else:
            true_set = set(true_quads)
            pred_set = set(pred_quads)
        total_tp += len(true_set & pred_set)
        total_fp += len(pred_set - true_set)
        total_fn += len(true_set - pred_set)

    if total_tp == 0 and total_fp == 0 and total_fn == 0:
        return 1.0
    p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    return float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def extract_prediction_diaasq(
    solution_str: str,
    ground_truth: Any,
    answer_mode: str = "soft",
    data_source: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract DiaASQ quadruple predictions. Returned fields:
        pred (List[Tuple]), true (List[Tuple]),
        extracted (bool), parsed (bool)
  If answer extraction fails, pred=[]; if answer is extracted but parsing fails, parsed=False and pred=[].

  ``data_source`` must be ``diaasq_en`` and uses whitespace-collapse span normalization.
    """
    normalizer = _get_diaasq_span_normalizer(data_source)
    answer = _safe_extract_answer(solution_str, mode=answer_mode)
    extracted = answer is not None
    pred = (
        parse_diaasq_quadruples(answer, span_normalizer=normalizer)
        if answer is not None
        else []
    )
    # parsed means a valid quadruple list or an explicit empty set "[]" can be extracted from <answer>.
  # `<answer></answer>` empty strings like this are treated as"not providing a truly parseable answer",recorded as parsed=False,
  # to avoid inflating parse_rate with empty answers.
    parsed = False
    if extracted:
        norm = (answer or "").strip()
        if norm == "[]":
            parsed = True
        elif len(pred) > 0:
            parsed = True
    true = _gold_quadruples_from_ground_truth(ground_truth, span_normalizer=normalizer)
    return {
        "pred": pred,
        "true": true,
        "extracted": extracted,
        "parsed": parsed,
    }


# ============================================================================ #
# Stance — pred normalize + extract
# ============================================================================ #
def _normalize_stance_label(label: Any) -> str:
    if not isinstance(label, str):
        label = str(label) if label is not None else ""
    s = label.strip().upper()
    # Chinese / English / synonyms -> normalize to SUPPORT / AGAINST / NEUTRAL / NONE
    if s in ("FAVOR", "FAVOUR", "SUPPORT", "FOR", "支持"):
        return "SUPPORT"
    if s in ("AGAINST", "OPPOSE", "OPPOSED", "反对"):
        return "AGAINST"
    if s in ("NEUTRAL", "NEU", "中立"):
        return "NEUTRAL"
    if s in ("NONE", "NONE_STANCE"):
        return "NONE"
    return s


def _gold_stance_from_raw(stance: str) -> str:
    """raw item 'Stance 1' field -> normalized gold label.accepts both Chinese and English."""
    return _normalize_stance_label(stance)


def extract_prediction_stance_ood(
    solution_str: str, ground_truth: str, answer_mode: str = "soft",
) -> Dict[str, Any]:
    answer = _safe_extract_answer(solution_str, mode=answer_mode)
    extracted = answer is not None
    gt_label = _normalize_stance_label(ground_truth)
    if not extracted:
        return {
            "pred": "INVALID",
            "true": gt_label,
            "correct": False,
            "extracted": False,
            "parsed": False,
        }
    pred_label = _normalize_stance_label(answer)
    parsed = pred_label in {"SUPPORT", "AGAINST", "NEUTRAL"}
    return {
        "pred": pred_label,
        "true": gt_label,
        "correct": pred_label == gt_label,
        "extracted": True,
        "parsed": parsed,
    }


# ============================================================================ #
# iSarcasmEval Task A — binary sarcasm detection
# ============================================================================ #
_ISARC_TASKA_VALID_LABELS = ("SARCASTIC", "NON_SARCASTIC")


def _normalize_isarc_taska_label(label: Any) -> str:
    """Normalize Task A binary labels.

  Compatibility:
   - 'SARCASTIC' / 'NON_SARCASTIC' (including case, whitespace, and hyphen variants)
   - 'SARCASM' / 'NOT SARCASTIC' / 'NOT_SARCASTIC' / 'NONSARCASTIC' and other English aliases
   - 'YES'/'NO', '1'/'0', 'TRUE'/'FALSE' and other binary forms
      - Chinese aliases for sarcastic / non-sarcastic / yes / no

  Unrecognized values -> return 'INVALID', consistent with stance handling so metrics can treat it as NON_SARCASTIC
  for scoring penalties;callers decide coverage/parse_rate from the parsed field).
    """
    if not isinstance(label, str):
        label = str(label) if label is not None else ""
    s = label.strip()
    if not s:
        return "INVALID"
    u = re.sub(r"\s+", " ", s.upper())
  # Remove all separators (spaces / hyphens / underscores / middle dots / full-width spaces),for"form-insensitive"matching
    no_sep = re.sub(r"[\s\-_·　]+", "", u)

  # 1) direct match on valid labels
    if u in _ISARC_TASKA_VALID_LABELS:
        return u
    # 2) Match after removing separators, covering variants such as 'NON-SARCASTIC', 'non_sarcastic', and 'NotSarcastic'
    if no_sep in {"NONSARCASTIC", "NOTSARCASTIC"}:
        return "NON_SARCASTIC"
    if no_sep in {"SARCASTIC", "SARCASM", "ISSARCASTIC", "SARCASTICAL"}:
        return "SARCASTIC"

  # 3) English aliases / binary labels directly related to sarcasm
    #    (Intentionally exclude NEUTRAL/POSITIVE/NEGATIVE/LITERAL/PLAIN/LABEL_0 and similar tokens: in Task A,
  #   if the model outputs these tokens in Task A prompts,it is more likely a task-understanding error,mark it INVALID so parse_rate
  #   reflects this honestly,instead of silently mapping it to the negative class.)
    if u in {"IRONIC", "IRONY", "YES", "Y", "TRUE", "T", "1"}:
        return "SARCASTIC"
    if u in {"NO", "N", "FALSE", "F", "0"}:
        return "NON_SARCASTIC"

  # 4) Chinese aliases ('.upper()' is a no-op for Chinese)
    if u in {"讽刺", "是讽刺", "讽刺的", "反讽", "是"}:
        return "SARCASTIC"
    if u in {"非讽刺", "不是讽刺", "非讽刺的", "不讽刺", "不是", "否"}:
        return "NON_SARCASTIC"

  # 5) Fallback:substring matching - must match NON / NOT first,avoid 'NOT SARCASTIC' being treated as SARCASTIC
    if ("NON" in u or "NOT" in u) and "SARCAS" in u:
        return "NON_SARCASTIC"
    if "SARCAS" in u:
        return "SARCASTIC"

    return "INVALID"


def _gold_isarc_taska_label(ground_truth: Any) -> str:
    """ground_truth has already been normalized by ood_utils to SARCASTIC / NON_SARCASTIC."""
    g = _normalize_isarc_taska_label(ground_truth)
  # INVALID should never appear on the gold side (the loader filters it out),fall back to NON_SARCASTIC.
    return g if g in _ISARC_TASKA_VALID_LABELS else "NON_SARCASTIC"


def extract_prediction_isarcasmeval_taska_ood(
    solution_str: str, ground_truth: Any, answer_mode: str = "soft",
) -> Dict[str, Any]:
    """Task A binary prediction.

  parsed semantics match stance: the model must explicitly output SARCASTIC or NON_SARCASTIC to count as parsed=True;
  unrecognized output (INVALID) -> parsed=False, and metrics treat INVALID as NON_SARCASTIC for scoring penalties.
    """
    answer = _safe_extract_answer(solution_str, mode=answer_mode)
    extracted = answer is not None
    gt_label = _gold_isarc_taska_label(ground_truth)
    if not extracted:
        return {
            "pred": "INVALID",
            "true": gt_label,
            "correct": False,
            "extracted": False,
            "parsed": False,
        }
    pred_label = _normalize_isarc_taska_label(answer)
    parsed = pred_label in _ISARC_TASKA_VALID_LABELS
    return {
        "pred": pred_label,
        "true": gt_label,
        "correct": pred_label == gt_label,
        "extracted": True,
        "parsed": parsed,
    }


# ============================================================================ #
# Multilabel - fuzzy label normalization + dual pred_set
# ============================================================================ #
_SEM25_CHN_VALID_LABELS = ("ANGER", "DISGUST", "FEAR", "JOY", "SADNESS", "SURPRISE")
_SEM25_CHN_CN_ALIAS = {
    "愤怒": "ANGER", "生气": "ANGER", "怒": "ANGER",
    "厌恶": "DISGUST", "嫌恶": "DISGUST",
    "恐惧": "FEAR", "害怕": "FEAR", "畏惧": "FEAR",
    "快乐": "JOY", "高兴": "JOY", "开心": "JOY", "喜悦": "JOY",
    "悲伤": "SADNESS", "难过": "SADNESS", "悲": "SADNESS",
    "惊讶": "SURPRISE", "吃惊": "SURPRISE", "意外": "SURPRISE",
}


def _fuzzy_normalize_label(
    raw: Any,
    valid_labels: Tuple[str, ...],
    alias_map: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Normalize a model-output label string to one of valid_labels.

  Matching order:
   1. strict uppercase plus whitespace collapse matches valid_labels
      2. Replace ' ' / '-' / '·' with '_' and match
   3. alias_map (Chinese -> English)matches
      4. bidirectional valid_label substring matching: valid in s or s in valid
   5. return None if all fail
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None

    # 1) Strict uppercase plus internal whitespace collapse
    upper = re.sub(r"\s+", " ", s.upper())
    if upper in valid_labels:
        return upper

    # 2) Convert separators (spaces / hyphens / middle dots / full-width spaces) to underscores
    cleaned = re.sub(r"[\s\-·　]+", "_", upper)
    if cleaned in valid_labels:
        return cleaned

    # 3) Alias map: English aliases are matched case-insensitively; Chinese .upper() is a no-op, so
  #  use containment matching on the uppercase string,to cover both alias types.
    if alias_map:
        for ali, std in alias_map.items():
            ali_upper = ali.upper() if isinstance(ali, str) else str(ali).upper()
            if ali_upper == upper or ali_upper in upper:
                return std

    # 4) Remove all separators (spaces / hyphens / underscores / middle dots / full-width spaces), then match exactly,
  #  covers 'OVER-STATEMENT'/'RhetoricalQuestion' spellings with inconsistent case or separators.
    collapsed = re.sub(r"[\s\-_·　]+", "", upper)
    collapsed_to_valid = {re.sub(r"[\s\-_·　]+", "", vl): vl for vl in valid_labels}
    if collapsed in collapsed_to_valid:
        return collapsed_to_valid[collapsed]

  # 5) bidirectionalsubstring matching (lenient Fallback:only valid labels of length >= 4 allow substring matching,
  #  to prevent matches such as IRONY hitting RHETORICAL_QUESTION).
    for vl in valid_labels:
        if len(vl) >= 4 and (vl in cleaned or cleaned in vl):
            return vl

    return None


def _parse_multilabel_pairs(answer: Optional[str]) -> Optional[List[List[Any]]]:
    """Parse the [[label, 0/1], ...] format;return None when parsing completely fails."""
    if not answer:
        return None
    s = answer.strip()
    if s in ("[]", ""):
        return []
    parsed: Any = None
    try:
        parsed = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        pass
    if parsed is None:
        try:
            import ast
            parsed = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            parsed = None
    if not isinstance(parsed, (list, tuple)):
        return None
    return list(parsed)


def _resolve_multilabel_predset(
    parsed_pairs: Optional[List[List[Any]]],
    valid_labels: Tuple[str, ...],
    alias_map: Optional[Dict[str, str]],
    fuzzy: bool,
) -> Set[str]:
    """Extract pred_set from parsed_pairs.fuzzy=False accept only strict matches when."""
    if not parsed_pairs:
        return set()
    out: Set[str] = set()
    for pair in parsed_pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        label_raw, val = pair[0], pair[1]
        try:
            v = int(val)
        except (ValueError, TypeError):
            continue
        if v != 1:
            continue
        if fuzzy:
            std = _fuzzy_normalize_label(label_raw, valid_labels, alias_map)
        else:
            up = re.sub(r"\s+", " ", str(label_raw).strip().upper())
            std = up if up in valid_labels else None
        if std is not None:
            out.add(std)
    return out


def _gold_multilabel_set(ground_truth: Any, valid_labels: Tuple[str, ...]) -> Set[str]:
    """ground_truth is already the value emitted by ood_utils 'list-of-[LABEL, 1]' string or list."""
    if isinstance(ground_truth, list):
        items = ground_truth
    else:
        try:
            items = json.loads(ground_truth) if isinstance(ground_truth, str) else []
        except (json.JSONDecodeError, ValueError):
            try:
                import ast
                items = ast.literal_eval(ground_truth) if isinstance(ground_truth, str) else []
            except (ValueError, SyntaxError):
                items = []
    out: Set[str] = set()
    if not isinstance(items, (list, tuple)):
        return out
    for it in items:
        if not isinstance(it, (list, tuple)) or len(it) < 2:
            continue
        try:
            v = int(it[1])
        except (ValueError, TypeError):
            continue
        if v != 1:
            continue
        up = str(it[0]).strip().upper()
        if up in valid_labels:
            out.add(up)
    return out


def _is_multilabel_parsed(
    parsed_pairs: Optional[List[List[Any]]],
    pred_lenient: Set[str],
) -> bool:
    """parsed protocol, aligned with DiaASQ:
   - explicit empty set [] counts as parsed=True ("the model confidently says there are no labels")
   - at least one lenient match also counts as parsed=True
   - the list parsed successfully but all entries are invalid -> parsed=False
    """
    if parsed_pairs is None:
        return False
    if len(parsed_pairs) == 0:
        return True
    return len(pred_lenient) > 0

def extract_prediction_semeval25_t11_chn_ood(
    solution_str: str, ground_truth: Any, answer_mode: str = "soft",
) -> Dict[str, Any]:
    answer = _safe_extract_answer(solution_str, mode=answer_mode)
    extracted = answer is not None
    parsed_pairs = _parse_multilabel_pairs(answer) if extracted else None
    pred_strict = _resolve_multilabel_predset(parsed_pairs, _SEM25_CHN_VALID_LABELS, _SEM25_CHN_CN_ALIAS, fuzzy=False)
    pred_lenient = _resolve_multilabel_predset(parsed_pairs, _SEM25_CHN_VALID_LABELS, _SEM25_CHN_CN_ALIAS, fuzzy=True)
    parsed = _is_multilabel_parsed(parsed_pairs, pred_lenient)
    true_set = _gold_multilabel_set(ground_truth, _SEM25_CHN_VALID_LABELS)
    return {
        "pred_set_strict": pred_strict,
        "pred_set_lenient": pred_lenient,
        "true_set": true_set,
        "extracted": extracted,
        "parsed": parsed,
    }


# ============================================================================ #
# Main Dispatcher
# ============================================================================ #
def extract_prediction_ood(
    data_source: str, solution_str: str, ground_truth: Any, answer_mode: str = "soft",
) -> Dict[str, Any]:
    if data_source == "diaasq_en":
        return extract_prediction_diaasq(
            solution_str, ground_truth, answer_mode=answer_mode, data_source=data_source
        )
    if data_source == "c_stance_a":
        return extract_prediction_stance_ood(solution_str, ground_truth, answer_mode=answer_mode)
    if data_source == "isarcasmeval_taska":
        return extract_prediction_isarcasmeval_taska_ood(solution_str, ground_truth, answer_mode=answer_mode)
    if data_source == "semeval25_t11_track_a_chn":
        return extract_prediction_semeval25_t11_chn_ood(solution_str, ground_truth, answer_mode=answer_mode)
    raise NotImplementedError(f"Unknown OOD data_source: {data_source}")


# ============================================================================ #
# Multi-label macro F1 helper
# ============================================================================ #
def _build_multilabel_matrix(
    valid_predictions: List[Dict[str, Any]],
    pred_key: str,
    all_categories: Tuple[str, ...],
) -> Tuple[np.ndarray, np.ndarray]:
    y_true_matrix = []
    y_pred_matrix = []
    for p in valid_predictions:
        true_set = set(p.get("true_set", set()))
        pred_set = set(p.get(pred_key, set()))
        y_true_matrix.append([1 if cat in true_set else 0 for cat in all_categories])
        y_pred_matrix.append([1 if cat in pred_set else 0 for cat in all_categories])
    if not y_true_matrix:
        empty = np.zeros((0, len(all_categories)), dtype=int)
        return empty, empty
    return np.array(y_true_matrix), np.array(y_pred_matrix)


def _macro_f1_multilabel(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0 or y_pred.size == 0:
        return 0.0
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


# ============================================================================ #
# Data Loading and Prompt Template Rendering (OOD version)
# ============================================================================ #
def load_ood_test_data(test_data_file: str) -> Dict[str, List[Dict[str, Any]]]:
    """Load the raw test data mapping from pkl."""
    if not os.path.isabs(test_data_file):
        full = os.path.join(_PROJECT_ROOT, test_data_file)
    else:
        full = test_data_file
    if not os.path.exists(full):
        raise FileNotFoundError(
            f"OOD test data pkl not found: {full}\n"
            "Run `python preprocess/make_ood_test_dataset.py` first."
        )
    with open(full, "rb") as f:
        return pickle.load(f)


def _load_ood_icl_examples(
    data_source: str,
    icl_mode: str,
    icl_examples_dir: str,
) -> List[Dict[str, Any]]:
    """Load parquet examples from the OOD ICL subdirectory.return List[dict] (passed directly to jinja)."""
    if icl_mode == "0-shot":
        return []
    parquet_path = os.path.join(icl_examples_dir, icl_mode, f"{data_source}.parquet")
    if not os.path.exists(parquet_path):
    # Compatibility:also support files directly under icl_examples_dir
        alt = os.path.join(icl_examples_dir, f"{data_source}.parquet")
        if os.path.exists(alt):
            parquet_path = alt
        else:
            print(f"Warning: OOD ICL parquet not found: {parquet_path}, fallback to 0-shot")
            return []
    import pandas as pd
    return pd.read_parquet(parquet_path).to_dict("records")


def apply_ood_prompt_template(
    data_source: str,
    raw_data: List[Dict[str, Any]],
    icl_mode: str,
    icl_examples_dir: str,
) -> List[Dict[str, Any]]:
    """Render raw_data into item dictionaries expected by evaluate_single_sample_ood."""
  # For 0-shot _load_ood_icl_examples returns directly [],no extra clearing is needed
    icl_examples = _load_ood_icl_examples(data_source, icl_mode, icl_examples_dir)
    template = get_ood_prompt_template(data_source, icl_mode)

    # Dataset-level ICL demo order is fixed: derive once from (data_source, anchor_index=0)
  # select_icl_examples local RNG inside,so all test samples in the same dataset share the same
  # demo group (set plus order);order differs across datasets (seed includes data_source),across processes/
  # threads/reruns are fully reproducible.
    fixed_examples: List[Dict[str, Any]] = []
    if icl_mode != "0-shot" and icl_examples:
        anchor_item = {"extra_info": {"index": 0}}
        fixed_examples = select_icl_examples(
            icl_examples, icl_mode, data_source, anchor_item
        )

    out: List[Dict[str, Any]] = []
    for item_index, item in enumerate(raw_data):
        examples = fixed_examples

    # Field mapping for each task
        topic = ""
        if data_source == "diaasq_en":
            dialogue = item.get("dialogue", "")
            if not dialogue:
                continue
            render_kwargs = {"dialogue": dialogue}
            ground_truth = json.dumps(item.get("quadruples", []), ensure_ascii=False)
            ability = "absa_quad"
        elif data_source == "c_stance_a":
            text = (item.get("Text") or "").strip()
            target = (item.get("Target 1") or "").strip()
            stance = (item.get("Stance 1") or "").strip()
            if not text or not target or not stance:
                continue
            render_kwargs = {"text": text, "target": target}
            ground_truth = _gold_stance_from_raw(stance)
            ability = "stance"
            extra = item.get("extra_info") or {}
      # c_stance_a is a single-target / in-target evaluation,topic is not used for F1 computation;
      # the field is kept only to aid debugging in details.
            topic = (extra.get("topic")
                     or extra.get("Domain")
                     or item.get("Domain")
                     or item.get("Target 1")
                     or "")
            topic = (topic or "").strip()
        elif data_source == "isarcasmeval_taska":
            text = (item.get("text") or "").strip()
            if not text:
                continue
            render_kwargs = {"text": text}
            # ground_truth has already been normalized by ood_utils to SARCASTIC / NON_SARCASTIC;
      # normalize as a fallback if raw 0/1 appears.
            raw_gt = item.get("ground_truth")
            if raw_gt is None:
                raw_gt = "SARCASTIC" if int(item.get("label", 0)) == 1 else "NON_SARCASTIC"
            ground_truth = str(raw_gt)
            ability = "sarcasm_binary"
        elif data_source == "semeval25_t11_track_a_chn":
            text = (item.get("text") or "").strip()
            if not text:
                continue
            render_kwargs = {"text": text}
            ground_truth = item.get("ground_truth", "[]")
            ability = "emotion"
        else:
            raise ValueError(f"Unknown OOD data_source: {data_source}")

        if examples:
            render_kwargs["examples"] = examples

        user_prompt = template.render(**render_kwargs)
        construct_item: Dict[str, Any] = {
            "data_source": data_source,
            "prompt": [{"role": "user", "content": user_prompt}],
            "ability": ability,
            "reward_model": {"ground_truth": ground_truth, "style": "rule"},
            "extra_info": {"index": item_index + 1, "split": "test"},
        }
        if topic:
            construct_item["_topic"] = topic
        out.append(construct_item)
    return out


def load_test_datasets_ood(
    data_sources: Optional[List[str]],
    icl_mode: str,
    icl_examples_dir: str,
    test_data_file: str,
) -> List[Dict[str, Any]]:
    """Load OOD test data and render it into message-list examples."""
    raw_mapping = load_ood_test_data(test_data_file)
    targets = data_sources or list(OOD_DATA_SOURCES)
    unsupported = [ds for ds in targets if ds not in OOD_DATA_SOURCES]
    if unsupported:
        raise ValueError(
            f"Unsupported OOD data_source(s): {unsupported}. "
            f"Supported: {OOD_DATA_SOURCES}"
        )

    print(f"Loading OOD test datasets (icl_mode={icl_mode})...")
    print(f"  test_data_file: {test_data_file}")
    print(f"  icl_examples_dir: {icl_examples_dir}")
    all_items: List[Dict[str, Any]] = []
    for ds in targets:
        if ds not in raw_mapping:
            print(f"  Warning: {ds} not in pkl, skipping.")
            continue
        raw = raw_mapping[ds]
        rendered = apply_ood_prompt_template(ds, raw, icl_mode, icl_examples_dir)
        print(f"  {ds:30s}: raw={len(raw):>6d} rendered={len(rendered):>6d}")
        all_items.extend(rendered)
    print(f"Total: {len(all_items)} samples")
    return all_items


# ============================================================================ #
# Single-sample Evaluation and Main Loop (isomorphic with evaluate.py,with the dispatcher switched to ood)
# ============================================================================ #
def evaluate_single_sample_ood(
    idx: int,
    item: Dict[str, Any],
    model_type: str,
    model_path: Optional[str] = None,
    model_name: Optional[str] = None,
    server_url: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
    per_ds_max_new_tokens: Optional[Dict[str, int]] = None,
    answer_mode: str = "soft",
) -> Dict[str, Any]:
    data_source = item.get("data_source", "unknown")
    messages = item.get("prompt", [])
    ground_truth = (item.get("reward_model") or {}).get("ground_truth", "")

  # Override max_new_tokens by data_source.DiaASQ needs to output multiple quadruples (especially with
  # <think>...</think>),512 is too small,truncation can significantly reduce recall.
    eff_max_new_tokens = max_new_tokens
    if per_ds_max_new_tokens and data_source in per_ds_max_new_tokens:
        eff_max_new_tokens = per_ds_max_new_tokens[data_source]

    response_text = ""
    if model_type == "vllm":
        if not server_url:
            raise ValueError("server_url is required for vllm model type")
        response_text = generate_response_vllm(
            server_url=server_url, model_path=model_path, messages=messages,
            api_key=api_key, max_new_tokens=eff_max_new_tokens,
            temperature=temperature, top_p=top_p,
        )
    elif model_type == "openai":
        if not model_name or not api_key:
            raise ValueError("model_name and api_key are required for openai model type")
        response_text = generate_response_openai(
            model_name=model_name, messages=messages, api_key=api_key, base_url=base_url,
            max_new_tokens=eff_max_new_tokens, temperature=temperature, top_p=top_p,
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    if not response_text:
        print(f"Warning: Empty response for sample {idx} (data_source={data_source})")
  # Important:even if response is empty,still run extract_prediction_ood,
  # this keeps the correct gold labels (true / true_set) in the prediction,prevent later metrics from treating
  # missing samples as"correct empty-prediction negatives".extract_prediction_ood already handles gracefully
        # empty or abnormal solution_str values (answer=None -> empty pred + extracted/parsed=False).
    prediction_result: Optional[Dict[str, Any]] = None
    try:
        prediction_result = extract_prediction_ood(
            data_source=data_source,
            solution_str=response_text or "",
            ground_truth=ground_truth,
            answer_mode=answer_mode,
        )
    except Exception as e:
        print(f"Error extracting prediction for sample {idx}: {e}")
        try:
            prediction_result = extract_prediction_ood(
                data_source=data_source,
                solution_str="",
                ground_truth=ground_truth,
                answer_mode=answer_mode,
            )
        except Exception:
            prediction_result = None

    result = {
        "index": idx,
        "data_source": data_source,
        "prediction": prediction_result,
        "details": {
            "index": idx,
            "messages": messages,
            "response": response_text,
            "ground_truth": ground_truth,
            "prediction": prediction_result,
        },
    }
    if "_topic" in item:
        result["topic"] = item["_topic"]
        result["details"]["topic"] = item["_topic"]
    return result


# ============================================================================ #
# Per-task Metric Computation
# ============================================================================ #
_DISPLAY_NAMES = {
    "diaasq_en":                 "DiaASQ-en",
    "c_stance_a":                "C-Stance-a",
    "isarcasmeval_taska":        "iSarcasmEval-A",
    "semeval25_t11_track_a_chn": "SemEval25 T11 chn",
}

_CATEGORY_GROUPS = {
    "Aspect":  ["diaasq_en"],
    "Stance":  ["c_stance_a"],
    "Sarcasm": ["isarcasmeval_taska"],
    "Emotion": ["semeval25_t11_track_a_chn"],
}

_DATASET_ORDER = [
    "semeval25_t11_track_a_chn",
    "diaasq_en",
    "c_stance_a",
    "isarcasmeval_taska",
]


def _stance_macro_f1(y_true: List[str], y_pred: List[str]) -> float:
    """3-class macro F1 over SUPPORT / AGAINST / NEUTRAL。

  Align with in-domain `evaluate.py` as the primary OOD c_stance metric.
    """
    return float(f1_score(
        y_true, y_pred,
        labels=["SUPPORT", "AGAINST", "NEUTRAL"],
        average="macro", zero_division=0,
    ))


def _stance_f_avg_two_class(y_true: List[str], y_pred: List[str]) -> float:
    """C-Stance paper §3.2 / SemEval-2016 Task 6 protocol:F_avg = (F1_FAVOR + F1_AGAINST) / 2.

  auxiliary metric,to ease comparison with C-Stance papertable values;the primary metric remains `_stance_macro_f1`.
  NEUTRAL is excluded from the average, but prediction errors on NEUTRAL samples still affect FAVOR/AGAINST F1 as FP/FN.
    """
    return float(f1_score(
        y_true, y_pred,
        labels=["SUPPORT", "AGAINST"],
        average="macro", zero_division=0,
    ))


def _per_dataset_metrics(
    data_source: str,
    predictions: List[Optional[Dict[str, Any]]],
    topics: List[str],
) -> Dict[str, Any]:
    """Compute metrics and coverage for all predictions of one data_source."""
    num_total = len(predictions)
    num_extracted = sum(1 for p in predictions if p is not None and p.get("extracted"))
    num_parsed = sum(1 for p in predictions if p is not None and p.get("parsed"))
    coverage = num_extracted / num_total if num_total else 0.0
    parse_rate = num_parsed / max(num_extracted, 1) if num_extracted else 0.0

    out: Dict[str, Any] = {
        "data_source": data_source,
        "display_name": _DISPLAY_NAMES.get(data_source, data_source),
        "num_samples": num_total,
        "num_extracted": num_extracted,
        "num_parsed": num_parsed,
        "coverage": coverage,
        "parse_rate": parse_rate,
    }

    # For multilabel / DiaASQ tasks, None predictions should still participate as empty predictions
    # For stance tasks, None is treated as INVALID

    if data_source == "diaasq_en":
        # DiaASQ: corpus-level micro F1. None falls back to (true=[], pred=[])
        # where TP/FP/FN are all 0, so it does not affect overall P/R and is safe to keep.
        y_true_list, y_pred_list = [], []
        for p in predictions:
            if p is None:
                y_true_list.append([])
                y_pred_list.append([])
            else:
                y_true_list.append(p.get("true", []))
                y_pred_list.append(p.get("pred", []))
        f1_cls = calculate_quad_f1_score(y_true_list, y_pred_list, mode="classification")
        f1_iden = calculate_quad_f1_score(y_true_list, y_pred_list, mode="identification")
        out.update({
      "f1": f1_cls,         # primary metric
            "f1_classification": f1_cls,
            "f1_identification": f1_iden,
        })
        return out

    if data_source == "c_stance_a":
    # Samples that are truly None (where even gold parsing failed)are dropped with dropna;the rest None / INVALID
    # have already been evaluate_single_sample_ood by extract_prediction_ood converted to dict fallbacks.
        valid = []
        valid_topics = []
        for p, t in zip(predictions, topics):
            if p is None:
                continue
            valid.append(p)
            valid_topics.append(t or "")

        y_true_list = [p.get("true", "") for p in valid]
        y_pred_list = [p.get("pred", "") for p in valid]
        correct = sum(1 for p in valid if p.get("correct"))
        # The accuracy denominator uses num_total: None samples from evaluation crashes also count as wrong.
        # F1 is still computed only on valid rows because valid (true, pred) pairs cannot be constructed without gold labels.
        acc = correct / max(num_total, 1)
        f1 = _stance_macro_f1(y_true_list, y_pred_list)
        f1_two = _stance_f_avg_two_class(y_true_list, y_pred_list)
        out.update({
      # primary metric (`f1`):3-class macro F1 (SUPPORT/AGAINST/NEUTRAL),
            # aligned with in-domain `evaluate.py`.
            "f1": f1,
            "f1_macro_three_class": f1,
      # auxiliary (`f1_avg_two_class`):C-Stance paper §3.2 protocol
      # F_avg = (F1_FAVOR + F1_AGAINST)/2,to ease comparison withpapertable values.
            "f1_avg_two_class": f1_two,
            "acc": acc,
            "num_correct": correct,
            "num_skipped_none": num_total - len(valid),
        })
        return out

    if data_source == "isarcasmeval_taska":
    # iSarcasmEval Task A official primary metric = binary F1, pos_label=SARCASTIC=1
    # (see data/OOD/iSarcasmEval-main/README.md §Metrics)
        #
        # INVALID handling, aligned with c_stance style but focused on a different issue:
        #   - f1 / f1_macro / f1_binary_sarcastic: INVALID is always folded into NON_SARCASTIC (=0),
        #     matching the SemEval'22 leaderboard submission format, where files require 0/1 with no abstention slot.
    #   effect:when gold=SARCASTIC,INVALID contributes one FN,penalizing sarcastic recall.
        #   - acc / num_correct: INVALID does not count as correct and must exactly match a valid label.
    #   this is a stricter"format plus answer correctness"combined metric,useful for diagnosing format collapse.
    #  both protocols are meaningful,f1 is the primary reported metric.
        #
    # None prediction:should not occur in theory (extraction already handles empty solution_str).if it occurs anyway,
        # Count as (0,0) in the matrix: contributes neither TP/FP/FN for the sarcastic class, nor counts as correct.
        y_true: List[int] = []
        y_pred: List[int] = []
        correct = 0
        num_skipped_none = 0
        for p in predictions:
            if p is None:
                num_skipped_none += 1
                y_true.append(0)
                y_pred.append(0)
                continue
            t = p.get("true", "NON_SARCASTIC")
            pr = p.get("pred", "INVALID")
            y_true.append(1 if t == "SARCASTIC" else 0)
            y_pred.append(1 if pr == "SARCASTIC" else 0)
            if pr in _ISARC_TASKA_VALID_LABELS and pr == t:
                correct += 1
        if y_true:
            f1 = float(f1_score(
                y_true, y_pred, average="binary", pos_label=1, zero_division=0,
            ))
            try:
                f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
            except Exception:
                f1_macro = 0.0
        else:
            f1 = 0.0
            f1_macro = 0.0
        acc = correct / max(num_total, 1)
        out.update({
      "f1": f1,             # primary metric:binary F1 (sarcastic class)
            "f1_binary_sarcastic": f1,
            "f1_macro": f1_macro,              # Auxiliary: macro F1 for comparison with stance / multilabel tasks
            "acc": acc,
            "num_correct": correct,
            "num_sarcastic_gold": int(sum(y_true)),
            "num_sarcastic_pred": int(sum(y_pred)),
            "num_skipped_none": num_skipped_none,
        })
        return out

    if data_source == "semeval25_t11_track_a_chn":
        cats = _SEM25_CHN_VALID_LABELS
    else:
        raise NotImplementedError(data_source)

    # Multilabel tasks ideally should not receive None from evaluate_single_sample_ood; if they do,
  # dropna here (to avoid pretending"empty predictions got all negative labels right",polluting metrics).
    valid: List[Dict[str, Any]] = []
    num_skipped = 0
    for p in predictions:
        if p is None:
            num_skipped += 1
            continue
        valid.append({
            "true_set": set(p.get("true_set", set())),
            "pred_set_strict": set(p.get("pred_set_strict", set())),
            "pred_set_lenient": set(p.get("pred_set_lenient", set())),
            "extracted": p.get("extracted", False),
            "parsed": p.get("parsed", False),
        })
    yt_s, yp_strict = _build_multilabel_matrix(valid, "pred_set_strict", cats)
    _,    yp_lenient = _build_multilabel_matrix(valid, "pred_set_lenient", cats)
    f1_strict = _macro_f1_multilabel(yt_s, yp_strict)
    f1_lenient = _macro_f1_multilabel(yt_s, yp_lenient)
  # accuracy uses strict pred_set (consistent with the primary metric)
    correct = sum(1 for p in valid if p["true_set"] == p["pred_set_strict"])
    # The accuracy denominator uses num_total: None samples from evaluation crashes also count as wrong.
    # F1 is still computed only on valid rows because valid matrix rows cannot be built without gold labels.
    acc = correct / max(num_total, 1)
    out.update({
        "f1": f1_strict,             # Primary metric = strict, aligned with official leaderboard protocol
        "f1_strict": f1_strict,
        "f1_lenient": f1_lenient,
        "acc": acc,
        "num_correct": correct,
        "num_skipped_none": num_skipped,
    })
    return out


# ============================================================================ #
# Main Loop
# ============================================================================ #
def _make_worker_failure_result(
    idx: int,
    item: Dict[str, Any],
    err: str,
    answer_mode: str = "soft",
) -> Dict[str, Any]:
    """Worker fallback result when a worker raises at top level.

  Key invariant:**each input sample produces exactly one prediction**,regardless of worker failure.
  otherwise `_per_dataset_metrics` num_total will be smaller than the real test set,causing:
   - DiaASQ: missing expected FNs -> recall inflated
   - Stance / Multilabel: smaller denominator -> macro F1 / acc inflated
  run once with an empty solution_str through `extract_prediction_ood`,construct a result matching"an empty model response"
  empty prediction (empty pred / INVALID),so downstream metrics handle it as FN / miss.
    """
    data_source = item.get("data_source", "unknown")
    ground_truth = (item.get("reward_model") or {}).get("ground_truth", "")
    prediction_result: Optional[Dict[str, Any]] = None
    try:
        prediction_result = extract_prediction_ood(
            data_source=data_source,
            solution_str="",
            ground_truth=ground_truth,
            answer_mode=answer_mode,
        )
    except Exception:
        # If even gold parsing crashes, keep None so downstream metrics can selectively drop it,
    # while keep an error field in details for later debugging.
        prediction_result = None

    result: Dict[str, Any] = {
        "index": idx,
        "data_source": data_source,
        "prediction": prediction_result,
        "details": {
            "index": idx,
            "messages": item.get("prompt", []),
            "response": "",
            "ground_truth": ground_truth,
            "prediction": prediction_result,
            "error": err,
        },
    }
    if "_topic" in item:
        result["topic"] = item["_topic"]
        result["details"]["topic"] = item["_topic"]
    return result


def evaluate_dataset_ood(
    datasets: List[Dict[str, Any]],
    model_type: str,
    model_path: Optional[str] = None,
    model_name: Optional[str] = None,
    server_url: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
    output_path: Optional[str] = None,
    num_threads: int = 1,
    per_ds_max_new_tokens: Optional[Dict[str, int]] = None,
    answer_mode: str = "soft",
) -> Dict[str, Any]:
    data_source_predictions: Dict[str, List[Optional[Dict[str, Any]]]] = defaultdict(list)
    data_source_details: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    data_source_topics: Dict[str, List[str]] = defaultdict(list)
    num_worker_failures = 0
    lock = threading.Lock()

    def _consume(result: Dict[str, Any]):
        with lock:
            ds = result["data_source"]
            data_source_predictions[ds].append(result["prediction"])
            data_source_details[ds].append(result["details"])
            data_source_topics[ds].append(result.get("topic", ""))

    def _process(idx_item):
        idx, item = idx_item
        return evaluate_single_sample_ood(
            idx=idx, item=item,
            model_type=model_type, model_path=model_path, model_name=model_name,
            server_url=server_url, api_key=api_key, base_url=base_url,
            max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
            per_ds_max_new_tokens=per_ds_max_new_tokens,
            answer_mode=answer_mode,
        )

    print(f"\nEvaluating {len(datasets)} OOD samples using {model_type} (threads={num_threads})...")
    # Note: as_completed iteration and _consume both run sequentially on the main thread,
  # `num_worker_failures` does not need lock protection;`_consume` the lock inside is for
  # future-proofing if workers call _consume directly,kept as defensive style.
    if num_threads > 1:
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
      # store both (idx, item) in the futures map,so item is available for fallback construction on exceptions.
            futures = {
                executor.submit(_process, (idx, it)): (idx, it)
                for idx, it in enumerate(datasets)
            }
            with tqdm(total=len(datasets)) as pbar:
                for fut in as_completed(futures):
                    idx, item = futures[fut]
                    try:
                        _consume(fut.result())
                    except Exception as e:
                        print(f"Error processing sample {idx}: {e}")
                        _consume(_make_worker_failure_result(
                            idx, item, repr(e), answer_mode=answer_mode,
                        ))
                        num_worker_failures += 1
                    pbar.update(1)
    else:
        for idx, item in tqdm(enumerate(datasets), total=len(datasets)):
            try:
                _consume(_process((idx, item)))
            except Exception as e:
                print(f"Error processing sample {idx}: {e}")
                _consume(_make_worker_failure_result(
                    idx, item, repr(e), answer_mode=answer_mode,
                ))
                num_worker_failures += 1

  # Invariant check:ensure (sum of per-ds predictions) == len(datasets).
    total_consumed = sum(len(v) for v in data_source_predictions.values())
    if total_consumed != len(datasets):
        print(
            f"WARNING: predictions count mismatch: consumed={total_consumed}, "
            f"input={len(datasets)}. Metrics may be biased."
        )
    if num_worker_failures > 0:
        print(
            f"WARNING: {num_worker_failures} sample(s) triggered worker-level "
            f"exceptions; treated as INVALID and kept in num_samples."
        )

  # Compute metrics
    results: Dict[str, Any] = {}
    print("\n" + "=" * 80)
    print("OOD Evaluation Results")
    print("=" * 80)

    overall_f1_by_dataset: List[float] = []   # Simple average over all datasets
    overall_acc_by_dataset: List[float] = []
    overall_f1_by_category: List[float] = []  # Average within each category first, then over the four categories
    overall_acc_by_category: List[float] = []
    num_present_categories = 0

    for category, ds_list in _CATEGORY_GROUPS.items():
        present = [ds for ds in ds_list if ds in data_source_predictions]
        if not present:
            continue
        num_present_categories += 1
        print(f"\n[{category}]")
        cat_f1: List[float] = []
        cat_acc: List[float] = []
        for ds in [d for d in _DATASET_ORDER if d in present]:
            metrics = _per_dataset_metrics(
                ds, data_source_predictions[ds], data_source_topics[ds]
            )
            results[ds] = metrics

            disp = metrics["display_name"]
            f1 = metrics.get("f1", 0.0)
            num_total = metrics.get("num_samples", 0)
            cov = metrics.get("coverage", 0.0)
            pr = metrics.get("parse_rate", 0.0)

            line_main = f"  {disp}: f1={f1:.4f}"
            if "f1_classification" in metrics:
                line_main += (
                    f"  (cls={metrics['f1_classification']:.4f}, "
                    f"iden={metrics['f1_identification']:.4f})"
                )
            if "f1_strict" in metrics:
                line_main += (
                    f"  (strict={metrics['f1_strict']:.4f}, "
                    f"lenient={metrics['f1_lenient']:.4f})"
                )
            if "f1_binary_sarcastic" in metrics:
                line_main += (
                    f"  (binary={metrics['f1_binary_sarcastic']:.4f}, "
                    f"macro={metrics.get('f1_macro', 0.0):.4f})"
                )
            if "f1_avg_two_class" in metrics:
        # C-Stance:primary metric 3-class macro,withpaper §3.2 F_avg(FAVOR, AGAINST)
                line_main += (
                    f"  (3cls={metrics['f1_macro_three_class']:.4f}, "
                    f"2cls={metrics['f1_avg_two_class']:.4f})"
                )
            if "acc" in metrics:
                line_main += f"  acc={metrics['acc']:.4f}"
                cat_acc.append(metrics["acc"])
                overall_acc_by_dataset.append(metrics["acc"])
            line_main += f"  | n={num_total}"
            print(line_main)
            print(f"    coverage={cov:.4%}  parse_rate={pr:.4%}")
            cat_f1.append(f1)
            overall_f1_by_dataset.append(f1)

        if cat_f1:
            cat_avg_f1 = sum(cat_f1) / len(cat_f1)
            cat_avg_acc = (sum(cat_acc) / len(cat_acc)) if cat_acc else 0.0
            overall_f1_by_category.append(cat_avg_f1)
            overall_acc_by_category.append(cat_avg_acc)
            print(f"  [{category} Avg]: f1={cat_avg_f1:.4f}, acc={cat_avg_acc:.4f}")

    print("\n" + "=" * 80)
    if overall_f1_by_dataset:
        ovr_f1_ds = sum(overall_f1_by_dataset) / len(overall_f1_by_dataset)
        ovr_acc_ds = (sum(overall_acc_by_dataset) / len(overall_acc_by_dataset)
                      if overall_acc_by_dataset else 0.0)
        ovr_f1_cat = (sum(overall_f1_by_category) / len(overall_f1_by_category)
                      if overall_f1_by_category else 0.0)
        ovr_acc_cat = (sum(overall_acc_by_category) / len(overall_acc_by_category)
                       if overall_acc_by_category else 0.0)
        results["overall"] = {
      # primary metric:for each category (Aspect / Stance / Sarcasm / Emotion) average within the category first,then average over the four categories.
      # so Aspect does not get double weight in the aggregate just because it has two datasets.
            "f1": ovr_f1_cat,
            "acc": ovr_acc_cat,
            "f1_by_category": ovr_f1_cat,
            "acc_by_category": ovr_acc_cat,
            "f1_by_dataset": ovr_f1_ds,
            "acc_by_dataset": ovr_acc_ds,
            "num_data_sources": len(overall_f1_by_dataset),
            "num_categories": num_present_categories,
            "num_worker_failures": num_worker_failures,
        }
        print(
            f"OOD Overall (by category, primary): "
            f"f1={ovr_f1_cat:.4f}, acc={ovr_acc_cat:.4f} "
            f"(across {num_present_categories} categories)"
        )
        print(
            f"OOD Overall (by dataset, reference): "
            f"f1={ovr_f1_ds:.4f}, acc={ovr_acc_ds:.4f} "
            f"(across {len(overall_f1_by_dataset)} datasets)"
        )
    else:
        results["overall"] = {
            "f1": 0.0, "acc": 0.0,
            "f1_by_category": 0.0, "acc_by_category": 0.0,
            "f1_by_dataset": 0.0, "acc_by_dataset": 0.0,
            "num_data_sources": 0, "num_categories": 0,
            "num_worker_failures": num_worker_failures,
        }
        print("OOD Overall: no metrics computed")
    print("=" * 80)

    if output_path:
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to {output_path}")
        details_path = output_path.replace(".json", "_details.json")
        serializable = convert_sets_to_lists(dict(data_source_details))
        with open(details_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)
        print(f"Detailed results saved to {details_path}")

    return results


# ============================================================================ #
# CLI
# ============================================================================ #
_DEFAULT_TEST_PKL = "data/processed/test_data_mapping_ood.pkl"
_DEFAULT_ICL_DIR = "data/processed/icl_examples_context_window_size_7/10-shot/ood"


def main() -> None:
    parser = argparse.ArgumentParser(description="OOD evaluation entry point")
    parser.add_argument("--data_sources", type=str, nargs="+", default=None,
                        help=f"Subset of OOD data_sources. Default all supported. Available: {OOD_DATA_SOURCES}")

    parser.add_argument("--model_type", type=str, required=True, choices=["vllm", "openai"])
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--server_url", type=str, default=None)
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--base_url", type=str, default=None)

    parser.add_argument("--max_new_tokens", type=int, default=512,
                        help="Default max new tokens (applies unless overridden per-dataset).")
    parser.add_argument("--max_new_tokens_diaasq", type=int, default=2048,
                        help="DiaASQ-en needs many quadruples + reasoning; default 2048.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)

    parser.add_argument("--output_path", type=str, default="outputs/evaluation_ood/results.json")
    parser.add_argument("--icl_mode", type=str, default="0-shot",
                        choices=["0-shot", "1-shot", "3-shot", "5-shot", "10-shot", "all-category"])
    parser.add_argument("--icl_examples_dir", type=str, default=_DEFAULT_ICL_DIR,
                        help="Base dir of OOD ICL parquet (default points to 10-shot/ood/)")
    parser.add_argument("--num_threads", type=int, default=64)
    parser.add_argument("--test_data_file", type=str, default=_DEFAULT_TEST_PKL)
    parser.add_argument("--seed", type=int, default=42,
                        help="Global seed for ICL example sampling (random module).")
    parser.add_argument("--answer_mode", type=str, default="soft", choices=["soft", "hard"],
                        help="'soft' = match the last <answer> tag (default); "
                             "'hard' = require strict <think>...</think>\\n<answer>...</answer> format.")
    args = parser.parse_args()

  # Set the global random seed:to make ICL sampling and any random.sample calls reproducible.
    import random as _random
    _random.seed(args.seed)
    np.random.seed(args.seed)

  # data_source-specific max_new_tokens override table.DiaASQ has long outputs,raised separately.
    per_ds_max_new_tokens = {
        "diaasq_en": args.max_new_tokens_diaasq,
    }

  # icl_examples_dir is treated as a parent-directory concept in evaluate.py (with the path appending {icl_mode}/{ds}.parquet)
  # but OOD ICL parquet files are placed directly under .../10-shot/ood/,without another icl_mode level;
  # therefore _load_ood_icl_examples supports both in the implementation "<dir>/<icl_mode>/<ds>.parquet"
  # and "<dir>/<ds>.parquet".the default uses the latter.
    datasets = load_test_datasets_ood(
        data_sources=args.data_sources,
        icl_mode=args.icl_mode,
        icl_examples_dir=args.icl_examples_dir,
        test_data_file=args.test_data_file,
    )
    if not datasets:
        print("Error: No OOD test data loaded!")
        sys.exit(1)

    evaluate_dataset_ood(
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
        per_ds_max_new_tokens=per_ds_max_new_tokens,
        answer_mode=args.answer_mode,
    )
    print("\nOOD evaluation completed.")


if __name__ == "__main__":
    main()
