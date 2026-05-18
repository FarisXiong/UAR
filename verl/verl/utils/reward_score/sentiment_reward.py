# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
import json
import random
from collections import Counter

def print_generation(ground_truth, solution_str):
    do_print = random.randint(1, 64) == 1

    if do_print:
        print("--------------------------------")
        print(f"Golden answers: {ground_truth}")
        print(f"Solution string: {solution_str}")


def extract_answer(solution_str, mode='soft'):
    """
    Extract the answer from the solution string.
    Args:
        solution_str (str): The model's output string.
        mode (str): 'soft' to extract the last <answer> tag found.
                    'strict' to enforce <think>...\n...<answer> format uniquely.
    """
    if mode == 'soft':
        # Soft mode: 只找 <answer>，不管前面有没有 think，取最后一个
        answer_pattern = r"<answer>(.*?)</answer>"
        matches = re.findall(answer_pattern, solution_str, re.DOTALL)
        if not matches:
            return None
        return matches[-1].strip()
    elif mode == 'hard':
        # Strict mode: 必须是 <think>...</think>\n<answer>...</answer>，中间只能是换行符 (\n*)
        pattern = r"<think>(.*?)</think>\n*<answer>(.*?)</answer>"
        matches = re.findall(pattern, solution_str, re.DOTALL)
        if not matches or len(matches) > 1:
            return None
        return matches[0][1].strip()
    else:
        raise NotImplementedError


def normalize_label(label):
    """Normalize label to standard format (uppercase, trimmed)."""
    if not label:
        return ""
    return label.strip().upper()



def normalize_emotion_iemocap(label):
    """Normalize IEMOCAP emotion labels."""
    label = normalize_label(label)
    # Map variations to standard labels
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
    """Normalize MELD emotion labels."""
    label = normalize_label(label)
    # Map variations to standard labels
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


def normalize_stance_label(label):
    """Normalize stance labels (FAVOR/AGAINST/NEUTRAL/NONE/SUPPORT)."""
    label = normalize_label(label)
    # Handle variations and Chinese labels
    # Note: C-STANCE uses SUPPORT, other datasets use FAVOR, but we map both to SUPPORT for consistency
    if label in ["FAVOR", "FAVOUR", "SUPPORT", "FOR", "支持"]:
        return "SUPPORT"  # Unified to SUPPORT for C-STANCE compatibility
    elif label in ["AGAINST", "OPPOSE", "OPPOSED", "反对"]:
        return "AGAINST"
    elif label in ["NEUTRAL", "中立"]:
        return "NEUTRAL"
    elif label in ["NONE", "NONE_STANCE"]:
        return "NONE"
    return label


def parse_absa_answer(answer_str):
    """Parse ABSA answer from string to list of [aspect, sentiment] pairs."""
    if not answer_str:
        return []
    
    answer_str = answer_str.strip()
    
    # Try to parse as JSON
    try:
        parsed = json.loads(answer_str)
        if isinstance(parsed, list):
            # Validate format: should be list of [aspect, sentiment] pairs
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
    
    # Fallback: try to extract from text patterns
    # Look for patterns like ['aspect', 'sentiment'] or ["aspect", "sentiment"]
    pattern = r"\[['\"]([^'\"]+)['\"],\s*['\"]([^'\"]+)['\"]\]"
    matches = re.findall(pattern, answer_str)
    result = []
    for match in matches:
        aspect = match[0].strip()
        sentiment = match[1].strip().upper()
        if aspect and sentiment:
            result.append([aspect, sentiment])
    
    return result


def _is_valid_empty_list_answer(answer_str):
    """判断 answer 是否为合法的"空列表"答案（如 '[]' 或合法 JSON 解析后为空 list）。

    Prompt 明确要求："If there are no aspect terms, use an empty list []"，
    因此 ABSA 任务中输出 [] 是一种合法的正确输出，需与解析失败的空 list 区分开。
    """
    if not answer_str:
        return False
    s = answer_str.strip()
    if s == "[]":
        return True
    try:
        parsed = json.loads(s)
        return isinstance(parsed, list) and len(parsed) == 0
    except (json.JSONDecodeError, ValueError):
        return False


def normalize_absa_sentiment(sentiment):
    """Normalize ABSA sentiment labels."""
    sentiment = sentiment.strip().upper()
    if sentiment in ["POSITIVE", "POS"]:
        return "POSITIVE"
    elif sentiment in ["NEGATIVE", "NEG"]:
        return "NEGATIVE"
    elif sentiment in ["NEUTRAL", "NEU"]:
        return "NEUTRAL"
    return sentiment


def calculate_single_absa_f1_score(pred_list, gt_list):
    """
    计算单个样本的 ABSA F1 分数（基于 aspect-sentiment pairs）
    
    Args:
        pred_list: 预测答案列表，每个元素是一个 [aspect, sentiment] pair
        gt_list: 真实答案列表，每个元素是一个 [aspect, sentiment] pair（必须是已解析的列表格式）
    
    Returns:
        float: F1 分数 (0.0 到 1.0)
    """
    # 确保是列表格式
    if not isinstance(pred_list, list):
        pred_list = []
    if not isinstance(gt_list, list):
        gt_list = []
    
    # 将 pair 转换为字符串以便比较
    true_pairs_str = []
    for pair in gt_list:
        if isinstance(pair, list) and len(pair) >= 2:
            aspect = str(pair[0]).strip().lower()
            sentiment = normalize_absa_sentiment(str(pair[1]))
            if aspect and sentiment:
                true_pairs_str.append(f"{aspect}|{sentiment}")
    
    pred_pairs_str = []
    for pair in pred_list:
        if isinstance(pair, list) and len(pair) >= 2:
            aspect = str(pair[0]).strip().lower()
            sentiment = normalize_absa_sentiment(str(pair[1]))
            if aspect and sentiment:
                pred_pairs_str.append(f"{aspect}|{sentiment}")
    
    # 计算 TP, FP, FN
    true_counter = Counter(true_pairs_str)
    pred_counter = Counter(pred_pairs_str)
    
    # TP: 预测中正确匹配的 pair 数量（考虑重复）
    tp = 0
    for pair in true_counter:
        tp += min(true_counter[pair], pred_counter.get(pair, 0))
    
    # FP: 预测中存在但真实中不存在的 pair 数量
    fp = 0
    for pair in pred_counter:
        if pair not in true_counter:
            fp += pred_counter[pair]
        else:
            fp += max(0, pred_counter[pair] - true_counter[pair])
    
    # FN: 真实中存在但预测中不存在的 pair 数量
    fn = 0
    for pair in true_counter:
        if pair not in pred_counter:
            fn += true_counter[pair]
        else:
            fn += max(0, true_counter[pair] - pred_counter[pair])
    
    # 空匹配空：当 tp=fp=fn=0（pred 与 gt 都为空）时返回 1.0，
    # 与 evaluator (calculate_absa_f1_score) 的 corpus-level 口径一致。
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0

    # 计算 F1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return f1

def compute_score_emotion_iemocap(solution_str, ground_truth, format_score=0.0, score=1.0):
    """Compute score for IEMOCAP emotion recognition.
    
    Args:
        solution_str: The solution string from the model
        ground_truth: The ground truth label
        format_score: Score for format-correct but wrong-answer cases (default: 0.0)
        score: Score for correct answer (default: 1.0)
    
    Returns:
        - score: If answer is correct
        - format_score: If format is correct but answer is wrong (default: 0.0)
        - 0.0: If format is wrong (cannot extract answer)
    """
    print_generation(ground_truth, solution_str)
    answer = extract_answer(solution_str)
    if answer is None:
        # Format error: cannot extract answer, return 0 (no reward)
        return 0.0
    
    pred_label = normalize_emotion_iemocap(answer)
    gt_label = normalize_emotion_iemocap(ground_truth)
    
    if pred_label == gt_label:
        # Correct answer: return full score
        return score
    else:
        # Format correct but answer wrong: return format_score (default: 0.0)
        return format_score


def compute_score_emotion_meld(solution_str, ground_truth, format_score=0.0, score=1.0):
    """Compute score for MELD emotion recognition.
    
    Args:
        solution_str: The solution string from the model
        ground_truth: The ground truth label
        format_score: Score for format-correct but wrong-answer cases (default: 0.0)
        score: Score for correct answer (default: 1.0)
    
    Returns:
        - score: If answer is correct
        - format_score: If format is correct but answer is wrong (default: 0.0)
        - 0.0: If format is wrong (cannot extract answer)
    """
    print_generation(ground_truth, solution_str)
    answer = extract_answer(solution_str)
    if answer is None:
        # Format error: cannot extract answer, return 0 (no reward)
        return 0.0
    
    pred_label = normalize_emotion_meld(answer)
    gt_label = normalize_emotion_meld(ground_truth)
    
    if pred_label == gt_label:
        # Correct answer: return full score
        return score
    else:
        # Format correct but answer wrong: return format_score (default: 0.0)
        return format_score


def compute_score_stance(solution_str, ground_truth, format_score=0.0, score=1.0):
    """Compute score for stance detection (pstance).
    
    Args:
        solution_str: The solution string from the model
        ground_truth: The ground truth label
        format_score: Score for format-correct but wrong-answer cases (default: 0.0)
        score: Score for correct answer (default: 1.0)
    
    Returns:
        - score: If answer is correct
        - format_score: If format is correct but answer is wrong (default: 0.0)
        - 0.0: If format is wrong (cannot extract answer)
    """
    print_generation(ground_truth, solution_str)
    answer = extract_answer(solution_str)
    if answer is None:
        # Format error: cannot extract answer, return 0 (no reward)
        return 0.0
    
    pred_label = normalize_stance_label(answer)
    gt_label = normalize_stance_label(ground_truth)
    
    if pred_label == gt_label:
        # Correct answer: return full score
        return score
    else:
        # Format correct but answer wrong: return format_score (default: 0.0)
        return format_score


def normalize_covid19_label(label):
    """Normalize COVID-19 stance labels (FAVOR, AGAINST, NONE).

    与 evaluator (evaluate.py: normalize_stance_label + labels=['SUPPORT','AGAINST','NONE']) 对齐：
    - Prompt 明确限定三类 [FAVOR, AGAINST, NONE]，模型输出 NEUTRAL 属于 off-label，
      不应被悄悄合并为 NONE（否则训练信号会奖励违反 instruction-following 的输出）；
    - 因此这里**不**做 NEUTRAL → NONE 的合并，让 NEUTRAL 预测落到 format_score 兜底。
    """
    label = normalize_label(label)
    mapping = {
        "FAVOR": "FAVOR",
        "FAVOUR": "FAVOR",
        "FOR": "FAVOR",
        "SUPPORT": "FAVOR",  # Some models might use SUPPORT instead of FAVOR
        "AGAINST": "AGAINST",
        "OPPOSE": "AGAINST",
        "OPPOSED": "AGAINST",
        "NONE": "NONE",
        "NONE_STANCE": "NONE",
    }
    return mapping.get(label, label)


def compute_score_covid19(solution_str, ground_truth, format_score=0.0, score=1.0):
    """Compute score for COVID-19 stance detection.
    
    Args:
        solution_str: The solution string from the model
        ground_truth: The ground truth label (FAVOR, AGAINST, NONE)
        format_score: Score for format-correct but wrong-answer cases (default: 0.0)
        score: Score for correct answer (default: 1.0)
    
    Returns:
        - score: If answer is correct
        - format_score: If format is correct but answer is wrong (default: 0.0)
        - 0.0: If format is wrong (cannot extract answer)
    """
    print_generation(ground_truth, solution_str)
    answer = extract_answer(solution_str)
    if answer is None:
        # Format error: cannot extract answer, return 0 (no reward)
        return 0.0
    
    pred_label = normalize_covid19_label(answer)
    gt_label = normalize_covid19_label(ground_truth)
    
    if pred_label == gt_label:
        # Correct answer: return full score
        return score
    else:
        # Format correct but answer wrong: return format_score (default: 0.0)
        return format_score


def compute_score_absa(solution_str, ground_truth, format_score=0.0, score=1.0):
    """Compute score for aspect-based sentiment analysis (lap, res16, asap, mabsa, diaasq_en, diaasq_zh).
    
    Uses F1 score as reward: format_score for correct format, plus F1 * (score - format_score) for accuracy.
    
    Args:
        solution_str: The solution string from the model
        ground_truth: The ground truth answer (JSON string or list of [aspect, sentiment] pairs)
        format_score: Score for format-correct cases (default: 0.0)
        score: Maximum score for perfect answer (default: 1.0)
    
    Returns:
        - 0.0: If format is wrong (cannot extract answer)
        - format_score + f1_score * (score - format_score): If format is correct
    """
    print_generation(ground_truth, solution_str)
    answer = extract_answer(solution_str)
    if answer is None:
        # Format error: cannot extract answer, return 0 (no reward)
        return 0.0

    pred_list = parse_absa_answer(answer)
    # 注意：prompt 明确允许 "[]" 作为合法答案（"If there are no aspect terms, use an empty list []"）。
    # 仅当 pred_list 为空且 answer 不是合法的空列表（说明是真正的解析失败）时才判为格式错。
    if not pred_list and not _is_valid_empty_list_answer(answer):
        return 0.0
    
    # Parse ground_truth if it's a string (reuse parse_absa_answer logic)
    if isinstance(ground_truth, str):
        gt_list = parse_absa_answer(ground_truth)
        # If parse_absa_answer fails, try JSON parsing as fallback
        if not gt_list:
            try:
                gt_list = json.loads(ground_truth)
                if not isinstance(gt_list, list):
                    gt_list = []
            except (json.JSONDecodeError, ValueError):
                gt_list = []
    else:
        gt_list = ground_truth if isinstance(ground_truth, list) else []
    
    # Calculate F1 score
    f1 = calculate_single_absa_f1_score(pred_list, gt_list)
    
    # Return format_score + f1 * (score - format_score)
    # This ensures:
    # - Minimum reward is format_score (when f1=0)
    # - Maximum reward is score (when f1=1)
    return format_score + f1 * (score - format_score)


def normalize_sarcasm_label(label):
    """Normalize sarcasm detection labels."""
    label = normalize_label(label)
    # Map variations to standard labels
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


def compute_score_sarcasm(solution_str, ground_truth, format_score=0.0, score=1.0):
    """Compute score for sarcasm detection (ghosh, sarc).
    
    Args:
        solution_str: The solution string from the model
        ground_truth: The ground truth label
        format_score: Score for format-correct but wrong-answer cases (default: 0.0)
        score: Score for correct answer (default: 1.0)
    
    Returns:
        - score: If answer is correct
        - format_score: If format is correct but answer is wrong (default: 0.0)
        - 0.0: If format is wrong (cannot extract answer)
    """
    print_generation(ground_truth, solution_str)
    answer = extract_answer(solution_str)
    if answer is None:
        # Format error: cannot extract answer, return 0 (no reward)
        return 0.0
    
    pred_label = normalize_sarcasm_label(answer)
    gt_label = normalize_sarcasm_label(ground_truth)
    
    if pred_label == gt_label:
        # Correct answer: return full score
        return score
    else:
        # Format correct but answer wrong: return format_score (default: 0.0)
        return format_score


def normalize_emotion_mteb_emotion(label):
    """Normalize MTEB Emotion labels."""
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


def compute_score_emotion_mteb_emotion(solution_str, ground_truth, format_score=0.0, score=1.0):
    """Compute score for MTEB Emotion recognition.
    
    Args:
        solution_str: The solution string from the model
        ground_truth: The ground truth label
        format_score: Score for format-correct but wrong-answer cases (default: 0.0)
        score: Score for correct answer (default: 1.0)
    
    Returns:
        - score: If answer is correct
        - format_score: If format is correct but answer is wrong (default: 0.0)
        - 0.0: If format is wrong (cannot extract answer)
    """
    print_generation(ground_truth, solution_str)
    answer = extract_answer(solution_str)
    if answer is None:
        return 0.0
    
    pred_label = normalize_emotion_mteb_emotion(answer)
    gt_label = normalize_emotion_mteb_emotion(ground_truth)
    
    if pred_label == gt_label:
        return score
    else:
        return format_score



def normalize_emotion_goemotions(label):
    """Normalize GoEmotions labels."""
    label = normalize_label(label)
    valid_labels = [
        "ADMIRATION", "AMUSEMENT", "ANGER", "ANNOYANCE", "APPROVAL", "CARING",
        "CONFUSION", "CURIOSITY", "DESIRE", "DISAPPOINTMENT", "DISAPPROVAL", "DISGUST",
        "EMBARRASSMENT", "EXCITEMENT", "FEAR", "GRATITUDE", "GRIEF", "JOY",
        "LOVE", "NERVOUSNESS", "OPTIMISM", "PRIDE", "REALIZATION", "RELIEF",
        "REMORSE", "SADNESS", "SURPRISE", "NEUTRAL"
    ]
    if label in valid_labels:
        return label
    label_upper = label.upper()
    for valid_label in valid_labels:
        if valid_label in label_upper or label_upper in valid_label:
            return valid_label
    return label


def compute_score_emotion_goemotions(solution_str, ground_truth, format_score=0.0, score=1.0):
    """Compute score for GoEmotions recognition.
    
    Args:
        solution_str: The solution string from the model
        ground_truth: The ground truth label
        format_score: Score for format-correct but wrong-answer cases (default: 0.0)
        score: Score for correct answer (default: 1.0)
    
    Returns:
        - score: If answer is correct
        - format_score: If format is correct but answer is wrong (default: 0.0)
        - 0.0: If format is wrong (cannot extract answer)
    """
    print_generation(ground_truth, solution_str)
    answer = extract_answer(solution_str)
    if answer is None:
        return 0.0
    
    pred_label = normalize_emotion_goemotions(answer)
    gt_label = normalize_emotion_goemotions(ground_truth)
    
    if pred_label == gt_label:
        return score
    else:
        return format_score


def normalize_irony_label(label):
    """Normalize irony detection labels."""
    label = normalize_label(label)
    mapping = {
        "IRONIC": "IRONIC",
        "IRONY": "IRONIC",
        "NOT_IRONIC": "NOT_IRONIC",
        "NOT IRONIC": "NOT_IRONIC",
        "NOTIRONIC": "NOT_IRONIC",
        "IRONIC_BY_CLASH": "IRONIC_BY_CLASH",
        "SITUATIONAL_IRONY": "SITUATIONAL_IRONY",
        "OTHER_IRONY": "OTHER_IRONY",
    }
    return mapping.get(label, label)


def compute_score_irony(solution_str, ground_truth, format_score=0.0, score=1.0):
    """Compute score for irony detection (semeval2018_t3_taska, semeval2018_t3_taskb).
    
    Args:
        solution_str: The solution string from the model
        ground_truth: The ground truth label
        format_score: Score for format-correct but wrong-answer cases (default: 0.0)
        score: Score for correct answer (default: 1.0)
    
    Returns:
        - score: If answer is correct
        - format_score: If format is correct but answer is wrong (default: 0.0)
        - 0.0: If format is wrong (cannot extract answer)
    """
    print_generation(ground_truth, solution_str)
    answer = extract_answer(solution_str)
    if answer is None:
        return 0.0
    
    pred_label = normalize_irony_label(answer)
    gt_label = normalize_irony_label(ground_truth)
    
    if pred_label == gt_label:
        return score
    else:
        return format_score

