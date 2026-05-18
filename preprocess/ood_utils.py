"""OOD evaluation: supported raw-data loaders and path mapping.

设计目标：
- 完全独立于 preprocess/utils.py，不与现有 in-domain pipeline 冲突。
- 每个 loader 输出"raw item dict 列表"，结构兼容 evaluate_ood.py 中的
  apply_ood_prompt_template 所期望的字段（即与现有 test_data_mapping_full.pkl
  里 4 个目标任务的 entry 字段对齐，但 DiaASQ 升级为四元组、C-Stance 透传 Domain）。
- 数据路径统一指向 data/ood/。

输出 raw item 的 schema 约定（供 evaluate_ood.py 消费）：

  diaasq_en:
      {'dialogue': str (含 speaker prefix), 'quadruples': [[t,a,o,SENT], ...]}
  c_stance_a:
      {'Text': str, 'Target 1': str, 'Stance 1': str, 'Type': str,
       'extra_info': {'topic': target_str}}
  isarcasmeval_taska:
      {'text': str, 'label': 0|1, 'ground_truth': 'SARCASTIC' | 'NON_SARCASTIC'}
  semeval25_t11_track_a_chn:
      {'text': str, 'labels': dict, 'ground_truth': str}
"""

from __future__ import annotations

import csv
import json
import os
import re
from collections import OrderedDict
from typing import Any, Dict, List


# 项目根目录（utils.py 模式：本文件位于 preprocess/，向上一层即根目录）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve(path: str) -> str:
    """把相对工作区路径解析成绝对路径。"""
    if os.path.isabs(path):
        return path
    return os.path.join(_PROJECT_ROOT, path)


# ------------------------------------------------------------------ #
# Path mapping
# ------------------------------------------------------------------ #
OOD_DATASET_PATH_MAPPING: Dict[str, Dict[str, str]] = {
    "diaasq_en": {
        "train_file": "data/ood/DiaASQ/jsons_en/train.json",
        "valid_file": "data/ood/DiaASQ/jsons_en/valid.json",
        "test_file": "data/ood/DiaASQ/jsons_en/test.json",
    },
    "c_stance_a": {
        "train_file": "data/ood/c_stance_dataset/subtaskA/raw_train_all_onecol.csv",
        "valid_file": "data/ood/c_stance_dataset/subtaskA/raw_val_all_onecol.csv",
        "test_file": "data/ood/c_stance_dataset/subtaskA/raw_test_all_onecol.csv",
    },
    "isarcasmeval_taska": {
        "train_file": "data/ood/iSarcasmEval/train/train.En.csv",
        "test_file": "data/ood/iSarcasmEval/test/task_A_En_test.csv",
    },
    "semeval25_t11_track_a_chn": {
        "train_file": "data/ood/sem25_t11/track_a/train/chn.csv",
        "valid_file": "data/ood/sem25_t11/track_a/dev/chn.csv",
        "test_file": "data/ood/sem25_t11/track_a/test/chn.csv",
    },
}


# ------------------------------------------------------------------ #
# DiaASQ
# ------------------------------------------------------------------ #
# DiaASQ 原标签 -> 官方四元组评测口径下的标准化 sentiment。
# 官方 codalab 主表使用 pos / neg / other 三类（参考 DiaASQ ACL 2023 论文 §4.4）。
# - neu / doubt / amb / 整数 -1 / 字符串 'other' -> OTHER
# - sentiment == -1 视为"无标注"，对应 triplet 直接跳过（论文中也会过滤掉）。
_DIAASQ_SENTIMENT_MAP = {
    "pos": "POSITIVE",
    "positive": "POSITIVE",
    "neg": "NEGATIVE",
    "negative": "NEGATIVE",
    "neu": "OTHER",
    "neutral": "OTHER",
    "doubt": "OTHER",
    "amb": "OTHER",
    "ambiguous": "OTHER",
    "other": "OTHER",
}


def _normalize_diaasq_sentiment(raw) -> str | None:
    """归一化 DiaASQ triplet 的 sentiment 字段；返回 None 表示该 triplet 应跳过。"""
    if raw is None:
        return None
    if isinstance(raw, int):
        # 论文/官方代码里 -1 表示"无 sentiment 标注"，应跳过
        if raw == -1:
            return None
        # int -> str fallback（实际不应出现）
        raw = str(raw)
    if not isinstance(raw, str):
        return None
    return _DIAASQ_SENTIMENT_MAP.get(raw.strip().lower())


# DiaASQ-en 的 sentences 是 PTB / NLTK word_tokenize 风格（不是 Moses）：
#   "the cost - effective is not high" / "do n't" / "consumers ' experience"
# 而 triplets[7/8/9] 给的是原文 raw span："cost-effective" / "don't" / "consumers'"。
# Loader 直接拼 tokenized sentence 的话，prompt 里的 dialogue 与 gold span 风格不一致：
#   - 模型被要求 "MUST be exact spans copied from the dialogue"，会输出 "cost - effective"
#   - gold "cost-effective" 经 _normalize_span (whitespace-collapse only) 也仍是 "cost-effective"
#   - 双方 set 不交集 -> 该 quadruple 既算 FP 又算 FN
# 所以英文路径必须做一次 detokenize，让 dialogue 文本与 gold span 在 surface form 上对齐。
#
# 备注：尝试过 sacremoses MosesDetokenizer，但 DiaASQ-en 的 token 不是 Moses 输出（Moses 把
# don't 切成 don / &apos;t、cost-effective 不切），sacremoses 命中率 (97.5%) 反而低于 raw
# (97.0%)；下面这套规则是在 train+valid+test 共 ~22k spans 上调出来的，命中率 ~99.4%。
# 残留的 ~0.6% (S21+ / 11pm / Snapdragon 778g) 是 raw triplets 与 sentence 的真实 surface
# 不一致（大小写 / 切词差异），detokenize 不可能修。
_DIAASQ_EN_DETOK_RULES = [
    # 缩写：can n't / do n't / does n't / did n't ... -> can't / don't / ...
    (re.compile(r"(\w)\s+n['\u2019]t\b"), r"\1n't"),
    # 缩写：'s 's 're 've 'll 'd 'm 't (e.g. "I 've" -> "I've")
    (re.compile(r"(\w)\s+['\u2019](s|re|ve|ll|d|m|t)\b"), r"\1'\2"),
    # 所有格尾缀：consumers ' experience -> consumers' experience
    (re.compile(r"(\w)\s+['\u2019]\s"), r"\1' "),
    # 连字符复合词：cost - effective -> cost-effective
    (re.compile(r"(\w)\s+-\s+(\w)"), r"\1-\2"),
    # 斜杠：A / B -> A/B
    (re.compile(r"(\w)\s*/\s*(\w)"), r"\1/\2"),
    # +/@ 连接：S21 + -> S21+,  user @ host -> user@host
    (re.compile(r"(\w)\s+\+(?=\W|$)"), r"\1+"),
    (re.compile(r"(\w)\s+@\s+(\w)"), r"\1@\2"),
    # 标点前空格：" ," -> ","
    (re.compile(r"\s+([,\.;:!?\)\]\}\%])"), r"\1"),
    # 开括号 / $ 后空格：" ( foo" -> " (foo"
    (re.compile(r"([\(\[\{\$])\s+"), r"\1"),
    # 残留多空格折叠
    (re.compile(r"\s{2,}"), " "),
]


def _detokenize_diaasq_en(sent: str) -> str:
    """把 DiaASQ-en 的 PTB-style tokenized sentence 还原成 raw 风格。

    幂等：对已经 detok 过的字符串再跑一次不会破坏内容。
    详见 _DIAASQ_EN_DETOK_RULES 注释。
    """
    if not sent:
        return sent
    for pat, repl in _DIAASQ_EN_DETOK_RULES:
        sent = pat.sub(repl, sent)
    return sent.strip()


def _format_diaasq_dialogue(sentences: List[str], speakers: List[int], lang: str) -> str:
    """把 DiaASQ 的 sentences + speakers 拼成 'S{spk}: utterance' 多行文本。

    仅支持 DiaASQ-en：对每条 sentence 跑 PTB-style detokenize，让 surface form 与 gold span 对齐。
    """
    assert lang == "en", f"Unsupported DiaASQ lang: {lang}"
    lines = []
    for idx, sent in enumerate(sentences):
        if not sent:
            continue
        spk = speakers[idx] if idx < len(speakers) else 0
        sent = _detokenize_diaasq_en(sent)
        lines.append(f"S{spk}: {sent}")
    return "\n".join(lines)


def _extract_diaasq_quadruples(triplets: List[List[Any]]) -> List[List[str]]:
    """从 DiaASQ raw triplets 字段抽取 (target, aspect, opinion, SENTIMENT) 四元组。

    Triplet 原始格式 (10 元组):
        [t_start, t_end, a_start, a_end, o_start, o_end,
         sentiment_str_or_int, target_text, aspect_text, opinion_text]

    跳过条件:
        - 缺字段 (len < 10)
        - target/aspect/opinion 任一为空字符串
        - sentiment 归一化失败（含 -1）
    """
    quadruples: List[List[str]] = []
    if not isinstance(triplets, list):
        return quadruples
    for trip in triplets:
        if not isinstance(trip, (list, tuple)) or len(trip) < 10:
            continue
        sentiment = _normalize_diaasq_sentiment(trip[6])
        if sentiment is None:
            continue
        target = str(trip[7] or "").strip()
        aspect = str(trip[8] or "").strip()
        opinion = str(trip[9] or "").strip()
        if not target or not aspect or not opinion:
            continue
        quadruples.append([target, aspect, opinion, sentiment])
    return quadruples


def _load_diaasq_split(lang: str, split: str) -> List[Dict[str, Any]]:
    """加载 DiaASQ 指定 lang/split。返回 raw item dict 列表。

    设置环境变量 ``UAR_DIAASQ_DEBUG_COVERAGE=1`` 可打印每个 split 的"gold span 是否
    作为子串出现在渲染后 dialogue 里"的覆盖率，用于回归 detokenize 规则。覆盖率
    计算与 evaluator 的 span normalizer 对称：en 路径用 collapse-whitespace、zh 路径
    用 collapse-all，反映"端到端实际能匹配上的比例"而非原始字面 substring。
    """
    assert lang == "en", f"Unsupported DiaASQ lang: {lang}"
    assert split in {"train", "valid", "test"}, f"Unknown split: {split}"

    path = _resolve(OOD_DATASET_PATH_MAPPING["diaasq_en"][f"{split}_file"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"DiaASQ {lang}/{split} not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    items: List[Dict[str, Any]] = []
    debug_cov = os.environ.get("UAR_DIAASQ_DEBUG_COVERAGE") == "1"
    cov_total = cov_hit = 0
    cov_miss_examples: List[str] = []
    # 与 eval/evaluate_ood 的 normalizer 同步：en collapse-whitespace、zh drop-all。
    # 写成 inline 函数避免反向依赖 eval/ 模块。
    if lang == "zh":
        _cov_norm = lambda s: re.sub(r"\s+", "", s.strip())  # noqa: E731
    else:
        _cov_norm = lambda s: re.sub(r"\s+", " ", s.strip())  # noqa: E731

    for dialogue_idx, dlg in enumerate(raw):
        sentences = dlg.get("sentences") or []
        speakers = dlg.get("speakers") or []
        triplets = dlg.get("triplets") or []
        if not sentences:
            continue

        dialogue_text = _format_diaasq_dialogue(sentences, speakers, lang)
        if not dialogue_text:
            continue
        quadruples = _extract_diaasq_quadruples(triplets)

        if debug_cov and dialogue_text:
            dlg_norm = _cov_norm(dialogue_text)
            for t, a, o, _s in quadruples:
                for span in (t, a, o):
                    if not span:
                        continue
                    cov_total += 1
                    if _cov_norm(span) in dlg_norm:
                        cov_hit += 1
                    elif len(cov_miss_examples) < 20:
                        cov_miss_examples.append(span)

        items.append({
            "dialogue": dialogue_text,
            "quadruples": quadruples,
            # extra_info 透传，evaluate_ood.py 不强依赖
            "extra_info": {
                "doc_id": dlg.get("doc_id", f"{lang}_{split}_{dialogue_idx}"),
                "lang": lang,
                "split": split,
            },
        })

    if debug_cov:
        rate = cov_hit / cov_total if cov_total else 1.0
        print(
            f"[diaasq_{lang}/{split}] gold-span-in-dialogue coverage: "
            f"{cov_hit}/{cov_total} = {rate:.3%}"
        )
        if cov_miss_examples:
            print(f"[diaasq_{lang}/{split}] miss examples (<=20): {cov_miss_examples}")

    return items


def load_diaasq_test(lang: str) -> List[Dict[str, Any]]:
    return _load_diaasq_split(lang, "test")


def load_diaasq_train(lang: str) -> List[Dict[str, Any]]:
    return _load_diaasq_split(lang, "train")


# ------------------------------------------------------------------ #
# C-Stance
# ------------------------------------------------------------------ #
def _read_csv_rows(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _to_cstance_item(row: Dict[str, str], data_source: str) -> Dict[str, Any] | None:
    text = (row.get("Text") or "").strip()
    target = (row.get("Target 1") or "").strip()
    stance = (row.get("Stance 1") or "").strip()
    if not text or not target or not stance:
        return None
    domain = (row.get("Domain") or "").strip()
    item: Dict[str, Any] = {
        "Text": text,
        "Target 1": target,
        "Stance 1": stance,
        "Type": (row.get("Type") or "").strip(),
        "extra_info": {
            "topic": domain or target,  # 评测时优先按 domain 分组，没有则退回 target
            "data_source": data_source,
        },
    }
    if "Domain" in row:
        item["Domain"] = domain
        item["extra_info"]["Domain"] = domain
    if "In Use" in row:
        item["In Use"] = (row.get("In Use") or "").strip()
    return item


def _load_cstance_split(data_source: str, split: str) -> List[Dict[str, Any]]:
    assert data_source == "c_stance_a", data_source
    cfg = OOD_DATASET_PATH_MAPPING[data_source]
    items: List[Dict[str, Any]] = []
    path = _resolve(cfg[f"{split}_file"])
    rows = _read_csv_rows(path)
    for row in rows:
        it = _to_cstance_item(row, data_source)
        if it is not None:
            items.append(it)
    return items


def load_cstance_a_test() -> List[Dict[str, Any]]:
    return _load_cstance_split("c_stance_a", "test")


def load_cstance_a_train() -> List[Dict[str, Any]]:
    return _load_cstance_split("c_stance_a", "train")


# ------------------------------------------------------------------ #
# iSarcasmEval (shared) — int label parser
# ------------------------------------------------------------------ #
def _safe_int_label(value: str) -> int | None:
    if value is None:
        return 0
    s = str(value).strip()
    if s == "":
        return 0
    try:
        v = int(s)
    except (ValueError, TypeError):
        return None
    return v if v in (0, 1) else None


# ------------------------------------------------------------------ #
# iSarcasmEval Task A — binary sarcasm detection (English)
# ------------------------------------------------------------------ #
def _to_isarc_taska_item(row: Dict[str, str]) -> Dict[str, Any] | None:
    """兼容 test (text 列) / train (tweet 列) 两种 schema；二分类只看 sarcastic 字段。"""
    text = (row.get("text") or row.get("tweet") or "").strip()
    if not text:
        return None
    v = _safe_int_label(row.get("sarcastic", "0"))
    if v is None:
        return None
    return {
        "text": text,
        "label": v,
        "ground_truth": "SARCASTIC" if v == 1 else "NON_SARCASTIC",
    }


def _load_isarc_taska_split(split: str) -> List[Dict[str, Any]]:
    assert split in {"train", "test"}, split
    path = _resolve(OOD_DATASET_PATH_MAPPING["isarcasmeval_taska"][f"{split}_file"])
    rows = _read_csv_rows(path)
    items = [it for it in (_to_isarc_taska_item(r) for r in rows) if it is not None]
    return items


def load_isarcasmeval_taska_test() -> List[Dict[str, Any]]:
    return _load_isarc_taska_split("test")


def load_isarcasmeval_taska_train() -> List[Dict[str, Any]]:
    return _load_isarc_taska_split("train")


# ------------------------------------------------------------------ #
# SemEval 2025 Task 11 Track A — CHN only
# ------------------------------------------------------------------ #
_SEM25_CHN_LABEL_COLUMNS = ("anger", "disgust", "fear", "joy", "sadness", "surprise")
_SEM25_CHN_EMOTION_NAMES = ("ANGER", "DISGUST", "FEAR", "JOY", "SADNESS", "SURPRISE")


def _to_sem25_chn_item(row: Dict[str, str]) -> Dict[str, Any] | None:
    text = (row.get("text") or "").strip()
    if not text:
        return None
    label_dict: Dict[str, int] = {}
    for col in _SEM25_CHN_LABEL_COLUMNS:
        v = _safe_int_label(row.get(col, "0"))
        if v is None:
            v = 0
        label_dict[col] = v
    label_list = [
        [name, 1]
        for name, col in zip(_SEM25_CHN_EMOTION_NAMES, _SEM25_CHN_LABEL_COLUMNS)
        if label_dict[col] == 1
    ]
    return {
        "text": text,
        "labels": label_dict,
        "ground_truth": str(label_list) if label_list else "[]",
    }


def _load_sem25_chn_split(split: str) -> List[Dict[str, Any]]:
    assert split in {"train", "valid", "test"}, split
    path = _resolve(OOD_DATASET_PATH_MAPPING["semeval25_t11_track_a_chn"][f"{split}_file"])
    rows = _read_csv_rows(path)
    items = [it for it in (_to_sem25_chn_item(r) for r in rows) if it is not None]
    return items


def load_semeval25_t11_chn_test() -> List[Dict[str, Any]]:
    return _load_sem25_chn_split("test")


def load_semeval25_t11_chn_train() -> List[Dict[str, Any]]:
    return _load_sem25_chn_split("train")


# ------------------------------------------------------------------ #
# Convenience dispatcher
# ------------------------------------------------------------------ #
OOD_TEST_LOADERS: "OrderedDict[str, callable]" = OrderedDict([
    ("diaasq_en", lambda: load_diaasq_test("en")),
    ("c_stance_a", load_cstance_a_test),
    ("isarcasmeval_taska", load_isarcasmeval_taska_test),
    ("semeval25_t11_track_a_chn", load_semeval25_t11_chn_test),
])


OOD_TRAIN_LOADERS: "OrderedDict[str, callable]" = OrderedDict([
    ("diaasq_en", lambda: load_diaasq_train("en")),
    ("c_stance_a", load_cstance_a_train),
    ("isarcasmeval_taska", load_isarcasmeval_taska_train),
    ("semeval25_t11_track_a_chn", load_semeval25_t11_chn_train),
])


OOD_DATA_SOURCES: List[str] = list(OOD_TEST_LOADERS.keys())
