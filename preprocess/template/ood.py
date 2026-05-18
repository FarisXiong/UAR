from jinja2 import Template


# ============================================================================ #
# DiaASQ-en  ——  四元组抽取 (target, aspect, opinion, sentiment)
# ============================================================================ #

DIAASQ_EN_PROMPT_TEMPLATE = Template("""You are a dialogue-level aspect-based sentiment quadruple extraction expert.
Given the following multi-party dialogue, where each line starts with a speaker tag (e.g., S0, S1, ...):
{{ dialogue }}

Please extract ALL aspect-based sentiment quadruples expressed in this dialogue. A quadruple is:

  [target, aspect, opinion, sentiment]

where:
  - target  : the entity being discussed (e.g., a product name, a person, a brand)
  - aspect  : a specific aspect of the target (e.g., "battery life", "screen")
  - opinion : the opinion expression toward (target, aspect)
  - sentiment : the sentiment polarity, one of [POSITIVE, NEGATIVE, OTHER]

Rules:
  - target / aspect / opinion MUST be exact spans copied from the dialogue (do not paraphrase).
  - Quadruples may span multiple utterances and multiple speakers.
  - Use OTHER for neutral / doubt / ambiguous sentiment.
  - If no quadruple exists, output an empty list [].

Format the output as: [['target1', 'aspect1', 'opinion1', 'SENTIMENT1'], ['target2', 'aspect2', 'opinion2', 'SENTIMENT2'], ...]

You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)


DIAASQ_EN_PROMPT_TEMPLATE_ICL = Template("""You are a dialogue-level aspect-based sentiment quadruple extraction expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Dialogue: {{ example.dialogue }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following multi-party dialogue, where each line starts with a speaker tag (e.g., S0, S1, ...):
{{ dialogue }}

Please extract ALL aspect-based sentiment quadruples expressed in this dialogue. A quadruple is:

  [target, aspect, opinion, sentiment]

where:
  - target  : the entity being discussed (e.g., a product name, a person, a brand)
  - aspect  : a specific aspect of the target (e.g., "battery life", "screen")
  - opinion : the opinion expression toward (target, aspect)
  - sentiment : the sentiment polarity, one of [POSITIVE, NEGATIVE, OTHER]

Rules:
  - target / aspect / opinion MUST be exact spans copied from the dialogue (do not paraphrase).
  - Quadruples may span multiple utterances and multiple speakers.
  - Use OTHER for neutral / doubt / ambiguous sentiment.
  - If no quadruple exists, output an empty list [].

Format the output as: [['target1', 'aspect1', 'opinion1', 'SENTIMENT1'], ['target2', 'aspect2', 'opinion2', 'SENTIMENT2'], ...]

You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)


# ============================================================================ #
# C-Stance (Subtask A) 
# ============================================================================ #

C_STANCE_PROMPT_TEMPLATE = Template("""You are to function as a sentiment analysis expert.
Given the following Chinese text about a target:

Text: {{ text }}
Target: {{ target }}

Determine whether the text expresses a stance of 支持 (SUPPORT/FAVOR), 反对 (AGAINST), or 中立 (NEUTRAL) toward the given target. Select the label from [支持, 反对, 中立] or [SUPPORT, AGAINST, NEUTRAL].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)


C_STANCE_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sentiment analysis expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Text: {{ example.text }}
Target: {{ example.target }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following Chinese text about a target:

Text: {{ text }}
Target: {{ target }}

Determine whether the text expresses a stance of 支持 (SUPPORT/FAVOR), 反对 (AGAINST), or 中立 (NEUTRAL) toward the given target. Select the label from [支持, 反对, 中立] or [SUPPORT, AGAINST, NEUTRAL].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)


# ============================================================================ #
# iSarcasmEval Task A 
# ============================================================================ #

ISARCASMEVAL_TASKA_PROMPT_TEMPLATE = Template("""You are a sarcasm detection expert.
Given the following English text:
{{ text }}

Determine whether the author *intends* the text to be sarcastic (e.g., irony, satire,
understatement, overstatement, rhetorical question all count as sarcastic).

Answer with exactly one label from the set: [SARCASTIC, NON_SARCASTIC].

You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)


ISARCASMEVAL_TASKA_PROMPT_TEMPLATE_ICL = Template("""You are a sarcasm detection expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Text: {{ example.text }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following English text:
{{ text }}

Determine whether the author *intends* the text to be sarcastic (e.g., irony, satire,
understatement, overstatement, rhetorical question all count as sarcastic).

Answer with exactly one label from the set: [SARCASTIC, NON_SARCASTIC].

You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)


# ============================================================================ #
# SemEval 2025 Task 11 Track A — CHN
# ============================================================================ #

SEMEVAL25_T11_TRACK_A_CHN_PROMPT_TEMPLATE = Template("""You are to function as a sentiment analysis expert.
Given the following Chinese text:
{{ text }}

Please analyze and determine which emotions are present in the text. This is a multi-label classification task where each emotion can be independently labeled as present (1) or absent (0).

The emotions are:
- ANGER: 愤怒
- DISGUST: 厌恶
- FEAR: 恐惧
- JOY: 快乐
- SADNESS: 悲伤
- SURPRISE: 惊讶

Format your answer as a list of [emotion, label] pairs, where label is 1 if the emotion is present, 0 otherwise. Only include emotions that are present (label=1). Format: [['ANGER', 1], ['FEAR', 1], ...]. If no emotions are present, use an empty list [].

You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)


SEMEVAL25_T11_TRACK_A_CHN_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sentiment analysis expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Text: {{ example.text }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following Chinese text:
{{ text }}

Please analyze and determine which emotions are present in the text. This is a multi-label classification task where each emotion can be independently labeled as present (1) or absent (0).

The emotions are:
- ANGER: 愤怒
- DISGUST: 厌恶
- FEAR: 恐惧
- JOY: 快乐
- SADNESS: 悲伤
- SURPRISE: 惊讶

Format your answer as a list of [emotion, label] pairs, where label is 1 if the emotion is present, 0 otherwise. Only include emotions that are present (label=1). Format: [['ANGER', 1], ['FEAR', 1], ...]. If no emotions are present, use an empty list [].

You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)


# ============================================================================ #
# Dispatcher: data_source -> template
# ============================================================================ #

OOD_TEMPLATE_REGISTRY = {
    # 0-shot
    "diaasq_en":                 ("DIAASQ_EN_PROMPT_TEMPLATE", "DIAASQ_EN_PROMPT_TEMPLATE_ICL"),
    "c_stance_a":                ("C_STANCE_PROMPT_TEMPLATE", "C_STANCE_PROMPT_TEMPLATE_ICL"),
    "isarcasmeval_taska":        ("ISARCASMEVAL_TASKA_PROMPT_TEMPLATE", "ISARCASMEVAL_TASKA_PROMPT_TEMPLATE_ICL"),
    "semeval25_t11_track_a_chn": ("SEMEVAL25_T11_TRACK_A_CHN_PROMPT_TEMPLATE", "SEMEVAL25_T11_TRACK_A_CHN_PROMPT_TEMPLATE_ICL"),
}


def get_ood_prompt_template(data_source: str, icl_mode: str = "0-shot") -> Template:
    """根据 data_source 与 icl_mode 取对应模板对象。"""
    if data_source not in OOD_TEMPLATE_REGISTRY:
        raise ValueError(f"Unknown OOD data_source: {data_source}")
    base_name, icl_name = OOD_TEMPLATE_REGISTRY[data_source]
    name = base_name if icl_mode == "0-shot" else icl_name
    tmpl = globals().get(name)
    if tmpl is None:
        raise ValueError(f"Template '{name}' not defined in template/ood.py")
    return tmpl
