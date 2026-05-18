from jinja2 import Template

# ICL 模板：支持 0-shot, 3-shot, 5-shot, all-category
# 这些模板接受 examples 参数（示例列表）和当前输入

# ==================== Sentiment Analysis ====================


# ==================== Stance Detection ====================

PSTANCE_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sentiment analysis expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Tweet: {{ example.tweet }}
Target: {{ example.target }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following tweet about a political target:

Tweet: {{ tweet }}
Target: {{ target }}

Determine whether the tweet expresses a stance of FAVOR or AGAINST toward the given target. Select the label from [FAVOR, AGAINST].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)

SEM16_T6_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sentiment analysis expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Tweet: {{ example.tweet }}
Target: {{ example.target }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following tweet about a target:

Tweet: {{ tweet }}
Target: {{ target }}

Determine whether the tweet expresses a stance of FAVOR, AGAINST, or NONE toward the given target. Select the label from [FAVOR, AGAINST, NONE].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)

VAST_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sentiment analysis expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Text: {{ example.text }}
Topic: {{ example.topic }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following text about a topic:

Text: {{ text }}
Topic: {{ topic }}

Determine whether the text expresses a stance of FAVOR, AGAINST, or NEUTRAL toward the given topic. Select the label from [FAVOR, AGAINST, NEUTRAL].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)

COVID19_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sentiment analysis expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Tweet: {{ example.tweet }}
Target: {{ example.target }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following tweet about a target:

Tweet: {{ tweet }}
Target: {{ target }}

Determine whether the tweet expresses a stance of FAVOR, AGAINST, or NONE toward the given target. Select the label from [FAVOR, AGAINST, NONE].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)


# ==================== Emotion Recognition in Conversations ====================

IEMOCAP_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sentiment analysis expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Conversation:
{{ example.conversation }}

The emotion for Utterance {{ example.utterance_num_id }}: {{ example.utterance_content }} is {{ example.answer }}

{% endfor %}
{% endif %}
Given the following conversation:
{{ conversation }}

Please analyze utterance {{ utterance_num_id }}: {{ utterance_content }} and determine its emotional tone from the following list: [HAPPY, SAD, NEUTRAL, ANGRY, EXCITED, FRUSTRATED].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)

MELD_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sentiment analysis expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Conversation:
{{ example.conversation }}

The emotion for Utterance {{ example.utterance_num_id }}: {{ example.utterance_content }} is {{ example.answer }}

{% endfor %}
{% endif %}
Given the following conversation:
{{ conversation }}

Please analyze utterance {{ utterance_num_id }}: {{ utterance_content }} and determine its emotional tone from the following list: [NEUTRAL, SURPRISE, FEAR, SADNESS, JOY, DISGUST, ANGER].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)

MTEB_EMOTION_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sentiment analysis expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Text: {{ example.text }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following text:
{{ text }}

Please analyze and determine its emotional tone from the following list: [SADNESS, JOY, LOVE, ANGER, FEAR, SURPRISE].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)

GOEMOTIONS_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sentiment analysis expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Text: {{ example.text }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following text:
{{ text }}

Please analyze and determine its emotional tone from the following list: [ADMIRATION, AMUSEMENT, ANGER, ANNOYANCE, APPROVAL, CARING, CONFUSION, CURIOSITY, DESIRE, DISAPPOINTMENT, DISAPPROVAL, DISGUST, EMBARRASSMENT, EXCITEMENT, FEAR, GRATITUDE, GRIEF, JOY, LOVE, NERVOUSNESS, OPTIMISM, PRIDE, REALIZATION, RELIEF, REMORSE, SADNESS, SURPRISE, NEUTRAL].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)

# SemEval 2025 Task 11 Track A: Multi-label Emotion Detection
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


# ==================== Aspect-based Sentiment Analysis ====================

RES_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sentiment analysis expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Text: {{ example.review }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following text:
{{ review }}

Please extract the aspect term(s) and determine their corresponding sentiment polarity from [POSITIVE, NEGATIVE, NEUTRAL]. Format the label as follows: [['aspect1', 'sentiment1'], ['aspect2', 'sentiment2'], ...]. If there are no aspect terms, use an empty list [].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)

LAP_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sentiment analysis expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Text: {{ example.review }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following text:
{{ review }}

Please extract the aspect term(s) and determine their corresponding sentiment polarity from [POSITIVE, NEGATIVE, NEUTRAL]. Format the label as follows: [['aspect1', 'sentiment1'], ['aspect2', 'sentiment2'], ...]. If there are no aspect terms, use an empty list [].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)


# ==================== Sarcasm Detection ====================

GHOSH_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sarcasm detection expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Text: {{ example.text }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following text:
{{ text }}

Please analyze and determine whether the text contains sarcasm. Select the label from [SARCASM, NOT_SARCASM].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)

# IACv1: Internet Argument Corpus v1 - Sarcasm Detection
IACV1_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sarcasm detection expert specialized in analyzing online forum discussions.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Text: {{ example.text }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following text from an online discussion:
{{ text }}

Please analyze and determine whether the text contains sarcasm. Consider the context of online debates and discussions when making your judgment. Select the label from [SARCASM, NOT_SARCASM].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)

# IACv2: Internet Argument Corpus v2 - Sarcasm Detection
IACV2_PROMPT_TEMPLATE_ICL = Template("""You are to function as a sarcasm detection expert specialized in analyzing online forum discussions.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Text: {{ example.text }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following text from an online discussion:
{{ text }}

Please analyze and determine whether the text contains sarcasm. Consider the context of online debates and discussions when making your judgment. Select the label from [SARCASM, NOT_SARCASM].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)

# SemEval 2018 Task 3: Irony Detection
SEMEVAL2018_T3_TASKA_PROMPT_TEMPLATE_ICL = Template("""You are to function as an irony detection expert.
{% if examples %}
Here are some examples:

{% for example in examples %}
Example {{ loop.index }}:
Tweet: {{ example.text }}
Answer: {{ example.answer }}

{% endfor %}
{% endif %}
Given the following tweet:
{{ text }}

Please analyze and determine whether the tweet contains irony. Select the label from [IRONIC, NOT_IRONIC].
You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The final answer MUST BE enclosed within <answer> </answer> tags."""
)

# iSarcasmEval Task B: Sarcasm Category Classification (Multi-label Binary)

