import os
import json
import csv
import random
import re
# Dynamically import template modules
_template_module_cache = {}
_current_template_type = "base"
_current_icl_mode = "0-shot"

def get_template_module(template_type=None):
    """
    Get the template module.
    
    Args:
        template_type: Template type, "base" or "icl". If None, use the global setting.
        
    Returns:
        Template module object.
    """
    if template_type is None:
        template_type = _current_template_type
    
    if template_type not in _template_module_cache:
        if template_type == "base":
            from template import base as template_module
        elif template_type == "icl":
            from template import icl as template_module
        else:
            raise ValueError(f"Unknown template_type: {template_type}")
        _template_module_cache[template_type] = template_module
    return _template_module_cache[template_type]

def get_template(template_name, template_type=None):
    """
    Get a template object by template name and type.
    
    Args:
        template_name: Template name, such as "IEMOCAP_PROMPT_TEMPLATE" or "IEMOCAP_PROMPT_TEMPLATE_ICL".
        template_type: Template type, "base" or "icl". If None, use the global setting.
        
    Returns:
        Jinja2 Template object.
    """
    module = get_template_module(template_type)
    
    # If using ICL mode, try to get the ICL version of the template
    if template_type == "icl" or (template_type is None and _current_template_type == "icl"):
        # Try to get the ICL version of the template name
        if not template_name.endswith("_ICL"):
            icl_template_name = f"{template_name}_ICL"
            if hasattr(module, icl_template_name):
                return getattr(module, icl_template_name)
        else:
            if hasattr(module, template_name):
                return getattr(module, template_name)
    
    # Fall back to the original template name
    if hasattr(module, template_name):
        return getattr(module, template_name)
    
    raise ValueError(f"Template '{template_name}' not found in module '{template_type or _current_template_type}'")

# Use base templates by default for backward compatibility
from template.base import (
    IEMOCAP_PROMPT_TEMPLATE,
    MELD_PROMPT_TEMPLATE,
    MTEB_EMOTION_PROMPT_TEMPLATE,
    GOEMOTIONS_PROMPT_TEMPLATE,
    LAP_PROMPT_TEMPLATE,
    RES_PROMPT_TEMPLATE,
    PSTANCE_PROMPT_TEMPLATE,
    SEM16_T6_PROMPT_TEMPLATE,
    VAST_PROMPT_TEMPLATE,
    COVID19_PROMPT_TEMPLATE,
    GHOSH_PROMPT_TEMPLATE,
    IACV1_PROMPT_TEMPLATE,
    IACV2_PROMPT_TEMPLATE,
    SEMEVAL2018_T3_TASKA_PROMPT_TEMPLATE,
)
from pathlib import Path
random.seed(42)

from collections import defaultdict


def train_test_split(dataset, test_ratio=0.2, seed=42):
    """
    Split the dataset into training and validation sets, keep the result reproducible, and set the correct split flag directly.
    
    Args:
        dataset: Dataset list to split.
        test_ratio: Validation set ratio, default 0.2 (20%).
        seed: Random seed, default 42.
    
    Returns:
        train_dataset, valid_dataset: Training and validation sets with the correct split flags set.
    """
    # Use a local random number generator to avoid changing global random state
    rng = random.Random(seed)
    # Copy and shuffle the dataset
    shuffled_dataset = dataset.copy()
    rng.shuffle(shuffled_dataset)
    # Compute the split point
    split_point = int(len(shuffled_dataset) * (1 - test_ratio))
    # Split the dataset and set split flags directly
    train_dataset = shuffled_dataset[:split_point]
    valid_dataset = shuffled_dataset[split_point:]
    # Update split flags directly during splitting
    for item in train_dataset:
        item['extra_info']['split'] = 'train'
    for item in valid_dataset:
        item['extra_info']['split'] = 'valid'
    return train_dataset, valid_dataset


def _split_raw_dataset(dataset_obj, test_ratio=0.2, seed=42):
    """
    Split the dataset at the raw data level before processing.
    
    Args:
        dataset_obj: Raw dataset object (iterable).
        test_ratio: Validation set ratio, default 0.2 (20%).
        seed: Random seed, default 42.
    
    Returns:
        train_raw, valid_raw: Split raw training and validation sets.
    """
    # Convert to a list for splitting
    dataset_list = list(dataset_obj)
    # Use a local random number generator
    rng = random.Random(seed)
    # Copy and shuffle
    shuffled_dataset = dataset_list.copy()
    rng.shuffle(shuffled_dataset)
    # Compute the split point
    split_point = int(len(shuffled_dataset) * (1 - test_ratio))
    # Split
    train_raw = shuffled_dataset[:split_point]
    valid_raw = shuffled_dataset[split_point:]
    return train_raw, valid_raw


def extract_iemocap_training_units(filepath, context_window_size=-1):
    emotion_mapping = {"neu": "neutral", "fru": "frustrated", "ang": "angry", "hap": "happy", "exc": "excited", "sad": "sad"}
    if not os.path.exists(filepath):
        return []
    conversations = defaultdict(list)
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            utterance_id, emotion, text = line.split('\t', 2)
            conversation_id = '_'.join(utterance_id.split('_')[:-1])
            utterance_speaker = utterance_id.split('_')[-1][0]
            if utterance_speaker == 'F':
                utterance_speaker = 'Female'
            elif utterance_speaker == 'M':
                utterance_speaker = 'Male'
            else:
                raise NotImplementedError
            conversations[conversation_id].append({
                "id": utterance_id,
                "num_id": len(conversations[conversation_id]),
                "speaker": utterance_speaker,
                "emotion": emotion_mapping[emotion],
                "text": text,
            })
        
    training_units = []
    for conv_id, utterances in conversations.items():
        conversation_content = [u["text"] for u in utterances]
        conversation_speaker = [u["speaker"] for u in utterances]
        conversation_utterance_id = [u["num_id"] for u in utterances]  # TODO: use i+1 to enhance positional awareness

        for cur_idx, utterance_data in enumerate(utterances):
            # Center on the current utterance and slice part of the conversation according to context_window_size
            # If context_window_size <= 0 or is at least the full length, fall back to using the full conversation
            if context_window_size <= 0 or context_window_size >= len(utterances):
                start_idx, end_idx = 0, len(utterances)
            else:
                half_window = context_window_size // 2
                start_idx = max(0, cur_idx - half_window)
                end_idx = start_idx + context_window_size
                if end_idx > len(utterances):
                    end_idx = len(utterances)
                    start_idx = max(0, end_idx - context_window_size)

            window_conversation_content = conversation_content[start_idx:end_idx]
            window_conversation_speaker = conversation_speaker[start_idx:end_idx]
            window_conversation_utterance_id = conversation_utterance_id[start_idx:end_idx]

            unit = {
                "conversation": {
                    "num_id": window_conversation_utterance_id,
                    "content": window_conversation_content,
                    "speaker": window_conversation_speaker,
                },
                "num_id": utterance_data["num_id"],
                "content": utterance_data["text"],
                "emotion": utterance_data["emotion"],
                "speaker": utterance_data["speaker"],
            }
            # print(json.dumps(unit, indent=4, sort_keys=True))
            training_units.append(unit)
    return training_units


def extract_meld_training_units(filepath, context_window_size=-1):
    if not os.path.exists(filepath):
        return []
    conversations = defaultdict(list)
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            dialogue_id = row['Dialogue_ID']
            conversations[dialogue_id].append(row)

    training_units = []
    for dialogue_id, utterances in conversations.items():
        conversation_content = [u["Utterance"] for u in utterances]
        conversation_speaker = [u["Speaker"] for u in utterances]
        conversation_utterance_num_id = [u["Utterance_ID"] for u in utterances]
        for cur_idx, utterance_data in enumerate(utterances):
            # Center on the current utterance and slice part of the conversation according to context_window_size
            # If context_window_size <= 0 or is at least the full length, fall back to using the full conversation
            if context_window_size <= 0 or context_window_size >= len(utterances):
                start_idx, end_idx = 0, len(utterances)
            else:
                half_window = context_window_size // 2
                start_idx = max(0, cur_idx - half_window)
                end_idx = start_idx + context_window_size
                if end_idx > len(utterances):
                    end_idx = len(utterances)
                    start_idx = max(0, end_idx - context_window_size)
            
            window_conversation_content = conversation_content[start_idx:end_idx]
            window_conversation_speaker = conversation_speaker[start_idx:end_idx]
            window_conversation_utterance_num_id = conversation_utterance_num_id[start_idx:end_idx]
            
            unit = {
                "conversation": {
                    "num_id": window_conversation_utterance_num_id,
                    "content": window_conversation_content,
                    "speaker": window_conversation_speaker
                },
                "num_id": utterance_data["Utterance_ID"],
                "content": utterance_data["Utterance"],
                "emotion": utterance_data["Emotion"],
                "speaker": utterance_data["Speaker"],
            }
            training_units.append(unit)
            
    return training_units


dataset_path_mapping = {
    "iemocap": {
        "train_file": "data/raw/iemocap/train.txt",
        "test_file": "data/raw/iemocap/test.txt"
    },
    "meld": {
        "train_file": "data/raw/MELD/train_sent_emo.csv",
        "valid_file": "data/raw/MELD/dev_sent_emo.csv",
        "test_file": "data/raw/MELD/test_sent_emo.csv"
    },
    "mteb_emotion": {
        "train_file": "data/raw/mteb_emotion/train.jsonl",
        "valid_file": "data/raw/mteb_emotion/validation.jsonl",
        "test_file": "data/raw/mteb_emotion/test.jsonl"
    },
    "goemotions": {
        "train_file": "data/raw/goemotions/train.jsonl",
        "valid_file": "data/raw/goemotions/dev.jsonl",
        "test_file": "data/raw/goemotions/test.jsonl"
    },
    "lap": {
        "train_file": "data/raw/lap/train_all.json",
        "valid_file": "data/raw/lap/dev_all.json",
        "test_file": "data/raw/lap/test_all.json"
    },
    "res14": {
        "train_file": "data/raw/res/train_all.json",
        "valid_file": "data/raw/res/dev_all.json",
        "test_file": "data/raw/res/test_all.json"
    },
    "res15": {
        "train_file": "data/raw/res15/train_all.json",
        "valid_file": "data/raw/res15/dev_all.json",
        "test_file": "data/raw/res15/test_all.json"
    },
    "res16": {
        "train_file": "data/raw/res16/train_all.json",
        "valid_file": "data/raw/res16/dev_all.json",
        "test_file": "data/raw/res16/test_all.json"
    },
    "pstance": {
        "train_pattern": "data/raw/PStance/raw_train_*.csv",
        "valid_pattern": "data/raw/PStance/raw_val_*.csv",
        "test_pattern": "data/raw/PStance/raw_test_*.csv"
    },
    "semeval16_t6": {
        "train_file": "data/raw/sem16-t6/semeval2016-task6-trainingdata-utf-8.txt",
        "test_file": "data/raw/sem16-t6/SemEval2016-Task6-subtaskA-testdata.txt"
    },
    "vast": {
        "train_file": "data/raw/vast/vast_train.csv",
        "valid_file": "data/raw/vast/vast_dev.csv",
        "test_file": "data/raw/vast/vast_test.csv"
    },
    "ghosh": {
        "train_file": "data/raw/ghosh/train.txt",
        "test_file": "data/raw/ghosh/test.txt"
    },
    "iacv1": {
        "train_file": "data/raw/iacv1/train_iacv1.csv",
        "test_file": "data/raw/iacv1/test_iacv1.csv"
    },
    "iacv2": {
        "train_file": "data/raw/iacv2/train_iacv2.csv",
        "test_file": "data/raw/iacv2/test_iacv2.csv"
    },
    "semeval2018_t3_taska": {
        "train_file": "data/raw/sem18_t3/train/SemEval2018-T3-train-taskA_emoji.txt",
        "test_file": "data/raw/sem18_t3/goldtest_TaskA/SemEval2018-T3_gold_test_taskA_emoji.txt"
    },
    "covid19": {
        "train_file": "data/raw/COVID-19/covid19.csv",
        "test_file": "data/raw/COVID-19/covid19.csv"
    },
}


def get_training_item(data_source, user_prompt, ability, ground_truth, index, split):
    return {
        "data_source": data_source,
        "prompt": [
            {
                "content": user_prompt,
                "role": "user"
            }
        ],
        "ability": ability,
        "reward_model": {
            "ground_truth": ground_truth,
            "style": "rule"
        },
        "extra_info": {
            "index": index,
            "split": split
        }
    }


def _process_iemocap_dataset(filepath, split='train'):
    """Core implementation for processing the IEMOCAP dataset: accepts a file path, reads and iterates internally, and sets split directly."""
    dataset = []
    iemocap_dataset = extract_iemocap_training_units(filepath)
    # Get the template according to the global setting
    template = get_template("IEMOCAP_PROMPT_TEMPLATE")
    
    for item_index, item in enumerate(iemocap_dataset):
        conversation = ""
        for utterance_num_id, speaker, content in zip(item['conversation']['num_id'], item['conversation']['speaker'], item['conversation']['content']):
            conversation += f"Utterance {utterance_num_id} | {speaker} | {content}\n"
        # If using an ICL template, pass an empty examples list
        render_kwargs = {
            "conversation": conversation.strip(),
            "utterance_num_id": item['num_id'],
            "utterance_content": item['content']
        }
        if _current_template_type == "icl":
            render_kwargs["examples"] = []  # Examples are empty in training data
        user_prompt = template.render(**render_kwargs)
        ability = 'emotion'
        ground_truth = item['emotion']
        construct_item = get_training_item(
            data_source='iemocap',
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index+1,
            split=split
        )
        dataset.append(construct_item)
    return dataset


def process_iemocap_dataset(context_window_size=-1):
    """Process the IEMOCAP dataset: split validation data from the training set, then process each split separately."""
    # IEMOCAP has no valid_file, so split validation data from train
    train_filepath = dataset_path_mapping['iemocap']['train_file']
    train_raw = extract_iemocap_training_units(train_filepath, context_window_size=context_window_size)
    train_raw_list, valid_raw_list = _split_raw_dataset(train_raw, test_ratio=0.2, seed=42)
    train_dataset = _process_iemocap_dataset_from_units(train_raw_list, split='train')
    valid_dataset = _process_iemocap_dataset_from_units(valid_raw_list, split='valid')
    return train_dataset, valid_dataset


def _process_iemocap_dataset_from_units(iemocap_units, split='train'):
    """Process the dataset from an IEMOCAP units list."""
    dataset = []
    for item_index, item in enumerate(iemocap_units):
        conversation = ""
        for utterance_num_id, speaker, content in zip(item['conversation']['num_id'], item['conversation']['speaker'], item['conversation']['content']):
            conversation += f"Utterance {utterance_num_id} | {speaker} | {content}\n"
        user_prompt = IEMOCAP_PROMPT_TEMPLATE.render(conversation=conversation.strip(), utterance_num_id=item['num_id'], utterance_content=item['content'])
        ability = 'emotion'
        ground_truth = item['emotion']
        construct_item = get_training_item(
            data_source='iemocap',
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index+1,
            split=split
        )
        dataset.append(construct_item)
    return dataset


def process_iemocap_trainset():
    """Process the IEMOCAP training set by loading directly from the training file."""
    train_dataset, _ = process_iemocap_dataset()
    return train_dataset


def process_iemocap_valset():
    """Process the IEMOCAP validation set by loading directly from the validation file."""
    _, valid_dataset = process_iemocap_dataset()
    return valid_dataset


def _process_meld_dataset(filepath, split='train', context_window_size=-1):
    """Core implementation for processing the MELD dataset: accepts a file path, reads and iterates internally, and sets split directly."""
    dataset = []
    meld_dataset = extract_meld_training_units(filepath, context_window_size=context_window_size)
    for item_index, item in enumerate(meld_dataset):
        conversation = ""
        for utterance_num_id, speaker, content in zip(item['conversation']['num_id'], item['conversation']['speaker'], item['conversation']['content']):
            conversation += f"Utterance {utterance_num_id} | {speaker} | {content}\n"
        user_prompt = MELD_PROMPT_TEMPLATE.render(conversation=conversation.strip(), utterance_num_id=item['num_id'], utterance_content=item['content'])
        ability = 'emotion'
        ground_truth = item['emotion']
        construct_item = get_training_item(
            data_source='meld',
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index+1,
            split=split
        )
        dataset.append(construct_item)
    return dataset


def process_meld_dataset(context_window_size=-1):
    """Process the MELD dataset and return both training and validation sets."""
    train_filepath = dataset_path_mapping['meld']['train_file']
    valid_filepath = dataset_path_mapping['meld']['valid_file']
    train_dataset = _process_meld_dataset(train_filepath, split='train', context_window_size=context_window_size)
    valid_dataset = _process_meld_dataset(valid_filepath, split='valid', context_window_size=context_window_size)
    return train_dataset, valid_dataset


def process_meld_trainset():
    """Process the MELD training set by loading directly from the training file."""
    train_dataset, _ = process_meld_dataset()
    return train_dataset


def process_meld_valset():
    """Process the MELD validation set by loading directly from the validation file."""
    _, valid_dataset = process_meld_dataset()
    return valid_dataset


def _process_mteb_emotion_dataset(filepath, split='train'):
    """Core implementation for processing the MTEB Emotion dataset: accepts a file path, reads JSONL and iterates internally, and sets split directly."""
    dataset = []
    if not os.path.exists(filepath):
        return dataset
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for item_index, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            text = item.get('text', '')
            label_text = item.get('label_text', '')
            # Convert labels to uppercase for normalization
            label_text = label_text.upper()
            user_prompt = MTEB_EMOTION_PROMPT_TEMPLATE.render(text=text)
            ability = 'emotion'
            ground_truth = label_text
            construct_item = get_training_item(
                data_source='mteb_emotion',
                user_prompt=user_prompt,
                ability=ability,
                ground_truth=ground_truth,
                index=item_index+1,
                split=split
            )
            dataset.append(construct_item)
    return dataset


def process_mteb_emotion_dataset():
    """Process the MTEB Emotion dataset and return both training and validation sets."""
    train_filepath = dataset_path_mapping['mteb_emotion']['train_file']
    valid_filepath = dataset_path_mapping['mteb_emotion']['valid_file']
    train_dataset = _process_mteb_emotion_dataset(train_filepath, split='train')
    valid_dataset = _process_mteb_emotion_dataset(valid_filepath, split='valid')
    return train_dataset, valid_dataset


def process_mteb_emotion_trainset():
    """Process the MTEB Emotion training set by loading directly from the training file."""
    train_dataset, _ = process_mteb_emotion_dataset()
    return train_dataset


def process_mteb_emotion_valset():
    """Process the MTEB Emotion validation set by loading directly from the validation file."""
    _, valid_dataset = process_mteb_emotion_dataset()
    return valid_dataset


def _process_goemotions_dataset(filepath, split='train'):
    """Core implementation for processing the GoEmotions dataset: accepts a file path, reads JSONL and iterates internally, and sets split directly."""
    dataset = []
    if not os.path.exists(filepath):
        return dataset
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for item_index, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            text = item.get('text', '')
            label_text = item.get('label_text', 'NEUTRAL')
            # Ensure labels are uppercase
            label_text = label_text.upper()
            user_prompt = GOEMOTIONS_PROMPT_TEMPLATE.render(text=text)
            ability = 'emotion'
            ground_truth = label_text
            construct_item = get_training_item(
                data_source='goemotions',
                user_prompt=user_prompt,
                ability=ability,
                ground_truth=ground_truth,
                index=item_index+1,
                split=split
            )
            dataset.append(construct_item)
    return dataset


def process_goemotions_dataset():
    """Process the GoEmotions dataset and return both training and validation sets."""
    train_filepath = dataset_path_mapping['goemotions']['train_file']
    valid_filepath = dataset_path_mapping['goemotions']['valid_file']
    train_dataset = _process_goemotions_dataset(train_filepath, split='train')
    valid_dataset = _process_goemotions_dataset(valid_filepath, split='valid')
    return train_dataset, valid_dataset


def process_goemotions_trainset():
    """Process the GoEmotions training set by loading directly from the training file."""
    train_dataset, _ = process_goemotions_dataset()
    return train_dataset


def process_goemotions_valset():
    """Process the GoEmotions validation set by loading directly from the validation file."""
    _, valid_dataset = process_goemotions_dataset()
    return valid_dataset


def _process_lap_dataset(filepath, split='train'):
    """Core implementation for processing the LAP dataset: accepts a file path, reads JSON and iterates internally, and sets split directly."""
    dataset = []
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        lap_dataset = json.load(f)
    for item_index, item in enumerate(lap_dataset):
        user_prompt = LAP_PROMPT_TEMPLATE.render(review=item['sentence'])
        ability = 'aspect'
        formatted_aspects = _format_absa_ground_truth(item.get('aspects'))
        ground_truth = json.dumps(formatted_aspects, ensure_ascii=False)
        construct_item = get_training_item(
            data_source='lap',
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index+1,
            split=split
        )
        dataset.append(construct_item)
    return dataset


def process_lap_dataset():
    """Process the LAP dataset and return both training and validation sets."""
    train_filepath = dataset_path_mapping['lap']['train_file']
    valid_filepath = dataset_path_mapping['lap']['valid_file']
    train_dataset = _process_lap_dataset(train_filepath, split='train')
    valid_dataset = _process_lap_dataset(valid_filepath, split='valid')
    return train_dataset, valid_dataset


def process_lap_trainset():
    """Process the LAP training set by loading directly from the training file."""
    train_dataset, _ = process_lap_dataset()
    return train_dataset


def process_lap_valset():
    """Process the LAP validation set by loading directly from the validation file."""
    _, valid_dataset = process_lap_dataset()
    return valid_dataset


def _format_absa_ground_truth(aspects):
    """Convert ABSA annotations to [['aspect', 'SENTIMENT'], ...].
    
    Supports two input formats:
    1. List of dicts: [{'target': 'aspect', 'polarity': 'positive'}, ...]
    2. List of lists: [['aspect', 'POSITIVE'], ...]
    """
    polarity_mapping = {
        'positive': 'POSITIVE',
        'negative': 'NEGATIVE',
        'neutral': 'NEUTRAL',
        'conflict': 'NEUTRAL',  # collapse unsupported label
    }
    formatted = []
    for aspect in aspects or []:
        # Handle list format: [['aspect', 'sentiment'], ...]
        if isinstance(aspect, list) and len(aspect) >= 2:
            target = str(aspect[0]).strip() if aspect[0] else ''
            polarity_str = str(aspect[1]).strip().upper() if aspect[1] else ''
            # Use standard format directly; otherwise map it
            if polarity_str in ['POSITIVE', 'NEGATIVE', 'NEUTRAL']:
                polarity = polarity_str
            else:
                polarity = polarity_mapping.get(polarity_str.lower(), 'NEUTRAL')
        # Handle dict format: {'target': 'aspect', 'polarity': 'positive'}
        elif isinstance(aspect, dict):
            target = aspect.get('target', '').strip()
            polarity = polarity_mapping.get(aspect.get('polarity', '').lower(), 'NEUTRAL')
        else:
            continue
        
        if not target or not polarity:
            continue
        formatted.append([target, polarity])
    return formatted


    
def _process_res16_dataset(filepath, split='train'):
    """Core implementation for processing the RES16 dataset: accepts a file path, reads JSON and iterates internally, and sets split directly."""
    dataset = []
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        res16_dataset = json.load(f)
    for item_index, item in enumerate(res16_dataset):
        user_prompt = RES_PROMPT_TEMPLATE.render(review=item['sentence'])
        ability = 'aspect'
        formatted_aspects = _format_absa_ground_truth(item.get('aspects'))
        ground_truth = json.dumps(formatted_aspects, ensure_ascii=False)
        construct_item = get_training_item(
            data_source='res16',
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index+1,
            split=split
        )
        dataset.append(construct_item)
    return dataset


def process_res16_dataset():
    """Process the RES16 dataset and return both training and validation sets."""
    train_filepath = dataset_path_mapping['res16']['train_file']
    valid_filepath = dataset_path_mapping['res16']['valid_file']
    train_dataset = _process_res16_dataset(train_filepath, split='train')
    valid_dataset = _process_res16_dataset(valid_filepath, split='valid')
    return train_dataset, valid_dataset


def process_res16_trainset():
    """Process the RES16 training set by loading directly from the training file."""
    train_dataset, _ = process_res16_dataset()
    return train_dataset


def process_res16_valset():
    """Process the RES16 validation set by loading directly from the validation file."""
    _, valid_dataset = process_res16_dataset()
    return valid_dataset


def _process_res14_dataset(filepath, split='train'):
    """Core implementation for processing the RES14 dataset: accepts a file path, reads JSON and iterates internally, and sets split directly."""
    dataset = []
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        res14_dataset = json.load(f)
    for item_index, item in enumerate(res14_dataset):
        user_prompt = RES_PROMPT_TEMPLATE.render(review=item['sentence'])
        ability = 'aspect'
        formatted_aspects = _format_absa_ground_truth(item.get('aspects'))
        ground_truth = json.dumps(formatted_aspects, ensure_ascii=False)
        construct_item = get_training_item(
            data_source='res14',
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index+1,
            split=split
        )
        dataset.append(construct_item)
    return dataset


def process_res14_dataset():
    """Process the RES14 dataset and return both training and validation sets."""
    train_filepath = dataset_path_mapping['res14']['train_file']
    valid_filepath = dataset_path_mapping['res14']['valid_file']
    train_dataset = _process_res14_dataset(train_filepath, split='train')
    valid_dataset = _process_res14_dataset(valid_filepath, split='valid')
    return train_dataset, valid_dataset


def process_res14_trainset():
    """Process the RES14 training set by loading directly from the training file."""
    train_dataset, _ = process_res14_dataset()
    return train_dataset


def process_res14_valset():
    """Process the RES14 validation set by loading directly from the validation file."""
    _, valid_dataset = process_res14_dataset()
    return valid_dataset


def _process_res15_dataset(filepath, split='train'):
    """Core implementation for processing the RES15 dataset: accepts a file path, reads JSON and iterates internally, and sets split directly."""
    dataset = []
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        res15_dataset = json.load(f)
    for item_index, item in enumerate(res15_dataset):
        user_prompt = RES_PROMPT_TEMPLATE.render(review=item['sentence'])
        ability = 'aspect'
        formatted_aspects = _format_absa_ground_truth(item.get('aspects'))
        ground_truth = json.dumps(formatted_aspects, ensure_ascii=False)
        construct_item = get_training_item(
            data_source='res15',
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index+1,
            split=split
        )
        dataset.append(construct_item)
    return dataset


def process_res15_dataset():
    """Process the RES15 dataset and return both training and validation sets."""
    train_filepath = dataset_path_mapping['res15']['train_file']
    valid_filepath = dataset_path_mapping['res15']['valid_file']
    train_dataset = _process_res15_dataset(train_filepath, split='train')
    valid_dataset = _process_res15_dataset(valid_filepath, split='valid')
    return train_dataset, valid_dataset


def process_res15_trainset():
    """Process the RES15 training set by loading directly from the training file."""
    train_dataset, _ = process_res15_dataset()
    return train_dataset


def process_res15_valset():
    """Process the RES15 validation set by loading directly from the validation file."""
    _, valid_dataset = process_res15_dataset()
    return valid_dataset


def _process_p_stance_row(row, index, split):
    """Core implementation for processing a single P-Stance row without file I/O."""
    tweet = row.get('Tweet', '').strip()
    target = row.get('Target', '').strip()
    stance = row.get('Stance', '').strip().upper()

    if not tweet or not target or not stance:
        return None  # Skip malformed rows

    user_prompt = PSTANCE_PROMPT_TEMPLATE.render(tweet=tweet, target=target)
    ability = 'stance'
    ground_truth = stance
    return get_training_item(
        data_source='pstance',
        user_prompt=user_prompt,
        ability=ability,
        ground_truth=ground_truth,
        index=index,
        split=split
    )


def _process_p_stance_dataset(pattern, split='train'):
    """Core implementation for processing the P-Stance dataset: load data from files matching the given pattern and set split directly."""
    dataset = []
    # Extract the glob pattern (file name portion) from the full path
    pattern_path = Path(pattern)
    pstance_dir = pattern_path.parent
    glob_pattern = pattern_path.name  # Extract the file name portion, e.g. "raw_train_*.csv"
    csv_files = sorted(pstance_dir.glob(glob_pattern))

    index = 1
    for csv_file in csv_files:
        with csv_file.open('r', encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                item = _process_p_stance_row(row, index, split)
                if item is not None:
                    dataset.append(item)
                    index += 1
    return dataset


def process_p_stance_dataset():
    """Process the P-Stance dataset and return both training and validation sets."""
    train_pattern = dataset_path_mapping['pstance']['train_pattern']
    valid_pattern = dataset_path_mapping['pstance']['valid_pattern']
    train_dataset = _process_p_stance_dataset(train_pattern, split='train')
    valid_dataset = _process_p_stance_dataset(valid_pattern, split='valid')
    return train_dataset, valid_dataset


def process_p_stance_trainset():
    """Process the P-Stance training set by loading directly from the training file."""
    train_dataset, _ = process_p_stance_dataset()
    return train_dataset


def process_p_stance_valset():
    """Process the P-Stance validation set by loading directly from the validation file."""
    _, valid_dataset = process_p_stance_dataset()
    return valid_dataset

def _process_covid19_row(row, index, split):
    """Core implementation for processing a single COVID-19 row without file I/O."""
    tweet = row.get('tweet_text', '').strip()
    target = row.get('target', '').strip()
    label = row.get('label', '').strip().upper()

    if not tweet or not target or not label:
        return None  # Skip malformed rows

    user_prompt = COVID19_PROMPT_TEMPLATE.render(tweet=tweet, target=target)
    ability = 'stance'
    ground_truth = label
    return get_training_item(
        data_source='covid19',
        user_prompt=user_prompt,
        ability=ability,
        ground_truth=ground_truth,
        index=index,
        split=split
    )


def _process_covid19_dataset(filepath, split='train'):
    """Core implementation for processing the COVID-19 dataset: accepts a file path, reads CSV and iterates internally, and sets split directly."""
    dataset = []
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_filepath = os.path.join(project_root, filepath)
    
    if not os.path.exists(full_filepath):
        print(f"Warning: COVID-19 {split} file not found: {full_filepath}")
        return dataset
    
    with open(full_filepath, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        index = 1
        for row in reader:
            item = _process_covid19_row(row, index, split)
            if item is not None:
                dataset.append(item)
                index += 1
    return dataset


def process_covid19_dataset():
    """Process the COVID-19 dataset: split validation data from the training set, then process each split separately."""
    # COVID-19 has no valid_file, so split validation data from train
    train_filepath = dataset_path_mapping['covid19']['train_file']
    # Read all raw data first
    train_raw = []
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), train_filepath), 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            train_raw.append(row)
    
    # Split data
    train_raw_list, valid_raw_list = _split_raw_dataset(train_raw, test_ratio=0.2, seed=42)
    
    # Process the training and validation sets separately
    train_dataset = []
    for item_index, row in enumerate(train_raw_list):
        item = _process_covid19_row(row, item_index + 1, split='train')
        if item is not None:
            train_dataset.append(item)
    
    valid_dataset = []
    for item_index, row in enumerate(valid_raw_list):
        item = _process_covid19_row(row, item_index + 1, split='valid')
        if item is not None:
            valid_dataset.append(item)
    
    return train_dataset, valid_dataset


def process_covid19_trainset():
    """Process the COVID-19 training set: load from train, split, and return the training portion."""
    train_dataset, _ = process_covid19_dataset()
    return train_dataset


def process_covid19_valset():
    """Process the COVID-19 validation set: load from train, split, and return the validation portion."""
    _, valid_dataset = process_covid19_dataset()
    return valid_dataset


# SemEval 2016 Task 6 Stance Detection

def clean_sem16_t6_tweet(tweet):
    """Clean identifiers at the end of a SemEval 2016 Task 6 tweet.
    
    Remove the trailing #SemST tag from the tweet. This dataset identifier should not be part of the actual content.
    
    Args:
        tweet: Raw tweet text.
    
    Returns:
        str: Cleaned tweet text.
    """
    if not tweet:
        return tweet
    # Remove the trailing #SemST tag, allowing preceding whitespace
    tweet = re.sub(r'\s*#SemST\s*$', '', tweet, flags=re.IGNORECASE)
    return tweet.strip()


def _clean_sem16_t6_tweet(tweet):
    """Internal cleanup function that calls the public function."""
    return clean_sem16_t6_tweet(tweet)


def _process_sem16_t6_dataset_from_rows(sem16_t6_rows, split='train'):
    """Process the dataset from a SemEval 2016 Task 6 rows list."""
    dataset = []
    for item_index, row in enumerate(sem16_t6_rows):
        tweet = _clean_sem16_t6_tweet(row.get('Tweet', '').strip())
        target = row.get('Target', '').strip()
        stance = row.get('Stance', '').strip().upper()
        user_prompt = SEM16_T6_PROMPT_TEMPLATE.render(tweet=tweet, target=target)
        ability = 'stance'
        ground_truth = stance
        construct_item = get_training_item(
            data_source='semeval16_t6',
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index+1,
            split=split
        )
        dataset.append(construct_item)
    return dataset

def process_sem16_t6_dataset():
    """Process the SemEval 2016 Task 6 dataset: split validation data from the training set, then process each split separately."""
    # sem16-t6 has no valid_file, so split validation data from train
    train_filepath = dataset_path_mapping['semeval16_t6']['train_file']
    # Read all raw data first, filtering out invalid rows
    train_raw = []
    with open(train_filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            # Clean identifiers at the end of the tweet
            tweet = _clean_sem16_t6_tweet(row.get('Tweet', '').strip())
            target = row.get('Target', '').strip()
            stance = row.get('Stance', '').strip().upper()
            if tweet and target and stance and stance != 'UNKNOWN':
                # Update the row tweet with the cleaned version
                row['Tweet'] = tweet
                train_raw.append(row)
    
    # Split data
    train_raw_list, valid_raw_list = _split_raw_dataset(train_raw, test_ratio=0.2, seed=42)
    
    # Process the training and validation sets separately
    train_dataset = _process_sem16_t6_dataset_from_rows(train_raw_list, split='train')
    valid_dataset = _process_sem16_t6_dataset_from_rows(valid_raw_list, split='valid')
    return train_dataset, valid_dataset


def process_sem16_t6_trainset():
    """Process the SemEval 2016 Task 6 training set by loading directly from the training file."""
    train_dataset, _ = process_sem16_t6_dataset()
    return train_dataset


def process_sem16_t6_valset():
    """Process the SemEval 2016 Task 6 validation set by loading directly from the validation file."""
    _, valid_dataset = process_sem16_t6_dataset()
    return valid_dataset


# VAST Stance Detection

def _process_vast_dataset_from_rows(vast_rows, split='train'):
    """Process the dataset from a VAST rows list."""
    dataset = []
    label_mapping = {0: 'AGAINST', 1: 'FAVOR', 2: 'NEUTRAL'}
    
    for item_index, row in enumerate(vast_rows):
        text = row.get('text_s', '').strip()
        topic = row.get('topic_str', '').strip()
        label = row.get('label', '')
        
        # Skip invalid data
        if not text or not topic or label == '':
            continue
        
        # Convert label to string
        try:
            label_int = int(label)
            ground_truth = label_mapping.get(label_int, 'NEUTRAL')
        except (ValueError, TypeError):
            continue
        
        user_prompt = VAST_PROMPT_TEMPLATE.render(text=text, topic=topic)
        ability = 'stance'
        construct_item = get_training_item(
            data_source='vast',
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index+1,
            split=split
        )
        dataset.append(construct_item)
    return dataset


def process_vast_dataset():
    """Process the VAST dataset and return both training and validation sets."""
    train_filepath = dataset_path_mapping['vast']['train_file']
    valid_filepath = dataset_path_mapping['vast']['valid_file']
    
    # Read the training set
    train_raw = []
    with open(train_filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            train_raw.append(row)
    
    # Read the validation set
    valid_raw = []
    with open(valid_filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            valid_raw.append(row)
    
    # Process the training and validation sets separately
    train_dataset = _process_vast_dataset_from_rows(train_raw, split='train')
    valid_dataset = _process_vast_dataset_from_rows(valid_raw, split='valid')
    return train_dataset, valid_dataset


def process_vast_trainset():
    """Process the VAST training set by loading directly from the training file."""
    train_dataset, _ = process_vast_dataset()
    return train_dataset


def process_vast_valset():
    """Process the VAST validation set by loading directly from the validation file."""
    _, valid_dataset = process_vast_dataset()
    return valid_dataset


def extract_ghosh_training_units(filepath):
    """Extract raw training units from the Ghosh dataset without generating prompts.
    
    Ghosh dataset format:
    - Text file, one row per line: TrainSen\tlabel\ttext content
    - Labels: 0=NOT_SARCASM, 1=SARCASM
    
    Returns:
        list: Raw data unit list, where each unit contains {'text': str, 'label': int}.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_filepath = os.path.join(project_root, filepath)
    
    if not os.path.exists(full_filepath):
        print(f"Warning: Ghosh file not found: {full_filepath}")
        return []
    
    training_units = []
    with open(full_filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Parse format: TrainSen\tlabel\ttext content
            parts = line.split('\t', 2)
            if len(parts) < 3:
                continue
            
            label_str = parts[1].strip()
            text = parts[2].strip()
            
            if not text:
                continue
            
            # Remove sarcasm-related tags at the end of text, such as #sarcasm, #Sarcasm, and #SARCASM
            # Match the trailing #sarcasm tag, allowing preceding whitespace
            text = re.sub(r'\s+#\s*sarcas[mt]?\w*\s*$', '', text, flags=re.IGNORECASE)
            # Trim trailing whitespace
            text = text.rstrip()
            
            if not text:
                continue
            
            try:
                label = int(label_str)
                training_units.append({
                    'text': text,
                    'label': label
                })
            except ValueError:
                continue
    
    return training_units


def _process_ghosh_dataset_from_units(ghosh_units, split='train'):
    """Process the dataset from a Ghosh units list."""
    dataset = []
    for item_index, item in enumerate(ghosh_units):
        text = item['text']
        label = item['label']
        
        # Map labels: 0=NOT_SARCASM, 1=SARCASM
        ground_truth = 'SARCASM' if label == 1 else 'NOT_SARCASM'
        
        # Generate the prompt with the template
        user_prompt = GHOSH_PROMPT_TEMPLATE.render(text=text)
        ability = 'sarcasm'
        
        construct_item = get_training_item(
            data_source='ghosh',
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index+1,
            split=split
        )
        dataset.append(construct_item)
    
    return dataset


def process_ghosh_dataset():
    """Process the Ghosh dataset: split validation data from the training set, then process each split separately."""
    # The Ghosh dataset only has train and test, so split valid from train
    train_filepath = dataset_path_mapping['ghosh']['train_file']
    
    # Extract raw training units first without generating prompts
    train_raw = extract_ghosh_training_units(train_filepath)
    # Split validation data from the training set
    train_raw_list, valid_raw_list = _split_raw_dataset(train_raw, test_ratio=0.2, seed=42)
    # Process the training and validation sets separately
    train_dataset = _process_ghosh_dataset_from_units(train_raw_list, split='train')
    valid_dataset = _process_ghosh_dataset_from_units(valid_raw_list, split='valid')
    
    return train_dataset, valid_dataset


def process_ghosh_trainset():
    """Process the Ghosh training set: load from train, split, and return the training portion."""
    train_dataset, _ = process_ghosh_dataset()
    return train_dataset


def process_ghosh_valset():
    """Process the Ghosh validation set: load from train, split, and return the validation portion."""
    _, valid_dataset = process_ghosh_dataset()
    return valid_dataset


def extract_iacv1_training_units(filepath):
    """Extract raw training units from the IACv1 dataset without generating prompts.
    
    IACv1 dataset format:
    - CSV file with Text and Label columns
    - Labels: 0=NOT_SARCASM, 1=SARCASM
    
    Returns:
        list: Raw data unit list, where each unit contains {'text': str, 'label': int}.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_filepath = os.path.join(project_root, filepath)
    
    if not os.path.exists(full_filepath):
        print(f"Warning: IACv1 file not found: {full_filepath}")
        return []
    
    training_units = []
    with open(full_filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row.get('Text', '').strip()
            label_str = row.get('Label', '').strip()
            
            if not text:
                continue
            
            try:
                label = int(label_str)
                training_units.append({
                    'text': text,
                    'label': label
                })
            except ValueError:
                continue
    
    return training_units


def _process_iacv1_dataset_from_units(iacv1_units, split='train'):
    """Process the dataset from an IACv1 units list."""
    dataset = []
    # Get the template, choosing base or icl according to the current template type
    template = get_template("IACV1_PROMPT_TEMPLATE")
    
    for item_index, item in enumerate(iacv1_units):
        text = item['text']
        label = item['label']
        
        # Map labels: 0=NOT_SARCASM, 1=SARCASM
        ground_truth = 'SARCASM' if label == 1 else 'NOT_SARCASM'
        
        # Generate the prompt with the template
        user_prompt = template.render(text=text)
        ability = 'sarcasm'
        
        construct_item = get_training_item(
            data_source='iacv1',
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index+1,
            split=split
        )
        dataset.append(construct_item)
    
    return dataset


def process_iacv1_dataset():
    """Process the IACv1 dataset: split validation data from the training set, then process each split separately."""
    train_filepath = dataset_path_mapping['iacv1']['train_file']
    
    # Extract raw training units first without generating prompts
    train_raw = extract_iacv1_training_units(train_filepath)
    # Split validation data from the training set
    train_raw_list, valid_raw_list = _split_raw_dataset(train_raw, test_ratio=0.2, seed=42)
    # Process the training and validation sets separately
    train_dataset = _process_iacv1_dataset_from_units(train_raw_list, split='train')
    valid_dataset = _process_iacv1_dataset_from_units(valid_raw_list, split='valid')
    
    return train_dataset, valid_dataset


def process_iacv1_trainset():
    """Process the IACv1 training set: load from train, split, and return the training portion."""
    train_dataset, _ = process_iacv1_dataset()
    return train_dataset


def process_iacv1_valset():
    """Process the IACv1 validation set: load from train, split, and return the validation portion."""
    _, valid_dataset = process_iacv1_dataset()
    return valid_dataset


def extract_iacv2_training_units(filepath):
    """Extract raw training units from the IACv2 dataset without generating prompts.
    
    IACv2 dataset format:
    - CSV file with Text and Label columns
    - Labels: 0=NOT_SARCASM, 1=SARCASM
    
    Returns:
        list: Raw data unit list, where each unit contains {'text': str, 'label': int}.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_filepath = os.path.join(project_root, filepath)
    
    if not os.path.exists(full_filepath):
        print(f"Warning: IACv2 file not found: {full_filepath}")
        return []
    
    training_units = []
    with open(full_filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row.get('Text', '').strip()
            label_str = row.get('Label', '').strip()
            
            if not text:
                continue
            
            try:
                label = int(label_str)
                training_units.append({
                    'text': text,
                    'label': label
                })
            except ValueError:
                continue
    
    return training_units


def _process_iacv2_dataset_from_units(iacv2_units, split='train'):
    """Process the dataset from an IACv2 units list."""
    dataset = []
    # Get the template, choosing base or icl according to the current template type
    template = get_template("IACV2_PROMPT_TEMPLATE")
    
    for item_index, item in enumerate(iacv2_units):
        text = item['text']
        label = item['label']
        
        # Map labels: 0=NOT_SARCASM, 1=SARCASM
        ground_truth = 'SARCASM' if label == 1 else 'NOT_SARCASM'
        
        # Generate the prompt with the template
        user_prompt = template.render(text=text)
        ability = 'sarcasm'
        
        construct_item = get_training_item(
            data_source='iacv2',
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index+1,
            split=split
        )
        dataset.append(construct_item)
    
    return dataset


def process_iacv2_dataset():
    """Process the IACv2 dataset: split validation data from the training set, then process each split separately."""
    train_filepath = dataset_path_mapping['iacv2']['train_file']
    
    # Extract raw training units first without generating prompts
    train_raw = extract_iacv2_training_units(train_filepath)
    # Split validation data from the training set
    train_raw_list, valid_raw_list = _split_raw_dataset(train_raw, test_ratio=0.2, seed=42)
    # Process the training and validation sets separately
    train_dataset = _process_iacv2_dataset_from_units(train_raw_list, split='train')
    valid_dataset = _process_iacv2_dataset_from_units(valid_raw_list, split='valid')
    
    return train_dataset, valid_dataset


def process_iacv2_trainset():
    """Process the IACv2 training set: load from train, split, and return the training portion."""
    train_dataset, _ = process_iacv2_dataset()
    return train_dataset


def process_iacv2_valset():
    """Process the IACv2 validation set: load from train, split, and return the validation portion."""
    _, valid_dataset = process_iacv2_dataset()
    return valid_dataset


# ==================== SemEval 2018 Task 3: Irony Detection ====================

def extract_semeval2018_t3_taska_training_units(filepath):
    """Extract raw training units from SemEval2018-Task3 Task A without generating prompts.
    
    Task A data format:
    - Text file, one row per line: Tweet index\tLabel\tTweet text
    - Labels: 0=NOT_IRONIC, 1=IRONIC
    
    Returns:
        list: Raw data unit list, where each unit contains {'text': str, 'label': int}.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_filepath = os.path.join(project_root, filepath)
    
    if not os.path.exists(full_filepath):
        print(f"Warning: SemEval2018-Task3 Task A file not found: {full_filepath}")
        return []
    
    training_units = []
    with open(full_filepath, 'r', encoding='utf-8') as f:
        # Skip the header
        next(f, None)
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Parse format: Tweet index\tLabel\tTweet text
            parts = line.split('\t', 2)
            if len(parts) < 3:
                continue
            
            label_str = parts[1].strip()
            text = parts[2].strip()
            
            if not text:
                continue
            
            try:
                label = int(label_str)
                if label not in [0, 1]:
                    continue
                training_units.append({
                    'text': text,
                    'label': label
                })
            except ValueError:
                continue
    
    return training_units


def _process_semeval2018_t3_taska_dataset_from_units(units, split='train'):
    """Process the dataset from a SemEval2018-Task3 Task A units list."""
    dataset = []
    for item_index, item in enumerate(units):
        text = item['text']
        label = item['label']
        
        # Map labels: 0=NOT_IRONIC, 1=IRONIC
        ground_truth = 'IRONIC' if label == 1 else 'NOT_IRONIC'
        
        # Generate the prompt with the template
        user_prompt = SEMEVAL2018_T3_TASKA_PROMPT_TEMPLATE.render(text=text)
        ability = 'sarcasm'
        
        construct_item = get_training_item(
            data_source='semeval2018_t3_taska',
            user_prompt=user_prompt,
            ability=ability,
            ground_truth=ground_truth,
            index=item_index+1,
            split=split
        )
        dataset.append(construct_item)
    
    return dataset


def process_semeval2018_t3_taska_dataset():
    """Process the SemEval2018-Task3 Task A dataset: split validation data from the training set, then process each split separately."""
    train_filepath = dataset_path_mapping['semeval2018_t3_taska']['train_file']
    
    # Extract raw training units first without generating prompts
    train_raw = extract_semeval2018_t3_taska_training_units(train_filepath)
    # Split validation data from the training set
    train_raw_list, valid_raw_list = _split_raw_dataset(train_raw, test_ratio=0.2, seed=42)
    # Process the training and validation sets separately
    train_dataset = _process_semeval2018_t3_taska_dataset_from_units(train_raw_list, split='train')
    valid_dataset = _process_semeval2018_t3_taska_dataset_from_units(valid_raw_list, split='valid')
    
    return train_dataset, valid_dataset


def process_semeval2018_t3_taska_trainset():
    """Process the SemEval2018-Task3 Task A training set: load from train, split, and return the training portion."""
    train_dataset, _ = process_semeval2018_t3_taska_dataset()
    return train_dataset


def process_semeval2018_t3_taska_valset():
    """Process the SemEval2018-Task3 Task A validation set: load from train, split, and return the validation portion."""
    _, valid_dataset = process_semeval2018_t3_taska_dataset()
    return valid_dataset


def _print_dataset_example(name, dataset, k=1):
    """
    Write several dataset examples to JSON files under data/ours/demo, overwriting existing files.
    Each data source corresponds to one JSON file, for example: data/processed/demo/iemocap.json.
    """
    save_dir = Path("data/processed/demo")
    save_dir.mkdir(parents=True, exist_ok=True)

    # Normalize the file name: lowercase, with spaces and hyphens converted to underscores
    file_stem = name.lower().replace(" ", "_").replace("-", "_")
    save_path = save_dir / f"{file_stem}.json"

    examples = list(dataset[:k])
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2)
    print(json.dumps(examples, ensure_ascii=False, indent=2))
    print(f"[INFO] Wrote {len(examples)} examples from {name} to {save_path}")


if __name__ == "__main__":
    demo_specs = [
        ("IEMOCAP", process_iemocap_trainset),
        ("MELD", process_meld_trainset),
        ("MTEB Emotion", process_mteb_emotion_trainset),
        ("GoEmotions", process_goemotions_trainset),
        ("LAP", process_lap_trainset),
        ("RES14", process_res14_trainset),
        ("RES15", process_res15_trainset),
        ("RES16", process_res16_trainset),
        ("P-Stance", process_p_stance_trainset),
        ("SemEval2016-Task6", process_sem16_t6_trainset),
        ("VAST", process_vast_trainset),
        ("COVID-19", process_covid19_trainset),
        ("Ghosh", process_ghosh_trainset),
        ("SemEval2018-Task3-TaskA", process_semeval2018_t3_taska_trainset),
        ("IACv1", process_iacv1_trainset),
        ("IACv2", process_iacv2_trainset),
    ]
    for name, loader in demo_specs:
        _print_dataset_example(name, loader()[:1000], k=1)
