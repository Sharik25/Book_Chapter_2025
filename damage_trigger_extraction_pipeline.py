# -*- coding: utf-8 -*-
"""
Damage Event Extraction and Propaganda Classification Pipeline
for Russian-Language Telegram Posts

This pipeline combines two fine-tuned BERT models to analyse Telegram posts
about the Russia–Ukraine war:

  1. **Propaganda classifier** (text classification)
     Classifies each post as PROPAGANDA or OPPOSITION.
     Model: Lolimorimorf/ranlp_2023_russian_propaganda_opposition_model

  2. **Damage event NER** (token classification, BIO scheme)
     Extracts four entity types from each post:
       - damage_trigger  — the weapon / cause of damage (e.g. "ракета")
       - effect          — the consequence (e.g. "взрыв", "жертвы")
       - region          — Russian administrative region
       - city            — city / settlement name

  3. **Geocoding + visualisation**
     Normalises extracted region names using pymorphy2 (all grammatical cases),
     geocodes them with Nominatim, and renders an interactive Plotly map and
     a density heat-map of damage events by region.

Data annotation was done in LightTag; the NER dataset is hosted on HuggingFace:
  https://huggingface.co/datasets/Lolimorimorf/dataset_ner_damage_trigger_effect_location

Published in: [Book chapter citation — see README]
"""

# ── 0. Imports ──────────────────────────────────────────────────────────────

import datetime
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import torch

from datasets import (
    Dataset, DatasetDict, Features, Sequence, Value, ClassLabel,
    load_dataset,
)
from evaluate import evaluator, load as load_metric
from geopy.geocoders import Nominatim
from seqeval.metrics import accuracy_score, classification_report, f1_score
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForTokenClassification,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertForTokenClassification,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    pipeline,
)
import evaluate
import pymorphy2
import plotly.express as px
import geopandas as gpd
from geopandas import GeoDataFrame
from shapely.geometry import Point


# ── 1. Configuration ─────────────────────────────────────────────────────────

# Base BERT model for the NER task
NER_BASE_MODEL = "DeepPavlov/bert-base-bg-cs-pl-ru-cased"

# Published NER model on HuggingFace Hub
NER_HUB_MODEL = "Lolimorimorf/damage_trigger_effect_location_final"

# Propaganda / opposition classifier
PROPAGANDA_MODEL = "Lolimorimorf/ranlp_2023_russian_propaganda_opposition_model"
PROPAGANDA_TOKENIZER = "DeepPavlov/bert-base-bg-cs-pl-ru-cased"

# HuggingFace Hub dataset identifiers
NER_DATASET_ID = "Lolimorimorf/dataset_ner_damage_trigger_effect_location"
PROPAGANDA_TEST_DATASET_ID = "Lolimorimorf/dataset_ner_propaganda_opposition_test"

# Training hyperparameters
BATCH_SIZE = 16
NUM_EPOCHS = 5
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
MAX_TOKEN_LENGTH = 510   # BERT hard limit minus 2 special tokens
TRAIN_SIZE = 0.85
VALIDATION_SIZE = 0.05   # fraction of train split

# NER label scheme (BIO)
TAG_NAMES = [
    "OUT",
    "B-damage_trigger", "I-damage_trigger",
    "B-effect",         "I-effect",
    "B-region",         "I-region",
    "B-city",           "I-city",
]
ID2LABEL = {i: t for i, t in enumerate(TAG_NAMES)}
LABEL2ID = {t: i for i, t in enumerate(TAG_NAMES)}

# Path to regions reference file (Russian region names + English translations)
REGIONS_FILE = "/content/drive/MyDrive/YOUR_PATH/regions.xlsx"

# Russian grammatical cases used for region name normalisation
GRAMMATICAL_CASES = ["nomn", "gent", "datv", "accs", "ablt", "loct",
                     "voct", "gen2", "acc2", "loc2"]

# LightTag annotation API (deprecated — kept for reference)
_LIGHTTAG_WORKSPACE = "sce-ner"
_LIGHTTAG_JOB_ID = "48262843-9ae1-496d-b776-847c94794e06"
_LIGHTTAG_DATASET = "dataset_train_locations_3"
_LIGHTTAG_SCHEMA = "damage_trigger_effect_location"


# ── 2. LightTag Data Extraction (Deprecated) ────────────────────────────────

def _get_lighttag_session(api_token: str) -> requests.Session:
    """Create an authenticated LightTag session."""
    sess = requests.Session()
    sess.headers.update({"Authorization": f"Token {api_token}"})
    return sess


def _paginate_lighttag(session: requests.Session, url: str, params: dict) -> list:
    """
    Fetch all pages from a paginated LightTag API endpoint.

    Args:
        session: Authenticated requests.Session.
        url:     Full endpoint URL.
        params:  Query parameters dict.

    Returns:
        Flat list of all result objects across all pages.
    """
    results = []
    response = session.get(url, params=params)
    data = response.json()
    results.extend(data["results"])
    while data.get("next") is not None:
        params["page"] = int(data["next"])
        response = session.get(url, params=params)
        data = response.json()
        results.extend(data["results"])
    return results


def build_annotation_dict_from_lighttag(
    annotations: list, examples: list
) -> dict:
    """
    Combine LightTag annotation metadata with full example texts.

    Args:
        annotations: List of annotation objects from LightTag API.
        examples:    List of example objects from LightTag API.

    Returns:
        Dict keyed by example_id, each value containing span annotations
        grouped by tag name plus the full text and propagandist label.
    """
    annotation_dict: dict = {}

    for ann in annotations:
        eid = ann["example_id"]
        tag = ann["tag"]
        span = {"value": ann["value"], "start": ann["start"], "end": ann["end"]}
        if eid not in annotation_dict:
            annotation_dict[eid] = {tag: [span]}
        elif tag not in annotation_dict[eid]:
            annotation_dict[eid][tag] = [span]
        else:
            annotation_dict[eid][tag].append(span)

    texts_without_annotations = []
    for ex in examples:
        eid = ex["id"]
        if eid in annotation_dict:
            annotation_dict[eid].update({
                "text": ex["content"],
                "label": ex["metadata"]["label"],
                "label_to_text": ex["metadata"]["label_to_text"],
            })
        else:
            texts_without_annotations.append(ex)

    print(f"Annotated examples: {len(annotation_dict)}")
    print(f"Unannotated texts:  {len(texts_without_annotations)}")
    return annotation_dict


# ── 3. BIO Tagging ───────────────────────────────────────────────────────────

_pre_tokenizer = Whitespace()

_TAG_NUMBER_MAP = {
    "damage_trigger": (1, 2),
    "effect":         (3, 4),
    "region":         (5, 6),
    "city":           (7, 8),
}


def _resolve_token_span(
    char_start: int, char_end: int, token_offsets: list
) -> tuple[int, int]:
    """
    Map character-level span to token-level start/end indices.

    Args:
        char_start:    Character offset where the annotation starts.
        char_end:      Character offset where the annotation ends.
        token_offsets: List of (token_string, (start_char, end_char)) tuples
                       from the Whitespace pre-tokenizer.

    Returns:
        (token_start_idx, token_end_idx) tuple.
    """
    start_idx = end_idx = 0
    for idx, (_, (s, e)) in enumerate(token_offsets):
        if char_start == s:
            start_idx = idx
        if char_end == e:
            end_idx = idx
    return start_idx, end_idx


def build_bio_dataset(annotation_dict: dict, max_text_chars: int = 2000) -> dict:
    """
    Convert annotated examples into a BIO-tagged token dataset.

    Each example is whitespace-tokenised; tokens are assigned integer tags
    according to the BIO scheme defined in TAG_NAMES.

    Args:
        annotation_dict: Output of build_annotation_dict_from_lighttag().
        max_text_chars:  Truncate texts to this length before tokenisation.

    Returns:
        Dict with keys "tokens", "tags", "texts", "labels" — each a list.
    """
    dataset: dict = {"tokens": [], "tags": [], "texts": [], "labels": []}
    errors = []

    for eid, base in annotation_dict.items():
        try:
            text = base["text"][:max_text_chars]
            token_offsets = _pre_tokenizer.pre_tokenize_str(text)

            tokens = [t for t, _ in token_offsets]
            tags = [0] * len(tokens)

            for tag_key, (b_tag, i_tag) in _TAG_NUMBER_MAP.items():
                if tag_key not in base:
                    continue
                for span in base[tag_key]:
                    start_tok, end_tok = _resolve_token_span(
                        span["start"], span["end"], token_offsets
                    )
                    for i in range(len(tags)):
                        if i == start_tok:
                            tags[i] = b_tag
                        elif start_tok < i <= end_tok:
                            tags[i] = i_tag

            dataset["tokens"].append(tokens)
            dataset["tags"].append(tags)
            dataset["texts"].append(text)
            dataset["labels"].append(base["label"])

        except Exception as exc:
            errors.append((eid, str(exc)))

    print(f"Built {len(dataset['tokens'])} examples. Errors: {len(errors)}")
    return dataset


# ── 4. Dataset Creation ──────────────────────────────────────────────────────

def create_huggingface_datasets(bio_data: dict) -> DatasetDict:
    """
    Wrap BIO data in a HuggingFace DatasetDict with train/validation/test splits.

    Split ratio: 85% train → 95% / 5% → validation; 15% test.

    Args:
        bio_data: Output of build_bio_dataset().

    Returns:
        DatasetDict with "train", "validation", "test" keys.
    """
    dataset_all = Dataset.from_dict(
        mapping=bio_data,
        features=Features({
            "tokens":  Sequence(feature=Value(dtype="string")),
            "tags":    Sequence(feature=ClassLabel(names=TAG_NAMES)),
            "texts":   Value(dtype="string"),
            "labels":  Value(dtype="int32"),
        }),
    )
    dataset_all = dataset_all.shuffle()
    train_test = dataset_all.train_test_split(train_size=TRAIN_SIZE)
    train_val = train_test["train"].train_test_split(
        train_size=1 - VALIDATION_SIZE
    )
    return DatasetDict({
        "train":      train_val["train"],
        "validation": train_val["test"],
        "test":       train_test["test"],
    })


# ── 5. Dataset Statistics ────────────────────────────────────────────────────

def plot_tag_distribution(split, split_name: str = "dataset") -> None:
    """
    Plot bar charts showing tag coverage and tag co-occurrence in a split.

    Args:
        split:      A HuggingFace Dataset split with a "tags" column.
        split_name: Label shown in chart titles.
    """
    tag_counts = {"damage_trigger": 0, "effect": 0, "region": 0, "city": 0}
    co_occurrence = {"4": 0, "3": 0, "2": 0, "1": 0}
    tag_groups = {1: "damage_trigger", 2: "damage_trigger",
                  3: "effect", 4: "effect",
                  5: "region", 6: "region",
                  7: "city", 8: "city"}

    for tag_set in split["tags"]:
        present = set()
        for tag_num in tag_set:
            if tag_num != 0:
                present.add(tag_groups[tag_num])
        for name in present:
            tag_counts[name] += 1
        count = len(present)
        if count > 0:
            co_occurrence[str(min(count, 4))] += 1

    def _bar(data: dict, title: str, xlabel: str) -> None:
        x = np.array(list(data.keys()))
        y = np.array(list(data.values()))
        plt.bar(x, y, color="orange")
        for i, v in enumerate(y):
            plt.text(i, v, str(v), ha="center")
        plt.title(f"{title} — {split_name}")
        plt.xlabel(xlabel)
        plt.ylabel("Count")
        plt.show()

    _bar(tag_counts, "Tag counts per class", "Tag type")
    _bar(co_occurrence, "Tag co-occurrence per example", "Number of tag types present")


# ── 6. Tokenisation ──────────────────────────────────────────────────────────

def load_tokenizer(model_name: str = NER_BASE_MODEL):
    """Load AutoTokenizer with prefix space (required for NER)."""
    return AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)


def tokenize_and_align_labels(examples: dict, tokenizer, label_all_tokens: bool = True) -> dict:
    """
    Tokenise pre-tokenised word sequences and align BIO labels to sub-word tokens.

    Special tokens receive label -100 (ignored in loss). Sub-word tokens of
    the same word receive the same label as the first sub-word token when
    label_all_tokens=True, otherwise -100.

    Source: https://huggingface.co/docs/transformers/tasks/token_classification

    Args:
        examples:          Batch from a HuggingFace Dataset.
        tokenizer:         Loaded AutoTokenizer instance.
        label_all_tokens:  Whether to assign labels to all sub-word tokens.

    Returns:
        Tokenized inputs dict with an additional "labels" key.
    """
    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        max_length=MAX_TOKEN_LENGTH,
        add_special_tokens=False,
    )
    all_labels = []
    for i, label_seq in enumerate(examples["tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        prev_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != prev_word_idx:
                label_ids.append(label_seq[word_idx])
            else:
                label_ids.append(label_seq[word_idx] if label_all_tokens else -100)
            prev_word_idx = word_idx
        all_labels.append(label_ids)
    tokenized["labels"] = all_labels
    return tokenized


# ── 7. Metrics ───────────────────────────────────────────────────────────────

_seqeval = load_metric("seqeval")


def compute_ner_metrics(p) -> dict:
    """
    Compute seqeval precision, recall, F1, and accuracy for token classification.

    Args:
        p: (predictions array, labels array) tuple from Trainer.

    Returns:
        Dict with "precision", "recall", "f1", "accuracy" keys.
    """
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    true_preds = [
        [TAG_NAMES[pred] for pred, lbl in zip(preds, lbls) if lbl != -100]
        for preds, lbls in zip(predictions, labels)
    ]
    true_labels = [
        [TAG_NAMES[lbl] for _, lbl in zip(preds, lbls) if lbl != -100]
        for preds, lbls in zip(predictions, labels)
    ]
    results = _seqeval.compute(predictions=true_preds, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall":    results["overall_recall"],
        "f1":        results["overall_f1"],
        "accuracy":  results["overall_accuracy"],
    }


# ── 8. Training ──────────────────────────────────────────────────────────────

def train_ner_model(tokenized_datasets: DatasetDict, tokenizer) -> Trainer:
    """
    Fine-tune BertForTokenClassification on the NER dataset.

    Args:
        tokenized_datasets: Output of tokenize_and_align_labels applied to splits.
        tokenizer:          Loaded tokenizer (used for padding).

    Returns:
        Trained Trainer instance.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H_%M")
    run_name = f"damage_trigger_effect_{timestamp}"

    model = BertForTokenClassification.from_pretrained(
        NER_BASE_MODEL,
        num_labels=len(TAG_NAMES),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    args = TrainingArguments(
        output_dir=run_name,
        evaluation_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=WEIGHT_DECAY,
    )
    data_collator = DataCollatorForTokenClassification(tokenizer)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=compute_ner_metrics,
    )
    trainer.train()
    return trainer


# ── 9. Inference: Extract Entities from Text ─────────────────────────────────

def _reconstruct_wordpieces(tokens: list[str]) -> list[str]:
    """
    Merge BERT WordPiece sub-tokens (tokens starting with '##') into full words.

    Args:
        tokens: List of possibly sub-word tokens from a pipeline result.

    Returns:
        List of reconstructed whole words (## tokens removed).
    """
    result = []
    for i, token in enumerate(tokens):
        if token.startswith("##"):
            suffix = token[2:]
            if result:
                result[-1] += suffix
        else:
            result.append(token)
    return result


def extract_entities_from_text(text: str, ner_pipeline) -> dict:
    """
    Run the NER pipeline on a single text and return grouped entities.

    Args:
        text:         Input text string.
        ner_pipeline: HuggingFace token-classification pipeline.

    Returns:
        Dict with keys "damage_trigger", "effect", "region", "city",
        each containing a list of reconstructed word tokens.
    """
    result = ner_pipeline(text)
    raw: dict = {"damage_trigger": [], "effect": [], "region": [], "city": []}

    for token in result:
        if token["entity"] == "OUT":
            continue
        tag_name = token["entity"].split("-")[1]   # strip B-/I- prefix
        raw[tag_name].append(token["word"])

    return {k: _reconstruct_wordpieces(v) for k, v in raw.items()}


# ── 10. Region Normalisation ─────────────────────────────────────────────────

def build_region_lookup(regions_file: str = REGIONS_FILE) -> tuple[list, list]:
    """
    Generate all grammatical case forms of Russian region names using pymorphy2.

    Used to match NER-extracted region tokens back to canonical region names
    so they can be geocoded.

    Args:
        regions_file: Path to .xlsx with columns "region_name_russian" and
                      "region_name_english".

    Returns:
        (region_form_list, token_list) — all inflected region name strings
        and a flat list of individual tokens from those strings.
    """
    df = pd.read_excel(regions_file)
    morph = pymorphy2.MorphAnalyzer()

    region_forms: list[str] = []
    for region_name in df["region_name_russian"]:
        words = region_name.split()
        for case in GRAMMATICAL_CASES:
            inflected_parts = []
            for word in words:
                parse = morph.parse(word)[0]
                inflected = parse.inflect({case})
                if inflected:
                    inflected_parts.append(inflected.word)
            if inflected_parts:
                region_forms.append(" ".join(inflected_parts))

    token_list = [tok for form in region_forms for tok in form.split()]
    return region_forms, token_list


def resolve_region_name(
    region_tokens: list[str],
    region_forms: list[str],
    token_list: list[str],
) -> list[str]:
    """
    Reconstruct canonical region names from a list of predicted region tokens.

    Greedily concatenates tokens that appear in the region token vocabulary,
    then checks whether the concatenated string matches a known region form.

    Args:
        region_tokens: Tokens tagged as B-region / I-region by the NER model.
        region_forms:  All inflected region name strings (from build_region_lookup).
        token_list:    Flat list of all individual tokens from region_forms.

    Returns:
        List of matched canonical region name strings.
    """
    matched = []
    current = ""
    for token in region_tokens:
        if token in token_list:
            current = (current + " " + token).strip()
        if current in region_forms:
            matched.append(current)
    return matched


# ── 11. Geocoding ─────────────────────────────────────────────────────────────

def geocode_regions(
    region_names: list[str],
    jitter: float = 0.01,
) -> list[dict]:
    """
    Geocode a list of region name strings using Nominatim.

    Small random jitter is added to coordinates to prevent dots from
    overlapping exactly on the map.

    Args:
        region_names: List of canonical Russian region name strings.
        jitter:       Maximum random offset applied to lat/lon (degrees).

    Returns:
        List of {"region_name", "latitude", "longitude"} dicts for
        successfully geocoded regions.
    """
    geolocator = Nominatim(user_agent="damage_trigger_pipeline")
    results = []
    for name in region_names:
        try:
            loc = geolocator.geocode(name)
            results.append({
                "region_name": name,
                "latitude":  float(loc.latitude)  + random.uniform(0, jitter),
                "longitude": float(loc.longitude) + random.uniform(0, jitter),
            })
        except Exception:
            continue
    return results


# ── 12. Full Inference Pipeline ──────────────────────────────────────────────

def run_full_pipeline(
    texts: list[str],
    region_forms: list[str],
    token_list: list[str],
    ner_pipe,
    propaganda_pipe,
) -> pd.DataFrame:
    """
    Run the complete analysis pipeline on a list of texts.

    For each text:
      1. Classify as PROPAGANDA / OPPOSITION.
      2. Extract damage_trigger, effect, region, city entities.
      3. Resolve and geocode region entities.

    Args:
        texts:           List of raw Telegram post strings.
        region_forms:    From build_region_lookup().
        token_list:      From build_region_lookup().
        ner_pipe:        Token-classification pipeline for NER.
        propaganda_pipe: Text-classification pipeline for propaganda detection.

    Returns:
        DataFrame with columns: original_text, damage_trigger, effect,
        region_name, region_latitude, region_longitude, predicted_label.
    """
    rows = []
    for text in texts:
        entities = extract_entities_from_text(text, ner_pipe)
        prop_result = propaganda_pipe(text[:1500])[0]
        predicted_label = prop_result["label"]

        matched_regions = resolve_region_name(
            entities["region"], region_forms, token_list
        )
        coords = geocode_regions(matched_regions)

        lat = coords[0]["latitude"]  if coords else 0.0
        lon = coords[0]["longitude"] if coords else 0.0
        region_name = coords[0]["region_name"] if coords else ""

        rows.append({
            "original_text":   text,
            "damage_trigger":  entities["damage_trigger"],
            "effect":          entities["effect"],
            "region_name":     region_name,
            "region_latitude": lat,
            "region_longitude": lon,
            "predicted_label": predicted_label,
        })

    return pd.DataFrame(rows)


# ── 13. Visualisation ─────────────────────────────────────────────────────────

def plot_events_map(df: pd.DataFrame) -> None:
    """
    Render an interactive scatter map of damage events coloured by label.

    Green = OPPOSITION, Red = PROPAGANDA.

    Args:
        df: DataFrame with region_latitude, region_longitude, predicted_label,
            damage_trigger, and effect columns.
    """
    color_scale = [(0, "green"), (1, "red")]
    fig = px.scatter_mapbox(
        df,
        lat="region_latitude",
        lon="region_longitude",
        hover_name="region_name",
        hover_data=["damage_trigger", "effect"],
        color="predicted_label",
        color_continuous_scale=color_scale,
        zoom=5,
        height=800,
        width=800,
    )
    fig.update_layout(mapbox_style="open-street-map",
                      margin={"r": 0, "t": 0, "l": 0, "b": 0})
    fig.show()


def plot_damage_heatmap(df: pd.DataFrame) -> None:
    """
    Render a density heat-map of damage event counts by region.

    Args:
        df: DataFrame output from run_full_pipeline().
    """
    heat_data = (
        df[df["region_name"] != ""]
        .groupby(["region_name", "region_latitude", "region_longitude"])
        .size()
        .reset_index(name="damage_count")
    )
    color_scale = [(0, "orange"), (1, "red")]
    fig = px.density_mapbox(
        heat_data,
        lat="region_latitude",
        lon="region_longitude",
        z="damage_count",
        hover_name="region_name",
        color_continuous_scale=color_scale,
        zoom=5,
        height=800,
        width=800,
    )
    fig.update_layout(mapbox_style="open-street-map",
                      margin={"r": 0, "t": 0, "l": 0, "b": 0})
    fig.show()


def plot_events_geopandas(df: pd.DataFrame) -> None:
    """
    Render a static world map with event points using GeoPandas.

    Args:
        df: DataFrame with region_longitude and region_latitude columns.
    """
    geometry = [
        Point(lon, lat)
        for lon, lat in zip(df["region_longitude"], df["region_latitude"])
    ]
    gdf = GeoDataFrame(df, geometry=geometry)
    world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    gdf.plot(ax=world.plot(figsize=(12, 8)), marker="o", color="red", markersize=12)
    plt.show()


# ── 14. Propaganda Classifier Evaluation ─────────────────────────────────────

def evaluate_propaganda_classifier(
    dataset_test,
    model_name: str = PROPAGANDA_MODEL,
    tokenizer_name: str = PROPAGANDA_TOKENIZER,
) -> None:
    """
    Evaluate the propaganda classifier on the NER test set texts.

    Prints accuracy, precision, F1, per-class recall, and a confusion matrix.

    Args:
        dataset_test: HuggingFace Dataset with "text" and "label" columns.
        model_name:   HuggingFace model identifier.
        tokenizer_name: HuggingFace tokenizer identifier.
    """
    from sklearn import metrics as sk_metrics

    pipe = pipeline(model=model_name, tokenizer=tokenizer_name)

    preds = []
    for item in dataset_test:
        res = pipe(item["text"])[0]
        preds.append(1 if res["label"] == "PROPAGANDA" else 0)

    refs = list(dataset_test["label"])

    clf_metric = evaluate.load("bstrai/classification_report")
    print(clf_metric.compute(references=refs, predictions=preds))

    cm = sk_metrics.confusion_matrix(refs, preds)
    sk_metrics.ConfusionMatrixDisplay(cm, display_labels=[0, 1]).plot()
    plt.show()


# ── 15. Main Pipeline ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Load datasets from HuggingFace Hub
    datasets = load_dataset(NER_DATASET_ID)
    dataset_propaganda_opposition = load_dataset(PROPAGANDA_TEST_DATASET_ID)

    # 2. Dataset statistics
    plot_tag_distribution(datasets["train"], "Train")
    plot_tag_distribution(datasets["validation"], "Validation")

    # 3. Tokenise
    tokenizer = load_tokenizer(NER_BASE_MODEL)
    tokenized_datasets = datasets.map(
        lambda ex: tokenize_and_align_labels(ex, tokenizer),
        batched=True,
    )

    # 4. Train NER model
    trainer = train_ner_model(tokenized_datasets, tokenizer)
    trainer.save_model(
        f"/content/model_{datetime.datetime.now().strftime('%Y-%m-%d_%H_%M')}"
    )

    # 5. Push to Hub
    trainer.push_to_hub("damage_trigger_effect_location")

    # 6. Build region lookup
    region_forms, token_list = build_region_lookup(REGIONS_FILE)

    # 7. Load inference pipelines
    ner_pipe = pipeline("token-classification",
                        model=NER_HUB_MODEL, tokenizer=NER_BASE_MODEL)
    prop_pipe = pipeline(model=PROPAGANDA_MODEL, tokenizer=PROPAGANDA_TOKENIZER)

    # 8. Run full pipeline on test texts
    test_texts = datasets["test"]["texts"]
    results_df = run_full_pipeline(test_texts, region_forms, token_list,
                                   ner_pipe, prop_pipe)
    results_df.to_excel("final_excel_with_coordinates.xlsx", index=False)

    # 9. Visualise
    plot_events_map(results_df)
    plot_damage_heatmap(results_df)
    plot_events_geopandas(results_df)

    # 10. Evaluate propaganda classifier
    evaluate_propaganda_classifier(dataset_propaganda_opposition["train"])
