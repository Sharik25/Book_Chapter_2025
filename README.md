# Structured Information Extraction and Geospatial Visualization from Social Media Posts

A two-stage NLP pipeline combining text classification and named entity recognition (NER) to extract structured event information from Russian-language social media posts, followed by geospatial visualization of the results.

**Published in:** [Russian–Ukrainian War through Telegram: Propaganda Detection, Analysis, and Visualization](https://books.google.com/books?id=VYx5EQAAQBAJ&pg=PA185) — *Detecting Online Propaganda and Misinformation*, p. 185, World Scientific, 2025

---

## What This Pipeline Does

Given a raw social media post, the pipeline produces structured output in three steps:

```
Raw text post
    │
    ├──► Text Classifier (BERT)       →  editorial stance label + confidence score
    ├──► NER Model (BERT, BIO scheme) →  event entities: cause, effect, region, city
    └──► Geocoder (Nominatim)         →  lat/lon coordinates → interactive map
```

This combines two independently trained models into a single inference pipeline, with a custom post-processing layer that handles Russian morphology for location matching.

---

## Entity Types (BIO NER Scheme)

| Entity | Tags | Description | 
|---|---|---|
| Event trigger | `B/I-damage_trigger` | The action or instrument causing an event | 
| Effect | `B/I-effect` | The consequence or outcome | 
| Region | `B/I-region` | Administrative region | 
| City | `B/I-city` | City or settlement |

9 labels total: `OUT` + 4 × `B-/I-` pairs.

---

## Models & Datasets

| Resource | Link |
|---|---|
| 🤗 NER model | [damage_trigger_effect_location_final](https://huggingface.co/Lolimorimorf/damage_trigger_effect_location_final) |
| 🤗 NER dataset | [dataset_ner_damage_trigger_effect_location](https://huggingface.co/datasets/Lolimorimorf/dataset_ner_damage_trigger_effect_location) |
| 🤗 Classifier model | [ranlp_2023_russian_propaganda_opposition_model](https://huggingface.co/Lolimorimorf/ranlp_2023_russian_propaganda_opposition_model) |
| 🤗 Classifier test set | [dataset_ner_propaganda_opposition_test](https://huggingface.co/datasets/Lolimorimorf/dataset_ner_propaganda_opposition_test) |

Base model for NER: `DeepPavlov/bert-base-bg-cs-pl-ru-cased`

Data annotation was performed in [LightTag](https://www.lighttag.io/).

---

## Quick Start

```python
from transformers import pipeline

# NER: extract entities from text
ner = pipeline(
    "token-classification",
    model="Lolimorimorf/damage_trigger_effect_location_final",
    tokenizer="DeepPavlov/bert-base-bg-cs-pl-ru-cased",
)

# Classifier: label editorial stance
classifier = pipeline(
    model="Lolimorimorf/ranlp_2023_russian_propaganda_opposition_model",
    tokenizer="DeepPavlov/bert-base-bg-cs-pl-ru-cased",
)

text = "В результате ракетного удара по Харьковской области произошли разрушения жилых домов."

print(classifier(text[:1500]))
# [{'label': 'LABEL_1', 'score': 0.92}]

print(ner(text))
# [{'entity': 'B-damage_trigger', 'word': 'ракетного', ...}, ...]
```

---

## Repository Structure

```
├── damage_trigger_extraction_pipeline.py   # Full pipeline: NER training → inference → maps
├── requirements.txt
└── README.md
```

---

## Key Technical Components

### Russian morphology for location matching

Extracted region tokens may appear in any of 10 grammatical case forms in Russian (nominative, genitive, dative, etc.). `pymorphy2` is used to pre-generate all inflected forms of every known region name, enabling fuzzy matching before geocoding — without this step, recall on location entities drops significantly.

### WordPiece reconstruction

BERT tokenises Russian words into sub-word pieces. A post-processing step merges `##`-prefixed tokens back into full words before returning results to the user.

### Dataset splits

| Split | Size |
|---|---|
| Train | 85% of annotated data |
| Validation | ~4% (5% of train) |
| Test | 15% |

---

## Training Details

| Parameter | Value |
|---|---|
| Base model | DeepPavlov/bert-base-bg-cs-pl-ru-cased |
| Task | Token classification (9 labels) |
| Batch size | 16 |
| Epochs | 5 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Max token length | 510 |
| Evaluation strategy | Per epoch (seqeval) |

---

## Reproducing

```bash
pip install -r requirements.txt
```

Set the regions reference file path in the script:
```python
REGIONS_FILE = "/your/path/regions.xlsx"
```

Run:
```bash
python damage_trigger_extraction_pipeline.py
```

---

## License

MIT
