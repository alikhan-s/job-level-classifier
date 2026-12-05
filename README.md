# Job Level Classifier

Predicts whether a job posting is entry-level from its text and metadata.

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B)
[![CI](https://github.com/alikhan-s/nonitvacancies-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/alikhan-s/nonitvacancies-classifier/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

![Job Level Classifier Streamlit app](docs/screenshots/app.png)

## Why it matters

On [Arbeitnow](https://www.arbeitnow.com), employers optionally tag the experience level of a posting, and **3,122 of 6,790** unique postings (46%) in our snapshot leave that field empty. Graduates and career changers filtering by level never see those roles. This project predicts `entry-level` (`y = 1`) vs `experienced` (`y = 0`) for non-IT postings (82% German, 18% English; 13.3% entry-level) so candidate entry-level postings can be surfaced for human review.

## Results

Evaluated with 5-fold stratified cross-validation on the training split (1,408 postings, 188 entry-level) and once on the held-out test split (353 postings, 47 entry-level; see [reports/final_results.csv](reports/final_results.csv) and [reports/chosen_model_final.json](reports/chosen_model_final.json)):

| Model | CV macro-F1 | CV PR-AUC | Test macro-F1 | Test PR-AUC |
|---|---:|---:|---:|---:|
| **Endterm forest (`RF structured`, threshold 0.5, selected)** | **0.766** | 0.653 | **0.815** | 0.749 |
| `TF-IDF + LR` | 0.743 | 0.612 | 0.750 | 0.643 |
| `e5 + LR` (`intfloat/multilingual-e5-small`) | 0.701 | 0.509 | 0.739 | 0.633 |
| `Stack: RF + TF-IDF` (best CV stack) | **0.781** | **0.686** | 0.808 | **0.772** |

Key takeaways:

- **The structured RandomForest remains selected.** Stacking the forest with TF-IDF improves 4 of 5 CV folds (+0.015 macro-F1, +0.032 PR-AUC), below the pre-stated 1-fold-SD (`0.039`) acceptance bar, so the simpler 22-feature forest stays the default model.
- **TF-IDF beats frozen transformer embeddings.** Because job level is carried by a few explicit words (`Junior`, `Trainee`, `Berufseinsteiger`, `Leiter`, `Berufserfahrung`), TF-IDF + LR outperforms frozen `intfloat/multilingual-e5-small` + LR (CV macro-F1 `0.743` vs `0.701`, PR-AUC `0.612` vs `0.509`; `0.753` vs `0.710` at threshold `0.5`).
- **Built for human-in-the-loop screening.** On the held-out test set, the selected forest finds 29 of 47 entry-level postings (62% recall, 74% precision, 10 false alarms). For postings submitted without a description, the app automatically switches to `Stack: RF (no description) + TF-IDF title` (CV macro-F1 `0.767`, test `0.792`).

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate

# 1. Core library & tests:
pip install -r requirements.txt
pytest -m "not raw_data and not model_bundle"

# 2. Streamlit app (light mode, no PyTorch required):
pip install -r app/requirements.txt
python -m src.download_model          # or train locally: python -m src.train_final
streamlit run app/streamlit_app.py
```

- **Full embedding environment:** to recompute frozen `intfloat/multilingual-e5-small` embeddings ([`src/text_embed.py`](src/text_embed.py)), install CPU PyTorch first (`pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`) followed by `pip install -r requirements-app.txt`.
- **CLI prediction:**

```bash
python -m src.predict \
  --title "Junior Controller (m/w/d)" \
  --description "Wir suchen Berufseinsteiger im Controlling mit abgeschlossener Ausbildung oder Studium." \
  --company "Muster GmbH" \
  --location "Munich" \
  --tags "Finance, Controlling"
```

- **Re-collecting raw snapshots:** raw API pages (`data/raw/`, `data/raw_extra/`) are omitted from this repository. To collect fresh snapshots and rebuild the processed tables:

```bash
python -m src.collect_arbeitnow
python -m src.build_dataset
```

## How it works

1. **Collection & verification** ([`src/collect_arbeitnow.py`](src/collect_arbeitnow.py), [`src/load_raw.py`](src/load_raw.py)): pages through the public Arbeitnow Job Board API politely (1.5 s delay), records byte-for-byte JSON responses and SHA-256 manifests, and deduplicates overlapping live pages by slug (`7,291` objects → `6,790` unique postings).
2. **Target labelling** ([`src/labels.py`](src/labels.py)): derives `entry` (`y=1`) and `experienced` (`y=0`) strictly from the `job_types` field using frozen lookup tables and word-boundary rules, excluding unlabelled postings (`3,122`) and keeping student/internship roles (`755`) separate for sensitivity checks only.
3. **Non-IT scope filter** ([`src/it_filter.py`](src/it_filter.py)): deterministic rule-based filter using only job title and tags (`986` IT postings removed, `1,761` clean non-IT postings remaining after duplicate removal).
4. **Feature engineering & contact masking** ([`src/features.py`](src/features.py), [`src/text_utils.py`](src/text_utils.py), [`src/text_prep.py`](src/text_prep.py), [`src/text_embed.py`](src/text_embed.py)): extracts 22 metadata, title, and description features, checks leakage ([`src/leakage.py`](src/leakage.py)), masks e-mails, URLs, and phone numbers (`EMAIL`, `URL`, `PHONE`), and optionally computes chunked 384-d `multilingual-e5-small` embeddings.
5. **Training, threshold tuning & inference** ([`src/modeling.py`](src/modeling.py), [`src/evaluation.py`](src/evaluation.py), [`src/train_final.py`](src/train_final.py), [`src/predict.py`](src/predict.py)): evaluates pipelines under fixed 5-fold stratified CV (`split.csv`), tunes decision thresholds inside training folds via `TunedThresholdClassifierCV`, and exports the inference bundle rendered in [`app/streamlit_app.py`](app/streamlit_app.py).

Full experimental details, Midterm/Endterm progression, error analysis, and design trade-offs are documented in [docs/methodology.md](docs/methodology.md) and [DATA_CARD.md](DATA_CARD.md).

## Data & ethics

- **Source & terms:** data comes from the public [Arbeitnow](https://www.arbeitnow.com) Job Board API (`https://www.arbeitnow.com/api/job-board-api`), collected respectfully (1.5 s request spacing) for an educational, non-commercial project in accordance with `robots.txt` (see [DATA_CARD.md](DATA_CARD.md#7-source-check)).
- **Privacy & cleanup:** raw API snapshots (`data/raw/`, `data/raw_extra/`) containing unmasked third-party job ads (~81 MB) have been removed from the repository. In the checked-in processed tables (`data/processed/jobs_main.csv`, `jobs_extra_train.csv`, `jobs_students_sensitivity.csv`) and demo examples ([`app/examples.json`](app/examples.json)), phone numbers, e-mail addresses, and links are masked with [`src/text_prep.py`](src/text_prep.py).
- **Data ownership:** job posting text and metadata belong to Arbeitnow and the respective hiring companies and are **not** covered by the MIT license below.

## Project structure

```text
├── .github/workflows/ci.yml        # Ruff + pytest CI on Python 3.12
├── app/
│   ├── examples.json               # 8 masked validation examples for the UI
│   ├── requirements.txt            # Lightweight Streamlit Community Cloud deps
│   └── streamlit_app.py            # Interactive Streamlit web app
├── data/processed/                 # Masked CSVs, split.csv, feature schema, e5 cache
├── docs/
│   ├── methodology.md              # Full project design, decisions, and history
│   ├── screenshots/app.png         # Streamlit app screenshot
│   └── course/                     # Archived course reports and presentation slides
├── models/
│   └── model_card.json             # Bundle metadata and held-out metrics
├── notebooks/                      # Midterm, Endterm, and Final analysis notebooks
├── reports/                        # Audit reports, figures, final_results.csv
├── src/                            # Collector, preprocessing, models, downloader, CLI
├── tests/                          # Pytest suite (offline unit + bundle tests)
├── DATA_CARD.md                    # Full schema, collection funnel, and source check
├── LICENSE                         # MIT License (code)
├── pyproject.toml                  # Ruff and pytest configuration
├── requirements.txt                # Core & test dependencies
├── requirements-app.txt            # Optional full app + e5 encoder dependencies
└── requirements-dev.txt            # Notebook & slide generation dependencies
```

## Team

- **Alikhan Serik** — lead author (API collection, SHA-256 verification, label mapping, data card & source check, `multilingual-e5` chunked embeddings & cache, Streamlit app, CLI prediction & bundle tooling, repository release preparation).
- **Altynay Ayazbayeva** — contributor (non-IT scope filter & audits, leakage checks, engineered features, TF-IDF & contact masking, stacking ablation, final written report).
- **Alizhan Toleukhan** — contributor (dataset build & fixed split, pytest suite, evaluation & threshold tuning protocol, extra-data pipeline, error analysis, slides).

See [docs/methodology.md](docs/methodology.md) and [docs/course/Final_Report.md](docs/course/Final_Report.md) for a stage-by-stage breakdown.

## License

Code in this repository is licensed under the [MIT License](LICENSE). Job posting data obtained from the Arbeitnow API belongs to its original owners and is excluded from the MIT license.
