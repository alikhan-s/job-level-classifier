# arbeitnow-experience

Authors: Alikhan Serik, Altynay Ayazbayeva, Alizhan Toleukhan

Course: Machine Learning Algorithms, Astana IT University (course project; this repository holds the Midterm, the Endterm and the Final stage)

Data collected: 2026-10-10, 04:03:28–04:05:53 UTC (Arbeitnow snapshot 20261010T040328Z)

AITU Machine Learning Algorithms course project: predicting the experience level (entry-level vs experienced) of non-IT job postings from the Arbeitnow Job Board API. Our design decisions are summarised in [Design decisions](#design-decisions).

**Current stage: Final.** The Final adds the text of the postings as a new source of information, read by a pretrained multilingual transformer and by a TF-IDF model we train ourselves, compares it fairly with the Endterm model, and adds a local app. See [Final](#final-text-as-a-new-source-and-a-local-app) right below, [notebooks/Final_Text_Experience_Level.ipynb](../notebooks/Final_Text_Experience_Level.ipynb), the report [docs/course/Final_Report.md](course/Final_Report.md) (PDF: `docs/course/Final_Report.pdf`), the slides [docs/course/slides/Final_Slides.pptx](course/slides/Final_Slides.pptx) and the fixes asked for at the Endterm defense in [docs/course/FIXES_FROM_ENDTERM.md](course/FIXES_FROM_ENDTERM.md). The sections after it describe the data, the Midterm and the Endterm and are unchanged.

## Final: text as a new source, and a local app

**Question.** Does the text of a posting (title and full description) help to predict its experience level, beyond the 22 hand-made features of the Midterm and the Endterm?

**New source.** The columns `title` and `description_text` of `jobs_main.csv`: same API snapshot, same rows (`id`), same `split.csv`. Every posting has both (1761 / 1761). Phone numbers, e-mails and links are masked before any text model sees the text (`src/text_prep.py`). Rights and access: [DATA_CARD.md](../DATA_CARD.md#7-source-check); the pretrained model `intfloat/multilingual-e5-small` is MIT-licensed and pinned to revision `614241f6`.

**Models** (all in `src/modeling.py`, all learned steps fitted inside the training folds):
- our own text model: TF-IDF (title words, title character n-grams, description words) + logistic regression;
- pretrained component: frozen multilingual-e5-small sentence embeddings of the title and of the whole description (read in 510-token pieces) + logistic regression (`src/text_embed.py`; cache `data/processed/text_embeddings_e5_small.npz`);
- combinations: the Endterm forest and a text model, stacked;
- Endterm feedback: PR-AUC for the entry-level class in every table, and every threshold chosen on the training folds (`TunedThresholdClassifierCV`).

**Results** (5-fold CV on the 1408 training rows; test = 353 rows used once after the decision in [reports/chosen_model_final.json](../reports/chosen_model_final.json); full table in [reports/final_results.csv](../reports/final_results.csv)):

| model | CV macro-F1 | CV PR-AUC | test macro-F1 | test PR-AUC | entry found (test, of 47) | false alarms (test, of 306) |
|---|---|---|---|---|---|---|
| **Endterm forest, threshold 0.5 (final model)** | **0.766** | 0.653 | **0.815** | 0.749 | 29 | 10 |
| Endterm forest, threshold from training folds | 0.738 | 0.653 | 0.815 | 0.749 | 29 | 10 |
| TF-IDF + LR (text only, ours) | 0.743 | 0.612 | 0.750 | 0.643 | 26 | 19 |
| e5 + LR (text only, pretrained) | 0.701 | 0.509 | 0.739 | 0.633 | 23 | 15 |
| Stack: forest + TF-IDF | 0.781 | 0.686 | 0.808 | 0.772 | 35 | 22 |
| Stack: forest + e5 | 0.765 | 0.661 | 0.870 | 0.786 | 36 | 10 |
| Stack: forest + TF-IDF + e5 | 0.775 | 0.682 | 0.839 | 0.773 | 32 | 10 |

**Answer.**
- **Text alone vs hand-made features.** The text alone is almost as informative as the hand-made features (TF-IDF 0.753 vs forest 0.766 at threshold 0.5).
- **Our own model vs the pretrained one.** Our simple TF-IDF model beats the pretrained transformer (0.753 vs 0.710; PR-AUC 0.612 vs 0.509), because the level is said in a few specific words.
- **Text + structured features.** Better in 4 of 5 folds and equal in the fifth (+0.015 macro-F1, +0.032 PR-AUC), also for unseen companies, but below the Endterm acceptance rule (gain ≥ one fold SD = 0.039), so **the Endterm forest stays the final model**.
- **Test rows.** The differences are within noise. The e5 stack's 0.870 on test was not supported by cross-validation and was not chosen.
- **The Endterm hypothesis.** The text finds 12 of the 44 postings every Endterm model missed.
- **Postings without a description.** The app uses a stack of a forest on metadata + title features with TF-IDF of the title (CV 0.767, test 0.792).

**Local app.** `streamlit run app/streamlit_app.py` loads [models/final_model.joblib](../models/model_card.json) (fitted pipelines with all preprocessing and the thresholds chosen on the training rows), takes a new posting, and shows the probability of entry-level, the decision, the words behind it, and the other saved models. Invalid input (no title, too long) gives an error; a missing or very short description, other languages, IT and student postings give warnings. The same prediction runs from the command line: `python -m src.predict --title "..." --description-file ad.txt`. The app's input path is tested to reproduce the stored training features exactly (`tests/test_predict.py`).

Data card (source, what one row is, every field, collection, source check): [DATA_CARD.md](../DATA_CARD.md).

## Question

Can the experience level (entry-level vs experienced) of a non-IT vacancy be predicted from its title, company, location, tags, publication date and description?

**Who would use the answer and why.** Job boards let employers mark the level of a job, but many postings leave it empty: 3122 of the 6790 unique postings in our snapshot have no level string. Graduates and career changers want to find entry-level jobs quickly, and a level filter cannot show them a posting whose level is empty. A job board could use a model that reads the posting to fill the gap, or to flag postings whose stated level contradicts the text.

The task is binary classification: each posting is entry-level (y = 1) or experienced (y = 0).

## Design decisions

We fixed these decisions before modelling; the notebook follows them.

- **Data and unit.** One source, the public Arbeitnow Job Board API (no key); one observation = one job posting, `id` = the Arbeitnow slug. A second source (Jobicy) was planned only for the case of fewer than 1500 rows and was not needed.
- **Target.** y = 1 for entry-level, y = 0 for experienced, derived only from the `job_types` field by [src/labels.py](../src/labels.py). Postings without a level string ("none") and postings with both an entry and an experienced string ("conflict") are excluded. Student-type postings (internships, working students, Werkstudent, Praktikum, Ausbildung, apprenticeships, thesis) are excluded from the main dataset and kept in `data/processed/jobs_students_sensitivity.csv` (y = 1) for a sensitivity check only; when a posting carries a student string, "student" wins. `job_types` is never a feature in any form.
- **Scope: non-IT postings only.** [src/it_filter.py](../src/it_filter.py) decides from the title and the tags only, never from `job_types` or the label (summary in [Scope rule](#scope-rule-non-it-only)). The rules were fixed on 2026-10-10 after two audits of samples; the label mapping and the filter were not changed afterwards.
- **Features.** Structured columns plus hand-made features from the title and the description (lengths, keyword flags and counts, years of experience, language); no TF-IDF or embeddings. All keyword and cue lists are fixed in [src/config.py](../src/config.py) before modelling and are never tuned on results.
- **Leakage rules.** Tags that are level words (labelled ENTRY / EXPERIENCED / STUDENT by the label tables, or professional, einstieg, junior, senior, mid; see [reports/leakage_checks.md](../reports/leakage_checks.md)) are ignored when tag features are built. Seniority-like role tags ("team leader", "chief executives", "directors") are job-function categories, not the `job_types` field (only 59 of the 102 "team leader" main rows also have "teamleitung" in `job_types`, and 3 are entry), so we keep them; replacing them by "none" changes CV macro-F1 only from 0.720 to 0.716 (notebook section 12).
- **Fixed split.** One stratified 80/20 split with random_state=42, stored in [data/processed/split.csv](../data/processed/split.csv) and never regenerated silently.
- **Cross-validation.** StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on the training rows only, with all preprocessing inside one sklearn Pipeline; StratifiedGroupKFold grouped by company as an extension.
- **Baselines and models.** DummyClassifier (most_frequent; stratified, random_state=42); LogisticRegression as the reference, DecisionTreeClassifier, KNeighborsClassifier and SVC (the last two on scaled features). random_state=42 everywhere.
- **Model choice.** The model with the highest mean CV macro-F1 is chosen; F1 per class, precision and recall for entry-level, balanced accuracy and accuracy are reported next to it.
- **Test rows.** The test rows were used exactly once, in the final section of the notebook, after the decision was saved in [reports/chosen_model.json](../reports/chosen_model.json). The notebook never uses the network.

## Sources and terms

- Endpoint: https://www.arbeitnow.com/api/job-board-api (public, no key). Data from [Arbeitnow](https://www.arbeitnow.com).
- Terms, as returned by the API (`meta.terms`, stored in the snapshot's manifest.json): "This is a free public API for jobs, please do not abuse. I would appreciate linking back to the site. By using the API, you agree to the terms of service present on Arbeitnow.com"
- The project is educational and non-commercial; requests send the User-Agent "AITU-ML-course-project (educational, non-commercial)" with 1.5 s between requests.
- Jobicy (the planned second source) was not used: the main dataset has more than 1500 rows.

### Source check

Written down in full in [DATA_CARD.md, section 7](../DATA_CARD.md#7-source-check). In short:

- **robots.txt.** https://www.arbeitnow.com/robots.txt, read on 2026-11-10: `User-agent: *`, an empty `Disallow:` and `Disallow: /*?__hstc`. The API path `/api/job-board-api` is allowed.
- **Terms of use.** The terms quoted above ask not to abuse the API and to link back. We made one run of 69 requests with 1.5 s between them, needed no key or login, use the data for an educational, non-commercial project and link to arbeitnow.com.
- **No data about private people.** The rows are job postings published by companies; we collect no applicant or user data. 188 of the 1761 descriptions (10.7%) contain a phone-like number, often next to the name of an HR contact or recruiter that the employer put in the ad; 0 contain a complete e-mail address. These contacts are not used: from the description we derive only lengths, keyword counts, years of experience and the language.

## Collection

- Code: [src/collect_arbeitnow.py](../src/collect_arbeitnow.py) (`python -m src.collect_arbeitnow`). Each run writes a new folder `data/raw/arbeitnow/<UTC timestamp>/` with every response body byte for byte and a `manifest.json` (URLs, HTTP status, timestamps, sizes, sha256). Raw files are never edited; [src/load_raw.py](../src/load_raw.py) verifies every sha256 and merges snapshots by slug (first sighting wins).

| snapshot (UTC) | started | finished | pages | job objects | stop reason |
|---|---|---|---|---|---|
| 20261010T040328Z | 2026-10-10T04:03:28Z | 2026-10-10T04:05:53Z | 69 | 7291 | no_next_link |

## Observation unit

One job posting; `id` = the Arbeitnow slug.

## Target definition

- y = 1 for entry-level, y = 0 for experienced, derived ONLY from the posting's `job_types` list by [src/labels.py](../src/labels.py). Each job_types string is mapped to ENTRY, EXPERIENCED, STUDENT or OTHER (exact table lookup, then a word-boundary keyword fallback, else OTHER; tables in [src/config.py](../src/config.py), every addition listed in [reports/job_types_mapping.csv](../reports/job_types_mapping.csv)). A posting is "student" if any string is STUDENT, "conflict" if it has ENTRY and EXPERIENCED strings, else "entry", "experienced" or "none".
- Main strings: ENTRY = berufseinstieg, entry, traineeship, trainee-programm, trainee; EXPERIENCED = berufserfahren, experienced, professional / experienced, teamleitung, mid, manager, executive, geschäftsleitung, mid-senior, director.
- Excluded: "none" (no level string), "conflict" (none in this data), and student-type postings (internships, working students, Werkstudent, Praktikum, Ausbildung, apprenticeships, thesis). Non-IT student postings are kept separately in `data/processed/jobs_students_sensitivity.csv` (y = 1) for a sensitivity check only.
- `job_types` is never a feature in any form.
- Label noise: the label is the employer's choice. Example: "Junior Flutter Developer (m/w/d) – Bling" is labelled `berufserfahren` (experienced) by the employer.

## Scope rule (non-IT only)

[src/it_filter.py](../src/it_filter.py) decides from the title and the tags only (never from job_types or the label); its rules were fixed after two audits of samples ([reports/it_filter_audit.md](../reports/it_filter_audit.md)):

- Tags: IT if any tag is an IT tag (software development, it security, sap/erp consulting, python, ...); the bare tag "it" and "engineering" alone are not IT.
- Title: ROLE terms name an IT job (developer, data engineer, solution architect, cto, ...); DOMAIN terms name an IT topic (software, SAP, ERP, Microsoft, the "IT" token, ...).
- Exceptions are removed from the title first. With a SALES exception (sales, vertrieb, business development, account executive, account manager) only a ROLE term makes the posting IT; with a DEVELOPMENT exception (produktentwicklung, projektentwicklung, personalentwicklung, ...) a ROLE or DOMAIN term does; in both cases the tags are ignored.
- "entwickler" counts only standalone or after an IT prefix (Softwareentwickler, SAP-Entwickler, not Hardwareentwickler); an AI rule catches titles such as "KI-Architekt" or "AI Solutions Engineer".

## Features

Built by [src/features.py](../src/features.py); definitions also in `data/processed/feature_columns.json`, missing shares in [reports/dataset_report.md](../reports/dataset_report.md). Keyword and cue lists are fixed in [src/config.py](../src/config.py) before modelling. No TF-IDF or embeddings.

| name | group | type | definition |
|---|---|---|---|
| remote | A metadata | binary | 1 if the posting is marked remote, else 0 |
| city | A metadata | categorical | location text before the first comma, stripped; spelling variants mapped to one German name (config.CITY_ALIASES, e.g. Munich -> München); empty values and markers that are not places (Germany, Remote, Homeoffice, Hybrid, ...; config.NON_PLACE_CITY_VALUES) -> "unspecified" |
| company | A metadata | categorical | company_name, stripped |
| primary_tag | A metadata | categorical | first tag (normalized) that is not "Remote", does not contain "degree" and is not a level word (src.leakage.is_level_tag); "none" if there is none |
| n_tags | A metadata | numeric | number of tags, not counting level-word tags |
| post_dow | A metadata | categorical | weekday (Mon..Sun) of created_at in Europe/Berlin time |
| post_hour | A metadata | numeric | hour 0-23 of created_at in Europe/Berlin time |
| title_n_words | B title | numeric | number of whitespace-separated words in the title |
| title_junior | B title | binary | 1 if the title contains junior \| jr. \| einsteiger \| entry \| graduate \| absolvent \| trainee |
| title_senior | B title | binary | 1 if the title contains senior \| sr. \| lead \| head \| leiter \| leitung \| principal \| director \| chief \| vice president \| vp (whole word) |
| title_manager | B title | binary | 1 if the title contains manager \| managerin |
| title_assistant | B title | binary | 1 if the title contains assistant \| assistenz \| helfer \| aushilfe |
| title_student_word | B title | binary | 1 if the title contains werkstudent \| praktik \| intern (whole word) \| ausbildung \| azubi \| student |
| title_gender_marker | B title | binary | 1 if the title has a German-style gender marker such as (m/w/d), (w/m/d), (m/f/d), (f/m/x), (all genders) |
| desc_n_chars | C description | numeric | characters in the cleaned description (the notebook applies log1p) |
| desc_n_bullets | C description | numeric | number of <li> elements in the description |
| desc_lang_de | C description | binary | 1 if the description is German by stopword counts (src.text_utils.detect_language) |
| years_mentioned | C description | binary | 1 if the description states a required number of years of experience |
| years_min | C description | numeric | smallest required number of years of experience found (1-15); NaN if none |
| n_entry_cues | C description | numeric | number of distinct ENTRY_CUES phrases in the description (../src/config.py) |
| n_senior_cues | C description | numeric | number of distinct SENIOR_CUES phrases in the description (../src/config.py) |
| n_degree_cues | C description | numeric | number of distinct DEGREE_CUES phrases in the description (../src/config.py) |

Types: binary = 0/1, numeric = counts or measurements, categorical = strings. has_degree_tag was dropped because it was near-constant (1 in only 8 of 1761 main rows; decided from its distribution, not from a model result). City spelling variants are mapped to one German name (Munich -> München, Cologne -> Köln, Frankfurt a.M. -> Frankfurt am Main, ...; `CITY_ALIASES` in src/config.py). Title keywords are case-insensitive substrings (so German compounds such as "Projektleiter" or "Werkstudentin" count), except the whole words "intern" and "vp". Years of experience: a number 1-15 followed within 3 tokens by year / years / yrs / Jahr / Jahre / Jahren, with "experience" or "Erfahrung" within 60 characters ("3+ years", "3-5 years" -> 3, "mindestens 3 Jahre"); number words (three, drei) are not handled.

## Funnel

| step | rows |
|---|---|
| job objects in all pages | 7291 |
| unique slugs | 6790 |
| label = entry / experienced / student / conflict / none | 305 / 2461 / 902 / 0 / 3122 |
| entry + experienced | 2766 |
| IT (removed) | 986 |
| non-IT | 1780 |
| exact duplicates removed (same company + title + location, earliest kept) | 15 |
| duplicate groups with disagreeing labels dropped (rows) | 4 |
| **FINAL main rows** | **1761** |
| entry (y = 1) | 235 (13.3%) |
| experienced (y = 0) | 1526 (86.7%) |
| sensitivity set (non-IT students, y = 1) | 755 |

Fixed split ([data/processed/split.csv](../data/processed/split.csv), stratified 80/20, random_state=42): train 1408 rows (188 entry), test 353 rows (47 entry).

## Known limitations

- Pagination ran over a live list: the snapshot 20261010T040328Z has 7291 job objects for 6790 unique slugs (the page size changed from 325 to 100 after page 2 and pages overlapped), so a few postings may have been missed. Snapshots from later days are merged by slug.
- "Hilfstätigkeit / Student" is one combined source category (helper jobs and students), so the student sensitivity set (../data/processed/jobs_students_sensitivity.csv) contains both.
- 165 postings whose job_types are marked both entry and student (internships, working-student jobs, apprenticeships) were treated as student ("student wins"; see reports/label_cooccurrence.md).
- Some non-IT roles at software companies are excluded as IT because of company-wide tags: 117 entry/experienced postings are IT only because of their tags (../reports/it_tag_only_main.md).
- The IT filter is rule-based (title terms, exceptions and tags in src/config.py) and audited by samples in reports/it_filter_audit.md; it can misclassify individual postings.
- `created_at` looks like the import time, not the publication date: the 6790 postings have only 2071 distinct timestamps, 5962 of them share their exact second with another posting (up to 43 in one second), and all fall between 2026-10-03 and 2026-10-10. post_dow and post_hour therefore describe the import schedule more than the employer.
- Only postings open at collection time are included (one collection run, one week of created_at values).
- German market: Arbeitnow is a German job board (a few postings are in Switzerland, France or the UK) and 82% of the main descriptions are German, so results may not transfer to other markets.
- The same job can appear twice, posted in German and in English (different titles, so the exact-duplicate rule keeps both).
- All keyword and cue lists are hand-made (fixed before modelling, never tuned on results); they miss synonyms and can match unrelated words.
- The label is a single category chosen by the employer and can be wrong (see the Flutter example above).
- Tags that are level words (../reports/leakage_checks.md, check 1) are ignored when building tag features to avoid leakage.
- Seniority-like role tags ("team leader", "chief executives", "directors") stay allowed in primary_tag: they are job-function categories, not the job_types field (only 59 of the 102 "team leader" main rows also have "teamleitung" in job_types, and 3 are entry). They are still strongly associated with the experienced class, so the notebook measures their effect in a sensitivity check.
- Overfitting: the gaps between the train and the CV macro-F1 are large (SVM 0.967 vs 0.720, tree 0.909 vs 0.716, KNN with k=1 1.000 vs 0.673).
- The three best models are tied within one fold SD (0.062), so the choice of the SVM over the tree and LogisticRegression is decided by the rule, not by a clear difference.
- Hyperparameters were tuned and the models were compared on the same 5 folds, so the CV score of the chosen model is slightly optimistic.
- The grids are small and hand-written (for example, the SVC gamma was not tuned).

## How to reproduce

**Final stage (from a clean start):**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU build of torch (about 200 MB)
pip install -r requirements.txt
python -m pytest                                   # all tests, including the app's prediction path
python -m src.text_embed                           # optional: rebuilds data/processed/text_embeddings_e5_small.npz
                                                   #   (downloads multilingual-e5-small once, ~470 MB; about 25 min on CPU)
jupyter nbconvert --to notebook --execute --inplace notebooks/Final_Text_Experience_Level.ipynb   # about 40-50 min
python -m src.train_final                          # optional: refits models/final_model.joblib from the saved decision
streamlit run app/streamlit_app.py                 # the local app, http://localhost:8501
python docs/course/slides/build_final_slides.py           # optional: rebuilds the Final slides
python docs/course/build_report_pdf.py                    # optional: rebuilds docs/course/Final_Report.pdf (needs Edge or Chrome)
```

The Final notebook needs only local files (`data/processed/`, including the embedding cache, and the decision files of the earlier stages); it loads the pretrained encoder only to encode a few new sentences in section 4c. Run-to-run variation is measured in its section 11: the forest's seed (seeds 0–9 give 0.752–0.764 instead of 0.766), the fold assignment (about ±0.01), and the embeddings (reproducible to 4·10⁻⁵); the conclusions hold in every case.

**Midterm and Endterm stages:**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m src.collect_arbeitnow        # optional: adds a new raw snapshot (uses the network)
python -m src.build_dataset            # rebuilds data/processed and reports/ from data/raw
python -m pytest                       # all tests
python -m src.build_extra              # optional: rebuilds data/processed/jobs_extra_train.csv from data/raw_extra (Endterm)
jupyter notebook notebooks/Midterm_Experience_Level.ipynb   # kernel "Python 3"; no network, about 40 s
jupyter notebook notebooks/Endterm_Experience_Level.ipynb   # Restart and run all; no network, 8 to 10 minutes
python docs/course/slides/build_endterm_slides.py                  # optional: rebuilds the Endterm slides (pip install python-pptx)
```

To run the Endterm notebook without opening it: `jupyter nbconvert --to notebook --execute --inplace notebooks/Endterm_Experience_Level.ipynb`. It needs only `data/processed/` (including `jobs_extra_train.csv`) and `reports/chosen_model.json`; it writes `reports/chosen_model_endterm.json`, `reports/endterm_results.csv` and the figures `reports/figures/e01 ... e14`.

`python -m src.build_dataset` never overwrites `data/processed/split.csv`; if the set of main ids changes (for example after a new snapshot) it stops with an error, and `--resplit` regenerates the split only while no model has been evaluated on the test rows.

## Repository contents

Final stage:

- `notebooks/Final_Text_Experience_Level.ipynb`: the Final analysis with saved outputs (new source, text models, threshold and PR-AUC, comparison, decision, hypothesis test, test rows, error analysis, run-to-run variation, the app's model, conclusions, who did what).
- `src/text_prep.py` (contact masking), `src/text_embed.py` (pretrained e5 encoder, chunked encoding, cache), `src/modeling.py` (all Final models and the registry of candidates), `src/evaluation.py` (one CV protocol for all models, bootstrap, McNemar), `src/predict.py` (input checks and prediction for new input), `src/train_final.py` (fits and saves the app's models).
- `app/streamlit_app.py` (the local app), `app/examples.json` (8 postings of the second snapshot for the demo), `.streamlit/config.toml` (no usage statistics are sent).
- `models/final_model.joblib` (saved models with preprocessing and thresholds), `models/model_card.json`.
- `data/processed/text_embeddings_e5_small.npz` (e5 embeddings of all postings, with text hashes).
- `reports/chosen_model_final.json` (the decision, saved before the test rows were loaded), `reports/final_results.csv` (CV and test scores of every candidate), `reports/figures/f01 ... f04`.
- `docs/course/Final_Report.md` / `.pdf` (the written report), `docs/course/slides/Final_Slides.pptx` and `docs/course/slides/build_final_slides.py` (slides with speaker notes), `docs/course/FIXES_FROM_ENDTERM.md` (the list of fixes from the Endterm defense and how they were addressed).
- `tests/test_text_prep.py`, `tests/test_modeling.py`, `tests/test_predict.py` (new tests).

Midterm and Endterm stages:

- [DATA_CARD.md](../DATA_CARD.md): the data card (source and link, what one row describes, all raw fields and all 33 columns of `jobs_main.csv`, collection, rows before and after cleaning, source check).
- [docs/course/project_report.md](course/project_report.md): the project report.
- `src/`: collector (`collect_arbeitnow.py`), raw loader (`load_raw.py`), target mapping (`labels.py`), non-IT filter (`it_filter.py`), word lists and paths (`config.py`), text helpers (`text_utils.py`), features (`features.py`), leakage checks (`leakage.py`), report writers (`reports.py`) and the build (`build_dataset.py`).
- `tests/`: pytest suite for the collector, loader, labels, filter, text helpers, features and the build.
- `data/raw/arbeitnow/<UTC timestamp>/`: API responses exactly as received, with `manifest.json` (sha256 of every page).
- `data/processed/`: `jobs_main.csv`, `jobs_students_sensitivity.csv`, `split.csv`, `feature_columns.json`.
- `reports/`: `collection_report.md` (snapshots, API terms, funnel), `dataset_report.md` (classes, split, features), `job_types_mapping.csv` (category of every job_types string), `label_cooccurrence.md`, `it_filter_audit.md` (rule, counts, samples), `it_tag_only_main.md`, `leakage_checks.md`, `vocab_job_types.csv` and `vocab_tags.csv` (vocabularies), `chosen_model.json` (the model decision).
- `notebooks/Midterm_Experience_Level.ipynb`: the Midterm analysis, with saved outputs.
- `notebooks/Endterm_Experience_Level.ipynb`: the Endterm analysis, with saved outputs (change log, tuned ensembles, PCA and KMeans, MLP, comparison of all models, error analysis, conclusions and the plan for the Final, who did what).
- `reports/chosen_model_endterm.json` (the Endterm model decision, saved before the test rows are loaded), `reports/endterm_results.csv` (the final table), `reports/figures/` (figures of both notebooks; Endterm files start with `e`).
- `data/raw_extra/arbeitnow/<UTC timestamp>/`, `data/processed/jobs_extra_train.csv`, `reports/extra_data_report.md`, `src/build_extra.py`: the second snapshot collected after the Midterm feedback (`python -m src.collect_arbeitnow --out data/raw_extra/arbeitnow`), used only as extra training rows in one Endterm experiment. The Midterm files in `data/raw/` and `data/processed/` are unchanged.
- `docs/course/slides/Endterm_Slides.pptx`: slides for the 7-minute Endterm talk, with speaker notes; built by `docs/course/slides/build_endterm_slides.py`. `docs/course/slides/Midterm_Slides.pptx`: the Midterm deck.

## Run in Google Colab

Each Colab notebook has its own runtime, so the files must be unzipped inside the notebook that runs the analysis:

1. Unzip the submission archive (`Endterm_Surname_Name_Group.zip`; the commands below call it `project.zip`) on your computer and open `notebooks/Endterm_Experience_Level.ipynb` (or the Midterm notebook) in Colab (File > Upload notebook).
2. In that notebook, upload the ZIP itself (Files panel on the left > Upload).
3. Insert a code cell at the top that unzips the ZIP, changes into the project folder and, if needed, installs the pinned packages:

   ```
   !unzip -q -o project.zip -d arbeitnow-experience
   %cd arbeitnow-experience
   !pip install -q -r requirements.txt   # if needed; restart the runtime if Colab asks
   ```

4. Run all cells (Runtime > Run all). The notebook finds `data/` from the project folder, reads only local files and never uses the network. With the pinned versions from requirements.txt the numbers match the saved outputs; other library versions can change them slightly. The Endterm notebook runs grid searches and nested cross-validation: 8 to 10 minutes on a laptop with 20 CPU threads, clearly longer on Colab's two cores.

## Results (Midterm)

From [notebooks/Midterm_Experience_Level.ipynb](../notebooks/Midterm_Experience_Level.ipynb) (all numbers copied from its outputs). Positive class: entry-level.

**Model choice (5-fold stratified CV on the 1408 training rows, highest mean macro-F1; [reports/chosen_model.json](../reports/chosen_model.json)):** SVC(kernel="rbf", C=10, class_weight=None) on all 22 features.

| model (tuned) | CV macro-F1 | fold SD | F1 entry | F1 experienced |
|---|---|---|---|---|
| **SVM (rbf, C=10)** | **0.720** | 0.062 | 0.500 | 0.939 |
| DecisionTree (max_depth=10) | 0.716 | 0.044 | 0.500 | 0.933 |
| LogisticRegression (C=10) | 0.708 | 0.053 | 0.478 | 0.937 |
| KNN (k=1) | 0.673 | 0.035 | 0.434 | 0.912 |
| dummy most_frequent | 0.464 | 0.000 | 0.000 | 0.928 |
| dummy stratified | 0.491 | 0.041 | 0.128 | 0.854 |

The SVM, the tree and LogisticRegression are practically tied (differences below one fold SD); the pre-stated rule decided. One improvement attempt (class_weight="balanced") gave a mean gain of 0.001 in 2 of 5 folds: no change.

**Test rows (353 postings, 47 entry-level, used once):**

| model | accuracy | balanced accuracy | macro-F1 | F1 entry | F1 experienced | precision entry | recall entry |
|---|---|---|---|---|---|---|---|
| **SVM (chosen)** | 0.909 | 0.732 | **0.769** | 0.590 | 0.949 | 0.742 | 0.489 |
| dummy most_frequent | 0.867 | 0.500 | 0.464 | 0.000 | 0.929 | 0.000 | 0.000 |
| dummy stratified | 0.748 | 0.449 | 0.449 | 0.043 | 0.855 | 0.043 | 0.043 |

- Test macro-F1 0.769, bootstrap 95% interval [0.695, 0.835]; the CV estimate 0.720 (fold SD 0.062) lies inside it.
- Goal check on test (not used for any decision): DecisionTree 0.694, KNN 0.733, SVM 0.769 macro-F1, all above both dummies; every class F1 is above both dummies.

**Final results table (notebook section 22): cross-validation and test for the baselines and every model.** The test scores of LogisticRegression, the tree and KNN were computed after the decision was saved and were not used to choose anything.

| model | CV macro-F1 (mean) | CV fold SD | test macro-F1 | test F1 entry | test recall entry | test precision entry |
|---|---|---|---|---|---|---|
| dummy most_frequent | 0.464 | 0.000 | 0.464 | 0.000 | 0.000 | 0.000 |
| dummy stratified | 0.491 | 0.041 | 0.449 | 0.043 | 0.043 | 0.043 |
| LogisticRegression (C=10) | 0.708 | 0.053 | 0.716 | 0.494 | 0.404 | 0.633 |
| DecisionTree (max_depth=10) | 0.716 | 0.044 | 0.694 | 0.456 | 0.383 | 0.562 |
| KNN (k=1) | 0.673 | 0.035 | 0.733 | 0.533 | 0.511 | 0.558 |
| **SVM (rbf, C=10), chosen** | 0.720 | 0.062 | **0.769** | 0.590 | 0.489 | 0.742 |

Every model beats both dummies on cross-validation and on the test rows. The SVM is first on both. LogisticRegression (+0.008), the tree (-0.023) and the SVM (+0.050) score on test within one fold SD of their CV mean; KNN is 0.060 above its CV mean (fold SD 0.035), so its test rank (2nd, after 4th on CV) is likely luck of one small test set.

- Research question: the title adds the most (A -> A+B: +0.149 CV macro-F1, all 5 folds); the description adds +0.043 (4 of 5 folds).
- Company-grouped CV (StratifiedGroupKFold): macro-F1 0.690 instead of 0.720, so part of the score comes from recognising companies.
- Without the seniority-like role tags ("team leader", "chief executives", "directors"): CV macro-F1 0.716 instead of 0.720.
- With the student postings added as entry-level: CV macro-F1 0.897 (an easier task; not used).

## Conclusions (Midterm)

Can the experience level be predicted? Partly yes.

- The model is far better than guessing: macro-F1 0.720 in cross-validation and 0.769 on the test rows, against 0.49 for the dummy.
- It still finds fewer than half of the entry-level postings: recall for entry-level is 0.42 in cross-validation and 0.49 on the test rows.
- Most of the signal is in the title (+0.149 macro-F1); the description adds +0.043.
- So the model is good enough to flag candidate postings for a person to check, and not good enough to label postings automatically.

## Endterm: ensembles, unsupervised analysis, MLP

From [notebooks/Endterm_Experience_Level.ipynb](../notebooks/Endterm_Experience_Level.ipynb) (all numbers copied from its outputs). Slides: [docs/course/slides/Endterm_Slides.pptx](course/slides/Endterm_Slides.pptx).

**Continuity.** The same `jobs_main.csv` (1761 rows, 22 features), the same `split.csv` (1408 train / 353 test; the notebook checks a sha256 fingerprint of its content), the same preprocessing pipeline, the same 5 folds, the same metric (macro-F1) and the same decision rule (highest mean CV macro-F1 on the training rows). The notebook refits the six Midterm models and stops if their cross-validation or test scores differ from the Midterm numbers.

**Change log** (feedback or weakness at the Midterm -> fix -> before/after; details and code in sections 1d, 6h and 8 of the notebook):

| feedback or weakness at the Midterm | fix | before -> after |
|---|---|---|
| Feedback at the defense: try to make the classes equal | Class weights, oversampling and undersampling inside the training folds | Forest 0.709 -> 0.766 with class weights (5 of 5 folds; part of the chosen model); oversampling 0.742; undersampling 0.666 |
| Feedback at the defense: collect more data | Second snapshot of the API (2026-11-11), same frozen rules, 909 new postings used only as extra training rows | No gain: forest CV 0.766 -> 0.758, test 0.815 -> 0.811; the new postings are only 10.6% entry-level |
| Small hand-written grids; SVC gamma never tuned | GridSearchCV over the whole pipeline, wider grids | SVM CV macro-F1 0.720 -> 0.724: no real gain |
| Settings chosen and models compared on the same folds | Nested cross-validation | Optimism measured: forest 0.002, SVM re-tuned 0.028, boosting 0.024, MLP 0.023 |
| Single tree overfits and varies | Random forest, gradient boosting | CV 0.716 -> 0.766; train-CV gap 0.193 -> 0.233 (not fixed) |
| Recall for entry-level 0.42 | Class weights in the grids; threshold check | CV recall 0.420 -> 0.596; missed entry-level 109 -> 76; false alarms 43 -> 74 |
| KNN weak, 78 sparse columns suspected | PCA inside the pipeline | 0.673 -> 0.672: the suspicion was wrong |
| Best three models tied | More families, fold-by-fold comparison | The forest beats the Midterm SVM in 5 of 5 folds (+0.046) |

**Tuned ensembles** (grid search with 5-fold CV on the training rows, preprocessing inside the pipeline):

- RandomForestClassifier, 54 candidates (max_depth, min_samples_leaf, max_features, class_weight; 300 trees): selected max_depth=None, min_samples_leaf=1, max_features="sqrt", class_weight="balanced". CV macro-F1 0.766, fold SD 0.039; nested CV 0.764.
- GradientBoostingClassifier, 54 candidates (n_estimators, learning_rate, max_depth, subsample): selected 400 stages, learning_rate=0.1, max_depth=4, subsample=1.0. CV macro-F1 0.749, fold SD 0.032; nested CV 0.725.

**Unsupervised analysis** (training rows, label not used): PCA needs 21 components for 90% of the variance and only the first component ("long, detailed posting") is stable under refits. KMeans has a silhouette of about 0.1 for every k; with k = 4 (the largest stable k) two groups are meaningful (long senior postings, 1% entry-level; postings with entry wording, 40% entry-level) and two differ only by the import hour. PCA components and cluster distances do not improve the SVM or the forest; the entry-wording group holds 15% of the rows and about 40% of all errors.

**MLP:** one hidden layer of 16 units, alpha=0.1 (32 candidates). The validation score reaches a plateau at about 200 epochs. CV macro-F1 0.735 (fold SD 0.047), 0.688 to 0.735 over six random seeds, nested CV 0.712; worse than the forest in 4 of 5 folds.

**All models, CV and test** (model choice on training data only, saved in [reports/chosen_model_endterm.json](../reports/chosen_model_endterm.json) before the test rows are loaded; table also in [reports/endterm_results.csv](../reports/endterm_results.csv)):

| model | stage | CV macro-F1 (mean) | CV fold SD | test macro-F1 | test F1 entry | test recall entry | test precision entry |
|---|---|---|---|---|---|---|---|
| dummy most_frequent | baseline | 0.464 | 0.000 | 0.464 | 0.000 | 0.000 | 0.000 |
| dummy stratified | baseline | 0.491 | 0.041 | 0.449 | 0.043 | 0.043 | 0.043 |
| LogisticRegression (C=10) | Midterm | 0.708 | 0.053 | 0.716 | 0.494 | 0.404 | 0.633 |
| DecisionTree (max_depth=10) | Midterm | 0.716 | 0.044 | 0.694 | 0.456 | 0.383 | 0.562 |
| KNN (k=1) | Midterm | 0.673 | 0.035 | 0.733 | 0.533 | 0.511 | 0.558 |
| SVM (rbf, C=10), Midterm best | Midterm | 0.720 | 0.062 | 0.769 | 0.590 | 0.489 | 0.742 |
| SVM re-tuned | Endterm | 0.724 | 0.033 | 0.775 | 0.607 | 0.574 | 0.643 |
| **RandomForest, chosen** | Endterm | **0.766** | 0.039 | **0.815** | 0.674 | 0.617 | 0.744 |
| GradientBoosting | Endterm | 0.749 | 0.032 | 0.749 | 0.553 | 0.447 | 0.724 |
| MLP | Endterm | 0.735 | 0.047 | 0.687 | 0.435 | 0.319 | 0.682 |

- Forest on test: macro-F1 0.815, bootstrap 95% interval [0.751, 0.870]. Forest minus Midterm SVM on test: +0.045, interval [-0.014, +0.106].
- Errors: the forest makes about as many out-of-fold errors as the Midterm SVM (150 vs 152) but of a different kind (76 missed entry-level and 74 false alarms, against 109 and 43). 44 of the 188 entry-level training postings and 13 of the 47 in test are missed by all eight models.
- Midterm feedback (section 6h): balancing by class weights is worth +0.057 for the forest; 909 newly collected postings added to the training folds change nothing (CV 0.758, test 0.811). The second snapshot is kept apart from the Midterm data: raw pages in `data/raw_extra/arbeitnow/20261111T162526Z/`, rows in `data/processed/jobs_extra_train.csv`, funnel in [reports/extra_data_report.md](../reports/extra_data_report.md), built by `python -m src.build_extra`.
- Without the two import-time features (`post_hour`, `post_dow`) the forest scores 0.750 in CV instead of 0.766.

**Conclusion.** The experience level can be predicted partly, and better than at the Midterm: the forest finds about 60% of the entry-level postings (42% at the Midterm). It is good enough to suggest candidate postings to a person and not good enough to label postings automatically. Limitations and remaining issues are listed in section 9 of the notebook.

### Plan for the Final

The Final adds the text of the postings: the columns `title` and `description_text` of `jobs_main.csv`, which come from the same Arbeitnow API snapshot (public API, terms followed; see [DATA_CARD.md](../DATA_CARD.md#7-source-check)) and are linked to the same rows by `id`, with the same `split.csv`. Reason: the postings that every model misses are entry-level by words our fixed keyword lists do not contain ("Associate", "Analyst", "Volontär"). Next step: TF-IDF of the title and the description inside the same pipeline. Its value is tested on the same folds with an ablation (structured features, + title text, + description text), the same acceptance rule (mean gain of at least one fold SD, in at least 4 of 5 folds) and a count of how many of the 44 postings missed by all Endterm models it finds.

## Contributions and AI tools

| team member | contribution |
|---|---|
| Alikhan Serik | **Midterm:** API collector (`src/collect_arbeitnow.py`), raw loader and SHA-256 verification (`src/load_raw.py`), target mapping (`src/labels.py`), data card and source check (`DATA_CARD.md`), error analysis and student sensitivity check (Midterm notebook sections 1–4, 17–18, 20, 23–24). **Endterm:** MLP architecture search, epoch learning curves, early-stopping and random-seed stability checks (Section 5), unified CV comparison of all models, permutation importance and model decision freeze (`reports/chosen_model_endterm.json`, Sections 6a–6b, 6f, 6i), test-set evaluation and bootstrap confidence intervals (`reports/endterm_results.csv`, Section 7), Endterm slide deck generation (`docs/course/slides/build_endterm_slides.py`), Endterm defense slides 5 and 6. |
| Altynay Ayazbayeva | **Midterm:** Non-IT scope filter and sample audits (`src/it_filter.py`, `reports/it_filter_audit.md`), leakage checks (`src/leakage.py`, `reports/leakage_checks.md`), feature engineering (`src/features.py`, `src/text_utils.py`, `src/config.py`), EDA, DecisionTree and KNN tuning, feature-group ablation (Midterm notebook sections 5, 10b–10c, 12). **Endterm:** Pipeline `GridSearchCV` setup and re-tuned SVM with `gamma` (Section 2), RandomForest and GradientBoosting tuning, tree/stage curves and nested cross-validation (Section 3), unsupervised analysis with PCA and KMeans stability and error linkage (Section 4), Endterm defense slides 3 and 4. |
| Alizhan Toleukhan | **Midterm:** Dataset build and fixed stratified split (`src/build_dataset.py`, `src/reports.py`, `data/processed/split.csv`), `pytest` suite (`tests/`), preprocessing pipeline (`ColumnTransformer`), metric validation, baselines, LogisticRegression and SVC tuning, company-grouped CV (`StratifiedGroupKFold`), Midterm test evaluation (Midterm notebook sections 6–9, 10a, 10d, 11, 13–16, 19, 21–22). **Endterm:** Continuity and Midterm reproduction checks (Section 1), second API snapshot and extra training data pipeline (`src/build_extra.py`, `reports/extra_data_report.md`), class-balancing experiments and learning curve (Section 6h), cross-model error analysis, 44 missed postings and threshold check (Sections 6c–6e, 6g), change log, conclusions, limitations and Final TF-IDF plan (Sections 8–9), Endterm defense slides 1, 2, 7 and 8. |

**Final stage:**

| team member | contribution at the Final |
|---|---|
| Alikhan Serik | Pretrained text component: choice of multilingual-e5, chunked encoding and embedding cache (`src/text_embed.py`), embedding checks (Final notebook section 4), local app (`app/streamlit_app.py`, `src/predict.py`), app demo |
| Altynay Ayazbayeva | TF-IDF text model and contact masking (`src/text_prep.py`, `src/modeling.py`), stacking and the ablation (sections 3 and 6), company-grouped and extra-data checks, written report (`docs/course/Final_Report.md`) |
| Alizhan Toleukhan | Continuity checks, threshold search and PR-AUC protocol (`src/evaluation.py`, section 5), decision file, hypothesis test, test evaluation and error analysis (sections 7–10), run-to-run variation (section 11), slides |

AI tools, Final: Claude Code (Anthropic) drafted most of the new code of the Final (`src/text_prep.py`, `src/text_embed.py`, `src/modeling.py`, `src/evaluation.py`, `src/predict.py`, `src/train_final.py`, `app/streamlit_app.py`, the new tests), the Final notebook, the report and the slide builder, following our Endterm plan and the proctor's feedback. The team reviewed the code, re-ran the notebook and the tests, checked the reported numbers against the outputs and tried the app on new postings.

AI tools, Midterm and Endterm:

- All machine learning code, feature engineering, preprocessing pipelines, hyperparameter tuning, unsupervised analysis (PCA and KMeans), MLP experiments and error analysis were written and run by the team.
- Claude Code (Anthropic), Midterm: used to assist with boilerplate `pytest` unit tests in `tests/`, `matplotlib` figure styling, `python-pptx` slide layout (`docs/course/slides/build_slides.py`) and polishing the English wording of the documentation.
- Claude Code (Anthropic), Endterm: used to assist with `matplotlib` figure layout, formatting markdown tables, polishing the English prose in the notebook and README, and generating the `python-pptx` layout for `docs/course/slides/build_endterm_slides.py`, as well as cross-checking that reported numbers match the notebook outputs. No other AI tools were used, and the team is prepared to explain every part of the work independently.
