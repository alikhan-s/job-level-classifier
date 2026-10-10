# arbeitnow-experience

Authors: Alikhan Serik, Altynay Ayazbayeva, Alizhan Toleukhan

Course: Machine Learning, Astana IT University (midterm project)

Data collected: 2026-10-10, 04:03:28–04:05:53 UTC (Arbeitnow snapshot 20261010T040328Z)

AITU Machine Learning midterm: predicting the experience level (entry-level vs experienced) of non-IT job postings from the Arbeitnow Job Board API. Our design decisions are summarised in [Design decisions](#design-decisions).

## Question

Can the experience level (entry-level vs experienced) of a non-IT vacancy be predicted from its title, company, location, tags, publication date and description?

## Design decisions

We fixed these decisions before modelling; the notebook follows them.

- **Data and unit.** One source, the public Arbeitnow Job Board API (no key); one observation = one job posting, `id` = the Arbeitnow slug. A second source (Jobicy) was planned only for the case of fewer than 1500 rows and was not needed.
- **Target.** y = 1 for entry-level, y = 0 for experienced, derived only from the `job_types` field by [src/labels.py](src/labels.py). Postings without a level string ("none") and postings with both an entry and an experienced string ("conflict") are excluded. Student-type postings (internships, working students, Werkstudent, Praktikum, Ausbildung, apprenticeships, thesis) are excluded from the main dataset and kept in `data/processed/jobs_students_sensitivity.csv` (y = 1) for a sensitivity check only; when a posting carries a student string, "student" wins. `job_types` is never a feature in any form.
- **Scope: non-IT postings only.** [src/it_filter.py](src/it_filter.py) decides from the title and the tags only, never from `job_types` or the label (summary in [Scope rule](#scope-rule-non-it-only)). The rules were fixed on 2026-10-10 after two audits of samples; the label mapping and the filter were not changed afterwards.
- **Features.** Structured columns plus hand-made features from the title and the description (lengths, keyword flags and counts, years of experience, language); no TF-IDF or embeddings. All keyword and cue lists are fixed in [src/config.py](src/config.py) before modelling and are never tuned on results.
- **Leakage rules.** Tags that are level words (labelled ENTRY / EXPERIENCED / STUDENT by the label tables, or professional, einstieg, junior, senior, mid; see [reports/leakage_checks.md](reports/leakage_checks.md)) are ignored when tag features are built. Seniority-like role tags ("team leader", "chief executives", "directors") are job-function categories, not the `job_types` field (only 59 of the 102 "team leader" main rows also have "teamleitung" in `job_types`, and 3 are entry), so we keep them; replacing them by "none" changes CV macro-F1 only from 0.720 to 0.716 (notebook section 12).
- **Fixed split.** One stratified 80/20 split with random_state=42, stored in [data/processed/split.csv](data/processed/split.csv) and never regenerated silently.
- **Cross-validation.** StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on the training rows only, with all preprocessing inside one sklearn Pipeline; StratifiedGroupKFold grouped by company as an extension.
- **Baselines and models.** DummyClassifier (most_frequent; stratified, random_state=42); LogisticRegression as the reference, DecisionTreeClassifier, KNeighborsClassifier and SVC (the last two on scaled features). random_state=42 everywhere.
- **Model choice.** The model with the highest mean CV macro-F1 is chosen; F1 per class, precision and recall for entry-level, balanced accuracy and accuracy are reported next to it.
- **Test rows.** The test rows were used exactly once, in the final section of the notebook, after the decision was saved in [reports/chosen_model.json](reports/chosen_model.json). The notebook never uses the network.

## Sources and terms

- Endpoint: https://www.arbeitnow.com/api/job-board-api (public, no key). Data from [Arbeitnow](https://www.arbeitnow.com).
- Terms, as returned by the API (`meta.terms`, stored in the snapshot's manifest.json): "This is a free public API for jobs, please do not abuse. I would appreciate linking back to the site. By using the API, you agree to the terms of service present on Arbeitnow.com"
- The project is educational and non-commercial; requests send the User-Agent "AITU-ML-course-project (educational, non-commercial)" with 1.5 s between requests.
- Jobicy (the planned second source) was not used: the main dataset has more than 1500 rows.

## Collection

- Code: [src/collect_arbeitnow.py](src/collect_arbeitnow.py) (`python -m src.collect_arbeitnow`). Each run writes a new folder `data/raw/arbeitnow/<UTC timestamp>/` with every response body byte for byte and a `manifest.json` (URLs, HTTP status, timestamps, sizes, sha256). Raw files are never edited; [src/load_raw.py](src/load_raw.py) verifies every sha256 and merges snapshots by slug (first sighting wins).

| snapshot (UTC) | started | finished | pages | job objects | stop reason |
|---|---|---|---|---|---|
| 20261010T040328Z | 2026-10-10T04:03:28Z | 2026-10-10T04:05:53Z | 69 | 7291 | no_next_link |

## Observation unit

One job posting; `id` = the Arbeitnow slug.

## Target definition

- y = 1 for entry-level, y = 0 for experienced, derived ONLY from the posting's `job_types` list by [src/labels.py](src/labels.py). Each job_types string is mapped to ENTRY, EXPERIENCED, STUDENT or OTHER (exact table lookup, then a word-boundary keyword fallback, else OTHER; tables in [src/config.py](src/config.py), every addition listed in [reports/job_types_mapping.csv](reports/job_types_mapping.csv)). A posting is "student" if any string is STUDENT, "conflict" if it has ENTRY and EXPERIENCED strings, else "entry", "experienced" or "none".
- Main strings: ENTRY = berufseinstieg, entry, traineeship, trainee-programm, trainee; EXPERIENCED = berufserfahren, experienced, professional / experienced, teamleitung, mid, manager, executive, geschäftsleitung, mid-senior, director.
- Excluded: "none" (no level string), "conflict" (none in this data), and student-type postings (internships, working students, Werkstudent, Praktikum, Ausbildung, apprenticeships, thesis). Non-IT student postings are kept separately in `data/processed/jobs_students_sensitivity.csv` (y = 1) for a sensitivity check only.
- `job_types` is never a feature in any form.
- Label noise: the label is the employer's choice. Example: "Junior Flutter Developer (m/w/d) – Bling" is labelled `berufserfahren` (experienced) by the employer.

## Scope rule (non-IT only)

[src/it_filter.py](src/it_filter.py) decides from the title and the tags only (never from job_types or the label); its rules were fixed after two audits of samples ([reports/it_filter_audit.md](reports/it_filter_audit.md)):

- Tags: IT if any tag is an IT tag (software development, it security, sap/erp consulting, python, ...); the bare tag "it" and "engineering" alone are not IT.
- Title: ROLE terms name an IT job (developer, data engineer, solution architect, cto, ...); DOMAIN terms name an IT topic (software, SAP, ERP, Microsoft, the "IT" token, ...).
- Exceptions are removed from the title first. With a SALES exception (sales, vertrieb, business development, account executive, account manager) only a ROLE term makes the posting IT; with a DEVELOPMENT exception (produktentwicklung, projektentwicklung, personalentwicklung, ...) a ROLE or DOMAIN term does; in both cases the tags are ignored.
- "entwickler" counts only standalone or after an IT prefix (Softwareentwickler, SAP-Entwickler, not Hardwareentwickler); an AI rule catches titles such as "KI-Architekt" or "AI Solutions Engineer".

## Features

Built by [src/features.py](src/features.py); definitions also in `data/processed/feature_columns.json`, missing shares in [reports/dataset_report.md](reports/dataset_report.md). Keyword and cue lists are fixed in [src/config.py](src/config.py) before modelling. No TF-IDF or embeddings.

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
| n_entry_cues | C description | numeric | number of distinct ENTRY_CUES phrases in the description (src/config.py) |
| n_senior_cues | C description | numeric | number of distinct SENIOR_CUES phrases in the description (src/config.py) |
| n_degree_cues | C description | numeric | number of distinct DEGREE_CUES phrases in the description (src/config.py) |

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

Fixed split ([data/processed/split.csv](data/processed/split.csv), stratified 80/20, random_state=42): train 1408 rows (188 entry), test 353 rows (47 entry).

## Known limitations

- Pagination ran over a live list: the snapshot 20261010T040328Z has 7291 job objects for 6790 unique slugs (the page size changed from 325 to 100 after page 2 and pages overlapped), so a few postings may have been missed. Snapshots from later days are merged by slug.
- "Hilfstätigkeit / Student" is one combined source category (helper jobs and students), so the student sensitivity set (data/processed/jobs_students_sensitivity.csv) contains both.
- 165 postings whose job_types are marked both entry and student (internships, working-student jobs, apprenticeships) were treated as student ("student wins"; see reports/label_cooccurrence.md).
- Some non-IT roles at software companies are excluded as IT because of company-wide tags: 117 entry/experienced postings are IT only because of their tags (reports/it_tag_only_main.md).
- The IT filter is rule-based (title terms, exceptions and tags in src/config.py) and audited by samples in reports/it_filter_audit.md; it can misclassify individual postings.
- `created_at` looks like the import time, not the publication date: the 6790 postings have only 2071 distinct timestamps, 5962 of them share their exact second with another posting (up to 43 in one second), and all fall between 2026-10-03 and 2026-10-10. post_dow and post_hour therefore describe the import schedule more than the employer.
- Only postings open at collection time are included (one collection run, one week of created_at values).
- German market: Arbeitnow is a German job board (a few postings are in Switzerland, France or the UK) and 82% of the main descriptions are German, so results may not transfer to other markets.
- The same job can appear twice, posted in German and in English (different titles, so the exact-duplicate rule keeps both).
- All keyword and cue lists are hand-made (fixed before modelling, never tuned on results); they miss synonyms and can match unrelated words.
- The label is a single category chosen by the employer and can be wrong (see the Flutter example above).
- Tags that are level words (reports/leakage_checks.md, check 1) are ignored when building tag features to avoid leakage.
- Seniority-like role tags ("team leader", "chief executives", "directors") stay allowed in primary_tag: they are job-function categories, not the job_types field (only 59 of the 102 "team leader" main rows also have "teamleitung" in job_types, and 3 are entry). They are still strongly associated with the experienced class, so the notebook measures their effect in a sensitivity check.

## How to reproduce

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m src.collect_arbeitnow        # optional: adds a new raw snapshot (uses the network)
python -m src.build_dataset            # rebuilds data/processed and reports/ from data/raw
python -m pytest                       # all tests
jupyter notebook notebooks/Midterm_Experience_Level.ipynb   # kernel "Python 3"; no network
```

`python -m src.build_dataset` never overwrites `data/processed/split.csv`; if the set of main ids changes (for example after a new snapshot) it stops with an error, and `--resplit` regenerates the split only while no model has been evaluated on the test rows.

## Repository contents

- `src/`: collector (`collect_arbeitnow.py`), raw loader (`load_raw.py`), target mapping (`labels.py`), non-IT filter (`it_filter.py`), word lists and paths (`config.py`), text helpers (`text_utils.py`), features (`features.py`), leakage checks (`leakage.py`), report writers (`reports.py`) and the build (`build_dataset.py`).
- `tests/`: pytest suite for the collector, loader, labels, filter, text helpers, features and the build.
- `data/raw/arbeitnow/<UTC timestamp>/`: API responses exactly as received, with `manifest.json` (sha256 of every page).
- `data/processed/`: `jobs_main.csv`, `jobs_students_sensitivity.csv`, `split.csv`, `feature_columns.json`.
- `reports/`: `collection_report.md` (snapshots, API terms, funnel), `dataset_report.md` (classes, split, features), `job_types_mapping.csv` (category of every job_types string), `label_cooccurrence.md`, `it_filter_audit.md` (rule, counts, samples), `it_tag_only_main.md`, `leakage_checks.md`, `vocab_job_types.csv` and `vocab_tags.csv` (vocabularies), `chosen_model.json` (the model decision).
- `notebooks/Midterm_Experience_Level.ipynb`: the analysis, with saved outputs.

## Run in Google Colab

Each Colab notebook has its own runtime, so the files must be unzipped inside the notebook that runs the analysis:

1. Unzip `ML_Midterm_Arbeitnow_ExperienceLevel.zip` on your computer and open `notebooks/Midterm_Experience_Level.ipynb` in Colab (File > Upload notebook).
2. In that notebook, upload the ZIP itself (Files panel on the left > Upload).
3. Insert a code cell at the top that unzips the ZIP, changes into the project folder and, if needed, installs the pinned packages:

   ```
   !unzip -q -o ML_Midterm_Arbeitnow_ExperienceLevel.zip -d arbeitnow-experience
   %cd arbeitnow-experience
   !pip install -q -r requirements.txt   # if needed; restart the runtime if Colab asks
   ```

4. Run all cells (Runtime > Run all). The notebook finds `data/` from the project folder, reads only local files and never uses the network. With the pinned versions from requirements.txt the numbers match the saved outputs; other library versions can change them slightly.

## Results

From [notebooks/Midterm_Experience_Level.ipynb](notebooks/Midterm_Experience_Level.ipynb) (all numbers copied from its outputs). Positive class: entry-level.

**Model choice (5-fold stratified CV on the 1408 training rows, highest mean macro-F1; [reports/chosen_model.json](reports/chosen_model.json)):** SVC(kernel="rbf", C=10, class_weight=None) on all 22 features.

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
- Research question: the title adds the most (A -> A+B: +0.149 CV macro-F1, all 5 folds); the description adds +0.043 (4 of 5 folds).
- Company-grouped CV (StratifiedGroupKFold): macro-F1 0.690 instead of 0.720, so part of the score comes from recognising companies.
- Without the seniority-like role tags ("team leader", "chief executives", "directors"): CV macro-F1 0.716 instead of 0.720.
- With the student postings added as entry-level: CV macro-F1 0.897 (an easier task; not used).
