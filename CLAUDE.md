# Project: Predicting the experience level of non-IT job postings (AITU Machine Learning, midterm)

## Question
Can the experience level (entry-level vs experienced) of a non-IT vacancy be predicted from its title, company, location, tags, publication date and description?

## Fixed decisions (ask the user before changing any of them)
- Main source: Arbeitnow public Job Board API, https://www.arbeitnow.com/api/job-board-api (no key). Second source Jobicy ONLY if the main dataset has fewer than 1500 rows after repeated collection on several days.
- Observation unit: one job posting. id = Arbeitnow slug.
- Target y: 1 = entry_level, 0 = experienced, derived ONLY from job_types by src/labels.py.
  - Rows with no level ("none") or with both entry and experienced strings ("conflict") are excluded.
  - Student-type postings (student, intern, working student, Werkstudent, Praktikum, Ausbildung, apprenticeship, thesis) are EXCLUDED from the main dataset and kept in data/processed/jobs_students_sensitivity.csv, labelled entry_level, for a sensitivity check only.
- job_types (and any level_raw column) is never a feature, in any form: it is the source of the target.
- Scope: non-IT postings only, decided by src/it_filter.py from tags and title. The filter never looks at job_types or the label.
- Features: structured columns plus hand-made numeric features from title and description (lengths, keyword counts, years of experience, language). No TF-IDF or embeddings at this stage.
- Split: one fixed stratified 80/20 split, random_state=42, stored in data/processed/split.csv and never regenerated silently. Test rows are used exactly once, in the final section of the notebook.
- CV: StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on training rows only. Extension: StratifiedGroupKFold grouped by company.
- Baselines: DummyClassifier(strategy="most_frequent") and DummyClassifier(strategy="stratified", random_state=42).
- Models: LogisticRegression (Week 2 reference), DecisionTreeClassifier, KNeighborsClassifier (scaled), SVC (scaled). All preprocessing inside one sklearn Pipeline.
- Model choice: highest mean CV macro-F1. Also report F1 per class, precision and recall for entry-level, balanced accuracy, accuracy.
- Course scope: tools from Lectures 1-4 and Demo notebooks W2-W4, plus F1 (explained from scratch). Anything new gets a "New tool -" explanation in the notebook, like the demos.
- random_state=42 everywhere. The notebook never uses the network.

## Notebook style (like the course Demo notebooks)
- English. Plan and "Words you will meet" table at the top.
- Every output is followed by a short "What we see:" markdown cell with the actual numbers from that output.
- Coefficients and importances describe associations in this sample, not causes.

## Layout
- src/: collect_arbeitnow.py, load_raw.py, labels.py, it_filter.py, config.py, text_utils.py, features.py, build_dataset.py
- data/raw/<source>/<UTC timestamp>/: responses exactly as received + manifest.json. NEVER edit or delete anything here.
- data/interim/, data/processed/: generated tables
- reports/: generated reports
- notebooks/Midterm_Experience_Level.ipynb
- tests/: pytest

## Rules
- Never invent numbers in text: copy them from executed outputs, then re-run to confirm they still match.
- Keyword and word lists are fixed in src/config.py before modelling and are never tuned on results.
- Commit after each step that produces working code.

## Filter and leakage decisions (frozen 2026-10-10)
- Tags: a posting is IT if any normalized tag is in IT_TAGS (brief list plus additions; the bare tag "it" is excluded, "engineering" alone is not IT) - unless its title has an exception phrase, then tags are ignored.
- Title terms: ROLE terms name an IT job (developer, data engineer, solution architect, cto, ...); DOMAIN terms name an IT topic or technology (software, SAP, ERP, Microsoft, the "IT" token, ...); without exceptions any ROLE or DOMAIN term makes the posting IT.
- Exceptions are removed from the title first: with a SALES exception (sales, vertrieb*, business develop*, account executive, account manager) only a ROLE term in the rest makes it IT; with a DEVELOPMENT exception (produktentwickl*, projektentwickl*, personalentwickl*, ...) a ROLE or DOMAIN term does.
- "entwickler" is a ROLE term only standalone or after an IT prefix (software, anwendungs, web, sap, java, ...); "informatik" matches inside compounds.
- AI rule (ROLE): an AI word (ai, ki, genai, llm, agentic, machine learning, artificial intelligence) together with engineer / ingenieur / architect / architekt / developer / entwickler, also inside compounds.
- The IT filter and the label mapping are frozen; later steps must not change src/it_filter.py, src/labels.py or their word lists.
- Tags that are level words (see reports/leakage_checks.md) are ignored when building tag features.
- README limitations must include: (1) pagination over a live list (7291 job objects for 6790 unique slugs); (2) 'Hilfstätigkeit / Student' is one combined source category; (3) 165 postings marked both entry and student were treated as student; (4) some non-IT roles at software companies are excluded as IT because of company-wide tags (count from reports/it_tag_only_main.md); (5) the IT filter is rule-based and audited by samples in reports/it_filter_audit.md.
- Seniority-like role tags ("team leader", "chief executives", "directors") are job-function categories, not the job_types field (only 59 of the 102 "team leader" main rows also have "teamleitung" in job_types, and 3 are entry), so they remain allowed in primary_tag (decided 2026-10-10). The notebook measures their effect in a sensitivity check.
