# Predicting the Experience Level of Non-IT Job Postings

**Project report.** Machine Learning Algorithms, Astana IT University (Midterm and Endterm stages)

Authors: Alikhan Serik, Altynay Ayazbayeva, Alizhan Toleukhan

Data collected: 2026-10-10, 04:03:28–04:05:53 UTC (Arbeitnow snapshot 20261010T040328Z)

All numbers in this report are copied from the executed notebooks `notebooks/Midterm_Experience_Level.ipynb` and `notebooks/Endterm_Experience_Level.ipynb`, from `README.md` or from the files in `reports/`. Sections 1–15 describe the data and the Midterm stage; Section 16 reports the Endterm stage.

## 1. The question and why it matters

Our question is: **can the experience level (entry-level vs experienced) of a non-IT vacancy be predicted from its title, company, location, tags, publication date and description?**

Job boards let employers mark the level of a job, but many postings leave this field empty: 3122 of the 6790 unique postings in our snapshot have no level string. People at the start of their career, such as graduates or career changers, want to find entry-level jobs quickly. A model that reads the posting and predicts the level could fill the gap or flag postings whose stated level does not match the text. Most public examples of job-data projects are about IT jobs. We look at the other part of the market: marketing, finance, sales, engineering, customer service and similar roles.

We treat this as binary classification. A classifier is a model that assigns each posting to one of two classes: entry-level (y = 1) or experienced (y = 0).

## 2. Data source and collection

**Source.** We use the public Arbeitnow Job Board API (https://www.arbeitnow.com/api/job-board-api). It needs no key. The API returns its terms with every response, and we keep them in the snapshot's `manifest.json`: "This is a free public API for jobs, please do not abuse. I would appreciate linking back to the site. By using the API, you agree to the terms of service present on Arbeitnow.com". The project is educational and non-commercial. We link back to arbeitnow.com in the README.

**Data card and source check.** `DATA_CARD.md` in the repository root is the data card: the source and its link, what one row describes, every raw API field and every column of `jobs_main.csv`, the collection, the rows before and after cleaning, and the source check. The source check has three parts. (1) robots.txt: https://www.arbeitnow.com/robots.txt, read on 2026-11-10, contains `User-agent: *`, an empty `Disallow:` and `Disallow: /*?__hstc`, so the API path is allowed. (2) Terms: the terms quoted above; we made one run of 69 requests with 1.5 s between them and needed no key or login. (3) No data about private people: the rows are job postings published by companies, and we collect no applicant or user data. 188 of the 1761 descriptions (10.7%) contain a phone-like number, often next to the name of an HR contact or recruiter that the employer put in the ad; 0 contain a complete e-mail address. We do not use these contacts: from the description we derive only lengths, keyword counts, years of experience and the language.

**Collector.** `src/collect_arbeitnow.py` requests the pages `?page=1`, `?page=2`, and so on. It waits 1.5 s between requests and gives up on a request after a 30 s timeout. On a connection error, HTTP 429 (too many requests) or a server error it retries up to 4 times with waits of 2, 4, 8 and 16 s, and it follows the server's Retry-After header when one is sent. It stops when a page is empty, when the response has no link to a next page, or when the server returns the same first posting twice. Every response body is saved byte for byte as `page_001.json`, `page_002.json`, and so on. A `manifest.json` stores, for every page, the URL, HTTP status, time, size in bytes and a sha256 hash. A sha256 hash is a fingerprint of a file: if one byte changes, the hash changes. Our loader (`src/load_raw.py`) checks every hash before it reads a page.

**Size.** We collected one snapshot on 2026-10-10 between 04:03:28 and 04:05:53 UTC: 69 pages with 7291 job objects. The collection stopped normally because the last page had no next link (section 1). Because the list was live while we paged through it, some postings appeared on two pages; after merging by slug there are 6790 unique postings.

**Why we keep a raw snapshot.** The API says that jobs are updated every hour, so the same request gives different data an hour later. With the raw pages saved, anyone can rebuild our exact dataset with `python -m src.build_dataset`, without the network. The hashes show that the raw files were never edited.

## 3. Target definition

Each posting has a field `job_types`, a list of strings chosen by the employer, for example `["Full Time", "berufserfahren"]`. The experience level comes only from this field.

**Mapping.** `src/labels.py` normalises every string (lower case, single spaces) and puts it into one category: ENTRY, EXPERIENCED, STUDENT or OTHER. It first looks the string up in fixed tables and then tries a keyword match with word boundaries. Of the 89 distinct strings, 5 are ENTRY, 12 EXPERIENCED, 20 STUDENT and 52 OTHER (`reports/job_types_mapping.csv`).

| category | most frequent strings (postings) |
|---|---|
| ENTRY | berufseinstieg (290), entry (163), traineeship (31), trainee-programm (26) |
| EXPERIENCED | berufserfahren (1293), experienced (592), professional / experienced (214), teamleitung (169) |
| STUDENT | internship (341), working student (332), praktikum (266), werkstudent (204) |
| OTHER | unbefristeter arbeitsvertrag (3207), full time (1150), permanent (514) |

OTHER strings describe the contract or schedule and carry no level. A posting gets the label "student" if any string is STUDENT, "conflict" if it has both ENTRY and EXPERIENCED strings, otherwise "entry", "experienced" or "none". Over the 6790 unique postings this gives 305 entry, 2461 experienced, 902 student, 0 conflict and 3122 none.

**Exclusions.** We exclude "none", because these postings carry no level information. We would exclude "conflict" because the employer gave two answers, but there were no such postings. We exclude student-type postings (internships, working students, apprenticeships, thesis jobs). They are a different kind of job: their titles give them away ("Werkstudent", "Praktikum"), so they would make the task much easier without telling us anything about ordinary entry-level jobs. When a posting carries both an ENTRY and a STUDENT string, the student label wins; this happened for 165 postings (`reports/label_cooccurrence.md`).

**Student sensitivity set.** The 755 non-IT student postings (after duplicate removal) are stored in `data/processed/jobs_students_sensitivity.csv` with y = 1. We use them only once, in a sensitivity check (section 20).

**Label noise.** Label noise means that some labels are wrong. Here the label is a single choice by the employer, and it is sometimes surprising. For example, the IT posting "Junior Flutter Developer (m/w/d) – Bling" is labelled `berufserfahren` (experienced). In our own data, the most confident mistakes of the final model are postings labelled entry-level with titles such as "Projektleiter (m/w/d)" or "Bezirksleiter" (section 17).

## 4. Scope: deciding what is "non-IT"

We study non-IT jobs only, so IT postings must be removed. `src/it_filter.py` decides this with fixed rules that use only the title and the tags. It never looks at `job_types` or the label.

- **Tags.** A posting is IT if one of its tags is an IT tag, such as "software development", "it security", "sap/erp consulting" or "python". The tag "engineering" alone does not count, because it also covers mechanical and materials engineering. The bare tag "it" does not count either, because it also appears on clearly non-IT jobs such as "Kuvertieroperator".
- **Title terms.** ROLE terms name an IT job, for example developer, data engineer, solution architect or cto. DOMAIN terms name an IT topic or technology, for example software, SAP, ERP, Microsoft or the token "IT". The audit lists 49 ROLE phrases and 49 DOMAIN phrases plus a few whole words (`reports/it_filter_audit.md`).
- **Exceptions.** Sales and development words are removed from the title first. With a SALES exception (sales, vertrieb, business development, account executive, account manager) the posting is IT only if a ROLE term remains, so "Software Sales Consultant" stays non-IT and "Software Developer Vertriebssysteme" is IT. With a DEVELOPMENT exception (Produktentwicklung, Projektentwicklung, Personalentwicklung and similar) a ROLE or DOMAIN term is needed, so "Projektentwickler Immobilien" (real estate) stays non-IT. In both cases the tags are ignored.
- **"entwickler".** The German word for developer counts only on its own or after an IT prefix: "Softwareentwickler" and "SAP-Entwickler" are IT, "Hardwareentwickler" and "Rezepturentwickler" are not.
- **AI rule.** A title with an AI word (AI, KI, GenAI, LLM, machine learning, ...) and an engineering word (engineer, Ingenieur, architect, developer, Entwickler) is IT, for example "KI-Architekt" or "AI Solutions Engineer". "AI Creative Strategist" is not.

**Audit.** We checked the rules on random samples of 40 IT and 40 non-IT titles. We changed only the rules, never single rows, and fixed them on 2026-10-10 after two audit rounds. Over all 6790 postings, 180 are IT by tags only, 1044 by title only, 740 by both, and 4826 are non-IT.

**Known errors.** 117 entry/experienced postings are IT only because of their tags (`reports/it_tag_only_main.md`). Some of them are non-IT roles at software companies whose tags describe the company, not the job; they are removed although they belong in our scope. In the other direction, a French developer posting ("Dévelopeur(euse) Logiciel C#") passed the filter because none of our terms covers the French spelling (section 17). We kept these errors visible instead of fixing single rows.

## 5. Leakage checks

Leakage means that information about the answer gets into the inputs, so the model looks better than it is. We took four steps.

1. **`job_types` is never a feature.** The processed tables do not contain it, and the feature code checks that no forbidden column (job_types, label, y, url and others) is used.
2. **Level-word tags are ignored.** Some tags repeat the level, for example "senior" or "management". A tag counts as a level word if the label tables map it to a level, or if it is professional, einstieg, junior, senior or mid. 130 main rows (7.4%) have at least one such tag; the most common is "management" (106 rows). These tags are skipped when tag features are built (`reports/leakage_checks.md`).
3. **Descriptions.** We searched the descriptions for template lines such as "Karrierestufe: ..." that could copy the level field. Only 2 main rows (0.1%) have such a line, below the 1% threshold we set in advance, and the string "professional / experienced" appears in 0 descriptions.
4. **Role tags kept and measured.** The tags "team leader", "chief executives" and "directors" sound senior, but they are job-function categories and not the `job_types` field: only 59 of the 102 "team leader" main rows also have "teamleitung" in `job_types`, and 3 are entry. We kept them and measured their effect. Replacing them by "none" in the 92 affected training rows changes the cross-validated macro-F1 only from 0.720 to 0.716 (section 12).

## 6. Final dataset

| step | rows |
|---|---|
| job objects in all pages | 7291 |
| unique slugs | 6790 |
| label = entry / experienced / student / conflict / none | 305 / 2461 / 902 / 0 / 3122 |
| entry + experienced | 2766 |
| IT (removed) | 986 |
| non-IT | 1780 |
| exact duplicates removed (same company, title and location) | 15 |
| duplicate groups with disagreeing labels dropped (rows) | 4 |
| **final main rows** | **1761** |
| entry (y = 1) | 235 (13.3%) |
| experienced (y = 0) | 1526 (86.7%) |
| student sensitivity set (y = 1) | 755 |

The classes are imbalanced: only 13.3% of the postings are entry-level. Class imbalance means one class is much rarer than the other, which matters for the choice of metric (section 9).

We made one fixed stratified split: 80% of the rows for training and 20% for testing, with random_state=42, stored in `data/processed/split.csv`. Stratified means the class shares are kept the same in both parts. The training part has 1408 rows (188 entry-level), the test part 353 rows (47 entry-level). The entry-level share is 0.133 in the full data, 0.134 in train and 0.133 in test (section 4). The test rows were not used until section 21.

## 7. Features

We built 22 hand-made features in three groups: A = metadata, B = title, C = description (`src/features.py`). There is no TF-IDF and no word embedding. All keyword and cue lists were fixed in `src/config.py` before modelling and were never tuned on results.

| feature | group | type | meaning |
|---|---|---|---|
| remote | A | binary | the posting is marked remote |
| city | A | categorical | text before the first comma of the location; spelling variants merged (Munich -> München); remote or empty values -> "unspecified" |
| company | A | categorical | company name |
| primary_tag | A | categorical | first tag that is not "Remote", not a degree and not a level word; "none" if there is none |
| n_tags | A | numeric | number of tags, without level-word tags |
| post_dow | A | categorical | weekday of created_at (Europe/Berlin time) |
| post_hour | A | numeric | hour of created_at (Europe/Berlin time) |
| title_n_words | B | numeric | number of words in the title |
| title_junior | B | binary | title contains junior, jr., einsteiger, entry, graduate, absolvent or trainee |
| title_senior | B | binary | title contains senior, sr., lead, head, leiter, leitung, principal, director, chief, vice president or vp |
| title_manager | B | binary | title contains manager or managerin |
| title_assistant | B | binary | title contains assistant, assistenz, helfer or aushilfe |
| title_student_word | B | binary | title contains werkstudent, praktik, intern, ausbildung, azubi or student |
| title_gender_marker | B | binary | title has a German gender marker such as (m/w/d) |
| desc_n_chars | C | numeric | length of the cleaned description in characters |
| desc_n_bullets | C | numeric | number of bullet points in the description |
| desc_lang_de | C | binary | the description is German (by stopword counts) |
| years_mentioned | C | binary | the description states a required number of years of experience |
| years_min | C | numeric | smallest required number of years found; missing if none |
| n_entry_cues | C | numeric | number of distinct entry-level phrases (for example "Berufseinsteiger", "first experience") |
| n_senior_cues | C | numeric | number of distinct senior phrases (for example "mehrjährige", "track record") |
| n_degree_cues | C | numeric | number of distinct degree phrases (for example "Studium", "bachelor") |

A binary feature takes only the values 0 and 1. A categorical feature is a text value such as a city name. The training rows already show strong patterns: 0.729 of the 70 titles with a junior word are entry-level, but only 0.021 of the 535 titles with a senior word (section 5). These are associations in our sample, not causes.

## 8. Preprocessing

All preprocessing sits inside one scikit-learn Pipeline together with the model. A Pipeline chains the preparation steps and the model, so in cross-validation every step is fitted on the training folds only and nothing from the validation fold leaks into fitting. The recipe has four parts (section 6):

- **Description length.** `desc_n_chars` has a long right tail: in the training rows the mean is 3529.9 characters, above the median of 3350.5, and the maximum is 9994.0. We take log1p (the logarithm of 1 + x), which pulls in the long tail, and then scale it.
- **Numeric features.** Missing values are filled with the median of the training rows, then the features are scaled. Scaling (standardising) subtracts the mean and divides by the standard deviation, so all numeric features have a similar range. `years_min` is missing in 75.0% of the rows, so it is filled with the median 3.0, and the flag `years_mentioned` keeps the information that no years were stated.
- **Binary flags.** They are filled with the most frequent value and **not scaled**. They are already on a 0/1 scale, like the one-hot columns. Scaling a rare flag would turn its 1s into large values, and that single flag would then dominate the distances that KNN and SVM compute.
- **Categorical features.** One-hot encoding turns a text column into one 0/1 column per value. Values seen fewer than 10 times in the training rows are merged into one "infrequent" column, and new values at prediction time (for example a company the model has never seen) land there too. City gives 15 columns (369 cities in train, 355 merged), company 7 columns (962 companies, 956 merged), primary_tag 31 columns (218 tags, 188 merged) and post_dow 7 columns.

In total the 22 input features become 78 columns.

## 9. Models and evaluation protocol

**Baselines.** A baseline is a model that ignores the inputs; every real model must beat it. We use two DummyClassifiers: "most_frequent" always predicts experienced, and "stratified" guesses at random with the class shares of the training data.

**Models and grids.** We tuned four model families, each in its own loop (section 10):

| model | hyperparameters tried |
|---|---|
| LogisticRegression (reference) | C in {0.01, 0.1, 1, 10} × class_weight in {None, "balanced"}, max_iter=5000 |
| DecisionTreeClassifier | max_depth in {2, 3, 4, 5, 6, 8, 10, None} × class_weight in {None, "balanced"} |
| KNeighborsClassifier (scaled) | n_neighbors in {1, 3, 5, 11, 21, 41} |
| SVC (scaled) | kernel in {linear, rbf} × C in {0.1, 1, 10} × class_weight in {None, "balanced"} |

class_weight="balanced" makes mistakes on the rarer class cost more during fitting.

**Cross-validation.** Cross-validation splits the training rows into 5 parts (folds); each fold is used once for validation while the model is fitted on the other 4. We use StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on the 1408 training rows only, with the same folds for every model.

**Metric.** Accuracy is misleading here. A model that always answers "experienced" reaches an accuracy of 0.867 but never finds an entry-level posting (section 3). We therefore use macro-F1. Precision is the share of postings predicted entry-level that really are entry-level; recall is the share of real entry-level postings that the model finds. F1 combines them: F1 = 2·P·R / (P + R). Macro-F1 is the mean of the F1 of the two classes, so the small entry-level class counts as much as the large one. Section 7 checks these formulas by hand against scikit-learn on a small example.

**Decision rule (stated before modelling).** We choose the model with the highest mean CV macro-F1. Within a family, candidates that tie at 3 decimals go to the simpler one (smaller C, smaller depth, larger k, linear before rbf, no class weights before "balanced"). We judge differences against the fold standard deviation and the number of folds won.

## 10. Cross-validation results

| model (tuned) | CV macro-F1 | fold SD | F1 entry | F1 experienced | precision entry | recall entry | train macro-F1 |
|---|---|---|---|---|---|---|---|
| **SVM (rbf, C=10)** | **0.720** | 0.062 | 0.500 | 0.939 | 0.652 | 0.420 | 0.967 |
| DecisionTree (max_depth=10) | 0.716 | 0.044 | 0.500 | 0.933 | 0.570 | 0.453 | 0.909 |
| LogisticRegression (C=10) | 0.708 | 0.053 | 0.478 | 0.937 | 0.623 | 0.393 | 0.768 |
| KNN (k=1) | 0.673 | 0.035 | 0.434 | 0.912 | 0.436 | 0.437 | 1.000 |
| dummy most_frequent | 0.464 | 0.000 | 0.000 | 0.928 | 0.000 | 0.000 | 0.464 |
| dummy stratified | 0.491 | 0.041 | 0.128 | 0.854 | 0.120 | 0.138 | 0.502 |

(Section 11.) All four tuned models beat both dummies in all 5 folds, with mean differences from 0.182 to 0.255. The best three are practically tied. The SVM leads the tree by 0.003 (better in 3 of 5 folds) and LogisticRegression by 0.012 (better in only 2 of 5 folds), both far less than its fold SD of 0.062. Its fold scores range from 0.631 to 0.792. By our pre-stated rule the SVM is chosen; the tie is resolved by the rule, not by any test result (section 16). The train scores show overfitting: the SVM reaches 0.967 on its training folds and the tree 0.909 (sections 10b and 10d).

**What the title and the description add** (section 12, SVM with the chosen settings):

| feature groups | CV macro-F1 | fold SD | recall entry |
|---|---|---|---|
| A (metadata) | 0.528 | 0.015 | 0.09 |
| A + B (+ title) | 0.677 | 0.057 | 0.33 |
| A + B + C (+ description) | 0.720 | 0.062 | 0.42 |

The title adds 0.149 macro-F1 and helps in all 5 folds. The description adds another 0.043 and helps in 4 of 5 folds. So most of the signal is in the title, and the description adds a smaller but fairly consistent gain.

**Scaling matters** (section 11b). Without the scaling steps, KNN drops from 0.673 to 0.612, and the SVM collapses to 0.464 with an F1 for entry-level of 0.000: it predicts experienced for every posting, like the most_frequent dummy.

**Out-of-fold confusion matrix of the SVM** (section 13). An out-of-fold prediction is the prediction for a training row made by the model fitted on the other folds.

| | predicted entry-level | predicted experienced |
|---|---|---|
| actual entry-level | 79 | 109 |
| actual experienced | 43 | 1177 |

Precision for entry-level is 79 / (79 + 43) = 0.648 and recall is 79 / (79 + 109) = 0.420; the model misses more entry-level postings than it finds.

## 11. Test result (used once)

After the decision was saved in `reports/chosen_model.json`, we built the test set and evaluated the final pipeline and both dummies once, all fitted on the 1408 training rows (section 21).

| model | accuracy | balanced accuracy | macro-F1 | F1 entry | F1 experienced | precision entry | recall entry |
|---|---|---|---|---|---|---|---|
| **SVM (chosen)** | 0.909 | 0.732 | **0.769** | 0.590 | 0.949 | 0.742 | 0.489 |
| dummy most_frequent | 0.867 | 0.500 | 0.464 | 0.000 | 0.929 | 0.000 | 0.000 |
| dummy stratified | 0.748 | 0.449 | 0.449 | 0.043 | 0.855 | 0.043 | 0.043 |

Balanced accuracy is the mean of the recall of the two classes. The test macro-F1 is 0.769 with a bootstrap 95% interval from 0.695 to 0.835. A bootstrap interval comes from drawing many new test sets of the same size from the test rows, with replacement, and taking the middle 95% of their scores; it shows how much the score could move with another sample. The CV estimate of 0.720 lies inside this interval. The test value is higher than the CV mean, but the test set has only 47 entry-level postings and is just one draw, so we report it next to the CV estimate, not as a better number.

| | predicted entry-level | predicted experienced |
|---|---|---|
| actual entry-level | 23 | 24 |
| actual experienced | 8 | 298 |

**Final results table** (section 22): cross-validation and test for the baselines and every model. The test scores of LogisticRegression, the tree and KNN were computed after the decision was saved and were not used for any decision.

| model | CV macro-F1 (mean) | CV fold SD | test macro-F1 | test F1 entry | test recall entry | test precision entry |
|---|---|---|---|---|---|---|
| dummy most_frequent | 0.464 | 0.000 | 0.464 | 0.000 | 0.000 | 0.000 |
| dummy stratified | 0.491 | 0.041 | 0.449 | 0.043 | 0.043 | 0.043 |
| LogisticRegression (C=10) | 0.708 | 0.053 | 0.716 | 0.494 | 0.404 | 0.633 |
| DecisionTree (max_depth=10) | 0.716 | 0.044 | 0.694 | 0.456 | 0.383 | 0.562 |
| KNN (k=1) | 0.673 | 0.035 | 0.733 | 0.533 | 0.511 | 0.558 |
| **SVM (rbf, C=10), chosen** | 0.720 | 0.062 | **0.769** | 0.590 | 0.489 | 0.742 |

Every model beats both dummies on cross-validation and on the test rows, and the SVM is first on both. LogisticRegression (+0.008), the tree (-0.023) and the SVM (+0.050) score on test within one fold SD of their CV mean. KNN is 0.060 above its CV mean (fold SD 0.035), so its second place on test, after fourth place in cross-validation, is likely luck of one small test set.

**Goal checklist** (section 22). The tree, KNN and SVM were also scored on the same test rows only to check the project goals; these numbers were not used for any decision.

| goal | evidence | met |
|---|---|---|
| at least 1500 non-IT rows | 1761 rows | yes |
| fixed split | 1408 train / 353 test in `split.csv` | yes |
| 3 models beat both dummies on CV macro-F1 | tree 0.716, KNN 0.673, SVM 0.720 vs 0.491 | yes |
| 3 models beat both dummies on test macro-F1 | tree 0.694, KNN 0.733, SVM 0.769 vs 0.464 and 0.449 | yes |
| both class F1 above the best dummy (SVM, CV) | entry 0.500, experienced 0.939 | yes |
| both class F1 above the best dummy (SVM, test) | entry 0.590, experienced 0.949 | yes |
| second source | Arbeitnow only; not needed with more than 1500 rows | no |

On test, the tree (0.931) and KNN (0.932) beat the most_frequent dummy's F1 for experienced (0.929) only narrowly. On CV, KNN's F1 for experienced (0.912) was below that dummy (0.928, section 15).

## 12. Additional checks

**Unseen companies** (section 19). The 1408 training rows come from 962 companies, and 0.477 of the training rows belong to companies with 2 or more postings. 162 of the 353 test rows come from a company that also appears in training. With StratifiedGroupKFold, which keeps all postings of a company in the same fold, the CV macro-F1 drops from 0.720 to 0.690 (fold SD 0.056), and recall for entry-level from 0.420 to 0.373. Part of the score comes from recognising known companies, but most of it remains for new employers.

**Students** (section 20). Adding the 755 student postings as entry-level gives 2163 rows with an entry-level share of 0.436. Macro-F1 rises to 0.897, F1 for entry-level to 0.882 and recall to 0.866. Students are easy to recognise from their titles, which supports our decision to keep them out of the main task.

**Rejected improvement** (section 18). The error analysis showed that most mistakes are missed entry-level postings, so we tried one change: the SVM with class_weight="balanced". Recall for entry-level rose from 0.420 to 0.537, but precision fell from 0.652 to 0.503, and macro-F1 stayed at 0.720. The mean gain was 0.001 and it was positive in only 2 of 5 folds. Our rule required a gain of at least one fold SD in at least 4 of 5 folds, so we made no change.

**Error analysis** (section 17). Out of fold, the SVM makes 152 errors on 1408 rows: 109 missed entry-level postings and 43 false entry-level predictions. The misses gather in tags where entry-level jobs are common: "customer service" has an error rate of 0.277 with 14 missed entry-level postings, "business consulting" 0.275 with 7 missed, and in "engineering" all 11 entry-level postings were missed. The 10 most confident mistakes are all postings labelled entry-level that the model calls experienced, with titles such as "Projektleiter (m/w/d)" or "Online Marketing Manager". Some of these labels are probably noisy; others are real entry-level jobs with senior-sounding titles. We kept every row, because removing hard cases would make the score look better without making the model better.

## 13. Limitations

- One job board and one collection run, so only postings open on 2026-10-10 are included, mostly from the German market. In the training rows, 1155 of 1408 descriptions are German.
- The list changed while we paged through it (7291 job objects for 6790 unique postings), so a few postings may be missing.
- 1761 rows is above our minimum of 1500 but below the 2000 we hoped for. The entry-level class is small (235 rows, 47 in test), so the test interval is wide.
- The label is a single employer choice and is noisy (section 17).
- "Hilfstätigkeit / Student" is one combined source category, so the student set mixes helper jobs and student jobs; 165 postings marked both entry and student were treated as student.
- The non-IT filter is rule-based and audited by samples; 117 entry/experienced postings are IT only by tags, and a few IT jobs pass.
- The features are hand-made keyword flags and counts. They miss synonyms and can match unrelated words.
- `created_at` behaves like the import time, not the publication date, so post_dow and post_hour describe the import schedule.
- Part of the score depends on companies seen in training (section 19).
- Seniority-like role tags are allowed features; their measured effect is small (0.720 vs 0.716).
- The models overfit: the gaps between the train and the CV macro-F1 are large (SVM 0.967 vs 0.720, tree 0.909 vs 0.716, KNN with k=1 1.000 vs 0.673).
- The three best models are tied within one fold SD (0.062), so the choice of the SVM is decided by the rule, not by a clear difference.
- Hyperparameters were tuned and the models were compared on the same 5 folds, so the CV score of the chosen model is slightly optimistic.
- The grids are small and hand-written (for example, the SVC gamma was not tuned).

## 14. Conclusions

Can the experience level of a non-IT vacancy be predicted? Partly yes.

- The model is far better than guessing: macro-F1 0.720 in cross-validation and 0.769 on the test rows, against 0.49 for the dummy.
- It still finds fewer than half of the entry-level postings: recall for entry-level is 0.42 in cross-validation and 0.49 on the test rows.
- Most of the signal is in the title (+0.149 macro-F1); the description adds +0.043.
- So the model is good enough to flag candidate postings for a person to check, and not good enough to label postings automatically.

## 15. Endterm plan (Weeks 5-8)

The syllabus topics for Weeks 5-8 are ensembles and hyperparameter tuning, clustering and PCA, and neural networks. We will use all of them. Each one addresses a weakness of the current results.

| topic | what we will do | weakness it addresses | why |
|---|---|---|---|
| Ensembles | RandomForest and gradient boosting on the same pipeline and the same split | The single tree overfits (train 0.909 vs CV 0.716) and the fold scores vary (SD up to 0.062) | Bagging averages many trees and cuts variance. Boosting concentrates on the hard rows, and 109 of the 152 out-of-fold errors are missed entry-level postings |
| Hyperparameter tuning | GridSearchCV / RandomizedSearchCV inside the pipeline with wider grids (SVC gamma, tree min_samples_leaf, forest size), scored by macro-F1; plus tuning of the decision threshold | Small hand-written grids; selection and comparison on the same folds; recall for entry-level 0.42 | A search inside the pipeline covers more settings without leakage, and separating the folds used for tuning from the folds used for comparison gives a less optimistic score. Moving the threshold trades precision for recall in a controlled way |
| Clustering and PCA | PCA on the 78 preprocessed columns: how much variance a few components carry, whether the classes separate, and the components as input for KNN. KMeans on the postings to find job segments | KNN works with distances in 78 mostly sparse columns (CV 0.673, the weakest model). The errors and the probably noisy labels gather in some kinds of jobs: customer service error rate 0.277, engineering all 11 entry-level postings missed, entry-level postings with senior-sounding titles | Fewer, denser dimensions can make distances more useful for KNN. Clusters show whether the errors concentrate in a few segments, which tells us where features or labels need work |
| Neural networks | An MLPClassifier in the same pipeline on the same folds | The hand-made flags enter the linear model one by one | An MLP can learn interactions between the flags. With 1408 training rows we expect at most a small gain, and we will report it honestly if it does not beat the SVM |

The same `split.csv` (seed 42) is reused at the Endterm and the Final, so the results stay comparable. TF-IDF on the title and the description is planned for the Final (text features): it turns the words of a text into weighted counts and would replace our hand-made keyword lists. We will collect more snapshots if time allows.

## 16. Endterm: ensembles, unsupervised analysis, MLP

From `notebooks/Endterm_Experience_Level.ipynb` (all numbers copied from its outputs). Slides: `docs/course/slides/Endterm_Slides.pptx`.

**Continuity.** The same `jobs_main.csv` (1761 rows, 22 features), the same `split.csv` (1408 train / 353 test; the notebook checks a sha256 fingerprint of its content), the same preprocessing pipeline, the same 5 folds, the same metric (macro-F1) and the same decision rule (highest mean CV macro-F1 on the training rows). The notebook refits the six Midterm models and stops if their cross-validation or test scores differ from the Midterm numbers.

**Change log** (feedback or weakness at the Midterm -> fix -> before/after; details and code in sections 1d, 6h and 8 of the Endterm notebook):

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

**All models, CV and test** (model choice on training data only, saved in `reports/chosen_model_endterm.json` before the test rows are loaded; table also in `reports/endterm_results.csv`):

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
- Without the two import-time features (`post_hour`, `post_dow`) the forest scores 0.750 in CV instead of 0.766.
- **Plan for the Final:** add the text columns `title` and `description_text` of `jobs_main.csv` from the same Arbeitnow snapshot (lawful access verified in `DATA_CARD.md`, linked by `id` and the same `split.csv`), build TF-IDF features inside the pipeline to capture words missed by the fixed keyword lists ("Associate", "Analyst", "Volontär"), and evaluate on the same 5 folds with an ablation (structured -> + title -> + description), the same acceptance rule, and a count of how many of the 44 universally missed postings are found.

## 17. How to reproduce

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m src.build_dataset            # rebuilds data/processed and reports/ from data/raw (no network)
python -m src.build_extra              # optional: rebuilds data/processed/jobs_extra_train.csv from data/raw_extra
python -m pytest                       # runs the tests
jupyter nbconvert --to notebook --execute --inplace notebooks/Midterm_Experience_Level.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/Endterm_Experience_Level.ipynb
python docs/course/slides/build_endterm_slides.py
```

`python -m src.collect_arbeitnow` adds a new raw snapshot and is the only step that uses the network. The build never overwrites `data/processed/split.csv`; if the set of postings changes, it stops with an error.

## 18. Contributions and AI tools

| team member | contribution |
|---|---|
| Alikhan Serik | **Midterm:** API collector (`src/collect_arbeitnow.py`), raw loader and SHA-256 verification (`src/load_raw.py`), target mapping (`src/labels.py`), data card and source check (`DATA_CARD.md`), error analysis and student sensitivity check (Midterm notebook sections 1–4, 17–18, 20, 23–24). **Endterm:** MLP architecture search, epoch learning curves, early-stopping and random-seed stability checks (Section 5), unified CV comparison of all models, permutation importance and model decision freeze (`reports/chosen_model_endterm.json`, Sections 6a–6b, 6f, 6i), test-set evaluation and bootstrap confidence intervals (`reports/endterm_results.csv`, Section 7), Endterm slide deck generation (`docs/course/slides/build_endterm_slides.py`), Endterm defense slides 5 and 6. |
| Altynay Ayazbayeva | **Midterm:** Non-IT scope filter and sample audits (`src/it_filter.py`, `reports/it_filter_audit.md`), leakage checks (`src/leakage.py`, `reports/leakage_checks.md`), feature engineering (`src/features.py`, `src/text_utils.py`, `src/config.py`), EDA, DecisionTree and KNN tuning, feature-group ablation (Midterm notebook sections 5, 10b–10c, 12). **Endterm:** Pipeline `GridSearchCV` setup and re-tuned SVM with `gamma` (Section 2), RandomForest and GradientBoosting tuning, tree/stage curves and nested cross-validation (Section 3), unsupervised analysis with PCA and KMeans stability and error linkage (Section 4), Endterm defense slides 3 and 4. |
| Alizhan Toleukhan | **Midterm:** Dataset build and fixed stratified split (`src/build_dataset.py`, `src/reports.py`, `data/processed/split.csv`), `pytest` suite (`tests/`), preprocessing pipeline (`ColumnTransformer`), metric validation, baselines, LogisticRegression and SVC tuning, company-grouped CV (`StratifiedGroupKFold`), Midterm test evaluation (Midterm notebook sections 6–9, 10a, 10d, 11, 13–16, 19, 21–22). **Endterm:** Continuity and Midterm reproduction checks (Section 1), second API snapshot and extra training data pipeline (`src/build_extra.py`, `reports/extra_data_report.md`), class-balancing experiments and learning curve (Section 6h), cross-model error analysis, 44 missed postings and threshold check (Sections 6c–6e, 6g), change log, conclusions, limitations and Final TF-IDF plan (Sections 8–9), Endterm defense slides 1, 2, 7 and 8. |

AI tools:

- All machine learning code, feature engineering, preprocessing pipelines, hyperparameter tuning, unsupervised analysis (PCA and KMeans), MLP experiments and error analysis were written and run by the team.
- Claude Code (Anthropic), Midterm: used to assist with boilerplate `pytest` unit tests in `tests/`, `matplotlib` figure styling, `python-pptx` slide layout (`docs/course/slides/build_slides.py`) and polishing the English wording of the documentation.
- Claude Code (Anthropic), Endterm: used to assist with `matplotlib` figure layout, formatting markdown tables, polishing the English prose in the notebook and report, and generating the `python-pptx` layout for `docs/course/slides/build_endterm_slides.py`, as well as cross-checking that reported numbers match the notebook outputs. No other AI tools were used, and the team is prepared to explain every part of the work independently.
