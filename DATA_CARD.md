# Data card

Project: predicting the experience level (entry-level vs experienced) of non-IT job postings. Course: Machine Learning Algorithms, Astana IT University (midterm project). Authors: Alikhan Serik, Altynay Ayazbayeva, Alizhan Toleukhan.

This card describes the data only. The analysis is in [notebooks/Midterm_Experience_Level.ipynb](notebooks/Midterm_Experience_Level.ipynb); the project overview is in [README.md](README.md). Every number below comes from the raw snapshot, from `data/processed/jobs_main.csv` or from the generated files in [reports/](reports/).

## 1. Source and link

- Source: the Arbeitnow Job Board API, https://www.arbeitnow.com/api/job-board-api. Arbeitnow (https://www.arbeitnow.com) is a job board, mostly for Germany.
- Access: public. No key, no login, no account.
- One source only. A second source (Jobicy) was planned for the case of fewer than 1500 rows and was not needed.

## 2. What one row describes

One row is one job posting that a company published on Arbeitnow and that was open at collection time. The identifier `id` is the Arbeitnow slug of the posting (for example `production-test-engineer-gilching-120244`); it is unique in the dataset.

## 3. How and when the data were collected

- Code: [src/collect_arbeitnow.py](src/collect_arbeitnow.py), run as `python -m src.collect_arbeitnow`. This is our own collection code; it is the only step of the project that uses the network.
- When: one run on 2026-10-10, from 04:03:28 to 04:05:53 UTC. Snapshot name: `20261010T040328Z`.
- What was requested: the pages `?page=1`, `?page=2`, ... of the endpoint, 69 requests in total. Every request returned HTTP 200. The run stopped normally because the last page had no link to a next page (`stop_reason` = `no_next_link`).
- Result: 69 pages with 7291 job objects (325 on pages 1 and 2, 100 on each of the next 66 pages, 41 on the last page), 40,190,295 bytes in total.
- Politeness: 1.5 s wait between requests; User-Agent "AITU-ML-course-project (educational, non-commercial)"; 30 s timeout; on a connection error, HTTP 429 or a server error up to 4 retries with waits of 2, 4, 8 and 16 s, following the server's Retry-After header when one is sent.
- Raw data: when collected locally (`python -m src.collect_arbeitnow`), every response body is saved byte for byte as `page_001.json` ... `page_069.json` under `data/raw/arbeitnow/20261010T040328Z/`. Raw snapshots are omitted from the public repository for privacy and size; the file `manifest.json` stores, for every page, the URL, HTTP status, fetch time, number of jobs, size in bytes and sha256 hash, plus the start and end time of the run and the `meta` block of page 1 (with the API terms).
- Raw files are never edited. [src/load_raw.py](src/load_raw.py) checks every sha256 before it reads a page and stops if one does not match.
- From raw to table: `python -m src.build_dataset` rebuilds `data/processed/` and `reports/` from the raw snapshot, without the network.

## 4. Rows before and after cleaning

| step | rows | reason |
|---|---|---|
| job objects in all 69 pages | 7291 | everything the API returned |
| unique slugs | 6790 | the list was live while we paged through it, so 501 objects repeat a posting already seen on an earlier page; the first sighting is kept |
| entry + experienced | 2766 | the target needs a level: 3122 postings with no level string ("none") and 902 student-type postings are excluded; 0 postings had conflicting levels |
| non-IT | 1780 | the question is about non-IT jobs: 986 IT postings are removed by the fixed rules in [src/it_filter.py](src/it_filter.py) |
| **final main rows** | **1761** | 15 exact duplicates removed (same company, title and location; the earliest is kept) and 4 rows dropped from 2 duplicate groups whose labels disagree |

Before cleaning: 7291 job objects (6790 unique postings). After cleaning: 1761 rows.

Classes in the final rows: 235 entry-level (y = 1, 13.3%) and 1526 experienced (y = 0, 86.7%).

Fixed split ([data/processed/split.csv](data/processed/split.csv), stratified 80/20, random_state=42): train 1408 rows (188 entry-level, 1220 experienced), test 353 rows (47 entry-level, 306 experienced).

A separate file, `data/processed/jobs_students_sensitivity.csv`, holds 755 non-IT student postings (y = 1). It is used for one sensitivity check only and is not part of the main dataset.

The full funnel is generated in [reports/collection_report.md](reports/collection_report.md) and [reports/dataset_report.md](reports/dataset_report.md).

## 5. Fields

### 5.1 Raw API fields

Each response is a JSON object with three keys: `data` (the list of job objects), `links` (first / last / prev / next page URLs) and `meta` (page numbers, page size, `terms`, `info`). Every one of the 7291 job objects has exactly these 10 fields, and none of them is null:

| field | type | meaning | how we use it |
|---|---|---|---|
| slug | string | Arbeitnow's unique name of the posting | identifier (`id`); also used to remove postings that appear on two pages |
| company_name | string | name of the company that published the posting | feature source (`company`); also used in the duplicate rule |
| title | string | job title as written by the employer | feature source (group B); also used by the non-IT filter and the duplicate rule |
| description | string (HTML) | full text of the posting | feature source (group C) after cleaning to plain text; kept as `description_text` |
| remote | boolean | the posting is marked as remote | feature source (`remote`) |
| url | string | link to the posting | kept for reference only; never a feature |
| tags | list of strings | categories of the job (for example "Hardware", "customer service") | feature source (`primary_tag`, `n_tags`); also used by the non-IT filter. Tags that are level words are ignored |
| job_types | list of strings | contract type and experience level chosen by the employer (for example "Full Time", "berufserfahren") | target source only; never a feature in any form; not stored in `jobs_main.csv` |
| location | string | place of work (for example "Gilching, Bayern, Germany") | feature source (`city`); also used in the duplicate rule |
| created_at | integer (Unix time, seconds) | time the posting was created on Arbeitnow | feature source (`post_dow`, `post_hour`); it behaves like an import time, see section 8 |

### 5.2 Columns of `data/processed/jobs_main.csv`

1761 rows, 33 columns: 9 reference columns, 2 target columns and 22 features. Missing = share of empty values over all 1761 rows. Feature groups: A = metadata, B = title, C = description. Feature definitions are the same as in [docs/methodology.md](docs/methodology.md#features) and `data/processed/feature_columns.json`. In the public repository, `title` and `description_text` have e-mails, links and phone numbers masked via `src/text_prep.py`.

| # | column | type | meaning | role | missing |
|---|---|---|---|---|---|
| 1 | id | string | Arbeitnow slug of the posting | identifier | 0.0% |
| 2 | source | string | always "arbeitnow" | identifier (source name) | 0.0% |
| 3 | title | string | job title as written by the employer | raw text kept for the Final; source of the group B features | 0.0% |
| 4 | company_name | string | company name as returned by the API | raw value kept for reference | 0.0% |
| 5 | location | string | location as returned by the API | raw value kept for reference | 0.0% |
| 6 | tags | string (JSON list) | tags as returned by the API; 116 rows have an empty list | raw value kept for reference | 0.0% |
| 7 | created_at_utc | string (ISO time, UTC) | `created_at` as a readable time; from 2026-10-03T05:30:11Z to 2026-10-10T03:53:11Z | raw value kept for reference | 0.0% |
| 8 | url | string | link to the posting | reference only, never a feature | 0.0% |
| 9 | description_text | string | the description as plain text: HTML tags removed, entities unescaped, whitespace collapsed, the Arbeitnow footer sentence removed | raw text kept for the Final; source of the group C features | 0.0% |
| 10 | label | string | "entry" or "experienced", derived from `job_types` | target (readable form) | 0.0% |
| 11 | y | integer 0/1 | 1 = entry-level, 0 = experienced | target | 0.0% |
| 12 | remote | binary | 1 if the posting is marked remote, else 0 | feature A | 0.0% |
| 13 | city | categorical | location text before the first comma; spelling variants mapped to one German name (Munich -> München); empty values and markers that are not places (Germany, Remote, Homeoffice, Hybrid, ...) -> "unspecified" | feature A | 0.0% |
| 14 | company | categorical | company_name, stripped | feature A | 0.0% |
| 15 | primary_tag | categorical | first tag (normalized) that is not "Remote", does not contain "degree" and is not a level word; "none" if there is none | feature A | 0.0% |
| 16 | n_tags | numeric | number of tags, not counting level-word tags | feature A | 0.0% |
| 17 | post_dow | categorical | weekday (Mon..Sun) of created_at in Europe/Berlin time | feature A | 0.0% |
| 18 | post_hour | numeric | hour 0-23 of created_at in Europe/Berlin time | feature A | 0.0% |
| 19 | title_n_words | numeric | number of whitespace-separated words in the title | feature B | 0.0% |
| 20 | title_junior | binary | 1 if the title contains junior, jr., einsteiger, entry, graduate, absolvent or trainee | feature B | 0.0% |
| 21 | title_senior | binary | 1 if the title contains senior, sr., lead, head, leiter, leitung, principal, director, chief, vice president or vp (whole word) | feature B | 0.0% |
| 22 | title_manager | binary | 1 if the title contains manager or managerin | feature B | 0.0% |
| 23 | title_assistant | binary | 1 if the title contains assistant, assistenz, helfer or aushilfe | feature B | 0.0% |
| 24 | title_student_word | binary | 1 if the title contains werkstudent, praktik, intern (whole word), ausbildung, azubi or student | feature B | 0.0% |
| 25 | title_gender_marker | binary | 1 if the title has a German-style gender marker such as (m/w/d), (w/m/d), (m/f/d), (f/m/x), (all genders) | feature B | 0.0% |
| 26 | desc_n_chars | numeric | characters in the cleaned description (the notebook applies log1p) | feature C | 0.0% |
| 27 | desc_n_bullets | numeric | number of `<li>` elements in the description | feature C | 0.0% |
| 28 | desc_lang_de | binary | 1 if the description is German by stopword counts | feature C | 0.0% |
| 29 | years_mentioned | binary | 1 if the description states a required number of years of experience | feature C | 0.0% |
| 30 | years_min | numeric | smallest required number of years of experience found (1-15); empty if none | feature C | 75.0% |
| 31 | n_entry_cues | numeric | number of distinct entry-level phrases in the description (ENTRY_CUES in src/config.py) | feature C | 0.0% |
| 32 | n_senior_cues | numeric | number of distinct senior phrases in the description (SENIOR_CUES in src/config.py) | feature C | 0.0% |
| 33 | n_degree_cues | numeric | number of distinct degree phrases in the description (DEGREE_CUES in src/config.py) | feature C | 0.0% |

Notes:

- Types: binary = 0/1, numeric = counts or measurements, categorical = strings.
- `years_min` is empty when the description states no number of years. This is expected; the flag `years_mentioned` keeps that information.
- `description_text` (and `title`) is the text field kept for the Final stage, where text features such as TF-IDF are planned. At the Midterm the model uses only the 22 structured features in columns 12-33. So the dataset has structured features and a text field, as the course data criteria ask.
- Columns 1-9 are never model inputs. The feature code checks that no forbidden column (job_types, label, y, url and others) is used.

## 6. Target

- y = 1 for entry-level, y = 0 for experienced. The target is derived only from the `job_types` list of the posting, by [src/labels.py](src/labels.py).
- Mapping: every `job_types` string is normalised and put into one category, ENTRY, EXPERIENCED, STUDENT or OTHER (exact table lookup, then a keyword match with word boundaries). Main ENTRY strings: berufseinstieg, entry, traineeship, trainee-programm, trainee. Main EXPERIENCED strings: berufserfahren, experienced, professional / experienced, teamleitung, mid, manager, executive, geschäftsleitung, mid-senior, director. The category of every string is listed in [reports/job_types_mapping.csv](reports/job_types_mapping.csv).
- Exclusions: postings with no level string ("none", 3122 of the 6790 unique postings), postings with both an entry and an experienced string ("conflict", 0 postings) and student-type postings (902: internships, working students, apprenticeships, thesis jobs). When a posting carries a student string, "student" wins.
- `job_types` is never a feature in any form and is not a column of `jobs_main.csv`. Tags that repeat a level word are ignored when tag features are built ([reports/leakage_checks.md](reports/leakage_checks.md)).
- The label is the employer's own choice and can be wrong (label noise).

## 7. Source check

### robots.txt

We read https://www.arbeitnow.com/robots.txt on 2026-11-10. This is after the collection run of 2026-10-10; we did not save a copy of the file on the collection day. Its full content on 2026-11-10:

```
User-agent: *
Disallow:
Disallow: /*?__hstc
```

The empty `Disallow:` line allows all paths. The only blocked pattern is a URL with the tracking parameter `?__hstc`, which we never request. The API path `/api/job-board-api` is allowed.

### Terms of use

The API returns its terms in `meta.terms` on every response. We store them in the snapshot's `manifest.json` and print them in [reports/collection_report.md](reports/collection_report.md):

> This is a free public API for jobs, please do not abuse. I would appreciate linking back to the site. By using the API, you agree to the terms of service present on Arbeitnow.com

How we comply:

- The API is offered for public use. We need no key and no login, and we bypass nothing.
- "Please do not abuse": one collection run of 69 requests, with 1.5 s between requests, in 2 minutes 25 seconds. The notebook and the build never use the network.
- Our requests identify the project with the User-Agent "AITU-ML-course-project (educational, non-commercial)".
- The use is educational and non-commercial.
- "Linking back to the site": the README links to https://www.arbeitnow.com, and every row keeps the `url` of its posting.

### No data about private people

The rows describe job postings that companies published to be read by the public. We collect no applicants, no user accounts, no profiles and no CVs.

We checked the 1761 values of `description_text` for contact details, because job ads often name a recruiter:

- 0 descriptions contain a complete e-mail address. 4 contain an "@" between two words; 2 of these are cut pieces of a company application address (bewerbung@..., jobs@...), the other 2 are a programme name.
- 188 descriptions (10.7%) contain a phone-like number (pattern: a number that starts with a country code such as +49 or with a 0 area code, 7 or more digits). We read a random sample of 20 of them: 19 were real phone numbers and 1 was a salary range. In 12 of the 20 the number stood next to the name of a contact person at the employer or its recruiting agency.

So about one description in ten contains a business contact (a phone number, often with the name of an HR contact or recruiter) that the employer published in the ad itself. We state this plainly: these are names of real people, in their professional role. We do not use them. No feature is built from names or phone numbers; from the description we derive only its length, the number of bullet points, the language, the stated years of experience and three keyword counts. We do not extract, list or combine contact details anywhere in the project.

### Course data criteria

| criterion | how the project meets it |
|---|---|
| own collection code, raw snapshot and collection date | [src/collect_arbeitnow.py](src/collect_arbeitnow.py); raw pages and `manifest.json` (`data/raw/arbeitnow/20261010T040328Z/`, omitted from the public repo and re-collectable); collected 2026-10-10, 04:03:28-04:05:53 UTC |
| at least 1,000 rows | 1761 rows after cleaning |
| structured features and a text field | 22 structured features (binary, numeric, categorical); `description_text` and `title` are kept as text |
| a target the features can reasonably explain | experience level from `job_types`; in cross-validation the chosen model reaches macro-F1 0.720 against 0.491 for the better dummy |
| the objects and the terms allow collection | job postings published by companies; public API without key; robots.txt allows the path; terms followed as described above |

## 8. Known limitations of the data

- One job board and one collection run: only postings open on 2026-10-10, mostly from the German market (82% of the main descriptions are German).
- The list changed while we paged through it (7291 job objects for 6790 unique postings), so a few postings may have been missed.
- The label is one category chosen by the employer and can be wrong.
- `created_at` looks like the import time, not the publication date, so `post_dow` and `post_hour` describe the import schedule more than the employer.
- The non-IT filter is rule-based and can misclassify single postings; 117 entry/experienced postings are IT only because of their tags.
- The entry-level class is small: 235 rows, 47 of them in the test part.
- Some descriptions contain a business contact of the employer (section 7).

The full list is in [docs/methodology.md](docs/methodology.md#known-limitations).

## 9. Final stage: the text as a new source

- **What changed.** Until the Endterm, the title and the description entered the models only through hand-made counts and flags (section 5). At the Final, text models read `title` and `description_text` directly. These columns come from the same snapshot and the same rows; nothing was collected again, and the objects and `split.csv` are unchanged.
- **Coverage.** All 1761 main postings have a title and a description (shortest description 324 characters), in both splits.
- **Contacts.** Before any text model sees the text, phone numbers (189 descriptions), links (53) and e-mail addresses (0) are replaced by the words PHONE, URL and EMAIL (`src/text_prep.py`). Recruiters' names are not removed; the TF-IDF vocabulary keeps only terms that occur in at least 3 training descriptions.
- **Derived file.** `data/processed/text_embeddings_e5_small.npz` holds the sentence embeddings of the cleaned titles and descriptions of the 1761 main and 909 extra postings, computed with the pretrained model `intfloat/multilingual-e5-small` (MIT licence, revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`), stored as float16 with a SHA-1 hash of every encoded text. It is rebuilt with `python -m src.text_embed`.
- **Use.** Educational, non-commercial, inside the course project, as for all other columns (section 7).
