# arbeitnow-experience

AITU Machine Learning midterm: predicting the experience level (entry-level vs experienced) of non-IT job postings from the Arbeitnow Job Board API. See CLAUDE.md for the fixed decisions.

Setup: `python -m venv .venv`, then `pip install -r requirements.txt`.

## Limitations

- Pagination ran over a live list: the snapshot 20261010T040328Z has 7291 job objects for 6790 unique slugs (the page size changed from 325 to 100 after page 2 and pages overlapped), so a few postings may have been missed. Snapshots from later days are merged by slug.
- "Hilfstätigkeit / Student" is one combined source category (helper jobs and students), so the student sensitivity set (data/processed/jobs_students_sensitivity.csv) contains both.
