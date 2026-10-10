# arbeitnow-experience

AITU Machine Learning midterm: predicting the experience level (entry-level vs experienced) of non-IT job postings from the Arbeitnow Job Board API. See CLAUDE.md for the fixed decisions.

Setup: `python -m venv .venv`, then `pip install -r requirements.txt`.

## Limitations

- Pagination ran over a live list: the snapshot 20261010T040328Z has 7291 job objects for 6790 unique slugs (the page size changed from 325 to 100 after page 2 and pages overlapped), so a few postings may have been missed. Snapshots from later days are merged by slug.
- "Hilfstätigkeit / Student" is one combined source category (helper jobs and students), so the student sensitivity set (data/processed/jobs_students_sensitivity.csv) contains both.
- 165 postings whose job_types are marked both entry and student (internships, working-student jobs, apprenticeships) were treated as student ("student wins"; see reports/label_cooccurrence.md).
- Some non-IT roles at software companies are excluded as IT because of company-wide tags: 117 entry/experienced postings are IT only because of their tags (reports/it_tag_only_main.md).
- The IT filter is rule-based (title terms, exceptions and tags in src/config.py) and audited by samples in reports/it_filter_audit.md; it can misclassify individual postings.
