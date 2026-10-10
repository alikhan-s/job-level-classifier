# Leakage checks

Over the FINAL main rows: 1761 (entry 235, experienced 1526). Descriptions are cleaned with src.text_utils.html_to_text.

## CHECK D: tags that are level words

A tag is a level word if src/labels.py maps its normalized form to ENTRY, EXPERIENCED or STUDENT by exact table lookup, or it is one of professional, einstieg, junior, senior, mid (config.LEVEL_TAG_EXTRA_WORDS). These tags are ignored when tag features are built (src.leakage.is_level_tag).

- Main rows with at least one level-word tag: 130 (7.4%): entry 9 (3.8% of entry rows), experienced 121 (7.9% of experienced rows)

| tag | main rows | entry | experienced |
|---|---|---|---|
| management | 106 | 3 | 103 |
| manager | 7 | 0 | 7 |
| senior | 5 | 0 | 5 |
| junior | 4 | 3 | 1 |
| traineeship | 3 | 3 | 0 |
| director | 3 | 0 | 3 |
| führungskraft | 3 | 0 | 3 |
| professional | 2 | 0 | 2 |
| teamleitung | 2 | 0 | 2 |
| lead | 1 | 0 | 1 |
| werkstudent | 1 | 1 | 0 |
| werkstudentin | 1 | 1 | 0 |
| trainee | 1 | 1 | 0 |
| einstieg | 1 | 1 | 0 |
| executive | 1 | 0 | 1 |

Not counted as level words: tags that src/labels.py reaches only through its keyword fallback (a level word inside a longer tag, e.g. "marketing manager"). Listed for information:

| tag | category (keyword) | main rows | entry | experienced |
|---|---|---|---|---|
| project management | EXPERIENCED | 73 | 3 | 70 |
| marketing manager | EXPERIENCED | 54 | 3 | 51 |
| social media manager | EXPERIENCED | 29 | 7 | 22 |
| product management | EXPERIENCED | 27 | 1 | 26 |
| fonds management | EXPERIENCED | 12 | 9 | 3 |
| account management | EXPERIENCED | 11 | 0 | 11 |
| sales manager | EXPERIENCED | 7 | 0 | 7 |
| process management | EXPERIENCED | 7 | 1 | 6 |
| account executive | EXPERIENCED | 6 | 0 | 6 |
| quality management | EXPERIENCED | 6 | 1 | 5 |
| account manager | EXPERIENCED | 6 | 0 | 6 |
| key account management | EXPERIENCED | 3 | 0 | 3 |
| team lead | EXPERIENCED | 3 | 0 | 3 |
| senior consultant | EXPERIENCED | 3 | 0 | 3 |
| online marketing manager | EXPERIENCED | 2 | 0 | 2 |
| crm manager | EXPERIENCED | 2 | 0 | 2 |
| product manager | EXPERIENCED | 2 | 0 | 2 |
| senior marketing manager | EXPERIENCED | 2 | 0 | 2 |
| lead generation | EXPERIENCED | 2 | 0 | 2 |
| pr-trainee | ENTRY | 1 | 1 | 0 |
| strategic management | EXPERIENCED | 1 | 0 | 1 |
| programme management | EXPERIENCED | 1 | 0 | 1 |
| senior legal counsel | EXPERIENCED | 1 | 0 | 1 |
| content management | EXPERIENCED | 1 | 0 | 1 |
| content manager | EXPERIENCED | 1 | 0 | 1 |
| marketplace manager | EXPERIENCED | 1 | 0 | 1 |
| e-commerce-manager | EXPERIENCED | 1 | 0 | 1 |
| customer relationship management | EXPERIENCED | 1 | 0 | 1 |
| senior crm manager:in | EXPERIENCED | 1 | 0 | 1 |
| client service director | EXPERIENCED | 1 | 0 | 1 |
| team lead trading & risk | EXPERIENCED | 1 | 0 | 1 |
| asset management | EXPERIENCED | 1 | 1 | 0 |
| project manager | EXPERIENCED | 1 | 0 | 1 |
| applicant management | EXPERIENCED | 1 | 0 | 1 |
| tax management | EXPERIENCED | 1 | 0 | 1 |
| stakeholder-management | EXPERIENCED | 1 | 0 | 1 |
| director of ai & data | EXPERIENCED | 1 | 0 | 1 |
| ai strategy lead | EXPERIENCED | 1 | 0 | 1 |
| lead generation manager | EXPERIENCED | 1 | 0 | 1 |
| performance marketing manager | EXPERIENCED | 1 | 0 | 1 |
| marketing lead | EXPERIENCED | 1 | 0 | 1 |
| senior marketing generalist | EXPERIENCED | 1 | 0 | 1 |
| marketing manager b2b | EXPERIENCED | 1 | 0 | 1 |
| brand manager | EXPERIENCED | 1 | 0 | 1 |
| growth marketing manager | EXPERIENCED | 1 | 0 | 1 |
| executive communications | EXPERIENCED | 1 | 0 | 1 |
| executive copywriting | EXPERIENCED | 1 | 0 | 1 |
| senior / berlin | EXPERIENCED | 1 | 0 | 1 |
| senior asset managerin | EXPERIENCED | 1 | 0 | 1 |
| senior asset manager | EXPERIENCED | 1 | 0 | 1 |
| asset manager | EXPERIENCED | 1 | 0 | 1 |
| asset manager köln | EXPERIENCED | 1 | 0 | 1 |
| düsseldorf senior bauleiter | EXPERIENCED | 1 | 0 | 1 |
| organic growth manager | EXPERIENCED | 1 | 1 | 0 |
| campaign management | EXPERIENCED | 1 | 1 | 0 |
| sea manager | EXPERIENCED | 1 | 0 | 1 |
| senior manager | EXPERIENCED | 1 | 0 | 1 |
| senior accounant | EXPERIENCED | 1 | 0 | 1 |
| lead account manager | EXPERIENCED | 1 | 0 | 1 |
| senior account manager | EXPERIENCED | 1 | 0 | 1 |
| content services management | EXPERIENCED | 1 | 0 | 1 |
| digital communications manager | EXPERIENCED | 1 | 1 | 0 |
| campaign manager:in | EXPERIENCED | 1 | 1 | 0 |
| campaign manager politische bildung | EXPERIENCED | 1 | 1 | 0 |
| communications & content manager | EXPERIENCED | 1 | 1 | 0 |
| content manager:in | EXPERIENCED | 1 | 1 | 0 |
| content marketing manager:in | EXPERIENCED | 1 | 1 | 0 |
| online communications manager | EXPERIENCED | 1 | 1 | 0 |
| communications manager ngo berlin teilzeit | EXPERIENCED | 1 | 1 | 0 |
| content manager ngo berlin | EXPERIENCED | 1 | 1 | 0 |
| content & campaign manager | EXPERIENCED | 1 | 1 | 0 |
| communications manager teilzeit berlin | EXPERIENCED | 1 | 1 | 0 |
| communications manager ngo | EXPERIENCED | 1 | 1 | 0 |
| lead management | EXPERIENCED | 1 | 0 | 1 |
| higher education management | EXPERIENCED | 1 | 0 | 1 |
| program management | EXPERIENCED | 1 | 0 | 1 |
| executive mba | EXPERIENCED | 1 | 0 | 1 |
| senior management | EXPERIENCED | 1 | 0 | 1 |
| executive education | EXPERIENCED | 1 | 0 | 1 |
| program director | EXPERIENCED | 1 | 0 | 1 |
| construction management | EXPERIENCED | 1 | 0 | 1 |
| product line management | EXPERIENCED | 1 | 1 | 0 |
| vendor management | EXPERIENCED | 1 | 0 | 1 |
| office management | EXPERIENCED | 1 | 1 | 0 |
| marketing management | EXPERIENCED | 1 | 0 | 1 |
| senior account executive | EXPERIENCED | 1 | 0 | 1 |
| key account manager | EXPERIENCED | 1 | 0 | 1 |
| sales manager luftfracht | EXPERIENCED | 1 | 0 | 1 |
| air & sea sales manager | EXPERIENCED | 1 | 0 | 1 |
| business development manager logistik | EXPERIENCED | 1 | 0 | 1 |
| sales manager seefracht | EXPERIENCED | 1 | 0 | 1 |
| country manager italy | EXPERIENCED | 1 | 0 | 1 |
| business development manager | EXPERIENCED | 1 | 0 | 1 |
| country manager poland | EXPERIENCED | 1 | 0 | 1 |
| merchant acquisition manager | EXPERIENCED | 1 | 0 | 1 |
| country manager uk | EXPERIENCED | 1 | 0 | 1 |
| claims executive | EXPERIENCED | 1 | 0 | 1 |
| campaign manager content | EXPERIENCED | 1 | 0 | 1 |
| digital pr manager | EXPERIENCED | 1 | 0 | 1 |
| seo content manager | EXPERIENCED | 1 | 0 | 1 |
| performance content manager | EXPERIENCED | 1 | 0 | 1 |
| content marketing manager | EXPERIENCED | 1 | 0 | 1 |

## CHECK E (1): job_types level strings echoed in the description

Whole word / phrase, case-insensitive, in the cleaned description. Left: main rows whose job_types carry the string; right: main rows that do not.

| job_types string | rows carrying it | share of those with it in description | rows not carrying it | share of those with it in description  |
|---|---|---|---|---|
| berufseinstieg | 163 | 1.2% | 1598 | 0.4% |
| berufserfahren | 796 | 0.1% | 965 | 0.0% |
| entry | 64 | 0.0% | 1697 | 0.4% |
| experienced | 352 | 6.0% | 1409 | 1.4% |
| professional / experienced | 75 | 0.0% | 1686 | 0.0% |
| teamleitung | 147 | 3.4% | 1614 | 1.4% |
| mid | 59 | 3.4% | 1702 | 1.3% |
| mid-senior | 10 | 0.0% | 1751 | 0.0% |
| traineeship | 22 | 13.6% | 1739 | 0.1% |
| trainee-programm | 19 | 10.5% | 1742 | 0.1% |
| geschäftsleitung | 21 | 4.8% | 1740 | 1.3% |
| manager | 41 | 43.9% | 1720 | 24.0% |
| executive | 20 | 25.0% | 1741 | 2.9% |

## CHECK E (2): structured level lines in the description

Pattern: `(karrierestufe|erfahrungsstufe|erfahrungslevel|berufslevel|experience level|career level|seniority level|seniority|job level)\s*[:：]` (case-insensitive).

- Main rows with a structured level line: 2 (0.1%); stop threshold 1%.
- Descriptions containing "professional / experienced" (case-insensitive): 0; exact case: 0.

Example snippets (up to 10, random_state=42, 30 characters on each side of the match):

- `40h Arbeitsstunden pro Woche) Erfahrungslevel: Berufserfahren (Midlevel, min`
- `l Government) - Contract Role Seniority: Consultant - Senior Manager D`

## Decision

No stop condition met (structured level lines below 1% of main rows, and "professional / experienced" does not appear in any description).
