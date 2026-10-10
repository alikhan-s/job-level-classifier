"""Paths and fixed word lists for the project.

Every word list here is fixed BEFORE modelling and is never tuned on results
(see CLAUDE.md). Words added beyond the seed lists given in the project brief
live in the *_ADDED lists so the reports can show exactly what was added.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_ARBEITNOW_DIR = RAW_DIR / "arbeitnow"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

FLAT_CSV = INTERIM_DIR / "arbeitnow_flat.csv"
MAIN_CSV = PROCESSED_DIR / "jobs_main.csv"
STUDENTS_CSV = PROCESSED_DIR / "jobs_students_sensitivity.csv"

VOCAB_JOB_TYPES_CSV = REPORTS_DIR / "vocab_job_types.csv"
VOCAB_TAGS_CSV = REPORTS_DIR / "vocab_tags.csv"
JOB_TYPES_MAPPING_CSV = REPORTS_DIR / "job_types_mapping.csv"
IT_FILTER_AUDIT_MD = REPORTS_DIR / "it_filter_audit.md"
COLLECTION_REPORT_MD = REPORTS_DIR / "collection_report.md"

# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------
ARBEITNOW_BASE_URL = "https://www.arbeitnow.com/api/job-board-api"
USER_AGENT = "AITU-ML-course-project (educational, non-commercial)"
REQUEST_TIMEOUT_S = 30
DEFAULT_DELAY_S = 1.5
DEFAULT_MAX_PAGES = 200
MAX_RETRIES = 4
BACKOFF_S = (2, 4, 8, 16)

RANDOM_STATE = 42

# Dataset size goals (FINAL main rows)
MIN_ROWS_GOAL = 1500
EXPECTED_ROWS_GOAL = 2000

# A job_types string with at least this many postings that falls through to
# OTHER (no table entry, no keyword) must be reviewed by the user.
REVIEW_MIN_COUNT = 5

# ---------------------------------------------------------------------------
# Target mapping (src/labels.py): job_types string -> category
# All entries are already normalized (lowercase, stripped, single spaces).
# ---------------------------------------------------------------------------
ENTRY_SEED = [
    "entry", "entry level", "entry-level", "berufseinstieg", "berufseinsteiger",
    "junior", "graduate", "absolvent", "absolventen", "trainee",
    "young professional",
]
EXPERIENCED_SEED = [
    "berufserfahren", "professional / experienced", "experienced", "professional",
    "mid-level", "mid level", "senior", "manager", "management", "führungskraft",
    "leitende position", "director", "executive", "lead",
]
STUDENT_SEED = [
    "student", "students", "working student", "werkstudent", "werkstudentin",
    "studentenjob", "intern", "internship", "praktikum", "praktikant",
    "pflichtpraktikum", "ausbildung", "apprenticeship", "azubi", "duales studium",
    "thesis", "abschlussarbeit",
]
OTHER_SEED = [
    "full time", "full-time", "fulltime", "part time", "part-time", "permanent",
    "fulltime permanent", "full-time permanent", "unbefristeter arbeitsvertrag",
    "permanent employment (unbefristeter arbeitsvertrag)", "befristet", "vollzeit",
    "teilzeit", "freelance", "contract", "temporary", "minijob",
]

# Additions found in reports/vocab_job_types.csv (each one is listed in
# reports/job_types_mapping.csv with table = "added").
ENTRY_ADDED: list[str] = []
EXPERIENCED_ADDED: list[str] = []
STUDENT_ADDED: list[str] = []
OTHER_ADDED: list[str] = []

# ---------------------------------------------------------------------------
# Non-IT filter (src/it_filter.py). Uses ONLY tags and title.
# ---------------------------------------------------------------------------
# Tag rule: exact match of the normalized tag.
# "engineering" is deliberately NOT here (it also covers mechanical and
# materials engineering).
IT_TAGS_SEED = [
    "software development", "data science", "information technology", "it",
    "devops", "computer science", "programming", "web development",
    "mobile development", "data engineering", "machine learning",
    "artificial intelligence", "cyber security", "it security",
    "system administration", "cloud computing", "java", "python", "javascript",
    "typescript", "php", "c#", "c++", "golang", "go", "ruby", "kotlin", "swift",
    "react", "angular", "vue", "node.js", ".net", "sql", "aws", "azure", "gcp",
    "kubernetes", "docker", "linux",
    "quantitative proramming",  # sic: spelled this way in the API
    "quantitative programming",
]
IT_TAGS_ADDED: list[str] = []

# Title rule, case-insensitive.
# Matching: each term must start at a word boundary; it may be followed by more
# letters (so "software" matches "Softwareentwicklung", "developer" matches
# "Developers"). A space or hyphen inside a term matches any run of spaces or
# hyphens, or nothing (so "full stack" matches "Full Stack", "Full-Stack",
# "Fullstack").
TITLE_IT_TERMS_SEED = [
    "developer", "entwickler", "programmer", "programmierer", "software", "devops",
    "site reliability", "data scientist", "data engineer", "data analyst",
    "machine learning", "ml engineer", "ai engineer", "frontend", "front end",
    "backend", "back end", "full stack", "web developer", "app developer",
    "android", "informatik", "fachinformatiker", "systemadministrator", "sysadmin",
    "netzwerkadministrator", "network engineer", "cloud engineer",
    "cloud architect", "cyber", "it-security", "it security",
    "informationssicherheit", "security engineer", "qa engineer",
    "test automation", "software tester", "sap developer", "sap consultant",
    "salesforce developer",
]
# Short tokens that must be whole words (both boundaries).
TITLE_IT_WHOLE_WORDS_SEED = ["sre", "ios"]
# German compound heads that may also appear INSIDE a word
# ("Anwendungsentwickler", "Wirtschaftsinformatiker").
TITLE_IT_INFIX_SEED = ["entwickler", "informatik"]
TITLE_IT_TERMS_ADDED: list[str] = []

# Case-SENSITIVE token "IT" as a standalone word or prefix ("IT-Administrator",
# "IT Support"); the English word "it" never matches.
TITLE_IT_UPPER_TOKEN = "IT"

# Titles matching any of these stay NON-IT under the title rule (the tag rule
# is independent). Stems are matched like TITLE_IT_TERMS (word start, may be
# followed by more letters) so gendered and noun forms are covered:
# "business develop" -> developer / development, "produktentwickl" ->
# Produktentwickler / Produktentwicklerin / Produktentwicklung.
TITLE_NON_IT_EXCEPTION_STEMS_SEED = [
    "business develop", "geschäftsentwickl", "vertrieb",
    "produktentwickl", "product develop", "personalentwickl",
    "organisationsentwickl",
]
# Whole-word exceptions ("sales" must not match "Salesforce").
TITLE_NON_IT_EXCEPTION_WHOLE_WORDS_SEED = ["sales"]
TITLE_NON_IT_EXCEPTIONS_ADDED: list[str] = []
