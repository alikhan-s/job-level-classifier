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
IT_BASELINE_CSV = REPORTS_DIR / "it_filter_before_review.csv"
IT_TAG_ONLY_REVIEW_MD = REPORTS_DIR / "it_tag_only_review.md"
LABEL_COOCCURRENCE_MD = REPORTS_DIR / "label_cooccurrence.md"
IT_REVIEW_MAIN_MD = REPORTS_DIR / "it_filter_review_main.md"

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
# Seniority strings decided by the user on 2026-10-10 (they fell through to
# OTHER with >= 5 postings in snapshot 20261010T040328Z):
#   teamleitung, mid, geschäftsleitung -> EXPERIENCED; traineeship -> ENTRY;
#   associate -> OTHER (too vague to be a level).
# Contract/schedule strings and "dual studies" (= duales studium) were added
# without a seniority question because they do not describe a level.
ENTRY_ADDED: list[str] = ["traineeship"]
EXPERIENCED_ADDED: list[str] = ["teamleitung", "mid", "geschäftsleitung"]
STUDENT_ADDED: list[str] = ["dual studies"]
OTHER_ADDED: list[str] = [
    "associate",
    "freiberufler / selbstständiger", "befristeter arbeitsvertrag", "side", "cdi",
    "fixed term", "freelancer / indepedent contractor",  # sic: spelled this way in the API
]

# ---------------------------------------------------------------------------
# Non-IT filter (src/it_filter.py). Uses ONLY tags and title.
# ---------------------------------------------------------------------------
# Tag rule: exact match of the normalized tag.
# "engineering" is deliberately NOT here (it also covers mechanical and
# materials engineering).
# The bare tag "it" was removed after the user's review on 2026-10-10 (Fix 1):
# it also sits on clearly non-IT postings ("Kuvertieroperator",
# "Absicherungsspezialist - Kredit"); see reports/it_tag_only_review.md.
IT_TAGS_SEED = [
    "software development", "data science", "information technology",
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
# Added from reports/vocab_tags.csv (snapshot 20261010T040328Z): tags with >= 2
# postings that name an IT job function, technology or skill. NOT added
# (seen on many sales / marketing / finance / customer-service postings):
# industry tags (saas, tech, computer software, internet and software,
# information technology and services), generic words (development, data,
# security, support, crm, digitalisierung, webprojekte, sap, helpdesk) and
# "ai" / "ki" / "künstliche intelligenz".
IT_TAGS_ADDED: list[str] = [
    # functions
    "system and network administration", "sap/erp consulting", "applications administration",
    "information systems", "data processing", "database administration", "systemintegration",
    "it-beratung", "it-consultant", "it-security", "it admin", "it infrastructure",
    "it operations", "cybersecurity", "information security", "fachinformatiker", "informatik",
    "medizinische informatik", "gesundheitsinformatik", "healthcare-it",
    # software development
    "software", "software engineering", "softwareentwicklung", "softwareentwickler",
    "software developer", "software engineer", "senior software engineer",
    "software architecture", "softwareintegration", "developer", "entwickler", "backend",
    "backend development", "backend developer", "backend engineer", "backend engineering",
    "frontend", "fullstack", "full stack", "webentwicklung", "embedded systems",
    "firmware development", "mobile engineering", "platform development",
    "platform engineering", "devops engineering", "clean code", "ci/cd",
    # data / ML
    "data engineer", "data scientist", "data pipelines", "data warehouse", "data analytics",
    "databricks", "machine learning", "generative ai", "genai", "generative ki", "llm",
    "end-to-end ml lifecycle",
    # cloud / technologies
    "cloud", "cloud engineer", "cloud infrastructure", "postgresql", "terraform", "git", "api",
    "apis", "django", "fastapi", "microsoft azure", "virtualisierung",
]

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
# Added after reviewing NON-IT titles in snapshot 20261010T040328Z (clear IT
# roles the seed missed). Not added (mixed IT / non-IT in this sample): AI-
# labelled roles (strategist, consultant, creator, ...), "product engineer",
# "cto" (also "CTO Office" assistant roles), "erp" alone.
TITLE_IT_TERMS_ADDED: list[str] = [
    "system administrator", "systems administrator", "network administrator",
    "netzwerk engineer", "system engineer", "platform engineer", "infrastructure engineer",
    "cloud operations", "cloud platform", "cloud native", "kubernetes", "analytics engineer",
    "data architect", "data platform", "database", "solution architect", "solutions architect",
    "erp consultant", "tech lead", "techlead", "founding engineer",
    # Fix 1 (review 2026-10-10): clearly IT roles among the postings whose only
    # IT signal was the bare tag "it" (reports/it_tag_only_review.md). Not added
    # (mixed): AI-labelled roles, "data center" (also construction project
    # leads), "systems engineer" alone, "storage", "hosting".
    "firewall", "linux", "microsoft 365", "azure", "vmware", "ruby on rails", "python",
    "level support", "1st level", "2nd level", "3rd level", "managed services",
    "systemadministration", "atlassian", "microsoft dynamics", "dynamics 365", "infor ln",
    "solution architekt", "solutions architekt", "enterprise architect", "enterprise architekt",
    # Fix 3 (review 2026-10-10): security roles.
    "threat intelligence", "soc analyst", "soc engineer", "security operations center",
    "penetration test", "pentest", "incident response",
]
# Whole-word additions: every title with the word "SAP" in this sample is an
# SAP role (consultant, developer, tester, architect, SAP project manager).
# Fix 1: edv (= IT in German), m365, dba, isms, erp, oracle.
TITLE_IT_WHOLE_WORDS_ADDED: list[str] = ["sap", "edv", "m365", "dba", "isms", "erp", "oracle"]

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
