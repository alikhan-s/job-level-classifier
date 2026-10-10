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
IT_ROUND1_CSV = REPORTS_DIR / "it_filter_after_round1.csv"
IT_TAG_ONLY_MAIN_MD = REPORTS_DIR / "it_tag_only_main.md"
LEAKAGE_CHECKS_MD = REPORTS_DIR / "leakage_checks.md"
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
# security, support, crm, digitalisierung, webprojekte, sap) and
# "ai" / "ki" / "künstliche intelligenz". "helpdesk" was added in round 2 at the
# user's request (Fix C).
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
    # round 2 (user: Fix C)
    "helpdesk",
]

# Title rule (round 2, user review 2026-10-10; FROZEN after this round).
# Matching, case-insensitive unless stated: each term must start at a word
# boundary and may be followed by more letters ("developer" matches
# "Developers", "software" matches "Softwareentwicklung"); a space or hyphen
# inside a term matches any run of spaces or hyphens, or nothing ("full stack"
# = "Full-Stack" = "Fullstack").
#
# ROLE terms name an IT job. DOMAIN terms name an IT topic or technology.
# Every term is in exactly one list. Logic (src/it_filter.py):
#   1. remove every exception phrase (with the rest of its word);
#   2. SALES exception present -> IT only if the rest has a ROLE term (tags ignored);
#   3. else DEVELOPMENT exception present -> IT if the rest has a ROLE or DOMAIN
#      term (tags ignored);
#   4. else IT if the title has a ROLE or DOMAIN term, or any IT tag.
TITLE_ROLE_TERMS = [
    # from the project brief
    "developer", "programmer", "programmierer", "devops", "site reliability",
    "data scientist", "data engineer", "data analyst", "ml engineer", "ai engineer",
    "frontend", "front end", "backend", "back end", "full stack", "web developer",
    "app developer", "fachinformatiker", "systemadministrator", "netzwerkadministrator",
    "network engineer", "cloud engineer", "cloud architect", "security engineer",
    "qa engineer", "test automation", "software tester",
    # added in round 1 (vocabulary review and review fixes)
    "system administrator", "systems administrator", "network administrator",
    "platform engineer", "infrastructure engineer", "analytics engineer", "data architect",
    "solution architect", "solutions architect", "solution architekt", "solutions architekt",
    "enterprise architect", "enterprise architekt", "tech lead", "techlead",
    # added in round 2 (user: Fix A, Fix C)
    "software engineer", "software architect", "softwarearchitekt", "machine learning engineer",
    "forward deployed", "qa automation", "chief technology officer",
]
TITLE_ROLE_WHOLE_WORDS = ["sre", "dba", "cto"]

# Fix B: "entwickler" is a ROLE term only as a standalone word ("Entwickler
# (m/w/d)", "Entwickler:in") or in a compound whose first part is one of these
# prefixes, glued or joined by a hyphen or space ("Softwareentwickler",
# "SAP-Entwickler"). Other compounds (Hardwareentwickler, Rezepturentwickler,
# ...) are not IT terms.
ENTWICKLER_IT_PREFIXES = [
    "software", "anwendungs", "applikations", "web", "app", "frontend", "front-end",
    "backend", "back-end", "fullstack", "full-stack", "java", "javascript", "python", "php",
    "sap", "abap", "datenbank", "mobile", "ios", "android", "game", "spiele", "salesforce",
    "embedded", "cloud", "ki", "ai", "bi", "erp", "crm", "plattform", "it",
]

# Fix C: AI rule (a ROLE hit). The title contains one of AI_WORDS as a whole
# word or hyphen-joined prefix ("KI-Architekt") AND one of AI_ROLE_WORDS
# anywhere, also inside compounds ("Automatisierungsingenieur").
AI_WORDS = ["ai", "ki", "artificial intelligence", "genai", "llm", "agentic",
            "machine learning"]
AI_ROLE_WORDS = ["engineer", "ingenieur", "architect", "architekt", "developer", "entwickler"]

TITLE_DOMAIN_TERMS = [
    # from the project brief
    "software", "machine learning", "android", "cyber", "it-security", "it security",
    "informationssicherheit", "sap developer", "sap consultant", "salesforce developer",
    "sysadmin",
    # added in round 1
    "netzwerk engineer", "system engineer", "cloud operations", "cloud platform",
    "cloud native", "kubernetes", "data platform", "database", "erp consultant",
    "founding engineer", "firewall", "linux", "microsoft 365", "azure", "vmware",
    "ruby on rails", "python", "level support", "1st level", "2nd level", "3rd level",
    "managed services", "systemadministration", "atlassian", "microsoft dynamics",
    "dynamics 365", "infor ln", "threat intelligence", "soc analyst", "soc engineer",
    "security operations center", "penetration test", "pentest", "incident response",
    # added in round 2 (user: Fix C)
    "information security", "power bi", "bi analyst", "business intelligence",
]
# Whole words only. "ios" from the brief; sap, edv, m365, isms, erp, oracle from
# round 1; microsoft from round 2.
TITLE_DOMAIN_WHOLE_WORDS = ["ios", "sap", "edv", "m365", "isms", "erp", "oracle", "microsoft"]
# Matched inside compounds too ("Wirtschaftsinformatik", "Medieninformatik").
TITLE_DOMAIN_INFIX = ["informatik"]
# DOMAIN: case-SENSITIVE token "IT" as a standalone word or prefix
# ("IT-Administrator", "IT Support"); the English word "it" never matches.
TITLE_IT_UPPER_TOKEN = "IT"

# Title terms given in the project brief (the audit marks every other term as added).
TITLE_TERMS_FROM_BRIEF = [
    "developer", "entwickler", "programmer", "programmierer", "software", "devops",
    "site reliability", "sre", "data scientist", "data engineer", "data analyst",
    "machine learning", "ml engineer", "ai engineer", "frontend", "front end", "backend",
    "back end", "full stack", "web developer", "app developer", "ios", "android", "informatik",
    "fachinformatiker", "systemadministrator", "sysadmin", "netzwerkadministrator",
    "network engineer", "cloud engineer", "cloud architect", "cyber", "it-security",
    "it security", "informationssicherheit", "security engineer", "qa engineer",
    "test automation", "software tester", "sap developer", "sap consultant",
    "salesforce developer",
]

# Title exceptions. Stems match at a word start and remove the rest of their
# word ("Vertriebsmitarbeiter", "Business Developer:in", "Key Account Managerin").
SALES_EXCEPTION_STEMS = ["business develop", "geschäftsentwickl", "vertrieb",
                         "account executive", "account manager"]
# Whole words ("sales" must not match "Salesforce").
SALES_EXCEPTION_WHOLE_WORDS = ["sales"]
DEVELOPMENT_EXCEPTION_STEMS = ["produktentwickl", "product develop", "projektentwickl",
                               "project develop", "personalentwickl", "organisationsentwickl"]

# ---------------------------------------------------------------------------
# Leakage checks (src/leakage.py). A tag is a level word if src/labels.py maps
# it to ENTRY / EXPERIENCED / STUDENT by exact table lookup, or it is one of
# these words. Such tags are ignored when tag features are built.
# ---------------------------------------------------------------------------
LEVEL_TAG_EXTRA_WORDS = ["professional", "einstieg", "junior", "senior", "mid"]

# ---------------------------------------------------------------------------
# Description cue lists for src/features.py. Fixed on 2026-10-10 BEFORE any
# modelling, copied from the project brief; never tuned on results.
# Matched case-insensitively with word boundaries; each distinct phrase counts once.
# ---------------------------------------------------------------------------
ENTRY_CUES = [
    "berufseinsteiger", "berufseinstieg", "erste berufserfahrung", "erste erfahrung",
    "erste erfahrungen", "first experience", "entry level", "entry-level", "graduate",
    "absolvent", "no experience required", "keine berufserfahrung", "quereinsteiger",
    "quereinstieg", "junior",
]
SENIOR_CUES = [
    "mehrjährige", "mehrjährig", "langjährige", "several years", "many years",
    "proven experience", "extensive experience", "track record", "senior",
    "führungserfahrung", "leadership experience", "personalverantwortung", "team lead",
]
DEGREE_CUES = [
    "studium", "hochschulabschluss", "degree", "bachelor", "master",
    "abgeschlossene ausbildung", "diploma", "phd", "promotion",
]

# Modelling dataset files
FEATURE_COLUMNS_JSON = PROCESSED_DIR / "feature_columns.json"
SPLIT_CSV = PROCESSED_DIR / "split.csv"
DATASET_REPORT_MD = REPORTS_DIR / "dataset_report.md"
TEST_SIZE = 0.20
LOCAL_TZ = "Europe/Berlin"

# City spelling variants mapped to one German name (matched case-insensitively on
# the location text before the first comma; src/features.py).
CITY_ALIASES = {
    "Munich": "München",
    "Cologne": "Köln",
    "Nuremberg": "Nürnberg",
    "Dusseldorf": "Düsseldorf",
    "Duesseldorf": "Düsseldorf",
    "Hanover": "Hannover",
    "Frankfurt": "Frankfurt am Main",
    "Frankfurt a.M.": "Frankfurt am Main",
    "Frankfurt/Main": "Frankfurt am Main",
    "Frankfurt (Main)": "Frankfurt am Main",
}

# City values that are not places (remote / hybrid / home-office / nationwide
# markers). Matched case-insensitively against the location text before the
# first comma (whitespace collapsed); they become "unspecified", like
# Germany / Deutschland / Remote / empty. Fixed list, no per-row decisions.
# Mixed values that also name a city ("München + Remote", "Remote / Düsseldorf")
# and countries or states ("Schweiz", "Bayern") are NOT in this list.
NON_PLACE_CITY_VALUES = [
    "germany", "deutschland", "remote",
    "homeoffice", "home office", "home-office", "hybrid", "remote job", "remote only",
    "fully remote", "100% remote", "bundesweit", "deutschlandweit", "europaweit", "europe",
    "eu", "dach", "anywhere", "anywhere in germany", "remote germany", "remote deutschland",
    "remote in deutschland", "remote innerhalb deutschlands", "remote schweiz",
    "germany - remote", "germany (remote)", "deutschland (remote)",
]
# Also "Remote (...)" with anything in the brackets, e.g. "Remote (Deutschland)".
NON_PLACE_CITY_PATTERNS = [r"remote\s*\([^)]*\)"]
