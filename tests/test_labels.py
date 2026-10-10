import pytest

from src.labels import EXPERIENCED, OTHER, STUDENT, ENTRY, classify_string, label_posting

CASES = [
    (["Unbefristeter arbeitsvertrag", "berufserfahren"], "experienced"),
    (["Permanent employment (unbefristeter arbeitsvertrag)", "entry"], "entry"),
    (["Experienced", "fulltime permanent"], "experienced"),
    (["Full-time permanent", "manager"], "experienced"),
    (["Student", "Working student", "Part time"], "student"),
    (["Student", "Intern", "Part time"], "student"),
    (["Full Time"], "none"),
    ([], "none"),
    (["entry", "berufserfahren"], "conflict"),
]


@pytest.mark.parametrize("job_types, expected", CASES)
def test_label_posting(job_types, expected):
    assert label_posting(job_types) == expected


@pytest.mark.parametrize("job_types, expected", CASES)
def test_case_and_space_variants(job_types, expected):
    upper = [s.upper() for s in job_types]
    spaced = ["  " + s.replace(" ", "   ") + "\t" for s in job_types]
    assert label_posting(upper) == expected
    assert label_posting(spaced) == expected


def test_none_input():
    assert label_posting(None) == "none"


def test_exact_and_keyword_rules():
    assert classify_string("Berufserfahren") == (EXPERIENCED, "exact", "seed")
    assert classify_string("Full time") == (OTHER, "exact", "seed")
    cat, rule, word = classify_string("Senior level")
    assert (cat, rule, word) == (EXPERIENCED, "keyword", "senior")
    assert classify_string("Pflichtpraktikum / Praktikum")[0] == STUDENT
    assert classify_string("Entry level position")[0] == ENTRY
    assert classify_string("Something else") == (OTHER, "other", "")


def test_keyword_needs_word_boundary():
    # "intern" must not match "international"; "lead" must not match "leading"
    assert classify_string("international")[0] == OTHER
    assert classify_string("leading")[0] == OTHER


def test_student_beats_conflict():
    assert label_posting(["Werkstudent", "Junior", "Senior"]) == "student"


def test_mapping_flags_frequent_unknown_strings_first():
    from src.labels import mapping_table
    lists = [["Full Time", "Berufserfahrung erwünscht"]] * 5 + [["Rare thing"]] * 4
    table = mapping_table(lists)
    top = table.iloc[0]
    assert top["normalized"] == "berufserfahrung erwünscht"
    assert top["rule"] == "other" and bool(top["needs_review"])
    assert not table.set_index("normalized").loc["rare thing", "needs_review"]
    assert not table.set_index("normalized").loc["full time", "needs_review"]


@pytest.mark.parametrize("job_types, expected", [
    (["Teamleitung", "Unbefristeter arbeitsvertrag"], "experienced"),
    (["Mid", "Fulltime permanent"], "experienced"),
    (["Geschäftsleitung"], "experienced"),
    (["Traineeship", "Trainee-Programm"], "entry"),
    (["Associate", "Full Time"], "none"),
    (["Dual studies", "Berufseinstieg"], "student"),
    (["Freiberufler / Selbstständiger", "Freelance"], "none"),
])
def test_user_decided_strings(job_types, expected):
    assert label_posting(job_types) == expected
