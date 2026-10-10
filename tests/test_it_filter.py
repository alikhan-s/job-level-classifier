import pytest

from src.it_filter import is_it

CASES = [
    ("Junior Flutter Developer (m/w/d)", ["Software Development"], True),
    ("Materialprüfer / NDT-Experte (m/w/d)", ["Engineering"], False),
    ("Customer Care & Claims Agent Netherlands (m/f/d)", ["Customer Service"], False),
    ("Business Development Manager", ["Sales"], False),
    ("IT-Administrator (m/w/d)", [], True),
    ("Sales Assistant - is it for you?", [], False),
    ("Werkstudent Softwareentwicklung", [], True),
]


@pytest.mark.parametrize("title, tags, expected", CASES)
def test_is_it(title, tags, expected):
    assert is_it(title, tags)[0] is expected


def test_reasons():
    assert is_it("Junior Flutter Developer (m/w/d)", ["Software Development"]) == (True, "both")
    assert is_it("Buchhalter (m/w/d)", ["software development"]) == (True, "tag")
    assert is_it("IT-Administrator (m/w/d)", []) == (True, "title")
    assert is_it("Buchhalter (m/w/d)", ["Accounting"]) == (False, "non-IT")


@pytest.mark.parametrize("title", [
    "IT Support Specialist", "Fachinformatiker für Systemintegration",
    "Anwendungsentwickler (m/w/d)", "Full-Stack Engineer", "Fullstack Engineer",
    "Senior Backend Engineer", "iOS Engineer", "Data Analyst (m/w/d)",
    "Salesforce Developer", "Cybersecurity Analyst", "Leiter IT",
])
def test_it_titles(title):
    assert is_it(title, [])[0] is True


@pytest.mark.parametrize("title", [
    "Edit Manager", "Italienisch Lehrer", "Mechanical Engineer", "Produktentwickler (m/w/d)",
    "Product Developer Textiles", "Referent Personalentwicklung",
    "Vertriebsmitarbeiter (m/w/d)", "Business Developer", "Geschäftsentwicklung Leiter",
    "Organisationsentwicklung Berater", "Biosensor Engineer", "Kassierer",
])
def test_non_it_titles(title):
    assert is_it(title, ["Engineering"])[0] is False


def test_exception_with_it_term_in_rest_is_it():
    # Fix 2 (b): the IT term outside the exception word decides
    assert is_it("Vertriebsmitarbeiter Software (m/w/d)", ["Engineering"])[0] is True


def test_engineering_tag_alone_is_not_it():
    assert is_it("Maschinenbauingenieur", ["Engineering"])[0] is False


def test_missing_title():
    assert is_it(None, [])[0] is False
    assert is_it(float("nan"), None)[0] is False


def test_audit_on_empty_table():
    import pandas as pd

    from src.it_filter import apply_filter, audit_markdown
    empty = pd.DataFrame({"title": pd.Series([], dtype=object), "tags": pd.Series([], dtype=object)})
    assert "n = 0" in audit_markdown(apply_filter(empty))


@pytest.mark.parametrize("title, expected", [
    ("SAP FI/CO Consultant (m/w/d)", True),
    ("System Administrator (m/w/d)", True),
    ("Senior Kubernetes Platform Engineer (m/f/d)", True),
    ("Solution Architect (m/w/d)", True),
    ("Sapporo Restaurant Koch", False),
    ("Product Engineer - Steel", False),
    # Fix 2: "sales" is removed, "SAP" remains -> IT by title
    ("SAP Sales Executive", True),
    ("Sales Executive", False),
])
def test_added_title_terms(title, expected):
    assert is_it(title, [])[0] is expected


# Fix 2 (review 2026-10-10): sales / business-development titles without an IT
# term in the rest of the title are NON-IT regardless of their tags.
@pytest.mark.parametrize("title, tags, expected", [
    ("Sales Manager/Assistant KI-Hardware (HPC Server/Cloud, Künstliche Intelligenz)",
     ["Software Development"], False),
    ("Partner Business Development & Sales Manager (m/w/d)", ["Software Development"], False),
    ("Business Developer (m/w/d)", ["Software Development"], False),
    ("Software Developer Vertriebssysteme (m/w/d)", [], True),
    ("Salesforce Developer", [], True),
])
def test_exception_phrases_removed_before_title_terms(title, tags, expected):
    assert is_it(title, tags)[0] is expected


# Fix 3: security roles.
def test_threat_intelligence_is_it():
    assert is_it("Senior Threat Intelligence Consultant (m/w/d)", [])[0] is True


# Fix 1: the bare tag "it" is no longer an IT signal; specific it-* tags are.
@pytest.mark.parametrize("title, tags, expected", [
    ("Kuvertieroperator (w/m/d)", ["IT"], False),
    ("Absicherungsspezialist - Kredit im Homeoffice (w/m/d)", ["Remote", "IT"], False),
    ("Buchhalter (m/w/d)", ["IT-Security"], True),
    ("It-Administrator / Edv-Techniker (M/W/D)", ["IT"], True),
    ("Team Lead Managed Services (m/w/d)", ["IT"], True),
    ("Linux Administrator (m/w/d)", ["IT"], True),
])
def test_bare_it_tag_removed(title, tags, expected):
    assert is_it(title, tags)[0] is expected
