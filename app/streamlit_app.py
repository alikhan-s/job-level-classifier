"""Streamlit web app: predict whether a non-IT job posting is entry-level or experienced.

Start from the project folder:
    streamlit run app/streamlit_app.py

The app loads ``models/final_model.joblib`` (if missing locally, it tries to download it
with ``src/download_model.py`` or fits the lightweight metadata + TF-IDF bundle from
``data/processed/``), computes the structured features and cleaned text using ``src/predict.py``,
and displays the entry-level probability, threshold decision, influential TF-IDF terms, and
comparison model outputs. Runs without PyTorch in light mode.
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.download_model import MODEL_URL, download_model  # noqa: E402
from src.predict import BUNDLE_PATH, Posting, e5_available, load_bundle, parse_tags, predict  # noqa: E402

EXAMPLES = ROOT / "app" / "examples.json"
BERLIN = "Europe/Berlin"
CARD = ROOT / "models" / "model_card.json"

st.set_page_config(page_title="Job Level Classifier", page_icon="🧭", layout="wide")


def _secret_model_url() -> str | None:
    try:
        return st.secrets.get("MODEL_URL")
    except Exception:  # noqa: BLE001 - secrets file may not exist locally
        return None


@st.cache_resource(show_spinner="Loading the model ...")
def get_bundle():
    if BUNDLE_PATH.exists():
        return load_bundle(BUNDLE_PATH)

    url = _secret_model_url() or os.environ.get("MODEL_URL") or MODEL_URL
    try:
        download_model(url=url, dest=BUNDLE_PATH)
        return load_bundle(BUNDLE_PATH)
    except Exception as download_exc:  # noqa: BLE001 - fall back to local lightweight fit
        decision_path = Path(config.REPORTS_DIR) / "chosen_model_final.json"
        split_path = Path(config.SPLIT_CSV)
        if config.MAIN_CSV.exists() and split_path.exists() and decision_path.exists():
            from src.train_final import fit_bundle

            decision = json.loads(decision_path.read_text(encoding="utf-8"))
            return fit_bundle(decision, verbose=False)
        raise FileNotFoundError(
            f"{BUNDLE_PATH} not found and automatic download failed ({download_exc}). "
            "Run `python -m src.download_model` or `python -m src.train_final` first."
        ) from download_exc


@st.cache_data
def get_examples() -> list[dict]:
    return json.loads(EXAMPLES.read_text(encoding="utf-8")) if EXAMPLES.exists() else []


@st.cache_data
def example_times() -> dict:
    """Real publication times (UTC) of the second-snapshot postings, by id."""
    path = ROOT / "data" / "processed" / "jobs_extra_train.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, usecols=["id", "created_at_utc"], encoding="utf-8")
    return dict(zip(df["id"], df["created_at_utc"]))


@st.cache_data
def get_card() -> dict:
    return json.loads(CARD.read_text(encoding="utf-8")) if CARD.exists() else {}


def fmt_scores(scores: dict) -> str:
    keys = [
        ("cv_f1_macro", "CV macro-F1"),
        ("cv_pr_auc_entry", "CV PR-AUC"),
        ("test_f1_macro", "test macro-F1"),
        ("test_pr_auc_entry", "test PR-AUC"),
        ("test_recall_entry", "test recall entry"),
        ("test_precision_entry", "test precision entry"),
    ]
    return " · ".join(f"{label} {scores[k]:.3f}" for k, label in keys if k in scores)


# ----------------------------------------------------------------- sidebar
try:
    bundle = get_bundle()
except FileNotFoundError as exc:
    st.error(f"{exc}")
    st.stop()
card = get_card()

with st.sidebar:
    st.header("Saved model")
    final = bundle["final"]
    st.markdown(f"**{final}**  \n{bundle['models'][final]['description']}")
    st.markdown(
        f"Decision threshold: **{bundle['models'][final]['threshold']:.2f}** "
        "(chosen by cross-validation on the training rows)"
    )
    scores = card.get("models", {}).get(final, {}).get("scores", {})
    if scores:
        st.caption(fmt_scores(scores))
    st.markdown(f"Without a description: **{bundle['no_description']}**")
    st.caption(
        f"Trained on {bundle['training_rows']} postings ({bundle['training_entry_level']} entry-level) "
        f"of the saved split · created {bundle['created_utc']}"
    )
    if not e5_available():
        st.caption("Runtime: Light mode (metadata RF + TF-IDF, no PyTorch required)")
    st.divider()
    st.subheader("How to read the answer")
    rec, prec = scores.get("test_recall_entry"), scores.get("test_precision_entry")
    quality = (
        f"- On the 353 test postings the final model found **{rec:.0%}** of the entry-level jobs, and "
        f"**{prec:.0%}** of its entry-level calls were right. Use it to **suggest** postings to a "
        "person, not to label them automatically.\n"
    ) if rec is not None and prec is not None else ""
    st.markdown(
        "- The number is the model's probability that the posting is **entry-level**.\n"
        "- The posting is called entry-level when the probability is at least the threshold.\n"
        + quality
        + "- Trained on non-IT postings from Arbeitnow (Germany), 82 % German, Oct 2026.\n"
        + "- Comparison text models (TF-IDF) are shown next to the structured RandomForest: in testing, "
        "combining text with structured features found more entry-level jobs with slightly more false alarms."
    )

# ------------------------------------------------------------------- input
st.title("Job Level Classifier")
st.write(
    "Paste a non-IT job posting to predict whether it is **entry-level** or **experienced**, "
    "and inspect the TF-IDF keywords and engineered features driving the prediction."
)

examples = get_examples()
labels = ["(type your own posting)"] + [f"{e['title'][:70]} — {e['company']}" for e in examples]
choice = st.selectbox(
    "Or load a masked example posting (Nov 2026 validation snapshot, unseen during training):",
    range(len(labels)),
    format_func=lambda i: labels[i],
)
ex = examples[choice - 1] if choice > 0 else {}

with st.form("posting"):
    c1, c2 = st.columns([2, 1])
    title = c1.text_input(
        "Job title *",
        value=ex.get("title", ""),
        max_chars=400,
        placeholder="e.g. Junior Controller (m/w/d)",
    )
    company = c2.text_input("Company", value=ex.get("company", ""))
    c3, c4, c5 = st.columns([1, 2, 1])
    location = c3.text_input("Location", value=ex.get("location", ""), placeholder="e.g. Berlin")
    tags = c4.text_input(
        "Tags (comma-separated)",
        value=", ".join(ex.get("tags", [])),
        placeholder="e.g. Finance, Accounting",
    )
    remote = c5.checkbox("Remote", value=bool(ex.get("remote", False)))
    description = st.text_area(
        "Description (plain text or HTML)",
        value=ex.get("description", ""),
        height=260,
        placeholder="Paste the full text of the posting here.",
    )
    # Two features (weekday and hour of publication, Berlin time) need a posting time;
    # examples use their real Arbeitnow time, new postings default to now.
    default_time = example_times().get(ex.get("id"))
    default_time = (
        pd.Timestamp(default_time).tz_convert(BERLIN) if default_time else pd.Timestamp.now(tz=BERLIN)
    ).floor("min")
    with st.expander("Posting time (used by the weekday and hour features)"):
        t1, t2 = st.columns(2)
        posted_date = t1.date_input("Date", value=default_time.date(), key=f"date_{choice}")
        posted_clock = t2.time_input("Time (Berlin)", value=default_time.time(), key=f"time_{choice}")
    submitted = st.form_submit_button("Predict", type="primary")

if not submitted:
    st.stop()

posted_at = pd.Timestamp.combine(posted_date, posted_clock).tz_localize(BERLIN)
with st.spinner("Reading the posting ..."):
    res = predict(
        bundle,
        Posting(
            title=title,
            description=description,
            company=company,
            location=location,
            tags=parse_tags(tags),
            remote=remote,
            posted_at=posted_at,
        ),
    )

if not res["ok"]:
    for e in res["errors"]:
        st.error(e)
    st.stop()
for w in res["warnings"]:
    st.warning(w)

# ------------------------------------------------------------------ answer
p, thr = res["probability_entry"], res["threshold"]
entry = res["label"] == "entry-level"
st.subheader(("🟢 Entry-level" if entry else "🔵 Experienced") + f" — probability of entry-level {p:.0%}")
st.progress(min(max(p, 0.0), 1.0))
st.caption(
    f"Threshold {thr:.2f}: postings with a probability of at least {thr:.0%} are called entry-level. "
    f"Model: {res['model']} ({res['model_description']})."
)
if ex and choice > 0:
    truth = "entry-level" if ex["y"] == 1 else "experienced"
    st.info(
        f"The employer marked this posting as **{truth}** on Arbeitnow "
        f"({'the model agrees' if truth == res['label'] else 'the model disagrees'})."
    )

left, right = st.columns(2)
with left:
    st.markdown("#### What the text says")
    words = res.get("words") or {}
    if words:
        for side in ["towards entry-level", "towards experienced"]:
            items = words.get(side, [])
            if items:
                st.markdown(f"**{side.capitalize()}:** " + ", ".join(f"`{t}` ({k})" for t, k, _ in items))
        st.caption(
            "Terms of this posting with the largest weight in the TF-IDF text model "
            "(TF-IDF value x logistic-regression weight)."
        )
        if res.get("words_model") != res["model"]:
            st.caption(f"Taken from the saved comparison model '{res['words_model']}'.")
    else:
        st.caption("No saved model has a word-level part.")
    comp = res.get("components") or {}
    if comp:
        st.markdown(f"#### How the parts were combined ({res['components_model']})")
        parts = pd.DataFrame({"P(entry-level)": comp["parts"], "weight": comp["meta_weights"]})
        st.dataframe(parts.style.format("{:.2f}"), width="stretch")
        st.caption("Stacking: a logistic regression combines the probability of each part.")
with right:
    st.markdown("#### Engineered features")
    f = res["features"]
    rows = {
        "title says junior / trainee / entry": f["title_junior"],
        "title says senior / lead / head": f["title_senior"],
        "title says manager": f["title_manager"],
        "title says assistant / helper": f["title_assistant"],
        "years of experience required (smallest)": f["years_min"],
        "entry-level phrases in text": f["n_entry_cues"],
        "senior phrases in text": f["n_senior_cues"],
        "degree phrases in text": f["n_degree_cues"],
        "description in German": f["desc_lang_de"],
        "description length (characters)": f["desc_n_chars"],
        "city": f["city"],
        "first tag": f["primary_tag"],
    }
    st.dataframe(
        pd.DataFrame({"value": [str(v) if v is not None else "not found" for v in rows.values()]}, index=list(rows)),
        width="stretch",
    )

if res["other_models"]:
    st.markdown("#### Other models on the same posting")
    other = pd.DataFrame(res["other_models"]).T
    other["probability"] = other["probability"].map(lambda v: f"{v:.0%}")
    other["threshold"] = other["threshold"].map(lambda v: f"{v:.2f}")
    st.dataframe(other[["probability", "threshold", "label"]], width="stretch")
st.caption(f"Prediction time {res['seconds']:.2f} s. Code: src/predict.py, model: models/final_model.joblib.")
