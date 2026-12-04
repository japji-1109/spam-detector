import html
import re
from pathlib import Path

import joblib
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ------------------------------------------------------------------ setup
st.set_page_config(page_title="Spam Desk · Email Spam Detector", page_icon="📧", layout="centered")

nltk.download("stopwords", quiet=True)


@st.cache_resource
def load_model():
    data = joblib.load(Path(__file__).parent / "spam_detection_model.pkl")
    return data["vectorizer"], data["model"]


tfidf, model = load_model()
stop_words = set(stopwords.words("english")) - {"no", "not", "nor"}
stemmer = PorterStemmer()
FEATURES = np.array(tfidf.get_feature_names_out())


def preprocess_text(text):
    text = re.sub(r"[^a-z0-9\s]", "", text.lower())
    tokens = [w for w in text.split() if w not in stop_words]
    return " ".join(stemmer.stem(w) for w in tokens)


SAMPLES = {
    "Prize scam": (
        "CONGRATULATIONS!!! You have been selected as the winner of a $1,000,000 cash prize. "
        "Click here NOW to claim your free reward before it expires. Limited time offer, "
        "act immediately and send your bank details to receive the money!"
    ),
    "Meeting reminder": (
        "This is a reminder that our project meeting is scheduled for tomorrow at 10:00 AM in the "
        "conference room. Please review the shared documents before attending and bring your updates.\n\n"
        "Looking forward to seeing everyone.\n\nRegards,\nRahul"
    ),
    "Fake bank alert": (
        "Dear customer, your account has been suspended due to suspicious activity. Verify your "
        "password and card number immediately at http://secure-bank-login.example.com or your "
        "account will be permanently closed."
    ),
}

# ------------------------------------------------------------------ style
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&display=swap');

:root { --ink:#1f3a5f; --spam:#c8372d; --ok:#2e7d5b; --line:rgba(128,128,128,.28); }

.block-container { padding-top: 2.2rem; max-width: 780px; }
h1, h2, h3, .stamp, .brand { font-family: 'Bricolage Grotesque', sans-serif !important; }

.brand { font-size: 2.6rem; font-weight: 800; line-height: 1.05; letter-spacing: -0.02em; margin: 0; }
.tagline { font-size: 1.08rem; opacity: .78; margin: .5rem 0 0; max-width: 34em; }

.verdict {
  display: flex; align-items: center; gap: 1.4rem; flex-wrap: wrap;
  border: 1px solid var(--line); border-left-width: 6px; border-radius: 6px;
  padding: 1.2rem 1.4rem; margin: 1rem 0 .6rem;
}
.verdict.spam { border-left-color: var(--spam); background: rgba(200,55,45,.07); }
.verdict.ok   { border-left-color: var(--ok);   background: rgba(46,125,91,.08); }

.stamp {
  font-size: 1.9rem; font-weight: 800; letter-spacing: .04em; padding: .15rem .9rem;
  border: 4px double currentColor; border-radius: 6px; transform: rotate(-5deg);
  opacity: .92; white-space: nowrap;
}
.spam .stamp { color: var(--spam); }
.ok .stamp   { color: var(--ok); }
.verdict h3 { margin: 0 0 .2rem; font-size: 1.15rem; }
.verdict p  { margin: 0; opacity: .8; font-size: .95rem; }

.meter { height: 10px; border-radius: 5px; background: var(--line); overflow: hidden; margin: .3rem 0 .2rem; }
.meter > div { height: 100%; border-radius: 5px; }
.meter-labels { display: flex; justify-content: space-between; font-size: .8rem; opacity: .7; }

.marked { line-height: 1.85; padding: 1rem 1.1rem; border: 1px solid var(--line); border-radius: 6px; white-space: pre-wrap; }
.marked .s { background: rgba(200,55,45,.22); border-bottom: 2px solid var(--spam); border-radius: 3px; padding: 0 2px; }
.marked .h { background: rgba(46,125,91,.22); border-bottom: 2px solid var(--ok); border-radius: 3px; padding: 0 2px; }

div[data-testid="stMetric"] { border: 1px solid var(--line); border-radius: 6px; padding: .6rem .8rem; }
div[data-testid="stMetricValue"] { font-family: 'Bricolage Grotesque', sans-serif; }
.stButton > button { border-radius: 6px; font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ state
st.session_state.setdefault("email_text", "")
st.session_state.setdefault("history", [])


def load_sample(name):
    st.session_state.email_text = SAMPLES[name]


def clear_text():
    st.session_state.email_text = ""


# ------------------------------------------------------------------ analysis helpers
def analyse(text):
    cleaned = preprocess_text(text)
    X = tfidf.transform([cleaned])
    score = float(model.decision_function(X)[0])  # >0 leans spam
    prob_spam = 1 / (1 + np.exp(-2.0 * score))     # squashed margin, a rough confidence
    is_spam = int(model.predict(X)[0]) == 1

    contrib = X.multiply(model.coef_[0]).tocoo()
    terms = {FEATURES[j]: float(v) for j, v in zip(contrib.col, contrib.data)}
    return cleaned, is_spam, prob_spam, terms


def highlight(text, terms):
    out, last = [], 0
    for m in re.finditer(r"[A-Za-z0-9']+", text):
        out.append(html.escape(text[last:m.start()]))
        word = m.group(0)
        stem = stemmer.stem(re.sub(r"[^a-z0-9]", "", word.lower()))
        w = terms.get(stem, 0)
        cls = "s" if w > 0.02 else "h" if w < -0.02 else ""
        out.append(f'<span class="{cls}">{html.escape(word)}</span>' if cls else html.escape(word))
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def text_stats(text):
    letters = [c for c in text if c.isalpha()]
    caps = sum(c.isupper() for c in letters) / max(len(letters), 1)
    return {
        "Words": len(text.split()),
        "Links": len(re.findall(r"https?://|www\.", text.lower())),
        "Exclamations": text.count("!"),
        "Capital letters": f"{caps:.0%}",
    }


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### About this tool")
    st.write(
        "Paste an email and the model tells you whether it looks like spam, "
        "how sure it is, and which words pushed it toward that answer."
    )
    st.markdown("### How it works")
    st.markdown(
        "1. **Clean**: lowercase the text, drop punctuation and common filler words.\n"
        "2. **Stem**: reduce words to their root (“winning” → “win”).\n"
        "3. **Score words**: TF-IDF gives rare, telling words more weight.\n"
        "4. **Decide**: a linear Support Vector Machine draws the line between spam and legitimate."
    )
    st.markdown("### Model details")
    st.write(f"**Classifier:** {type(model).__name__} (SVM)")
    st.write(f"**Vocabulary:** {len(FEATURES):,} terms")
    st.write(f"**N-grams:** {tfidf.ngram_range[0]}–{tfidf.ngram_range[1]} word(s)")
    st.markdown("### Session")
    h = st.session_state.history
    c1, c2 = st.columns(2)
    c1.metric("Checked", len(h))
    c2.metric("Spam found", sum(r["Verdict"] == "Spam" for r in h))
    st.caption("No emails are stored. This session's counts reset when you close the page.")

# ------------------------------------------------------------------ header
st.markdown('<p class="brand">📧 Spam Desk</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="tagline">Paste any email and get a verdict in a second, plus the exact words that gave it away.</p>',
    unsafe_allow_html=True,
)
st.write("")

# ------------------------------------------------------------------ input
st.markdown("**Try an example**")
b1, b2, b3, b4 = st.columns(4)
for col, name in zip((b1, b2, b3), SAMPLES):
    col.button(name, on_click=load_sample, args=(name,), width="stretch")
b4.button("Clear", on_click=clear_text, width="stretch")

email_text = st.text_area(
    "Email message",
    key="email_text",
    placeholder="Paste the email you want to check, subject line and body…",
    height=190,
)
run = st.button("Check this email", type="primary", width="stretch")

# ------------------------------------------------------------------ output
if run:
    if not email_text.strip():
        st.warning("Paste an email above, or pick one of the examples, then check again.")
    elif not preprocess_text(email_text):
        st.warning("That message has no usable words after cleaning. Try a longer email.")
    else:
        with st.spinner("Reading the email…"):
            cleaned, is_spam, p_spam, terms = analyse(email_text)

        conf = p_spam if is_spam else 1 - p_spam
        st.session_state.history.insert(
            0,
            {
                "Verdict": "Spam" if is_spam else "Legitimate",
                "Confidence": f"{conf:.0%}",
                "Preview": email_text.strip().replace("\n", " ")[:60] + ("…" if len(email_text) > 60 else ""),
            },
        )

        if is_spam:
            st.markdown(
                f'<div class="verdict spam"><div class="stamp">SPAM</div><div>'
                f"<h3>This email looks like spam</h3>"
                f"<p>The model is about {conf:.0%} confident. Don’t click links or share personal details.</p>"
                f"</div></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="verdict ok"><div class="stamp">CLEAR</div><div>'
                f"<h3>This email looks legitimate</h3>"
                f"<p>The model is about {conf:.0%} confident. Stay careful with unexpected links or requests.</p>"
                f"</div></div>",
                unsafe_allow_html=True,
            )

        colour = "var(--spam)" if p_spam >= 0.5 else "var(--ok)"
        st.markdown(
            f'<div class="meter"><div style="width:{p_spam*100:.0f}%;background:{colour}"></div></div>'
            f'<div class="meter-labels"><span>Legitimate</span><span>Spam likelihood: {p_spam:.0%}</span><span>Spam</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("Likelihood is estimated from the SVM’s distance to its decision boundary, so treat it as a guide rather than an exact probability.")

        st.write("")
        tab1, tab2, tab3 = st.tabs(["Highlighted words", "Why this verdict", "Email stats"])

        with tab1:
            st.markdown(
                "Words that pushed toward spam are <span class='marked'><span class='s'>red</span></span>, "
                "words that pushed toward legitimate are <span class='marked'><span class='h'>green</span></span>.",
                unsafe_allow_html=True,
            )
            st.markdown(f'<div class="marked">{highlight(email_text, terms)}</div>', unsafe_allow_html=True)

        with tab2:
            if terms:
                df = pd.DataFrame({"term": list(terms), "weight": list(terms.values())})
                df = df.reindex(df.weight.abs().sort_values(ascending=False).index).head(10)
                df = df.sort_values("weight")
                st.write("Top words that shaped the decision (right = toward spam, left = toward legitimate):")
                st.bar_chart(df.set_index("term")["weight"], horizontal=True, color="#1f3a5f")
                st.caption("Words are shown in their stemmed form, e.g. “winner” appears as “winner” or “win”.")
            else:
                st.info("None of the words in this email appear in the model’s vocabulary, so the verdict is a weak guess.")
            with st.expander("See the cleaned text the model actually read"):
                st.code(cleaned or "(empty)", language=None)

        with tab3:
            stats = text_stats(email_text)
            cols = st.columns(len(stats))
            for c, (k, v) in zip(cols, stats.items()):
                c.metric(k, v)
            st.caption("Spam often has many links, lots of exclamation marks and shouting in capitals, but the model judges the words, not just these counts.")

# ------------------------------------------------------------------ history
if st.session_state.history:
    st.divider()
    st.markdown("**Checked this session**")
    st.dataframe(pd.DataFrame(st.session_state.history[:8]), hide_index=True, width="stretch")

st.divider()
st.caption("Built with Streamlit · TF-IDF features + linear Support Vector Machine")
