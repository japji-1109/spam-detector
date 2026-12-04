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
    "Fast cash offer": (
        "Get a free loan approved instantly. No credit check. Apply now and receive cash in "
        "your bank account today! Limited offer, don't miss this chance to make money fast."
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
st.session_state.setdefault("batch_text", "")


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



URGENCY = ["urgent", "immediately", "act now", "expires", "limited time", "asap", "hurry", "final notice", "last chance", "today only"]
MONEY = ["winner", "won", "prize", "cash", "free", "million", "lottery", "reward", "bonus", "$", "cheap", "discount", "guaranteed"]
CREDENTIALS = ["password", "bank", "account", "verify", "ssn", "card number", "credit card", "pin", "login", "suspended", "confirm your"]


def red_flags(text):
    low = text.lower()
    letters = [c for c in text if c.isalpha()]
    caps = sum(c.isupper() for c in letters) / max(len(letters), 1)
    hit = lambda words: [w for w in words if w in low]
    flags = [
        ("Pressure to act fast", hit(URGENCY)),
        ("Money, prizes or freebies", hit(MONEY)),
        ("Asks for passwords or account details", hit(CREDENTIALS)),
        ("Contains links", re.findall(r"https?://\S+|www\.\S+", low)),
        ("Lots of exclamation marks", ["!" * min(text.count("!"), 6)] if text.count("!") >= 3 else []),
        ("Shouting in capital letters", [f"{caps:.0%} capitals"] if caps > 0.3 and len(letters) >= 20 else []),
    ]
    return flags


def batch_analyse(texts):
    cleaned = [preprocess_text(t) for t in texts]
    X = tfidf.transform(cleaned)
    score = model.decision_function(X)
    prob = 1 / (1 + np.exp(-2.0 * score))
    pred = model.predict(X)
    return pred, prob


def remove_words(text, stems):
    def repl(m):
        stem = stemmer.stem(re.sub(r"[^a-z0-9]", "", m.group(0).lower()))
        return "" if stem in stems else m.group(0)

    return re.sub(r"\s{2,}", " ", re.sub(r"[A-Za-z0-9']+", repl, text)).strip()


BATCH_SAMPLE = (
    "WINNER!! You have won a free cash prize. Click here now to claim your reward!\n---\n"
    "Hi team, attaching the notes from today's review. Let's catch up on Thursday.\n---\n"
    "Congratulations! You have been selected to receive a free iPhone. Click the link below to claim your prize now. Offer expires today!\n---\n"
    "Can you send me the invoice for last month when you get a chance? Thanks!\n---\n"
    "Buy cheap viagra online. Special discount offer, no prescription needed. Order now and save money!"
)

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
    '<p class="tagline">Check one email or a whole inbox. See the verdict, the words behind it, '
    "and what happens when you change them.</p>",
    unsafe_allow_html=True,
)
st.write("")

single_tab, batch_tab = st.tabs(["Check one email", "Check many emails"])

# ================================================================== single email
with single_tab:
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
    r1, r2 = st.columns([2, 3])
    live = r2.toggle("Analyze automatically as I edit", help="Press Ctrl+Enter or click outside the box to update.")
    run = r1.button("Check this email", type="primary", width="stretch")

    text = email_text.strip()
    if run and not text:
        st.warning("Paste an email above, or pick one of the examples, then check again.")
    elif (run or live) and text and not preprocess_text(text):
        st.warning("That message has no usable words after cleaning. Try a longer email.")
    elif (run or live) and text:
        last = st.session_state.get("last")
        if not last or last["text"] != text:
            cleaned, is_spam, p_spam, terms = analyse(text)
            conf = p_spam if is_spam else 1 - p_spam
            st.session_state.last = dict(text=text, cleaned=cleaned, is_spam=is_spam, p_spam=p_spam, terms=terms)
            st.session_state.history.insert(
                0,
                {
                    "Verdict": "Spam" if is_spam else "Legitimate",
                    "Confidence": f"{conf:.0%}",
                    "Preview": text.replace("\n", " ")[:60] + ("…" if len(text) > 60 else ""),
                },
            )

    res = st.session_state.get("last")
    if res and res["text"] == text:
        is_spam, p_spam, terms = res["is_spam"], res["p_spam"], res["terms"]
        conf = p_spam if is_spam else 1 - p_spam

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
        st.caption(
            "Likelihood is estimated from the SVM’s distance to its decision boundary, "
            "so treat it as a guide rather than an exact probability."
        )
        st.write("")

        t1, t2, t3, t4, t5 = st.tabs(
            ["Highlighted words", "Why this verdict", "What if?", "Red flags", "Stats & report"]
        )

        with t1:
            st.markdown(
                "Words that pushed toward spam are <span class='marked'><span class='s'>red</span></span>, "
                "words that pushed toward legitimate are <span class='marked'><span class='h'>green</span></span>.",
                unsafe_allow_html=True,
            )
            st.markdown(f'<div class="marked">{highlight(text, terms)}</div>', unsafe_allow_html=True)

        with t2:
            if terms:
                df = pd.DataFrame({"term": list(terms), "weight": list(terms.values())})
                df = df.reindex(df.weight.abs().sort_values(ascending=False).index).head(10)
                df = df.sort_values("weight")
                st.write("Top words that shaped the decision (right = toward spam, left = toward legitimate):")
                st.bar_chart(df.set_index("term")["weight"], horizontal=True, color="#1f3a5f")
                st.caption("Words are shown in their stemmed (root) form.")
            else:
                st.info("None of the words in this email appear in the model’s vocabulary, so the verdict is a weak guess.")
            with st.expander("See the cleaned text the model actually read"):
                st.code(res["cleaned"] or "(empty)", language=None)

        with t3:
            spammy = sorted((t for t, w in terms.items() if w > 0.02), key=lambda t: -terms[t])[:8]
            if not spammy:
                st.info("No strong spam words found here, so there is nothing to remove. Try the prize scam example.")
            else:
                st.write(
                    "Pick the words you want to delete and see how the verdict changes. "
                    "This shows how much each word is driving the model."
                )
                picked = st.multiselect(
                    "Remove these spam words",
                    spammy,
                    default=spammy[:3],
                    key=f"whatif_{abs(hash(text))}",
                )
                if picked:
                    new_text = remove_words(text, set(picked))
                    if preprocess_text(new_text):
                        _, new_spam, new_p, _ = analyse(new_text)
                        m1, m2 = st.columns(2)
                        m1.metric("Original spam likelihood", f"{p_spam:.0%}")
                        m2.metric("After removing", f"{new_p:.0%}", delta=f"{(new_p - p_spam) * 100:+.0f} points", delta_color="inverse")
                        if new_spam != is_spam:
                            st.success("The verdict flipped to legitimate. Those words were enough to tip the model.") if is_spam else st.error("The verdict flipped to spam.")
                        else:
                            st.info("The verdict stayed the same, so other words are also driving it.")
                        with st.expander("See the edited email"):
                            st.write(new_text)
                    else:
                        st.warning("Removing those words leaves nothing to analyze.")

        with t4:
            flags = red_flags(text)
            n = sum(bool(f[1]) for f in flags)
            st.progress(n / len(flags), text=f"{n} of {len(flags)} warning signs found")
            for label, found in flags:
                if found:
                    shown = ", ".join(dict.fromkeys(found))[:90]
                    st.markdown(f"⚠️ **{label}**: {shown}")
                else:
                    st.markdown(f"✅ {label}: none found")
            st.caption("These are simple rule-of-thumb checks, separate from the machine learning model.")

        with t5:
            stats = text_stats(text)
            cols = st.columns(len(stats))
            for c, (k, v) in zip(cols, stats.items()):
                c.metric(k, v)
            top = ", ".join(sorted(terms, key=lambda t: -abs(terms[t]))[:8])
            report = (
                "SPAM DESK REPORT\n"
                f"Verdict: {'SPAM' if is_spam else 'LEGITIMATE'}\n"
                f"Confidence: {conf:.0%}\n"
                f"Spam likelihood: {p_spam:.0%}\n"
                f"Most influential words: {top or 'none'}\n"
                f"Warning signs: {sum(bool(f[1]) for f in red_flags(text))} of 6\n\n"
                f"--- Email ---\n{text}\n"
            )
            st.download_button("Download report", report, file_name="spam_report.txt", width="stretch")

    if st.session_state.history:
        st.divider()
        st.markdown("**Checked this session**")
        st.dataframe(pd.DataFrame(st.session_state.history[:8]), hide_index=True, width="stretch")

# ================================================================== batch
with batch_tab:
    st.write(
        "Check many emails in one go. Paste them with a line containing only `---` between each email, "
        "or upload a CSV file."
    )
    bcol1, bcol2 = st.columns([3, 1])
    bcol2.button("Load sample", on_click=lambda: st.session_state.update(batch_text=BATCH_SAMPLE), width="stretch")
    batch_text = st.text_area("Emails", key="batch_text", height=180, placeholder="Email one\n---\nEmail two\n---\nEmail three")
    upload = st.file_uploader("Or upload a CSV file", type="csv")

    texts = []
    if upload is not None:
        try:
            raw = pd.read_csv(upload)
            guess = next((c for c in raw.columns if c.lower() in ("text", "message", "email", "body", "content")), raw.columns[0])
            col = st.selectbox("Which column holds the email text?", raw.columns, index=list(raw.columns).index(guess))
            texts = raw[col].dropna().astype(str).tolist()[:2000]
        except Exception:
            st.error("That file couldn't be read as a CSV. Check it has a header row and try again.")
    elif batch_text.strip():
        texts = [t.strip() for t in re.split(r"\n\s*-{3,}\s*\n", batch_text) if t.strip()]

    if st.button("Check all emails", type="primary", width="stretch"):
        st.session_state.batch_texts = texts

    if st.session_state.get("batch_texts"):
        pred, prob = batch_analyse(st.session_state.batch_texts)
        out = pd.DataFrame(
            {
                "Verdict": np.where(pred == 1, "Spam", "Legitimate"),
                "Spam likelihood": np.round(prob * 100).astype(int),
                "Email": [t.replace("\n", " ")[:90] + ("…" if len(t) > 90 else "") for t in st.session_state.batch_texts],
            }
        ).sort_values("Spam likelihood", ascending=False)

        total, spam_n = len(out), int((out.Verdict == "Spam").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Emails checked", total)
        m2.metric("Spam", spam_n)
        m3.metric("Legitimate", total - spam_n)
        st.bar_chart(out.Verdict.value_counts(), color="#1f3a5f")
        st.dataframe(
            out,
            hide_index=True,
            width="stretch",
            column_config={
                "Spam likelihood": st.column_config.ProgressColumn("Spam likelihood", min_value=0, max_value=100, format="%d%%")
            },
        )
        st.download_button("Download results (CSV)", out.to_csv(index=False), file_name="spam_results.csv", width="stretch")
    elif st.session_state.get("batch_texts") == []:
        st.warning("No emails found. Paste some text or upload a CSV first.")

st.divider()
st.caption("Built with Streamlit · TF-IDF features + linear Support Vector Machine")
