
import html
import pickle
import string
import time
from pathlib import Path

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="SpamShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# How long the "scanning" animation plays before the verdict appears.
# Set to 0 to show results instantly.
SCAN_SECONDS = 1.2


# ==========================================================
# 2. PROJECT PATH
# ==========================================================

BASE_DIR = Path(__file__).parent


# ==========================================================
# 3. CUSTOM CSS
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
    --violet: #8b5cf6;
    --indigo: #6366f1;
    --cyan: #22d3ee;
    --ink: #f4f6fb;
    --muted: #9aa3b8;
    --glass: rgba(255, 255, 255, 0.045);
    --edge: rgba(255, 255, 255, 0.10);
}

/* ---------- App background ---------- */
.stApp {
    background:
        radial-gradient(rgba(255,255,255,0.05) 1px, transparent 1px),
        radial-gradient(900px 520px at 8% -8%, rgba(139, 92, 246, 0.24), transparent 60%),
        radial-gradient(700px 480px at 100% 0%, rgba(34, 211, 238, 0.12), transparent 55%),
        linear-gradient(160deg, #080a14 0%, #0e1222 55%, #140f26 100%);
    background-size: 26px 26px, auto, auto, auto;
    background-attachment: fixed;
    color: var(--ink);
}

.stApp p, .stApp label, .stApp textarea, .stApp button {
    font-family: 'IBM Plex Sans', sans-serif;
}

header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* ---------- Hero ---------- */
.hero { text-align: center; padding: 2.2rem 1rem 1.4rem; }
.hero-badge {
    width: 84px; height: 84px; margin: 0 auto 1.2rem;
    display: grid; place-items: center;
    font-size: 2.6rem;
    border-radius: 26px;
    background: linear-gradient(145deg, rgba(139,92,246,.35), rgba(34,211,238,.18));
    border: 1px solid rgba(167,139,250,.55);
    box-shadow: 0 0 0 8px rgba(139,92,246,.08), 0 18px 50px rgba(139,92,246,.45);
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2.5rem, 7vw, 4.1rem);
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.05;
    background: linear-gradient(90deg, #ffffff 0%, #c4b5fd 45%, #67e8f9 100%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub { color: var(--muted); font-size: 1.05rem; margin-top: 0.8rem; }

/* ---------- Feature cards ---------- */
.feat {
    display: flex; align-items: center; gap: 0.9rem;
    padding: 1.1rem 1.2rem;
    background: var(--glass);
    border: 1px solid var(--edge);
    border-radius: 18px;
    min-height: 92px;
    transition: border-color .2s ease, background .2s ease;
}
.feat:hover { border-color: rgba(167,139,250,.5); background: rgba(255,255,255,.07); }
.feat-icon {
    flex: none; width: 46px; height: 46px; border-radius: 14px;
    display: grid; place-items: center; font-size: 1.4rem;
    background: linear-gradient(145deg, rgba(139,92,246,.35), rgba(99,102,241,.15));
    border: 1px solid rgba(167,139,250,.35);
}
.feat-title { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 1.1rem; color: var(--ink); }
.feat-desc { color: var(--muted); font-size: 0.88rem; margin-top: 2px; }

/* ---------- Section headings ---------- */
.sec-title { font-family: 'Space Grotesk', sans-serif; font-size: 1.5rem; font-weight: 600; color: var(--ink); }
.sec-sub { color: var(--muted); font-size: 0.95rem; margin: 0.5rem 0 1.1rem; line-height: 1.55; max-width: 44rem; }
.try-label { color: var(--muted); font-size: 0.85rem; margin: 0.9rem 0 0.4rem; }

/* ---------- Text area ---------- */
div[data-baseweb="textarea"] {
    background: rgba(18, 24, 42, 0.85) !important;
    border: 1px solid #323b52 !important;
    border-radius: 16px !important;
    transition: border-color .2s ease, box-shadow .2s ease;
}
div[data-baseweb="textarea"]:focus-within {
    border-color: var(--violet) !important;
    box-shadow: 0 0 0 1px var(--violet), 0 0 28px rgba(139, 92, 246, 0.25) !important;
}
.stTextArea textarea {
    background: transparent !important;
    border: 0 !important;
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
    font-size: 15px !important;
    line-height: 1.55 !important;
    padding: 16px !important;
}
.stTextArea textarea::placeholder { color: #6b7490 !important; -webkit-text-fill-color: #6b7490 !important; }

/* ---------- Buttons ---------- */
.stButton > button { width: 100%; border-radius: 12px; font-weight: 600; transition: all .2s ease; }

.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
    height: 54px; border: 0; font-size: 16px; font-weight: 700; color: #fff;
    background: linear-gradient(90deg, #7c3aed 0%, #6366f1 60%, #3b82f6 100%);
    box-shadow: 0 12px 32px rgba(99, 102, 241, 0.40);
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
    transform: translateY(-2px); color: #fff; border: 0;
    filter: brightness(1.1);
    box-shadow: 0 16px 40px rgba(124, 58, 237, 0.55);
}
.stButton > button[kind="primary"] p, .stButton > button[data-testid="stBaseButton-primary"] p { color: #fff; font-weight: 700; }

.stButton > button[kind="secondary"], .stButton > button[data-testid="stBaseButton-secondary"] {
    min-height: 40px; font-size: 13.5px;
    background: var(--glass); color: #d6dbea;
    border: 1px solid var(--edge);
}
.stButton > button[kind="secondary"]:hover, .stButton > button[data-testid="stBaseButton-secondary"]:hover {
    border-color: var(--violet); color: #fff; background: rgba(139,92,246,.14);
}
.stButton > button:focus-visible { outline: 3px solid #c4b5fd; outline-offset: 2px; }

.stAlert { border-radius: 12px; }

/* ---------- Scanning state ---------- */
.scan {
    position: relative; overflow: hidden;
    margin-top: 1.1rem; padding: 1.2rem 1.4rem 1.3rem;
    border-radius: 18px;
    background: rgba(8, 14, 30, 0.8);
    border: 1px solid rgba(34, 211, 238, 0.4);
    box-shadow: 0 0 40px rgba(34, 211, 238, 0.12);
}
.scan-label { color: #67e8f9; font-weight: 600; font-size: 0.92rem; margin-bottom: 0.6rem; }
.scan-msg {
    color: #cbd5e1; font-size: 0.95rem; line-height: 1.55;
    white-space: pre-wrap; overflow-wrap: anywhere;
    max-height: 7.5rem; overflow: hidden;
}
.scan-beam {
    position: absolute; left: 0; right: 0; top: -70px; height: 70px;
    background: linear-gradient(180deg, transparent, rgba(34, 211, 238, 0.30));
    border-bottom: 2px solid #22d3ee;
    box-shadow: 0 6px 24px rgba(34, 211, 238, 0.6);
    animation: sweep 1.1s ease-in-out infinite;
}
@keyframes sweep { to { top: 100%; } }

/* ---------- Verdict card ---------- */
.verdict {
    --c: 255, 77, 109;
    margin-top: 1.1rem; padding: 1.6rem;
    border-radius: 24px;
    background: linear-gradient(180deg, rgba(var(--c), .15), rgba(var(--c), .04));
    border: 1px solid rgba(var(--c), .55);
    box-shadow: 0 24px 70px rgba(var(--c), .18);
    animation: rise .5s cubic-bezier(.2,.7,.2,1) both;
}
.verdict.safe { --c: 46, 230, 166; }
.v-head { display: flex; align-items: center; gap: 1.1rem; }
.v-icon {
    flex: none; width: 68px; height: 68px; border-radius: 20px;
    display: grid; place-items: center; font-size: 2.1rem;
    background: rgba(var(--c), .18); border: 1px solid rgba(var(--c), .55);
}
.v-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(1.6rem, 4vw, 2.1rem); font-weight: 700; letter-spacing: -0.01em;
    color: rgb(var(--c));
}
.v-text { color: #cbd5e1; font-size: 0.95rem; line-height: 1.6; margin-top: 2px; }

.meter { margin-top: 1.4rem; }
.m-head { display: flex; justify-content: space-between; color: #cbd5e1; font-size: 0.88rem; margin-bottom: 7px; }
.m-head strong { color: rgb(var(--c)); font-weight: 700; }
.m-track { height: 10px; border-radius: 999px; background: rgba(255,255,255,.10); overflow: hidden; }
.m-fill {
    height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, rgba(var(--c), .55), rgb(var(--c)));
    animation: fill 0.9s cubic-bezier(.2,.7,.2,1) both;
}
@keyframes fill { from { width: 0; } }

.tips { list-style: none; margin: 1.3rem 0 0; padding: 0; display: grid; gap: 8px; }
.tips li { color: #d6dbea; font-size: 0.92rem; padding-left: 1.4rem; position: relative; }
.tips li::before {
    content: ""; position: absolute; left: 0; top: 0.5em;
    width: 8px; height: 8px; border-radius: 50%; background: rgb(var(--c));
}
.stats { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 1.3rem; }
.chip {
    padding: 4px 12px; border-radius: 999px; font-size: 0.8rem; color: #cbd5e1;
    background: rgba(255,255,255,.06); border: 1px solid var(--edge);
}
@keyframes rise { from { opacity: 0; transform: translateY(18px); } to { opacity: 1; transform: translateY(0); } }

/* ---------- Footer ---------- */
.foot { text-align: center; color: #6b7490; font-size: 0.8rem; padding: 2.6rem 0 0.6rem; line-height: 1.8; }

@media (prefers-reduced-motion: reduce) {
    .scan-beam, .verdict, .m-fill { animation: none; }
    .stButton > button, .feat { transition: none; }
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# 4. NLTK RESOURCES
# ==========================================================

@st.cache_resource
def load_nltk_resources():

    # Required by nltk.word_tokenize()
    nltk.download("punkt_tab", quiet=True)

    # Required by stopword filtering
    nltk.download("stopwords", quiet=True)

    return set(stopwords.words("english"))


stop_words = load_nltk_resources()


# ==========================================================
# 5. LOAD MODEL + VECTORIZER
# ==========================================================

@st.cache_resource
def load_artifacts():

    with open(BASE_DIR / "vectorizer.pkl", "rb") as file:
        tfidf = pickle.load(file)

    with open(BASE_DIR / "model.pkl", "rb") as file:
        model = pickle.load(file)

    return tfidf, model


try:

    tfidf, model = load_artifacts()

except FileNotFoundError:

    st.error(
        "❌ Model files not found. "
        "Make sure model.pkl and vectorizer.pkl "
        "are present in the project directory."
    )

    st.stop()


# ==========================================================
# 6. TEXT PREPROCESSING
# ==========================================================

ps = PorterStemmer()


def transform_text(text):

    # Convert to lowercase
    text = text.lower()

    # Tokenization
    text = nltk.word_tokenize(text)

    # Keep alphanumeric words
    y = []

    for word in text:

        if word.isalnum():
            y.append(word)

    text = y[:]
    y.clear()

    # Remove stopwords
    for word in text:

        if word not in stop_words and word not in string.punctuation:
            y.append(word)

    text = y[:]
    y.clear()

    # Stemming
    for word in text:
        y.append(ps.stem(word))

    return " ".join(y)


# ==========================================================
# 7. UI HELPERS
# ==========================================================

def feature_card(icon, title, desc):
    return (
        f'<div class="feat"><div class="feat-icon">{icon}</div>'
        f'<div><div class="feat-title">{title}</div>'
        f'<div class="feat-desc">{desc}</div></div></div>'
    )


def scan_card(message):
    preview = html.escape(message.strip()[:260])
    return (
        '<div class="scan">'
        '<div class="scan-label">Scanning your message...</div>'
        f'<div class="scan-msg">{preview}</div>'
        '<div class="scan-beam"></div>'
        '</div>'
    )


def verdict_card(is_spam, confidence, message):
    if is_spam:
        css, icon, title = "spam", "🚨", "SPAM DETECTED"
        text = (
            "This message has been classified as spam. "
            "Exercise caution before clicking links "
            "or sharing personal information."
        )
        tips = [
            "Don't click links or open attachments in this message.",
            "Never share passwords, OTPs or card details with the sender.",
            "Delete it, or report it as spam.",
        ]
    else:
        css, icon, title = "safe", "✅", "NOT SPAM"
        text = (
            "This message has been classified as legitimate "
            "by the machine learning model."
        )
        tips = [
            "No classifier is perfect, so stay alert to unexpected links "
            "or requests for personal details.",
        ]

    meter = ""
    if confidence is not None:
        meter = (
            '<div class="meter">'
            f'<div class="m-head"><span>Model confidence</span><strong>{confidence:.1f}%</strong></div>'
            f'<div class="m-track"><div class="m-fill" style="width:{confidence:.1f}%"></div></div>'
            '</div>'
        )

    tips_html = "".join(f"<li>{t}</li>" for t in tips)
    words = len(message.split())
    chars = len(message)

    return (
        f'<div class="verdict {css}">'
        f'<div class="v-head"><div class="v-icon">{icon}</div>'
        f'<div><div class="v-title">{title}</div><div class="v-text">{text}</div></div></div>'
        f'{meter}'
        f'<ul class="tips">{tips_html}</ul>'
        f'<div class="stats"><span class="chip">{words} words</span>'
        f'<span class="chip">{chars} characters</span></div>'
        '</div>'
    )


def set_example(text):
    st.session_state["sms_input"] = text


# ==========================================================
# 8. HERO SECTION
# ==========================================================

st.html("""
<div class="hero">
<div class="hero-badge">🛡️</div>
<div class="hero-title">SpamShield AI</div>
<div class="hero-sub">Intelligent Message Detection Powered by Machine Learning</div>
</div>
""")


# ==========================================================
# 9. INFORMATION CARDS
# ==========================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.html(feature_card("🤖", "AI", "Machine Learning Powered"))

with col2:
    st.html(feature_card("⚡", "Fast", "Instant Message Analysis"))

with col3:
    st.html(feature_card("🛡️", "Secure", "Spam & Ham Classification"))

st.write("")
st.write("")


# ==========================================================
# 10. MESSAGE INPUT SECTION
# ==========================================================

st.html("""
<div>
<div class="sec-title">🔍 Analyze Your Message</div>
<div class="sec-sub">Enter an SMS or email message below. Our machine learning model will determine whether it is Spam or Not Spam.</div>
</div>
""")

input_sms = st.text_area(
    "Message",
    key="sms_input",
    placeholder=(
        "Example: Congratulations! You've won a free iPhone. "
        "Click here to claim your prize..."
    ),
    height=160,
    label_visibility="collapsed"
)

st.html('<div class="try-label">No message handy? Try an example:</div>')

EXAMPLES = [
    ("🎁 Prize message",
     "Congratulations! You've won a free iPhone. Click here to claim your prize before it expires: http://bit.ly/claim-now"),
    ("🏦 Account alert",
     "URGENT: Your account has been suspended. Verify your details now to avoid permanent closure."),
    ("🍕 Lunch plan",
     "Hey, are we still meeting for lunch at 1? Let me know if you want me to grab a table."),
]

ex_cols = st.columns(3)
for col, (label, sample) in zip(ex_cols, EXAMPLES):
    with col:
        st.button(label, key=f"ex_{label}", on_click=set_example, args=(sample,), type="secondary")

st.write("")


# ==========================================================
# 11. PREDICTION
# ==========================================================

if st.button("🔎  Analyze Message", type="primary"):

    # ------------------------------------------------------
    # Empty input validation
    # ------------------------------------------------------

    if not input_sms.strip():

        st.warning(
            "Please enter a message before analyzing."
        )

    else:

        scan_slot = st.empty()
        with scan_slot.container():
            st.html(scan_card(input_sms))

        started = time.time()

        # 1. Preprocess
        transformed_sms = transform_text(input_sms)

        # 2. Vectorize
        vector_input = tfidf.transform(
            [transformed_sms]
        )

        # 3. Predict
        result = model.predict(vector_input)[0]

        # 4. Confidence (only shown if the model supports probabilities)
        confidence = None
        try:
            probabilities = model.predict_proba(vector_input)[0]
            confidence = float(probabilities[list(model.classes_).index(result)]) * 100
        except Exception:
            confidence = None

        # Let the scan animation play for a moment
        remaining = SCAN_SECONDS - (time.time() - started)
        if remaining > 0:
            time.sleep(remaining)

        scan_slot.empty()

        st.html(verdict_card(result == 1, confidence, input_sms))


# ==========================================================
# 12. FOOTER
# ==========================================================

st.html("""
<div class="foot">
<div>SPAMSHIELD AI · Built with Python & Streamlit</div>
<div>Powered by Natural Language Processing & Machine Learning</div>
</div>
""")