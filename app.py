
import streamlit as st
import pickle
import string
import nltk
from pathlib import Path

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


# ==========================================================
# 2. PROJECT PATH
# ==========================================================

BASE_DIR = Path(__file__).parent


# ==========================================================
# 3. CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

/* ======================================================
   MAIN APPLICATION
====================================================== */

.stApp {
    background:
        radial-gradient(
            circle at top left,
            rgba(124, 58, 237, 0.10),
            transparent 35%
        ),
        linear-gradient(
            135deg,
            #0b1020 0%,
            #111827 55%,
            #17142b 100%
        );

    color: #f8fafc;
}


/* Remove default Streamlit header */

header[data-testid="stHeader"] {
    background: transparent;
}


/* Main container */

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}


/* ======================================================
   TEXT AREA
====================================================== */

.stTextArea textarea {

    background-color: #171f32 !important;

    color: #f8fafc !important;

    border: 1px solid #374151 !important;

    border-radius: 14px !important;

    font-size: 15px !important;

    padding: 15px !important;

    transition: all 0.2s ease;
}


.stTextArea textarea:focus {

    border-color: #8b5cf6 !important;

    box-shadow:
        0 0 0 1px #8b5cf6,
        0 0 20px rgba(139, 92, 246, 0.15) !important;
}


/* ======================================================
   ANALYZE BUTTON
====================================================== */

.stButton > button {

    width: 100%;

    height: 52px;

    border-radius: 12px;

    border: 0;

    background:
        linear-gradient(
            90deg,
            #7c3aed,
            #4f46e5
        );

    color: white;

    font-size: 16px;

    font-weight: 700;

    transition: all 0.25s ease;
}


.stButton > button:hover {

    background:
        linear-gradient(
            90deg,
            #6d28d9,
            #4338ca
        );

    transform: translateY(-2px);

    box-shadow:
        0 10px 30px rgba(124, 58, 237, 0.35);

    color: white;
}


/* ======================================================
   WARNING
====================================================== */

.stAlert {
    border-radius: 12px;
}


/* ======================================================
   HIDE STREAMLIT FOOTER
====================================================== */

footer {
    visibility: hidden;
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
# 7. HERO SECTION
# ==========================================================

st.html("""
<div style="
    text-align:center;
    padding:35px 20px 25px 20px;
">

    <div style="
        font-size:55px;
        margin-bottom:10px;
    ">
        🛡️
    </div>

    <div style="
        font-size:42px;
        font-weight:800;
        letter-spacing:-1.5px;

        background:
            linear-gradient(
                90deg,
                #ffffff,
                #a78bfa,
                #60a5fa
            );

        -webkit-background-clip:text;
        -webkit-text-fill-color:transparent;

        margin-bottom:10px;
    ">
        SpamShield AI
    </div>

    <div style="
        color:#9ca3af;
        font-size:16px;
    ">
        Intelligent Message Detection Powered by Machine Learning
    </div>

</div>
""")


# ==========================================================
# 8. INFORMATION CARDS
# ==========================================================

col1, col2, col3 = st.columns(3)


with col1:

    st.html("""
    <div style="
        background:rgba(255,255,255,0.045);
        border:1px solid rgba(255,255,255,0.09);
        border-radius:16px;
        padding:22px 15px;
        text-align:center;
        min-height:105px;
    ">

        <div style="
            font-size:25px;
            font-weight:800;
            color:#a78bfa;
        ">
            🤖 AI
        </div>

        <div style="
            color:#9ca3af;
            font-size:13px;
            margin-top:5px;
        ">
            Machine Learning Powered
        </div>

    </div>
    """)


with col2:

    st.html("""
    <div style="
        background:rgba(255,255,255,0.045);
        border:1px solid rgba(255,255,255,0.09);
        border-radius:16px;
        padding:22px 15px;
        text-align:center;
        min-height:105px;
    ">

        <div style="
            font-size:25px;
            font-weight:800;
            color:#a78bfa;
        ">
            ⚡ Fast
        </div>

        <div style="
            color:#9ca3af;
            font-size:13px;
            margin-top:5px;
        ">
            Instant Message Analysis
        </div>

    </div>
    """)


with col3:

    st.html("""
    <div style="
        background:rgba(255,255,255,0.045);
        border:1px solid rgba(255,255,255,0.09);
        border-radius:16px;
        padding:22px 15px;
        text-align:center;
        min-height:105px;
    ">

        <div style="
            font-size:25px;
            font-weight:800;
            color:#a78bfa;
        ">
            🛡️ Secure
        </div>

        <div style="
            color:#9ca3af;
            font-size:13px;
            margin-top:5px;
        ">
            Spam & Ham Classification
        </div>

    </div>
    """)


st.write("")
st.write("")


# ==========================================================
# 9. MESSAGE INPUT SECTION
# ==========================================================

st.html("""
<div style="
    margin-bottom:8px;
">

    <div style="
        font-size:21px;
        font-weight:700;
        color:#f8fafc;
    ">
        🔍 Analyze Your Message
    </div>

    <div style="
        color:#9ca3af;
        font-size:14px;
        margin-top:8px;
        margin-bottom:18px;
    ">
        Enter an SMS or email message below.
        Our machine learning model will determine
        whether it is Spam or Not Spam.
    </div>

</div>
""")


# ==========================================================
# 10. MESSAGE INPUT
# ==========================================================

input_sms = st.text_area(
    "Message",
    placeholder=(
        "Example: Congratulations! You've won a free iPhone. "
        "Click here to claim your prize..."
    ),
    height=160,
    label_visibility="collapsed"
)


# ==========================================================
# 11. PREDICTION
# ==========================================================

if st.button("🔎  Analyze Message"):

    # ------------------------------------------------------
    # Empty input validation
    # ------------------------------------------------------

    if not input_sms.strip():

        st.warning(
            "Please enter a message before analyzing."
        )

    else:

        with st.spinner("🤖 AI is analyzing your message..."):

            # 1. Preprocess
            transformed_sms = transform_text(input_sms)

            # 2. Vectorize
            vector_input = tfidf.transform(
                [transformed_sms]
            )

            # 3. Predict
            result = model.predict(vector_input)[0]


        st.write("")


        # ==================================================
        # SPAM
        # ==================================================

        if result == 1:

            st.html("""
            <div style="
                background:rgba(239,68,68,0.10);
                border:1px solid rgba(239,68,68,0.45);
                border-radius:16px;
                padding:28px 20px;
                text-align:center;
                margin-top:15px;
            ">

                <div style="
                    font-size:48px;
                ">
                    🚨
                </div>

                <div style="
                    font-size:27px;
                    font-weight:800;
                    color:#f87171;
                    margin:8px 0;
                ">
                    SPAM DETECTED
                </div>

                <div style="
                    color:#cbd5e1;
                    font-size:14px;
                    line-height:1.6;
                ">
                    This message has been classified as spam.
                    Exercise caution before clicking links
                    or sharing personal information.
                </div>

            </div>
            """)


        # ==================================================
        # NOT SPAM
        # ==================================================

        else:

            st.html("""
            <div style="
                background:rgba(34,197,94,0.10);
                border:1px solid rgba(34,197,94,0.45);
                border-radius:16px;
                padding:28px 20px;
                text-align:center;
                margin-top:15px;
            ">

                <div style="
                    font-size:48px;
                ">
                    ✅
                </div>

                <div style="
                    font-size:27px;
                    font-weight:800;
                    color:#4ade80;
                    margin:8px 0;
                ">
                    NOT SPAM
                </div>

                <div style="
                    color:#cbd5e1;
                    font-size:14px;
                    line-height:1.6;
                ">
                    This message has been classified as legitimate
                    by the machine learning model.
                </div>

            </div>
            """)


# ==========================================================
# 12. FOOTER
# ==========================================================

st.html("""
<div style="
    text-align:center;
    color:#6b7280;
    font-size:12px;
    padding:35px 0 10px 0;
">

    <div>
        SPAMSHIELD AI · Built with Python & Streamlit
    </div>

    <div style="
        margin-top:8px;
    ">
        Powered by Natural Language Processing
        & Machine Learning
    </div>

</div>
""")

