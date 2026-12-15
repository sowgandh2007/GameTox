"""GameTox: mobile-first chat moderation demo."""
import streamlit as st
from src.predict import MODES, load_model, classify

st.set_page_config(page_title="GameTox", page_icon="🎮", layout="centered")
st.markdown("""
<style>
.stApp {background:#10151c;color:#e2e8f0;}
[data-testid="stHeader"] {background:#10151c;}
.block-container {max-width:640px;padding:2.8rem 1rem 2rem;}
.arcade {background:#17232b;border:2px solid #8ff0a4;
box-shadow:4px 4px #354a4c;padding:1rem;margin-bottom:1rem;}
.arcade h1 {font-family:monospace;color:#8ff0a4;
font-size:clamp(1.8rem,8vw,2.8rem);letter-spacing:.08em;margin:0;}
.arcade p {font-family:monospace;color:#b4c8cf;font-size:.85rem;margin:0;}
.stButton button,.stFormSubmitButton button {min-height:48px;
font-family:monospace;border:2px solid #8ff0a4;}
[data-testid="stTextArea"] textarea {font-size:16px;}
@media(max-width:600px){.block-container{padding:2.5rem .85rem 1.5rem;}}
</style>
<div class="arcade"><p>ARCADE CONTROL / 199X</p><h1>GAMETOX</h1>
<p>GAMING CHAT TOXICITY DETECTOR</p></div>
""", unsafe_allow_html=True)

DETAILS = {
    "Binary Extra Trees": "Extra Trees trained directly on toxic/non-toxic labels, with improved normalization.",
    "Binary + feedback": "Binary Extra Trees with improved normalization and 48 manually labelled feedback examples. Optimized for exploratory moderation testing.",
    "Standard": "Extra Trees with character-level TF-IDF and Chi-square feature selection.",
    "Lightweight": "Logistic Regression designed for fast, lightweight text classification.",
    "Robust augmentation": "Extra Trees trained with additional spelling-distorted messages.",
    "Dual normalization": "Extra Trees combining original and normalized character-level TF-IDF features.",
    "Balanced": "Extra Trees with balanced class weights.",
    "Feedback trained": "Experimental model retrained with additional manually labelled examples.",
}

@st.cache_resource
def cached_model(name):
    return load_model(name)

mode = st.selectbox("Select model", list(MODES),
                    index=list(MODES).index("Binary + feedback") if "Binary + feedback" in MODES else 0)
with st.container(border=True):
    st.markdown("**Model details**")
    st.write(DETAILS.get(mode, "Experimental text classification model."))
    if mode == "Binary + feedback":
        st.caption("Binary development accuracy: 89.23% validation · 89.95% external")
    elif mode == "Binary Extra Trees":
        st.caption("Binary development accuracy: 90.06% validation · 91.77% external")
    elif mode == "Dual normalization":
        st.caption("Development validation accuracy: 79.01% · Three-class macro F1: 0.7239")
    elif mode == "Standard":
        st.caption("Development validation accuracy: 77.90%")
    elif mode == "Lightweight":
        st.caption("Development validation accuracy: 74.59%")
    st.caption("Results from development data, not guaranteed real-world accuracy.")

with st.form("scan"):
    message = st.text_area("Player message", placeholder="Type a gaming chat message...",
                           max_chars=1000, height=130)
    run = st.form_submit_button("SCAN MESSAGE", use_container_width=True, type="primary")

if run:
    if not message.strip():
        st.warning("Enter a message first.")
    else:
        try:
            with st.spinner("Loading model (first use may involve training)..."):
                model = cached_model(mode)
            result, elapsed = classify(model, [message])
            row = result.iloc[0]
            predicted = int(row["class"])
            if predicted == 0:
                st.success("NON-TOXIC")
            else:
                st.error("TOXIC — review recommended")
            st.caption(f"Model: {mode} · Inference: {elapsed:.2f} ms")
        except Exception as exc:
            st.error("Unable to classify the message. Check that the model files are available.")
            st.code(str(exc))

st.caption("Experimental ML learning project · Binary toxicity detection · Original models group classes 1 and 2 as toxic · Human review only")
