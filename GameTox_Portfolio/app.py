"""Mobile GameTox scanner. Only fitted models are cached, never player chat."""
from csv import DictReader
from html import escape
from pathlib import Path

import streamlit as st

from src.predict import classify, load_model
from src.spelling import recover_spelling

ROOT = Path(__file__).resolve().parent
DETAILS = {
    "Dual normalization": "Extra Trees reads both the original and normalized character patterns.",
    "Balanced": "Extra Trees gives extra weight to less frequent classes during training.",
    "Lightweight": "Logistic regression uses character patterns for a small, fast model.",
}
st.set_page_config(page_title="GameTox · Chat scanner", page_icon="🎮", layout="centered")


@st.cache_resource
def cached_model(name):
    return load_model(name)


def choose_example(text):
    st.session_state.message = text
    st.session_state.try_example = True


def show_result(row, mode):
    toxic = bool(row["toxic"])
    label = "TOXIC" if toxic else "NON-TOXIC"
    tone = "alert" if toxic else "clear"
    if row["decision_source"] == "rule":
        detail = "The n@@b rule flagged this spelling for review."
    elif row["spelling_changed"]:
        # The text is player-controlled. Render it only as escaped plain text.
        detail = f'Read as <bdi class="reading">{escape(row["model_input"])}</bdi>'
    else:
        detail = "Review the conversation for context." if toxic else "No toxicity detected in this message."
    st.markdown(
        f'<div class="verdict {tone}" role="status">'
        f'<div class="verdict-title">{label}</div>'
        f'<div class="detail">{detail}</div>'
        f'<div class="source">{escape(mode)} · Human review only</div></div>',
        unsafe_allow_html=True,
    )


st.markdown((ROOT / "assets" / "scanner.html").read_text(encoding="utf-8"), unsafe_allow_html=True)
message = st.text_area("Player message", key="message", height=103, max_chars=1000,
                       placeholder="Paste a message or try an example below")
with st.container(horizontal=True, key="examples", vertical_alignment="center"):
    for example in ("12fc3k", "n@@b", "gg 3v3"):
        st.button(example, on_click=choose_example, args=(example,))

mode = st.selectbox("Select model", list(DETAILS), key="model")
scan = st.button("SCAN MESSAGE", type="primary", width="stretch")
example_selected = st.session_state.pop("try_example", False)
# Switching models rechecks the last submitted message. Edits clear stale results.
if st.session_state.get("scanned") != message:
    st.session_state.pop("scanned", None)
if scan or example_selected or "scanned" in st.session_state:
    if not recover_spelling(message):
        st.warning("Enter a player message first.")
    else:
        try:
            with st.spinner("Scanning…"):
                result, _ = classify(cached_model(mode), [message])
            st.session_state.scanned = message
            show_result(result.iloc[0], mode)
        except (OSError, ValueError, ImportError):
            st.error("This model could not scan your message. Try another model.")

with st.expander("Model details"):
    st.write(DETAILS[mode])
    st.write("The scanner checks disguised spellings first. The model then predicts one of "
             "three classes. Classes 1 and 2 both count as toxic. A separate fallback "
             "rule covers the n@@b spelling.")
    with (ROOT / "results" / "spelling.csv").open(encoding="utf-8") as stream:
        score = next(r for r in DictReader(stream) if r["model"] == mode
                     and r["split"] == "validation" and r["variant"] == "original"
                     and r["version"] == "recovery")
    st.markdown(f'**{float(score["accuracy"]):.1%}** binary accuracy · '
                f'**{float(score["recall"]):.1%}** toxic recall on {score["n"]} validation messages.')
    st.caption("Development results only. Slang, jokes and usernames can be misread.")
    st.markdown("[See the evaluation on GitHub](https://github.com/sowgandh2007/GameTox#evaluation)")
