"""
SentiScan — a SaaS-style sentiment analysis web app.

Run:  streamlit run app.py
Uses the actual trained BiLSTM + GloVe model in ./artifacts (no mock logic).
"""
import os
import sys
import math

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ["ART_DIR"] = os.path.join(ROOT, "artifacts")

import streamlit as st
from predict import SentimentPredictor

st.set_page_config(page_title="SentiScan — Sentiment Analysis",
                   page_icon="\u25D0", layout="centered")

# ---- palette ----
BRAND = "#4F46E5"; INK = "#0F172A"; MUTED = "#64748B"
POS = "#059669"; NEG = "#E11D48"; AMBER = "#F59E0B"

# ---------------------------------------------------------------- styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

#MainMenu, footer, header {visibility: hidden;}
.stApp {background: #F8FAFC;}
.block-container {max-width: 760px; padding-top: 1.2rem; padding-bottom: 3rem;}
html, body, [class*="css"] {font-family: 'Inter', sans-serif; color: #0F172A;}

/* nav */
.nav {display:flex; align-items:center; justify-content:space-between; margin-bottom:2.6rem;}
.brand {display:flex; align-items:center; gap:.55rem; font-family:'Space Grotesk';
        font-weight:700; font-size:1.15rem; color:#0F172A; letter-spacing:-.01em;}
.brand .dot {width:12px; height:12px; border-radius:50%;
        background:conic-gradient(from 180deg,#E11D48,#F59E0B,#059669);}
.nav .tag {color:#64748B; font-size:.85rem; font-weight:500;}

/* hero */
.eyebrow {display:inline-block; background:#EEF2FF; color:#4F46E5; font-weight:600;
          font-size:.78rem; letter-spacing:.02em; padding:.34rem .8rem; border-radius:999px;
          margin-bottom:1.1rem;}
.hero-h {font-family:'Space Grotesk'; font-weight:700; font-size:2.9rem; line-height:1.05;
         letter-spacing:-.03em; margin:0 0 .8rem 0;}
.hero-h .grad {background:linear-gradient(90deg,#4F46E5,#7C3AED);
         -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent;}
.hero-p {color:#475569; font-size:1.12rem; line-height:1.55; max-width:34rem; margin-bottom:1.4rem;}
.stats {display:flex; gap:2.2rem; margin:.2rem 0 2.2rem 0;}
.stat b {font-family:'Space Grotesk'; font-size:1.35rem; color:#0F172A; display:block; line-height:1;}
.stat span {color:#64748B; font-size:.82rem;}

/* demo card */
.card {background:#FFFFFF; border:1px solid #E2E8F0; border-radius:20px;
       padding:1.6rem 1.6rem 1.8rem; box-shadow:0 10px 30px rgba(15,23,42,.05);}
.card-label {font-weight:600; font-size:.9rem; color:#0F172A; margin-bottom:.1rem;}
.card-hint {color:#94A3B8; font-size:.8rem; margin-bottom:.7rem;}

/* text area */
.stTextArea textarea {font-family:'Inter'; font-size:1.02rem; border-radius:14px;
    border:1px solid #E2E8F0; padding:.9rem 1rem; background:#FCFCFD; min-height:120px;}
.stTextArea textarea:focus {border-color:#4F46E5; box-shadow:0 0 0 3px rgba(79,70,229,.12);}
.stTextArea label {display:none;}

/* buttons: chips (secondary) + primary */
.stButton > button {font-family:'Inter'; font-weight:500; font-size:.82rem;
    border-radius:999px; border:1px solid #E2E8F0; background:#F8FAFC; color:#475569;
    padding:.34rem .85rem; transition:all .15s;}
.stButton > button:hover {border-color:#C7D2FE; background:#EEF2FF; color:#4F46E5;}
.stButton > button[kind="primary"] {background:#4F46E5; color:#fff; border:none;
    font-size:1rem; font-weight:600; padding:.7rem 1.6rem; width:100%;
    box-shadow:0 6px 16px rgba(79,70,229,.28);}
.stButton > button[kind="primary"]:hover {background:#4338CA; color:#fff;}

/* result */
.result {display:flex; align-items:center; gap:1.4rem; margin-top:1.4rem;
    border-radius:16px; padding:1.3rem 1.5rem; animation:fade .4s ease;}
.result .emoji {font-size:3.2rem; line-height:1;}
.result .verdict {font-family:'Space Grotesk'; font-weight:700; font-size:1.5rem; letter-spacing:-.01em;}
.result .sub {color:#64748B; font-size:.9rem; margin-top:.15rem;}
@keyframes fade {from{opacity:0; transform:translateY(6px);} to{opacity:1;}}

/* how it works */
.how {display:flex; gap:1rem; margin-top:2.8rem;}
.step {flex:1; background:#fff; border:1px solid #E2E8F0; border-radius:14px; padding:1.1rem;}
.step .n {font-family:'Space Grotesk'; font-weight:700; color:#4F46E5; font-size:.9rem;}
.step h4 {margin:.3rem 0 .25rem; font-size:.98rem; color:#0F172A;}
.step p {margin:0; color:#64748B; font-size:.84rem; line-height:1.45;}
.foot {text-align:center; color:#94A3B8; font-size:.8rem; margin-top:2.6rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return SentimentPredictor(run_name="glove")

predictor = load_model()

# ---------------------------------------------------------------- state
if "review_text" not in st.session_state:
    st.session_state.review_text = ""
if "result" not in st.session_state:
    st.session_state.result = None

def use_example(t):
    st.session_state.review_text = t
    st.session_state.result = None

def clear_result():
    st.session_state.result = None

# ---------------------------------------------------------------- gauge
def gauge_svg(prob_pos):
    """Semicircular needle gauge. prob_pos 0..1: left=negative, right=positive."""
    cx, cy, r, L = 130, 120, 92, 74
    theta = math.radians(180 * (1 - prob_pos))          # 0->right, pi->left
    nx = cx + L * math.cos(theta)
    ny = cy - L * math.sin(theta)
    return f"""
    <svg width="260" height="150" viewBox="0 0 260 150" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="senti" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="{NEG}"/>
          <stop offset="50%" stop-color="{AMBER}"/>
          <stop offset="100%" stop-color="{POS}"/>
        </linearGradient>
      </defs>
      <path d="M {cx-r},{cy} A {r},{r} 0 0 1 {cx+r},{cy}"
            fill="none" stroke="url(#senti)" stroke-width="16" stroke-linecap="round"/>
      <text x="{cx-r}" y="{cy+22}" fill="{MUTED}" font-size="11"
            font-family="Inter" text-anchor="start">Negative</text>
      <text x="{cx+r}" y="{cy+22}" fill="{MUTED}" font-size="11"
            font-family="Inter" text-anchor="end">Positive</text>
      <line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}"
            stroke="{INK}" stroke-width="4" stroke-linecap="round"/>
      <circle cx="{cx}" cy="{cy}" r="7" fill="{INK}"/>
    </svg>"""

# ---------------------------------------------------------------- nav + hero
st.markdown("""
<div class="nav">
  <div class="brand"><span class="dot"></span>SentiScan</div>
  <div class="tag">AI review sentiment, in one click</div>
</div>
<div class="eyebrow">Sentiment analysis &nbsp;·&nbsp; powered by a neural network</div>
<div class="hero-h">Know how customers<br><span class="grad">really feel.</span></div>
<div class="hero-p">Paste any product review and SentiScan reads the words and tells you
whether it's positive or negative — with a confidence gauge so you know how sure it is.</div>
<div class="stats">
  <div class="stat"><b>8,000</b><span>reviews learned from</span></div>
  <div class="stat"><b>~74%</b><span>accuracy on unseen reviews</span></div>
  <div class="stat"><b>Instant</b><span>no sign-up, no wait</span></div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- demo card
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="card-label">Try it now</div>'
            '<div class="card-hint">Type a review, or tap an example to autofill.</div>',
            unsafe_allow_html=True)

examples = [
    ("\U0001F44D Clear praise", "This is the best purchase I've made all year. Works perfectly and feels premium."),
    ("\U0001F44E Clear complaint", "Broke after two days. Cheap materials and it stopped working completely."),
    ("\U0001F914 Tricky one", "The sound is poor and the microphone vibrates needlessly."),
    ("\u2696\uFE0F Mixed", "Great product overall, but the shipping was slow and the box arrived dented."),
]
cols = st.columns(len(examples))
for col, (label, text) in zip(cols, examples):
    col.button(label, key="ex_" + label, on_click=use_example, args=(text,))

st.text_area("Review", key="review_text", on_change=clear_result,
             placeholder="e.g. The build quality is excellent and it works exactly as described...")

if st.button("Analyse sentiment", type="primary"):
    txt = st.session_state.review_text.strip()
    st.session_state.result = predictor.predict(txt) if txt else "empty"

r = st.session_state.result
if r == "empty":
    st.markdown('<div class="result" style="background:#FFF7ED;color:#9A3412;">'
                '<div class="emoji">\u270D\uFE0F</div><div><div class="verdict" '
                'style="font-size:1.15rem;">Type a review first</div>'
                '<div class="sub">Enter some text above, then tap Analyse.</div></div></div>',
                unsafe_allow_html=True)
elif r:
    conf = r["confidence"]; is_pos = r["label"] == 1
    if conf < 0.60:                       # honest "unsure" band
        emoji = "\U0001F610"              # neutral face
        verdict = "Leaning " + ("positive" if is_pos else "negative")
        sub = f"But only {conf*100:.0f}% sure — this one's close to the line."
        col = AMBER; bg = "#FFFBEB"
    else:
        emoji = "\U0001F604" if is_pos else "\U0001F61E"
        verdict = "Positive review" if is_pos else "Negative review"
        sub = f"{conf*100:.0f}% confident"
        col = POS if is_pos else NEG
        bg = "#ECFDF5" if is_pos else "#FFF1F2"
    left, right = st.columns([1, 1.15])
    with left:
        st.markdown(f'<div class="result" style="background:{bg};">'
                    f'<div class="emoji">{emoji}</div>'
                    f'<div><div class="verdict" style="color:{col};">{verdict}</div>'
                    f'<div class="sub">{sub}</div></div></div>', unsafe_allow_html=True)
    with right:
        st.markdown(f'<div style="text-align:center;margin-top:1.1rem;">'
                    f'{gauge_svg(r["prob_positive"])}</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- how it works
st.markdown("""
<div class="how">
  <div class="step"><div class="n">01</div><h4>Paste a review</h4>
    <p>Any product review, tweet, or comment — just the words, no ratings needed.</p></div>
  <div class="step"><div class="n">02</div><h4>The model reads it</h4>
    <p>A neural network trained on thousands of reviews weighs every word in context.</p></div>
  <div class="step"><div class="n">03</div><h4>Get a verdict</h4>
    <p>Positive or negative, plus a gauge showing exactly how confident the model is.</p></div>
</div>
<div class="foot">Built with a BiLSTM + GloVe model · trained on Amazon product reviews ·
a student data-science project</div>
""", unsafe_allow_html=True)
