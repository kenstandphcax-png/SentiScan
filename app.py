"""
SentiScan — a premium, single-page Streamlit app that works as a live demo AND
as a scrollable presentation. It runs the real trained BiLSTM + GloVe model.

Run:  streamlit run app.py     (or: python3 -m streamlit run app.py)

All performance numbers shown here are the project's real measured results.
"""
import os
import sys
import math

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ["ART_DIR"] = os.path.join(ROOT, "artifacts")

import streamlit as st
from predict import SentimentPredictor

st.set_page_config(page_title="SentiScan", page_icon="\u25D0", layout="wide")

# ---------- palette ----------
BG = "#0A0E1A"; INK = "#FFFFFF"; SUB = "#FFFFFF"; FAINT = "#FFFFFF"
INDIGO = "#6366F1"; VIOLET = "#8B5CF6"; CYAN = "#22D3EE"
POS = "#34D399"; NEG = "#FB7185"; AMBER = "#FBBF24"
GRAD = "linear-gradient(120deg,#6366F1,#8B5CF6 52%,#22D3EE)"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
#MainMenu, footer, header {{visibility:hidden;}}
.stApp {{background:{BG};}}
html {{scroll-behavior:smooth;}}
html, body, [class*="css"] {{font-family:'Inter',sans-serif; color:{INK};}}
.block-container {{max-width:1080px; padding-top:1rem; padding-bottom:3rem;}}
a {{color:{CYAN}; text-decoration:none;}}
.nav {{display:flex; align-items:center; justify-content:space-between;
  padding:10px 0 26px; border-bottom:1px solid rgba(255,255,255,.06); margin-bottom:34px;}}
.brand {{display:flex; align-items:center; gap:10px; font-weight:800; font-size:19px;}}
.brand .dot {{width:22px;height:22px;border-radius:7px;background:{GRAD};
  display:inline-flex;align-items:center;justify-content:center;box-shadow:0 4px 14px rgba(99,102,241,.5);}}
.navlinks a {{color:{SUB}; font-size:14px; font-weight:500; margin-left:22px;}}
.navlinks a:hover {{color:{INK};}}
.eyebrow {{display:inline-block;background:rgba(99,102,241,.10);border:1px solid rgba(255,255,255,.08);
  color:#B8BEF0;font-size:12.5px;font-weight:600;padding:6px 13px;border-radius:999px;margin-bottom:16px;}}
.h1 {{font-size:clamp(32px,4.6vw,52px);font-weight:800;line-height:1.05;letter-spacing:-.03em;margin:0 0 14px;}}
.grad {{background:{GRAD};-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;}}
.lead {{color:{SUB};font-size:18px;line-height:1.6;max-width:34rem;}}
.sec-eyebrow {{color:{VIOLET};font-weight:700;font-size:12.5px;letter-spacing:.08em;text-transform:uppercase;}}
.h2 {{font-size:clamp(24px,3.2vw,34px);font-weight:800;letter-spacing:-.02em;margin:6px 0 6px;}}
.sub {{color:{SUB};font-size:16px;line-height:1.6;}}
.card {{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:16px;
  padding:20px;height:100%;}}
.card h4 {{margin:12px 0 6px;font-size:17px;font-weight:700;}}
.card p {{margin:0;color:{SUB};font-size:14.5px;line-height:1.6;}}
.badge {{width:40px;height:40px;border-radius:11px;background:rgba(99,102,241,.12);
  border:1px solid rgba(255,255,255,.08);display:inline-flex;align-items:center;justify-content:center;font-size:19px;}}
.stat b {{font-size:30px;font-weight:800;letter-spacing:-.02em;display:block;line-height:1;}}
.stat span {{color:{SUB};font-size:13px;}}
.divider {{height:1px;background:rgba(255,255,255,.06);margin:44px 0;}}
section[data-testid="stSidebar"] {{display:none;}}
.stTextArea label {{display:none;}}
div[data-baseweb="base-input"], div[data-baseweb="textarea"] {{
  background-color:#0E1428 !important; border-radius:13px !important;}}
.stTextArea textarea {{background-color:#0E1428 !important; color:{INK} !important;
  -webkit-text-fill-color:{INK} !important; border:1px solid rgba(255,255,255,.14) !important;
  border-radius:13px !important; font-size:16px !important; font-family:'Inter' !important;
  padding:12px 14px !important; caret-color:{CYAN};}}
.stTextArea textarea::placeholder {{color:{FAINT} !important; -webkit-text-fill-color:{FAINT} !important;}}
.stTextArea textarea:focus {{border-color:{INDIGO} !important; box-shadow:0 0 0 3px rgba(99,102,241,.22) !important;}}
button:focus-visible, textarea:focus-visible, a:focus-visible {{outline:2px solid {CYAN}; outline-offset:2px;}}
div[data-testid="stVerticalBlockBorderWrapper"] {{background:rgba(12,16,36,.6);
  border:1px solid rgba(255,255,255,.14) !important;border-radius:20px;}}
.stButton > button {{font-family:'Inter';font-weight:500;font-size:13px;border-radius:999px;
  border:1px solid rgba(255,255,255,.10);background:rgba(255,255,255,.03);color:{SUB};padding:6px 14px;}}
.stButton > button:hover {{border-color:{INDIGO};color:{INK};background:rgba(99,102,241,.10);}}
.stButton > button[kind="primary"] {{background:{GRAD};color:#fff;border:none;font-size:16px;
  font-weight:600;padding:12px;box-shadow:0 10px 26px rgba(99,102,241,.32);}}
.stButton > button[kind="primary"]:hover {{opacity:.94;color:#fff;}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return SentimentPredictor(run_name="glove")

predictor = load_model()

DEFAULT = "I absolutely love this product. The quality is excellent and delivery was much faster than expected."
ss = st.session_state
if "review_text" not in ss:
    ss.review_text = DEFAULT
if "result" not in ss:
    ss.result = None

def analyze():
    txt = ss.review_text.strip()
    ss.result = predictor.predict(txt) if txt else "empty"

def use_example(t):
    ss.review_text = t
    ss.result = predictor.predict(t)


def gauge_svg(prob):
    cx, cy, r, L = 130, 120, 92, 74
    th = math.radians(180 * (1 - prob))
    nx = cx + L * math.cos(th); ny = cy - L * math.sin(th)
    return f"""<svg width="240" height="140" viewBox="0 0 260 150" xmlns="http://www.w3.org/2000/svg">
    <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="{NEG}"/><stop offset="50%" stop-color="{AMBER}"/>
    <stop offset="100%" stop-color="{POS}"/></linearGradient></defs>
    <path d="M {cx-r},{cy} A {r},{r} 0 0 1 {cx+r},{cy}" fill="none" stroke="url(#g)" stroke-width="16" stroke-linecap="round"/>
    <text x="{cx-r}" y="{cy+22}" fill="{FAINT}" font-size="11" font-family="Inter">Negative</text>
    <text x="{cx+r}" y="{cy+22}" fill="{FAINT}" font-size="11" font-family="Inter" text-anchor="end">Positive</text>
    <line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="{INK}" stroke-width="4" stroke-linecap="round"/>
    <circle cx="{cx}" cy="{cy}" r="7" fill="{INK}"/></svg>"""


# ===================== NAV =====================
st.markdown(f"""
<div class="nav">
  <div class="brand"><span class="dot">\u25D0</span> SentiScan</div>
  <div class="navlinks">
    <a href="#analyzer">Analyzer</a><a href="#how">How it works</a>
    <a href="#performance">Performance</a><a href="#about">About</a>
  </div>
</div>
<div id="analyzer"></div>
""", unsafe_allow_html=True)

# ===================== HERO + ANALYZER =====================
left, right = st.columns([1, 1.05], gap="large")
with left:
    st.markdown(f"""
    <div class="eyebrow">Machine learning sentiment analysis</div>
    <div class="h1">Turn customer reviews into <span class="grad">instant insight.</span></div>
    <div class="lead">SentiScan reads a customer review and tells you whether the sentiment
    is positive or negative, with a confidence score. Type a review and see the signal
    hidden inside the words.</div>
    """, unsafe_allow_html=True)

with right:
    with st.container(border=True):
        st.markdown(f"<div style='font-weight:600;font-size:15px;margin-bottom:2px'>"
                    f"\u2728 Analyze a review</div>"
                    f"<div style='color:{FAINT};font-size:12px;margin-bottom:8px'>"
                    f"Type one, or tap an example.</div>", unsafe_allow_html=True)
        ex = [("\U0001F44D Praise", "This is the best purchase I have made all year. Works perfectly and feels premium."),
              ("\U0001F44E Complaint", "Broke after two days. Cheap materials and it stopped working completely."),
              ("\u2696\uFE0F Tricky", "The product itself is great, but the shipping experience was terrible.")]
        cols = st.columns(3)
        for c, (lbl, txt) in zip(cols, ex):
            c.button(lbl, key="ex_" + lbl, on_click=use_example, args=(txt,), use_container_width=True)
        st.text_area("Review", key="review_text", height=110, label_visibility="collapsed")
        st.button("Analyze sentiment", type="primary", on_click=analyze, use_container_width=True)

        r = ss.result
        if r == "empty":
            st.markdown(f"<div style='margin-top:12px;padding:14px;border-radius:12px;"
                        f"background:rgba(251,191,36,.10);color:#E9B949;font-size:14px'>"
                        f"\u270D\uFE0F Please type a review first.</div>", unsafe_allow_html=True)
        elif r:
            conf = r["confidence"]; prob = r["prob_positive"]; is_pos = r["label"] == 1
            if conf < 0.60:
                emoji, verdict, col = "\U0001F610", ("Leaning positive" if is_pos else "Leaning negative"), AMBER
                sub = f"Low confidence ({conf*100:.0f}%). This one is close to the line."
            else:
                emoji = "\U0001F604" if is_pos else "\U0001F61E"
                verdict = "Positive review" if is_pos else "Negative review"
                col = POS if is_pos else NEG
                sub = f"{conf*100:.0f}% confidence"
            cA, cB = st.columns([1, 1])
            with cA:
                st.markdown(f"<div style='margin-top:10px'><span style='font-size:34px'>{emoji}</span>"
                            f"<div style='font-weight:800;font-size:22px;color:{col};margin-top:4px'>{verdict}</div>"
                            f"<div style='color:{SUB};font-size:13px;margin-top:2px'>{sub}</div></div>",
                            unsafe_allow_html=True)
            with cB:
                st.markdown(f"<div style='margin-top:6px'>{gauge_svg(prob)}</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='color:{FAINT};font-size:11.5px;text-align:center;margin-top:8px'>"
                f"Powered by the real trained BiLSTM + GloVe model.</div>", unsafe_allow_html=True)

# ===================== TRUST METRICS =====================
st.markdown("<div style='height:34px'></div>", unsafe_allow_html=True)
st.markdown(f"<div style='text-align:center;color:{FAINT};font-size:12px;font-weight:700;"
            f"letter-spacing:.08em;text-transform:uppercase;margin-bottom:16px'>Built on real review data</div>",
            unsafe_allow_html=True)
m = st.columns(4)
stats = [("7,851", "reviews trained on"), ("4", "product categories"),
         ("~74%", "accuracy on unseen reviews"), ("50/50", "positive / negative balance")]
for c, (v, l) in zip(m, stats):
    c.markdown(f"<div class='stat' style='text-align:center'><b class='grad'>{v}</b>"
               f"<span>{l}</span></div>", unsafe_allow_html=True)

st.markdown("<div class='divider'></div><div id='how'></div>", unsafe_allow_html=True)

# ===================== WHY =====================
st.markdown(f"<div class='sec-eyebrow'>The problem</div>"
            f"<div class='h2'>Customer feedback is everywhere. Insight is harder to find.</div>"
            f"<div class='sub' style='max-width:44rem'>Customers write reviews faster than any team can "
            f"read them. Collecting the words is easy. Finding the signal inside them is the hard part.</div>",
            unsafe_allow_html=True)
st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
w = st.columns(3)
whys = [("\U0001F50D", "Read less. Understand more.", "Automatically sort reviews by sentiment so you focus on what matters."),
        ("\u26A1", "Turn feedback into a signal.", "Transform unstructured text into a clear positive or negative result."),
        ("\u2728", "Test ideas instantly.", "Paste a review and see how the model reads it in seconds.")]
for c, (ic, t, d) in zip(w, whys):
    c.markdown(f"<div class='card'><div class='badge'>{ic}</div><h4>{t}</h4><p>{d}</p></div>", unsafe_allow_html=True)

st.markdown("<div style='height:34px'></div>", unsafe_allow_html=True)

# ===================== HOW IT WORKS =====================
st.markdown(f"<div class='sec-eyebrow'>How it works</div>"
            f"<div class='h2'>How the computer learned to read reviews.</div>"
            f"<div class='sub' style='max-width:44rem'>No jargon. The whole idea is a lot like "
            f"teaching a student with flashcards, in four simple steps.</div>", unsafe_allow_html=True)
st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
h = st.columns(4)
steps = [("01", "Show it examples", "We give the computer thousands of reviews already marked happy or unhappy, like flashcards to learn from."),
         ("02", "Keep a surprise test", "We hide some reviews so it never sees them while learning. They become its final exam, so the score is honest."),
         ("03", "Let it study", "It goes over the examples again and again until it can spot what makes a review sound positive or negative."),
         ("04", "Read new reviews", "Now it can read a review it has never seen and tell you positive or negative, plus how sure it is.")]
for c, (n, t, d) in zip(h, steps):
    c.markdown(f"<div class='card'><div style='font-weight:800;font-size:20px;' class='grad'>{n}</div>"
               f"<h4>{t}</h4><p>{d}</p></div>", unsafe_allow_html=True)
st.markdown(f"<div style='text-align:center;margin-top:22px;color:{SUB};font-size:14px'>"
            f"<span style='padding:8px 16px;border:1px solid rgba(255,255,255,.10);border-radius:999px'>Review</span>"
            f"&nbsp;&rarr;&nbsp;<span style='padding:8px 16px;border:1px solid rgba(255,255,255,.10);border-radius:999px'>Model</span>"
            f"&nbsp;&rarr;&nbsp;<span style='padding:8px 16px;border:1px solid rgba(255,255,255,.10);border-radius:999px'>Insight</span></div>",
            unsafe_allow_html=True)

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

# ===================== TECHNOLOGY =====================
st.markdown(f"<div class='sec-eyebrow'>Built, not magic</div>"
            f"<div class='h2'>Behind the simplicity is real machine learning.</div>", unsafe_allow_html=True)
st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
tcol = st.columns(3)
tech = [("Python", "The language the whole project is written in."),
        ("PyTorch", "The framework used to build and train the model."),
        ("GloVe", "Pre-trained word meanings that give the model a head start on language.")]
for c, (t, d) in zip(tcol, tech):
    c.markdown(f"<div class='card'><h4 class='grad' style='margin-top:0'>{t}</h4><p>{d}</p></div>", unsafe_allow_html=True)
st.markdown(f"<div class='sub' style='margin-top:16px'>The model reads each review as: "
            f"<b style='color:{INK}'>Embedding (GloVe) &rarr; bidirectional LSTM &rarr; classifier &rarr; "
            f"positive / negative</b>. The vocabulary of 18,937 words was built from the training data "
            f"only, so nothing leaks from the test set.</div>", unsafe_allow_html=True)

st.markdown("<div class='divider'></div><div id='performance'></div>", unsafe_allow_html=True)

# ===================== PERFORMANCE =====================
st.markdown(f"<div class='sec-eyebrow'>Proof</div>"
            f"<div class='h2'>Built with evidence, not assumptions.</div>", unsafe_allow_html=True)
st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
p1, p2 = st.columns([1, 1.1], gap="large")
with p1:
    st.markdown(f"<div class='card'><div style='font-size:60px;font-weight:800;line-height:1' class='grad'>~74%</div>"
                f"<div style='font-weight:600;font-size:16px;margin-top:8px'>Accuracy on reviews the model never saw.</div>"
                f"<div class='sub' style='margin-top:8px'>Measured once on a held-out test set of 1,178 reviews. "
                f"F1 score 0.74, ROC-AUC 0.82. Errors are balanced across positive and negative.</div></div>",
                unsafe_allow_html=True)
with p2:
    def bar(label, pct, color):
        return (f"<div style='margin-bottom:16px'><div style='display:flex;justify-content:space-between;"
                f"font-size:14px;margin-bottom:6px'><span>{label}</span><b>{pct}%</b></div>"
                f"<div style='height:12px;border-radius:999px;background:rgba(255,255,255,.06)'>"
                f"<div style='height:100%;width:{pct}%;border-radius:999px;background:{color}'></div></div></div>")
    st.markdown(f"<div class='card'><div style='color:{FAINT};font-size:12px;font-weight:700;"
                f"letter-spacing:.06em;text-transform:uppercase;margin-bottom:16px'>Development set, while tuning</div>"
                + bar("Initial model", 72, "rgba(148,163,184,.7)")
                + bar("Improved model (added GloVe)", 76, GRAD)
                + f"<div style='margin-top:6px;padding:11px;border-radius:10px;background:rgba(251,191,36,.08);"
                f"border:1px solid rgba(255,255,255,.08);color:{SUB};font-size:12px;line-height:1.5'>"
                f"The 74% is the held-out test result. The 72% and 76% come from the development set used "
                f"during tuning. They are measured on different data and should not be combined.</div></div>",
                unsafe_allow_html=True)

st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
cm = st.columns([1, 1.4])
with cm[0]:
    cells = [("True negative", 432, POS), ("False positive", 151, FAINT),
             ("False negative", 156, FAINT), ("True positive", 439, POS)]
    grid = "".join(
        f"<div style='background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);"
        f"border-radius:12px;padding:14px;text-align:center'>"
        f"<div style='font-size:24px;font-weight:800;color:{col}'>{n}</div>"
        f"<div style='color:{FAINT};font-size:11.5px;margin-top:3px'>{name}</div></div>"
        for name, n, col in cells)
    st.markdown(f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:10px'>{grid}</div>", unsafe_allow_html=True)
with cm[1]:
    st.markdown(f"<div style='padding-top:6px'><div style='font-weight:700;font-size:16px'>Where it gets things right, and wrong</div>"
                f"<div class='sub' style='margin-top:8px'>Out of 1,178 unseen reviews, the model correctly judged "
                f"871 of them. The mistakes are split fairly evenly, so it is not biased toward calling everything "
                f"positive or everything negative. That balance matters as much as the headline accuracy.</div></div>",
                unsafe_allow_html=True)

st.markdown("<div class='divider'></div><div id='about'></div>", unsafe_allow_html=True)

# ===================== HONEST AI =====================
st.markdown(f"<div class='sec-eyebrow'>Honest AI</div>"
            f"<div class='h2'>Good AI knows its limits.</div>"
            f"<div class='sub' style='max-width:44rem'>We do not pretend this is magic. Here is where it "
            f"struggles, and why.</div>", unsafe_allow_html=True)
st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
hcol = st.columns(3)
honest = [("Mixed sentiment", "\"Great product, terrible shipping.\" Conflicting opinions are hard for people and models alike, so confidence drops."),
          ("Imperfect labels", "Training labels came from star ratings, which do not always match the words. The rating was never used as an input, to avoid cheating."),
          ("Data matters", "The model is only as good as the reviews it learned from. About 74% reflects a small model trained on a laptop.")]
for c, (t, d) in zip(hcol, honest):
    c.markdown(f"<div class='card'><h4 style='margin-top:0'>{t}</h4><p>{d}</p></div>", unsafe_allow_html=True)

# ===================== FOOTER =====================
st.markdown(f"""<div class='divider'></div>
<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;
color:{FAINT};font-size:13px;padding-bottom:20px'>
  <div class='brand' style='font-size:16px'><span class='dot'>\u25D0</span> SentiScan</div>
  <div>A sentiment analysis project built with Python, PyTorch, and GloVe. Trained on about 7,851 reviews.</div>
</div>""", unsafe_allow_html=True)
