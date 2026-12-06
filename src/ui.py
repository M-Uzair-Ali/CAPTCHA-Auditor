"""UI layer for the Streamlit app: theme, animated loader, hero banners, gauges, cards.

Pure presentation. No model or data logic lives here, so app_core stays unit-testable.
"""
from contextlib import contextmanager
import random

import matplotlib.pyplot as plt
import streamlit as st

SILVER, STEEL, WHITE = "#e5e7eb", "#8b8f98", "#ffffff"
GREEN, AMBER, RED = "#5fcf9f", "#e6b84a", "#e8736f"
MUTED = "#8b8f98"
BG = "#050505"


def _h(html: str) -> str:
    """Strip indentation and blank lines so Markdown never turns the HTML into a code block."""
    return "\n".join(l.strip() for l in html.splitlines() if l.strip())


def html(markup: str):
    st.markdown(_h(markup), unsafe_allow_html=True)


# ================================================================== theme / CSS
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
:root{
  --bg:#050505; --panel:rgba(255,255,255,.035); --panel-b:rgba(255,255,255,.14); --panel-hi:rgba(255,255,255,.55);
  --silver:#e5e7eb; --steel:#8b8f98; --white:#fff; --green:#5fcf9f; --amber:#e6b84a; --red:#e8736f;
  --muted:#8b8f98; --text:#ececec;
  --metal:linear-gradient(135deg,#fff 0%,#a8abb3 28%,#4a4d54 55%,#d9dbe0 80%,#6b6e75 100%);
}
html, body, .stApp, .stMarkdown, button, input, textarea, label, p, h1, h2, h3, h4{font-family:'Space Grotesk',system-ui,sans-serif;}
[data-testid="stIconMaterial"], .material-icons, [class*="material-symbols"]{font-family:'Material Symbols Rounded','Material Icons' !important;}
code, pre, .mono{font-family:'JetBrains Mono',ui-monospace,monospace !important;}

/* ---------- matte black background with soft studio lighting ---------- */
.stApp{
  background:
    radial-gradient(1100px 620px at 50% -12%, rgba(255,255,255,.13), transparent 62%),
    radial-gradient(700px 520px at 100% 30%, rgba(200,205,215,.07), transparent 65%),
    radial-gradient(700px 520px at 0% 85%, rgba(200,205,215,.06), transparent 65%),
    linear-gradient(180deg,#0d0d0e 0%,#050505 45%,#090909 100%);
  background-attachment:fixed;
}
/* faint silver arcs, echoing the hero banner */
.stApp::before{
  content:""; position:fixed; inset:0; pointer-events:none; z-index:0;
  background:
    radial-gradient(circle at 108% -8%, transparent 0 560px, rgba(255,255,255,.16) 561px, transparent 563px),
    radial-gradient(circle at 108% -8%, transparent 0 620px, rgba(255,255,255,.07) 621px, transparent 623px),
    radial-gradient(circle at -8% 108%, transparent 0 520px, rgba(255,255,255,.13) 521px, transparent 523px),
    radial-gradient(circle at -8% 108%, transparent 0 590px, rgba(255,255,255,.06) 591px, transparent 593px);
}
/* slow drifting light beam */
.stApp::after{
  content:""; position:fixed; top:-30%; left:-20%; width:55%; height:160%; pointer-events:none; z-index:0;
  background:linear-gradient(100deg,transparent 30%,rgba(255,255,255,.045) 50%,transparent 70%);
  transform:rotate(12deg); filter:blur(18px); animation:beam 16s ease-in-out infinite alternate;
}
@keyframes beam{from{left:-30%;opacity:.5}to{left:75%;opacity:1}}
[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:2.2rem; max-width:1250px;}
::-webkit-scrollbar{width:9px;height:9px} ::-webkit-scrollbar-thumb{background:#2c2c2f;border-radius:9px}

/* ---------- headings ---------- */
h1,h2,h3{letter-spacing:-.01em;}
h2, [data-testid="stHeading"] h2{font-weight:700;}
.cx-grad, .cx-hero h1.cx-grad{color:#fff !important;-webkit-text-fill-color:#fff !important;background:none !important;
  text-transform:uppercase;letter-spacing:.04em;font-weight:700;}

/* ---------- hero: black banner with silver arc ---------- */
.cx-hero{position:relative;padding:34px 38px;border-radius:14px;overflow:hidden;margin-bottom:22px;
  background:linear-gradient(120deg,#000 0%,#0c0c0d 55%,#141416 100%);
  border:1px solid var(--panel-b);animation:rise .6s cubic-bezier(.2,.8,.2,1) both;}
.cx-hero::before{content:"";position:absolute;right:-300px;top:-270px;width:460px;height:460px;border-radius:50%;
  background:var(--metal);
  -webkit-mask:radial-gradient(farthest-side,transparent calc(100% - 9px),#000 calc(100% - 8px));
          mask:radial-gradient(farthest-side,transparent calc(100% - 9px),#000 calc(100% - 8px));opacity:.7;}
.cx-hero::after{content:"";position:absolute;right:-262px;top:-232px;width:380px;height:380px;border-radius:50%;
  background:var(--metal);
  -webkit-mask:radial-gradient(farthest-side,transparent calc(100% - 2px),#000 calc(100% - 1px));
          mask:radial-gradient(farthest-side,transparent calc(100% - 2px),#000 calc(100% - 1px));opacity:.45;}
.cx-hero > *{position:relative;z-index:1;}
.cx-hero .chip{display:inline-flex;align-items:center;gap:8px;font-size:.7rem;letter-spacing:.18em;
  text-transform:uppercase;color:var(--text);padding:5px 14px;border-radius:999px;
  background:transparent;border:1px solid var(--panel-hi);margin-bottom:16px;}
.cx-hero .chip i{width:6px;height:6px;border-radius:50%;background:#fff;animation:pulse 1.8s ease-in-out infinite;}
.cx-hero h1{margin:0 0 8px;font-size:2.3rem;line-height:1.12;}
.cx-hero p{margin:0;color:var(--muted);max-width:640px;font-size:1rem;line-height:1.6;}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.3;transform:scale(.7)}}
@keyframes rise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}

/* ---------- cards: dark glass, thin outline ---------- */
.cx-card{position:relative;background:linear-gradient(180deg,rgba(255,255,255,.05),rgba(255,255,255,.015));
  border:1px solid var(--panel-b);border-radius:14px;padding:20px 22px;height:100%;
  transition:transform .25s, border-color .25s;animation:rise .55s cubic-bezier(.2,.8,.2,1) both;}
.cx-card:hover{transform:translateY(-3px);border-color:var(--panel-hi);}
.cx-kpi .lab{font-size:.72rem;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);}
.cx-kpi .val{font-size:2rem;font-weight:700;margin-top:6px;line-height:1.1;color:#fff;}
.cx-kpi .sub{font-size:.82rem;color:var(--muted);margin-top:6px;}
.cx-kpi .bar{height:4px;border-radius:9px;background:rgba(255,255,255,.1);margin-top:12px;overflow:hidden;}
.cx-kpi .bar i{display:block;height:100%;border-radius:9px;background:linear-gradient(90deg,#6b6e75,#fff);
  animation:grow 1.1s cubic-bezier(.2,.8,.2,1) both;}
@keyframes grow{from{width:0}}

.cx-sec{display:flex;align-items:center;gap:12px;margin:32px 0 12px;}
.cx-sec b{font-size:1.1rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase;}
.cx-sec::after{content:"";flex:1;height:1px;background:linear-gradient(90deg,rgba(255,255,255,.35),transparent);}
.cx-sec span.dot{width:8px;height:8px;border-radius:50%;background:#fff;}

/* ---------- recommendations ---------- */
.cx-rec{display:flex;gap:14px;padding:16px 18px;margin-bottom:10px;border-radius:12px;
  background:var(--panel);border:1px solid var(--panel-b);border-left:3px solid var(--c);
  animation:rise .5s cubic-bezier(.2,.8,.2,1) both;}
.cx-rec .ic{flex:0 0 34px;height:34px;border-radius:50%;display:grid;place-items:center;
  background:color-mix(in srgb,var(--c) 16%,transparent);color:var(--c);font-weight:700;}
.cx-rec b{display:block;margin-bottom:2px;} .cx-rec span{color:#b4b6bc;font-size:.94rem;line-height:1.5;}

/* ---------- gauges ---------- */
.cx-gauge{text-align:center;}
.cx-gauge svg{overflow:visible;}
.cx-gauge .arc{stroke-dasharray:var(--len);stroke-dashoffset:var(--len);
  animation:draw 1.6s cubic-bezier(.2,.8,.2,1) .15s forwards;}
@keyframes draw{to{stroke-dashoffset:var(--off)}}
.cx-gauge .num{font-weight:700;} .cx-gauge .cap{fill:var(--muted);font-size:11px;letter-spacing:.14em;}

/* ---------- sidebar & widgets ---------- */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0a0a0b,#040404);border-right:1px solid var(--panel-b);}
.cx-brand{display:flex;align-items:center;gap:12px;margin:4px 0 18px;}
.cx-brand .logo{width:42px;height:42px;border-radius:50%;display:grid;place-items:center;
  background:var(--metal);}
.cx-brand b{display:block;font-size:1.02rem;line-height:1.1;letter-spacing:.04em;text-transform:uppercase;}
.cx-brand small{color:var(--muted);font-size:.68rem;letter-spacing:.14em;}
.cx-user{display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:12px;margin-bottom:14px;
  background:var(--panel);border:1px solid var(--panel-b);font-size:.9rem;}
.cx-user .av{width:30px;height:30px;border-radius:50%;display:grid;place-items:center;font-weight:700;color:#000;background:var(--metal);}
[data-testid="stSidebar"] .stRadio [role="radiogroup"]{gap:6px;}
[data-testid="stSidebar"] .stRadio label{padding:11px 14px;border-radius:10px;border:1px solid transparent;
  transition:all .2s;cursor:pointer;width:100%;}
[data-testid="stSidebar"] .stRadio label:hover{background:rgba(255,255,255,.05);}
[data-testid="stSidebar"] .stRadio label > div:first-child{display:none;}
[data-testid="stSidebar"] .stRadio label:has(input:checked){
  background:linear-gradient(180deg,rgba(255,255,255,.09),rgba(255,255,255,.03));border-color:var(--panel-hi);}

/* pill buttons: outline like the reference, white fill for primary */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button{
  border-radius:999px;border:1px solid var(--panel-hi);font-weight:600;padding:.55rem 1.5rem;
  background:transparent;color:var(--text);transition:all .22s;}
.stButton > button:hover, .stDownloadButton > button:hover{border-color:#fff;background:rgba(255,255,255,.08);transform:translateY(-2px);}
button[kind="primary"], button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"]{
  background:linear-gradient(180deg,#f4f4f5,#c9cbd0) !important;color:#050505 !important;border:0 !important;}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.06);}

[data-testid="stVerticalBlockBorderWrapper"]{border-radius:14px !important;border-color:var(--panel-b) !important;background:var(--panel);}
[data-testid="stMetric"]{background:var(--panel);border:1px solid var(--panel-b);border-radius:12px;padding:14px 18px;}
[data-testid="stMetricValue"]{font-weight:700;}
/* tabs: pill bar (works on old baseweb tabs and new react-aria tabs) */
.stTabs [data-baseweb="tab-list"], .stTabs [role="tablist"]{gap:6px !important;background:rgba(255,255,255,.04) !important;
  padding:5px !important;border-radius:999px !important;border:1px solid var(--panel-b) !important;box-shadow:none !important;
  margin-bottom:14px;}
.stTabs [data-baseweb="tab"], .stTabs [data-testid="stTab"], .stTabs [role="tab"]{border-radius:999px !important;
  padding:8px 22px !important;height:auto !important;flex:1;justify-content:center;text-align:center;
  background:transparent !important;border:1px solid transparent !important;box-shadow:none !important;
  color:var(--muted) !important;transition:all .2s;}
.stTabs [data-testid="stTab"]:hover, .stTabs [role="tab"]:hover{color:#fff !important;background:rgba(255,255,255,.05) !important;}
.stTabs [aria-selected="true"], .stTabs [data-selected="true"]{background:rgba(255,255,255,.13) !important;
  border-color:var(--panel-hi) !important;color:#fff !important;}
.stTabs [aria-selected="true"] p, .stTabs [data-selected="true"] p{color:#fff !important;font-weight:600;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"], .stTabs .react-aria-SelectionIndicator,
.stTabs [data-testid="stTabBorder"], .stTabs [data-testid="stTabHighlight"]{display:none !important;}
.stTabs [role="tablist"]::after, .stTabs [role="tablist"]::before{display:none !important;}
[data-testid="stFileUploader"] section{border:1.5px dashed rgba(255,255,255,.3);border-radius:12px;
  background:rgba(255,255,255,.02);transition:all .25s;}
[data-testid="stFileUploader"] section:hover{background:rgba(255,255,255,.06);border-color:#fff;}
[data-testid="stDataFrame"], .stImage img{border-radius:10px;overflow:hidden;}
[data-testid="stDataFrame"]{border:1px solid var(--panel-b);}
.stImage img{border:1px solid var(--panel-b);background:#fff;transition:transform .25s;}
.stImage img:hover{transform:scale(1.04);}
[data-testid="stExpander"]{border-radius:12px;border-color:var(--panel-b);background:var(--panel);}
[data-testid="stAlert"]{border-radius:12px;}
[data-baseweb="input"], [data-baseweb="select"] > div, .stNumberInput input, .stTextInput input{border-radius:10px !important;}
[data-baseweb="input"]:focus-within, [data-baseweb="select"]:focus-within > div{
  border-color:#fff !important;box-shadow:0 0 0 1px #fff !important;}
hr{border-color:var(--panel-b) !important;}

/* ---------- auth ---------- */
.cx-feat{display:flex;gap:14px;align-items:flex-start;margin:16px 0;}
.cx-feat .ic{flex:0 0 40px;height:40px;border-radius:50%;display:grid;place-items:center;font-size:1.1rem;
  background:var(--panel);border:1px solid var(--panel-hi);filter:grayscale(1);}
.cx-feat b{display:block} .cx-feat span{color:var(--muted);font-size:.92rem;}
.cx-glyphs{display:flex;gap:8px;margin:22px 0 8px;}
.cx-glyphs i{font-style:normal;font-family:'JetBrains Mono',monospace;font-weight:600;font-size:1.7rem;width:46px;height:58px;
  display:grid;place-items:center;border-radius:10px;color:#fff;background:rgba(255,255,255,.04);
  border:1px solid var(--panel-hi);animation:bob 3.4s ease-in-out infinite;}
@keyframes bob{0%,100%{transform:translateY(0) rotate(var(--r))}50%{transform:translateY(-9px) rotate(calc(var(--r) * -1))}}

/* ================= CENTRED LOADING OVERLAY ================= */
.cx-loader{position:fixed;inset:0;z-index:999999;display:grid;place-items:center;
  background:rgba(0,0,0,.9);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);animation:fadein .35s ease both;}
@keyframes fadein{from{opacity:0}to{opacity:1}}
.cx-lcard{position:relative;text-align:center;width:min(440px,88vw);padding:10px 10px 4px;}
.cx-orb{position:relative;width:210px;height:210px;margin:0 auto 22px;}
.cx-orb .ring{position:absolute;inset:0;border-radius:50%;border:2px solid transparent;}
.cx-orb .r1{border-top-color:#fff;border-right-color:rgba(255,255,255,.2);animation:spin 1.6s linear infinite;}
.cx-orb .r2{inset:20px;border-bottom-color:#a8abb3;border-left-color:rgba(255,255,255,.15);animation:spin 2.4s linear infinite reverse;}
.cx-orb .r3{inset:40px;border-top-color:#6b6e75;border-left-color:rgba(255,255,255,.1);animation:spin 3.2s linear infinite;}
.cx-orb .halo{position:absolute;inset:58px;border-radius:50%;background:radial-gradient(circle,rgba(255,255,255,.14),transparent 70%);
  animation:pulse 1.8s ease-in-out infinite;}
.cx-orb .core{position:absolute;inset:0;display:grid;place-items:center;}
.cx-orb .core svg{width:62px;height:62px;animation:float 3s ease-in-out infinite;}
.cx-orb .sat{position:absolute;inset:0;animation:spin 5s linear infinite;}
.cx-orb .sat i{position:absolute;top:-5px;left:50%;width:9px;height:9px;margin-left:-5px;border-radius:50%;background:#fff;}
.cx-orb .scan{position:absolute;left:30px;right:30px;height:1px;top:30px;
  background:linear-gradient(90deg,transparent,#fff,transparent);animation:scan 2.2s ease-in-out infinite;}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-5px)}}
@keyframes scan{0%,100%{top:34px;opacity:0}15%,85%{opacity:1}50%{top:172px}}
.cx-ltitle{font-size:1.2rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:#fff;}
.cx-lmsgs{position:relative;height:24px;margin-top:8px;}
.cx-lmsgs span{position:absolute;inset:0;color:var(--muted);font-size:.95rem;opacity:0;}
.cx-lbar{height:3px;width:70%;margin:18px auto 0;border-radius:9px;background:rgba(255,255,255,.12);overflow:hidden;}
.cx-lbar i{display:block;height:100%;width:40%;border-radius:9px;background:linear-gradient(90deg,#6b6e75,#fff);animation:slide 1.3s ease-in-out infinite;}
@keyframes slide{0%{transform:translateX(-110%)}100%{transform:translateX(280%)}}
.cx-fglyph{position:absolute;font-family:'JetBrains Mono',monospace;font-weight:600;color:rgba(255,255,255,.18);
  animation:drift var(--d) ease-in-out infinite;animation-delay:var(--dl);}
@keyframes drift{0%,100%{transform:translateY(0) rotate(var(--r));opacity:.12}50%{transform:translateY(-26px) rotate(calc(var(--r) * -1));opacity:.5}}
@media (prefers-reduced-motion:reduce){*{animation-duration:.01ms !important;animation-iteration-count:1 !important;}}
"""


def inject_css():
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# ================================================================== loader
SHIELD_SVG = ('<svg viewBox="0 0 24 24" fill="none" stroke="#e5e7eb" stroke-width="1.6" stroke-linecap="round" '
              'stroke-linejoin="round"><path d="M12 2.5 4 5.8v5.7c0 4.9 3.3 8.4 8 10 4.7-1.6 8-5.1 8-10V5.8z" '
              'fill="rgba(255,255,255,.08)"/><path d="m8.6 12.2 2.4 2.4 4.5-4.8"/></svg>')


@contextmanager
def loader(title="Working...", messages=None, seed=7):
    """Full-screen, centred loading overlay. Shown while the `with` body runs, then removed."""
    messages = messages or ["Please wait"]
    n, per = len(messages), 2.4
    total = n * per
    a, b = 100 / n, 100 / n
    keyframes = (f"@keyframes cxmsg{n}{{0%{{opacity:0;transform:translateY(8px)}}"
                 f"{min(6, a/3):.1f}%,{a-min(6, a/3):.1f}%{{opacity:1;transform:none}}"
                 f"{a:.1f}%,100%{{opacity:0;transform:translateY(-8px)}}}}")
    spans = "".join(f'<span style="animation:cxmsg{n} {total}s infinite;animation-delay:{i*per}s">{m}</span>'
                    for i, m in enumerate(messages))
    rng = random.Random(seed)
    glyphs = "".join(
        f'<div class="cx-fglyph" style="left:{rng.randint(-120,520)}px;top:{rng.randint(-110,300)}px;'
        f'font-size:{rng.randint(20,40)}px;--r:{rng.randint(8,28)}deg;--d:{rng.uniform(3.2,5.6):.1f}s;'
        f'--dl:{rng.uniform(0,2):.1f}s">{rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")}</div>'
        for _ in range(14))
    ph = st.empty()
    ph.markdown(_h(f"""
    <style>{keyframes}</style>
    <div class="cx-loader"><div class="cx-lcard">
      {glyphs}
      <div class="cx-orb">
        <div class="halo"></div><div class="ring r1"></div><div class="ring r2"></div><div class="ring r3"></div>
        <div class="sat"><i></i></div><div class="scan"></div>
        <div class="core">{SHIELD_SVG}</div>
      </div>
      <div class="cx-ltitle">{title}</div>
      <div class="cx-lmsgs">{spans}</div>
      <div class="cx-lbar"><i></i></div>
    </div></div>"""), unsafe_allow_html=True)
    try:
        yield
    finally:
        ph.empty()


# ================================================================== building blocks
def hero(title, subtitle, chip="Defensive security"):
    html(f'<div class="cx-hero"><div class="chip"><i></i>{chip}</div>'
         f'<h1 class="cx-grad">{title}</h1><p>{subtitle}</p></div>')


def section(title):
    html(f'<div class="cx-sec"><span class="dot"></span><b>{title}</b></div>')


def kpi(label, value, sub="", pct=None):
    bar = f'<div class="bar"><i style="width:{max(0, min(pct, 1))*100:.0f}%"></i></div>' if pct is not None else ""
    return (f'<div class="cx-card cx-kpi"><div class="lab">{label}</div><div class="val">{value}</div>'
            f'<div class="sub">{sub}</div>{bar}</div>')


def kpi_row(cols, items):
    for c, it in zip(cols, items):
        c.markdown(_h(kpi(*it)), unsafe_allow_html=True)


def _tone(score, good_high=True):
    s = score if good_high else 100 - score
    return GREEN if s >= 70 else AMBER if s >= 40 else RED


def ring_gauge(value, maximum, label, color, text=None, size=210):
    """Full-circle animated gauge."""
    r = 80
    circ = 2 * 3.14159265 * r
    frac = max(0.0, min(value / maximum, 1.0))
    return _h(f"""<div class="cx-gauge" style="--len:{circ:.1f};--off:{circ*(1-frac):.1f}">
    <svg width="{size}" height="{size}" viewBox="0 0 200 200">
    <defs><linearGradient id="g{label[:3]}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{color}"/>
    <stop offset="1" stop-color="#ffffff"/></linearGradient></defs>
    <circle cx="100" cy="100" r="{r}" fill="none" stroke="rgba(255,255,255,.10)" stroke-width="14"/>
    <circle class="arc" cx="100" cy="100" r="{r}" fill="none" stroke="url(#g{label[:3]})" stroke-width="14"
      stroke-linecap="round" transform="rotate(-90 100 100)"/>
    <text class="num" x="100" y="108" text-anchor="middle" font-size="40" fill="#fff">{text or f"{value:.0f}"}</text>
    <text class="cap" x="100" y="132" text-anchor="middle">{label}</text></svg></div>""")


def strength_gauge(score):
    return ring_gauge(score, 100, "STRENGTH / 100", _tone(score), f"{score:.1f}")


def risk_gauge(risk, band):
    color = {"Low": GREEN, "Medium": AMBER, "High": RED}.get(band, AMBER)
    return ring_gauge(risk, 0.5, f"{band.upper()} RISK", color, f"{risk:.3f}")


def recommendations(recs):
    style = {"high": (RED, "!"), "medium": (AMBER, "▲"), "info": (SILVER, "i")}
    out = ""
    for k, (prio, title, text) in enumerate(recs):
        c, ic = style.get(prio, style["info"])
        out += (f'<div class="cx-rec" style="--c:{c};animation-delay:{k*70}ms"><div class="ic">{ic}</div>'
                f'<div><b>{title}</b><span>{text}</span></div></div>')
    html(out)


def style_axes(fig, ax):
    """Dark, transparent Matplotlib styling that matches the theme."""
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#3a3a3e")
    ax.tick_params(colors=MUTED)
    ax.xaxis.label.set_color("#d4d4d8")
    ax.yaxis.label.set_color("#d4d4d8")
    ax.title.set_color("#ffffff")
    ax.grid(axis="y", color="#3a3a3e", alpha=.35, lw=.7)
    ax.set_axisbelow(True)
    leg = ax.get_legend()
    if leg:
        leg.get_frame().set_facecolor("#0b0b0c")
        leg.get_frame().set_edgecolor("#3a3a3e")
        for t in leg.get_texts():
            t.set_color("#d4d4d8")
    return fig


def new_fig(w=6, h=3.2):
    fig, ax = plt.subplots(figsize=(w, h))
    return fig, ax