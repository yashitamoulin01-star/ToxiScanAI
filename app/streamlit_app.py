"""
ToxiScan AI — Advanced Drug Toxicity Prediction Interface
Run: streamlit run app/streamlit_app.py
"""
import os, sys, glob, io, base64, datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.feature_engineering import featurize_single, smiles_to_mol, DESCRIPTOR_NAMES
from src.utils import load_model, TOX21_TASKS, TASK_DESCRIPTIONS

st.set_page_config(page_title="ToxiScan AI", page_icon="🧬", layout="wide",
                   initial_sidebar_state="collapsed")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:linear-gradient(135deg,#020408 0%,#060d1f 55%,#050b18 100%);color:#e2e8f0;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding-top:0!important;padding-bottom:2rem;max-width:100%!important;}

/* ── MEGA HERO ── */
.mega-hero{
  background:linear-gradient(135deg,#060f25 0%,#0a1628 45%,#07102a 100%);
  border-bottom:1px solid rgba(99,102,241,.18);
  padding:4.5rem 4rem 3.5rem; position:relative; overflow:hidden;
}
.mega-hero::before{content:'';position:absolute;inset:0;
  background:
    radial-gradient(ellipse at 12% 65%,rgba(99,102,241,.2) 0%,transparent 50%),
    radial-gradient(ellipse at 88% 15%,rgba(16,185,129,.13) 0%,transparent 50%),
    radial-gradient(ellipse at 55% 95%,rgba(139,92,246,.1) 0%,transparent 45%);
  animation:heroGlow 10s ease-in-out infinite alternate;}
@keyframes heroGlow{0%{opacity:.6}100%{opacity:1}}
.mega-hero::after{content:'';position:absolute;
  width:700px;height:700px;border-radius:50%;
  background:radial-gradient(circle,rgba(99,102,241,.05) 0%,transparent 70%);
  top:-250px;right:-150px;
  animation:floatOrb 18s ease-in-out infinite alternate;}
@keyframes floatOrb{0%{transform:translate(0,0)}100%{transform:translate(-60px,90px)}}

.hero-eyebrow{display:inline-flex;align-items:center;gap:8px;
  background:rgba(99,102,241,.1);border:1px solid rgba(99,102,241,.28);
  color:#a5b4fc;border-radius:50px;padding:5px 18px;
  font-size:.72rem;font-weight:700;letter-spacing:2px;text-transform:uppercase;
  margin-bottom:1.6rem;position:relative;z-index:2;}
.hero-eyebrow-dot{width:6px;height:6px;border-radius:50%;background:#818cf8;
  animation:blink 2s infinite;}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.15}}

.mega-title{font-size:6.5rem;font-weight:900;line-height:.95;letter-spacing:-3px;
  background:linear-gradient(110deg,#c7d2fe 0%,#a5f3fc 25%,#86efac 50%,#c084fc 75%,#f9a8d4 100%);
  background-size:300% 100%;animation:shimmer 7s linear infinite;
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
  position:relative;z-index:2;margin:0;}
@keyframes shimmer{0%{background-position:100% 0}100%{background-position:-100% 0}}

.mega-sub{font-size:1.15rem;color:#475569;margin:1.2rem 0 2rem;
  max-width:650px;line-height:1.7;position:relative;z-index:2;}

.badge-row{display:flex;flex-wrap:wrap;gap:10px;position:relative;z-index:2;}
.badge{display:inline-flex;align-items:center;gap:6px;
  background:rgba(15,23,42,.75);border:1px solid rgba(99,102,241,.18);
  color:#64748b;border-radius:9px;padding:6px 14px;font-size:.78rem;font-weight:600;
  transition:all .2s;}
.badge:hover{border-color:rgba(99,102,241,.45);color:#c7d2fe;}
.badge.g{border-color:rgba(16,185,129,.2);color:#34d399;}
.badge.p{border-color:rgba(139,92,246,.2);color:#c084fc;}

/* ── STATS STRIP ── */
.stats-strip{
  display:grid;grid-template-columns:repeat(5,1fr);
  background:rgba(3,7,18,.85);
  border-bottom:1px solid rgba(99,102,241,.1);
}
.stat-item{text-align:center;padding:1.6rem 1rem;
  border-right:1px solid rgba(99,102,241,.07);transition:background .2s;}
.stat-item:last-child{border-right:none;}
.stat-item:hover{background:rgba(99,102,241,.04);}
.stat-val{font-size:2.6rem;font-weight:900;line-height:1;
  background:linear-gradient(135deg,#818cf8,#60a5fa);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.stat-val.g{background:linear-gradient(135deg,#34d399,#10b981);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.stat-val.a{background:linear-gradient(135deg,#fbbf24,#f59e0b);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.stat-label{font-size:.68rem;color:#334155;text-transform:uppercase;letter-spacing:1.4px;font-weight:700;margin-top:6px;}
.stat-sub{font-size:.65rem;color:#1e293b;margin-top:3px;}

/* ── CONTENT WRAP ── */
.content-wrap{padding:2rem 3.5rem;}

/* ── QUICK PICKS ── */
.qp-label{font-size:.68rem;color:#334155;text-transform:uppercase;letter-spacing:1.8px;font-weight:700;margin-bottom:.8rem;}

/* ── GLASS CARDS ── */
.gc{background:rgba(8,16,32,.75);border:1px solid rgba(99,102,241,.16);
  border-radius:20px;padding:1.8rem;backdrop-filter:blur(16px);margin-bottom:1.2rem;}
.gc-green{background:rgba(5,45,30,.5);border:1px solid rgba(16,185,129,.22);border-radius:16px;padding:1.2rem;}
.gc-red{background:rgba(80,10,10,.5);border:1px solid rgba(239,68,68,.28);border-radius:16px;padding:1.2rem;}
.gc-amber{background:rgba(80,50,5,.5);border:1px solid rgba(245,158,11,.28);border-radius:16px;padding:1.2rem;}

/* ── METRIC CARD ── */
.mc{background:rgba(8,16,34,.9);border:1px solid rgba(99,102,241,.15);
  border-radius:16px;padding:1.2rem;text-align:center;transition:all .25s;}
.mc:hover{transform:translateY(-4px);border-color:rgba(99,102,241,.4);
  box-shadow:0 14px 36px rgba(99,102,241,.14);}
.mv{font-size:1.8rem;font-weight:800;
  background:linear-gradient(135deg,#818cf8,#60a5fa);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.ml{font-size:.66rem;color:#334155;font-weight:700;text-transform:uppercase;letter-spacing:1px;margin-top:5px;}

/* ── RISK BADGES ── */
.rh{background:rgba(127,29,29,.55);color:#fca5a5;border:1px solid rgba(239,68,68,.38);border-radius:7px;padding:3px 11px;font-weight:700;font-size:.77rem;}
.rm{background:rgba(120,53,15,.55);color:#fde68a;border:1px solid rgba(245,158,11,.38);border-radius:7px;padding:3px 11px;font-weight:700;font-size:.77rem;}
.rl{background:rgba(6,78,59,.55);color:#6ee7b7;border:1px solid rgba(16,185,129,.38);border-radius:7px;padding:3px 11px;font-weight:700;font-size:.77rem;}

/* ── ENDPOINT CARD ── */
.ep{background:rgba(8,16,32,.7);border-left:3px solid #6366f1;
  border-radius:0 14px 14px 0;padding:1rem 1.4rem;margin-bottom:.45rem;transition:all .2s;}
.ep:hover{background:rgba(14,26,58,.85);transform:translateX(3px);}
.ep.tx{border-left-color:#ef4444;}
.ep.sf{border-left-color:#10b981;}

/* ── INPUTS ── */
.stTextArea textarea{background:rgba(8,16,32,.95)!important;
  border:1.5px solid rgba(99,102,241,.28)!important;color:#e2e8f0!important;
  border-radius:14px!important;font-family:'JetBrains Mono',monospace!important;font-size:.92rem!important;}
.stTextArea textarea:focus{border-color:rgba(129,140,248,.65)!important;
  box-shadow:0 0 0 3px rgba(99,102,241,.1)!important;}

/* ── BUTTONS ── */
.stButton>button{background:linear-gradient(135deg,#4f46e5,#7c3aed)!important;
  color:#fff!important;border:none!important;border-radius:12px!important;
  font-weight:700!important;transition:all .2s!important;}
.stButton>button:hover{transform:translateY(-2px)!important;
  box-shadow:0 8px 28px rgba(99,102,241,.4)!important;}

/* ── SIDEBAR ── */
[data-testid="stSidebar"]{background:rgba(3,6,14,.98)!important;
  border-right:1px solid rgba(99,102,241,.1)!important;}

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"]{background:rgba(8,16,32,.85);
  border-radius:16px;padding:6px;gap:4px;border:1px solid rgba(99,102,241,.13);}
.stTabs [data-baseweb="tab"]{border-radius:12px;color:#475569!important;
  font-weight:600;padding:10px 30px;font-size:.92rem;}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,#4f46e5,#7c3aed)!important;
  color:#fff!important;box-shadow:0 4px 16px rgba(99,102,241,.3)!important;}

/* ── SECTION HEADING ── */
.sh{font-size:1.22rem;font-weight:800;color:#e2e8f0;margin:1.5rem 0 1rem;
  display:flex;align-items:center;gap:8px;}
.sh span{color:#818cf8;}

/* ── DIVIDER ── */
.sec-div{height:1px;
  background:linear-gradient(90deg,transparent,rgba(99,102,241,.18),transparent);
  margin:2rem 0;}

/* ── FILE UPLOADER ── */
[data-testid="stFileUploader"]{background:rgba(8,16,32,.7)!important;
  border:1.5px dashed rgba(99,102,241,.28)!important;border-radius:16px!important;}

/* ── FOOTER ── */
.ft{text-align:center;padding:2.5rem;color:#1e293b;font-size:.73rem;
  border-top:1px solid rgba(99,102,241,.07);margin-top:2rem;}

hr{border-color:rgba(99,102,241,.1)!important;}
</style>
""", unsafe_allow_html=True)

DARK = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(8,16,32,.5)",
            font=dict(color="#94a3b8", family="Inter"), margin=dict(l=10,r=10,t=40,b=10))

EXAMPLES = {
    "💊 Aspirin":      "CC(=O)Oc1ccccc1C(=O)O",
    "☕ Caffeine":     "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "⚠️ Bisphenol A":  "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1",
    "☠️ Aflatoxin B1": "O=c1occc2c1cc1c(c2)OC2OC(=O)c3c(OC)cc4c(c3-2)OCO4",
    "💉 Paracetamol":  "CC(=O)Nc1ccc(O)cc1",
    "🔬 Ibuprofen":    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "🧪 Tamoxifen":    "CCC(=C(c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1",
}

# ── HELPERS ───────────────────────────────────────────────────────────────────
@st.cache_resource
def load_all_models():
    md = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "models")
    models = {}
    if not os.path.exists(md): return models
    # Sort by descending key length so NR_AR_LBD is checked before NR_AR
    sorted_tasks = sorted(TOX21_TASKS, key=lambda t: len(t), reverse=True)
    for path in glob.glob(os.path.join(md, "*.pkl")):
        base = os.path.basename(path).replace(".pkl", "")
        for t in sorted_tasks:
            task_key = t.replace("-", "_")
            if base == task_key or base.startswith(task_key + "_"):
                models[t] = load_model(path); break
    return models

@st.cache_data
def get_props(smiles):
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        mol = Chem.MolFromSmiles(smiles)
        if not mol: return {}
        return {"Mol. Weight": round(Descriptors.MolWt(mol), 2),
                "LogP":        round(Descriptors.MolLogP(mol), 3),
                "TPSA (Å²)":  round(Descriptors.TPSA(mol), 2),
                "H-Donors":    Descriptors.NumHDonors(mol),
                "H-Acceptors": Descriptors.NumHAcceptors(mol),
                "Rot. Bonds":  Descriptors.NumRotatableBonds(mol),
                "Arom. Rings": Descriptors.NumAromaticRings(mol),
                "Heavy Atoms": mol.GetNumHeavyAtoms()}
    except: return {}

@st.cache_data
def get_summary_stats():
    sumpath = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "outputs", "model_summary.csv")
    if os.path.exists(sumpath):
        df = pd.read_csv(sumpath)
        best = df[df["best"] == True]
        if not best.empty:
            return {
                "avg_auc":   round(best["roc_auc"].mean(), 3),
                "best_auc":  round(best["roc_auc"].max(), 4),
                "best_task": best.loc[best["roc_auc"].idxmax(), "task"],
            }
    return {}

def lipinski(p):
    return [("MW ≤ 500 Da",   p.get("Mol. Weight", 9999) <= 500),
            ("LogP ≤ 5",      p.get("LogP", 9999) <= 5),
            ("H-Donors ≤ 5",  p.get("H-Donors", 9999) <= 5),
            ("H-Accept ≤ 10", p.get("H-Acceptors", 9999) <= 10)]

def predict_one(smiles, models, thr):
    try: feat = featurize_single(smiles).reshape(1, -1)
    except Exception as e: return pd.DataFrame(), str(e)
    rows = []
    for task, model in models.items():
        try:
            prob = model.predict_proba(feat)[0][1]
            rows.append({"Endpoint": task, "Description": TASK_DESCRIPTIONS.get(task, ""),
                         "Prob": round(prob, 4),
                         "Prediction": "Toxic" if prob >= thr else "Non-toxic",
                         "Risk": "High" if prob > .7 else ("Medium" if prob > .4 else "Low")})
        except Exception as e:
            rows.append({"Endpoint": task, "Description": TASK_DESCRIPTIONS.get(task, ""),
                         "Prob": float("nan"), "Prediction": f"Error: {e}", "Risk": "Unknown"})
    return pd.DataFrame(rows), None

def radar_chart(df):
    cats = df["Endpoint"].tolist(); vals = df["Prob"].tolist()
    fig = go.Figure(go.Scatterpolar(r=vals+[vals[0]], theta=cats+[cats[0]], fill="toself",
        fillcolor="rgba(99,102,241,.18)", line=dict(color="#818cf8", width=2.5)))
    fig.update_layout(polar=dict(bgcolor="rgba(8,16,32,.6)",
        radialaxis=dict(visible=True, range=[0,1], color="#334155",
                        gridcolor="rgba(99,102,241,.13)", tickfont=dict(size=9)),
        angularaxis=dict(color="#64748b", gridcolor="rgba(99,102,241,.13)", tickfont=dict(size=10))),
        showlegend=False, height=420, **DARK)
    return fig

def gauge_chart(val, thr):
    c = "#ef4444" if val > .7 else ("#f59e0b" if val > .4 else "#10b981")
    fig = go.Figure(go.Indicator(mode="gauge+number+delta", value=round(val*100, 1),
        delta={"reference": thr*100, "suffix": "%"},
        number={"suffix": "%", "font": {"color": c, "size": 38, "family": "Inter"}},
        title={"text": "Overall Risk Score", "font": {"color": "#475569", "size": 12}},
        gauge={"axis": {"range": [0,100], "tickcolor": "#334155"},
               "bar": {"color": c, "thickness": .22},
               "bgcolor": "rgba(8,16,32,.5)", "borderwidth": 0,
               "steps": [{"range": [0,40], "color": "rgba(16,185,129,.09)"},
                          {"range": [40,70],"color": "rgba(245,158,11,.09)"},
                          {"range": [70,100],"color": "rgba(239,68,68,.09)"}],
               "threshold": {"line": {"color": "#818cf8", "width": 2},
                             "thickness": .8, "value": thr*100}}))
    fig.update_layout(height=290, **DARK)
    return fig

def html_report(smiles, props, pred_df, mol_img_b64):
    n_tx = (pred_df["Prediction"] == "Toxic").sum(); n_tot = len(pred_df)
    mean_prob = pred_df["Prob"].mean()
    risk_label = "HIGH" if mean_prob > .7 else ("MEDIUM" if mean_prob > .4 else "LOW")
    rc = {"HIGH": "#ef4444", "MEDIUM": "#f59e0b", "LOW": "#10b981"}[risk_label]
    rows = "".join(f"""<tr style="border-bottom:1px solid #1e293b">
    <td style="padding:10px;font-weight:600;color:#a5b4fc">{r.Endpoint}</td>
    <td style="padding:10px;color:#64748b;font-size:.85rem">{r.Description}</td>
    <td style="padding:10px;font-family:monospace;color:{'#f87171' if r.Risk=='High' else('#fbbf24' if r.Risk=='Medium' else '#34d399')}">{r.Prob:.1%}</td>
    <td style="padding:10px"><span style="background:{'#7f1d1d' if r.Risk=='High' else('#78350f' if r.Risk=='Medium' else '#064e3b')};color:{'#fca5a5' if r.Risk=='High' else('#fde68a' if r.Risk=='Medium' else '#6ee7b7')};padding:2px 10px;border-radius:6px;font-size:.8rem;font-weight:700">{r.Risk.upper()}</span></td>
    <td style="padding:10px;font-weight:700;color:{'#f87171' if r.Prediction=='Toxic' else '#34d399'}">{r.Prediction.upper()}</td>
    </tr>""" for r in pred_df.itertuples())
    prop_cells = "".join(f'<td style="padding:10px;text-align:center"><div style="font-size:1.4rem;font-weight:800;color:#818cf8">{v}</div><div style="font-size:.68rem;color:#475569;text-transform:uppercase;letter-spacing:.8px">{k}</div></td>' for k, v in props.items())
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>ToxiScan Report</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;700;900&display=swap" rel="stylesheet">
<style>body{{background:#020408;color:#e2e8f0;font-family:Inter,sans-serif;margin:0;padding:2rem}}
h1{{background:linear-gradient(90deg,#a5b4fc,#34d399);-webkit-background-clip:text;-webkit-text-fill-color:transparent;font-size:2.4rem;font-weight:900;margin-bottom:.3rem}}
table{{width:100%;border-collapse:collapse;background:rgba(10,20,40,.6);border-radius:12px;overflow:hidden}}
th{{background:rgba(99,102,241,.18);padding:12px 10px;text-align:left;font-size:.75rem;text-transform:uppercase;letter-spacing:.8px;color:#818cf8}}
</style></head><body>
<h1>🧬 ToxiScan AI Report</h1>
<p style="color:#475569;font-size:.85rem">Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} · CODECURE AI Hackathon</p>
<div style="background:rgba(10,20,40,.6);border:1px solid rgba(99,102,241,.18);border-radius:16px;padding:1.5rem;margin:1.5rem 0;display:flex;gap:2rem;align-items:center;flex-wrap:wrap">
  <img src="data:image/png;base64,{mol_img_b64}" style="border-radius:12px;max-width:280px">
  <div><div style="font-size:.75rem;color:#475569;text-transform:uppercase;letter-spacing:1px">SMILES</div>
  <div style="font-family:monospace;color:#a5b4fc;word-break:break-all;margin:.5rem 0;font-size:.9rem">{smiles}</div>
  <div style="font-size:2.8rem;font-weight:900;color:{rc}">{risk_label} RISK</div>
  <div style="color:#64748b;margin-top:.3rem">{n_tx} of {n_tot} endpoints flagged toxic</div></div>
</div>
<h2 style="color:#818cf8;margin-top:2rem">Molecular Properties</h2>
<table><tr>{prop_cells}</tr></table>
<h2 style="color:#818cf8;margin-top:2rem">Endpoint Results</h2>
<table><thead><tr><th>Endpoint</th><th>Description</th><th>Probability</th><th>Risk</th><th>Prediction</th></tr></thead>
<tbody>{rows}</tbody></table>
<p style="color:#1e293b;margin-top:3rem;font-size:.72rem">ToxiScan AI · Tox21 + RDKit + XGBoost + RandomForest + MLP</p>
</body></html>"""

# ── INIT ──────────────────────────────────────────────────────────────────────
models = load_all_models()
stats  = get_summary_stats()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧬 ToxiScan AI")
    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    thr        = st.slider("Toxicity threshold", .1, .9, .5, .05)
    show_radar = st.checkbox("Radar chart", True)
    show_cards = st.checkbox("Endpoint cards", True)
    show_lip   = st.checkbox("Lipinski Ro5", True)
    st.markdown("---")
    if not models:
        st.markdown('<div style="background:rgba(245,158,11,.1);border:1px solid rgba(245,158,11,.3);border-radius:10px;padding:.8rem;color:#fde68a;font-size:.85rem">⚠️ No trained models.<br>Run <code>python main.py</code></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div style="background:rgba(16,185,129,.1);border:1px solid rgba(16,185,129,.3);border-radius:10px;padding:.8rem;color:#6ee7b7;font-size:.85rem">✅ {len(models)} / {len(TOX21_TASKS)} models loaded</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**Stack**\n- 🧬 RDKit · ECFP4 + 2D\n- 🌲 Random Forest\n- ⚡ XGBoost\n- 🧠 MLP Neural Net\n\n**Data**\n- Tox21 · 7,831 compounds\n- 12 biological pathways")

# ── MEGA HERO ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="mega-hero">
  <h1 class="mega-title">🧬 ToxiScan AI</h1>
  <p class="mega-sub">Predict drug toxicity across 12 biological pathways using state-of-the-art machine learning. Fast, accurate, and built for research.</p>
</div>
""", unsafe_allow_html=True)

# ── LIVE STATS STRIP ──────────────────────────────────────────────────────────
avg_auc  = f"{stats['avg_auc']}"  if stats.get("avg_auc")  else "—"
best_auc = f"{stats['best_auc']}" if stats.get("best_auc") else "—"
best_task = stats.get("best_task", "—")

st.markdown(f"""
<div class="stats-strip">
  <div class="stat-item">
    <div class="stat-val">{len(models)}</div>
    <div class="stat-label">Models Loaded</div>
    <div class="stat-sub">of {len(TOX21_TASKS)} endpoints</div>
  </div>
  <div class="stat-item">
    <div class="stat-val">7,831</div>
    <div class="stat-label">Training Compounds</div>
    <div class="stat-sub">Tox21 dataset</div>
  </div>
  <div class="stat-item">
    <div class="stat-val">2,148</div>
    <div class="stat-label">Features / Molecule</div>
    <div class="stat-sub">ECFP4 + RDKit descriptors</div>
  </div>
  <div class="stat-item">
    <div class="stat-val g">{avg_auc}</div>
    <div class="stat-label">Avg ROC-AUC</div>
    <div class="stat-sub">across all endpoints</div>
  </div>
  <div class="stat-item">
    <div class="stat-val a">{best_auc}</div>
    <div class="stat-label">Best ROC-AUC</div>
    <div class="stat-sub">{best_task}</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── QUICK COMPOUND PICKER ─────────────────────────────────────────────────────
st.markdown("<div style='height:1.8rem'></div>", unsafe_allow_html=True)

with st.container():
    st.markdown('<div style="padding:0 .5rem"><p style="font-size:.68rem;color:#334155;text-transform:uppercase;letter-spacing:2px;font-weight:700;margin-bottom:.7rem">⚡ Quick Load — click any compound to analyze instantly</p></div>', unsafe_allow_html=True)
    qp_cols = st.columns(len(EXAMPLES))
    for i, (name, smi) in enumerate(EXAMPLES.items()):
        with qp_cols[i]:
            if st.button(name, key=f"qp_{i}", use_container_width=True):
                st.session_state["smi"]      = smi
                st.session_state["auto_run"] = True

st.markdown('<div class="sec-div" style="margin:1.2rem 0 1.5rem"></div>', unsafe_allow_html=True)

# ── TABS ─────────────────────────────────────────────────────────────────────
tab_single, tab_batch, tab_dash = st.tabs([
    "🔬  Single Molecule", "📦  Batch Analysis", "📊  Model Dashboard"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — SINGLE MOLECULE
# ══════════════════════════════════════════════════════════════════════════════
with tab_single:
    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="sh">🧪 <span>SMILES Input</span></div>', unsafe_allow_html=True)

    default  = st.session_state.get("smi", "")
    auto_run = st.session_state.pop("auto_run", False)

    smi_in = st.text_area("SMILES", value=default, height=90,
                           placeholder="Enter SMILES… e.g.  CC(=O)Oc1ccccc1C(=O)O  (Aspirin)",
                           label_visibility="collapsed", key="smi")

    c1, c2, _ = st.columns([1.6, 1, 5])
    with c1: run = st.button("🔍  Analyze Toxicity", use_container_width=True)
    with c2:
        if st.button("✕  Clear", use_container_width=True):
            st.session_state["smi"] = ""; st.rerun()

    if (run or auto_run) and smi_in.strip():
        smiles = smi_in.strip()
        if smiles_to_mol(smiles) is None:
            st.markdown('<div class="gc-red">❌ <b>Invalid SMILES string.</b> Please check your input and try again.</div>', unsafe_allow_html=True)
            st.stop()

        st.markdown('<div class="sec-div"></div>', unsafe_allow_html=True)
        st.markdown('<div class="sh">🔬 <span>Molecular Profile</span></div>', unsafe_allow_html=True)
        cs, cp = st.columns([1, 2], gap="large")
        mol_img_b64 = ""

        with cs:
            st.markdown('<div class="gc" style="text-align:center">', unsafe_allow_html=True)
            st.markdown("**2D Structure**")
            try:
                from rdkit import Chem; from rdkit.Chem import Draw
                m = Chem.MolFromSmiles(smiles)
                if m:
                    img = Draw.MolToImage(m, size=(360, 280)); buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    mol_img_b64 = base64.b64encode(buf.getvalue()).decode()
                    st.image(buf.getvalue(), use_container_width=True)
            except: st.info("Install RDKit + Pillow for structure rendering.")
            st.markdown(f'<div style="font-family:JetBrains Mono,monospace;font-size:.62rem;color:#1e293b;word-break:break-all;margin-top:8px">{smiles}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with cp:
            props = get_props(smiles)
            if props:
                items = list(props.items())
                r1 = st.columns(4); r2 = st.columns(4)
                for i, (k, v) in enumerate(items):
                    (r1 if i < 4 else r2)[i % 4].markdown(
                        f'<div class="mc"><div class="mv">{v}</div><div class="ml">{k}</div></div>',
                        unsafe_allow_html=True)
            if show_lip and props:
                st.markdown("<br>", unsafe_allow_html=True)
                rules = lipinski(props); ok = sum(1 for _, p in rules if p)
                rc2   = "#10b981" if ok == 4 else ("#f59e0b" if ok >= 2 else "#ef4444")
                badges = "".join(f'<span style="color:{"#34d399" if p else "#f87171"};margin-right:16px;font-weight:600">{"✓" if p else "✗"} {r}</span>' for r, p in rules)
                st.markdown(f'<div class="gc"><b style="color:{rc2}">💊 Lipinski Rule of 5 — {ok}/4 passed</b><div style="margin-top:10px">{badges}</div></div>', unsafe_allow_html=True)

        # ── Predict
        if not models:
            st.markdown('<div class="gc-amber">⚠️ No trained models found. Run <code>python main.py</code> first.</div>', unsafe_allow_html=True)
        else:
            with st.spinner("🧠 Running toxicity models across 12 endpoints…"):
                pred_df, err = predict_one(smiles, models, thr)
            if err or pred_df.empty:
                st.error(f"Prediction failed: {err}"); st.stop()

            valid_pred = pred_df[pred_df["Prob"].notna()]
            n_tx  = (valid_pred["Prediction"] == "Toxic").sum()
            n_tot = len(valid_pred)
            mp    = valid_pred["Prob"].mean() if not valid_pred.empty else 0
            mxp   = valid_pred["Prob"].max() if not valid_pred.empty else 0
            rl2   = "HIGH" if mp > .7 else ("MEDIUM" if mp > .4 else "LOW")
            rc3   = {"HIGH": "#ef4444", "MEDIUM": "#f59e0b", "LOW": "#10b981"}[rl2]
            bg    = {"HIGH": "rgba(127,29,29,.22)", "MEDIUM": "rgba(80,50,5,.22)", "LOW": "rgba(6,78,59,.22)"}[rl2]

            st.markdown('<div class="sec-div"></div>', unsafe_allow_html=True)
            st.markdown(f"""
<div style="background:{bg};border:1px solid {rc3}35;border-radius:22px;padding:2rem 2.5rem;margin-bottom:1.5rem">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:2rem">
    <div>
      <div style="font-size:.68rem;color:#334155;text-transform:uppercase;letter-spacing:2px;font-weight:700;margin-bottom:.4rem">Overall Risk Assessment</div>
      <div style="font-size:3.5rem;font-weight:900;color:{rc3};line-height:1">{rl2}</div>
    </div>
    <div style="text-align:center">
      <div style="font-size:2.4rem;font-weight:800;color:#f87171">{n_tx}</div>
      <div style="font-size:.66rem;color:#334155;text-transform:uppercase;font-weight:700;letter-spacing:1.2px;margin-top:4px">Toxic Endpoints</div>
    </div>
    <div style="text-align:center">
      <div style="font-size:2.4rem;font-weight:800;color:#34d399">{n_tot - n_tx}</div>
      <div style="font-size:.66rem;color:#334155;text-transform:uppercase;font-weight:700;letter-spacing:1.2px;margin-top:4px">Safe Endpoints</div>
    </div>
    <div style="text-align:center">
      <div style="font-size:2.4rem;font-weight:800;color:#60a5fa">{mxp:.0%}</div>
      <div style="font-size:.66rem;color:#334155;text-transform:uppercase;font-weight:700;letter-spacing:1.2px;margin-top:4px">Peak Probability</div>
    </div>
    <div style="text-align:center">
      <div style="font-size:2.4rem;font-weight:800;color:#a78bfa">{mp:.0%}</div>
      <div style="font-size:.66rem;color:#334155;text-transform:uppercase;font-weight:700;letter-spacing:1.2px;margin-top:4px">Mean Probability</div>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

            # Charts
            cc = st.columns([1.3, 1] if show_radar else [1])
            with cc[0]:
                sdf = valid_pred.sort_values("Prob", ascending=True)
                fig = go.Figure()
                for rk, col in [("High","#ef4444"),("Medium","#f59e0b"),("Low","#10b981")]:
                    m2 = sdf["Risk"] == rk
                    if m2.any():
                        s = sdf[m2]
                        fig.add_trace(go.Bar(x=s["Prob"], y=s["Endpoint"], orientation="h",
                            name=rk, marker_color=col, marker_opacity=.85,
                            text=[f"{p:.1%}" for p in s["Prob"]], textposition="outside",
                            textfont=dict(color="#64748b", size=11),
                            hovertemplate="<b>%{y}</b><br>Probability: %{x:.4f}<extra></extra>"))
                fig.add_vline(x=thr, line_dash="dash", line_color="#818cf8", line_width=1.5,
                              annotation_text=f"Threshold ({thr:.0%})", annotation_font_color="#818cf8")
                fig.update_layout(height=430,
                    xaxis=dict(range=[0,1.2], tickformat=".0%", color="#475569", gridcolor="rgba(99,102,241,.1)"),
                    yaxis=dict(color="#94a3b8", gridcolor="rgba(99,102,241,.1)"),
                    title=dict(text="Toxicity Probability by Endpoint", font=dict(color="#475569", size=13)),
                    legend=dict(orientation="h", y=1.06, x=.5, xanchor="center", font=dict(color="#94a3b8")),
                    **DARK)
                st.plotly_chart(fig, use_container_width=True)

            if show_radar and len(valid_pred) >= 3:
                with cc[1]:
                    st.plotly_chart(radar_chart(valid_pred), use_container_width=True)

            g1, g2 = st.columns(2)
            with g1: st.plotly_chart(gauge_chart(mp, thr), use_container_width=True)
            with g2:
                rc4 = valid_pred["Risk"].value_counts()
                fd = go.Figure(go.Pie(labels=rc4.index.tolist(), values=rc4.values.tolist(),
                    hole=.65, marker_colors=["#ef4444","#f59e0b","#10b981"],
                    textfont=dict(color="#e2e8f0", size=13)))
                fd.update_layout(height=290,
                    annotations=[dict(text="Risk Split", x=.5, y=.5, font=dict(color="#94a3b8", size=13), showarrow=False)],
                    legend=dict(orientation="h", y=-.12, font=dict(color="#94a3b8")), **DARK)
                st.plotly_chart(fd, use_container_width=True)

            # Endpoint cards
            if show_cards:
                st.markdown('<div class="sec-div"></div>', unsafe_allow_html=True)
                st.markdown('<div class="sh">🎯 <span>Endpoint Breakdown</span></div>', unsafe_allow_html=True)
                for _, row in pred_df.sort_values("Prob", ascending=False, na_position="last").iterrows():
                    tx  = row["Prediction"] == "Toxic"
                    pc  = "#f87171" if row["Risk"] == "High" else ("#fbbf24" if row["Risk"] == "Medium" else "#34d399")
                    bc  = {"High":"rh","Medium":"rm","Low":"rl"}.get(row["Risk"], "rl")
                    prob_str = f"{row['Prob']:.1%}" if pd.notna(row["Prob"]) else "ERR"
                    st.markdown(f"""
<div class="ep {'tx' if tx else 'sf'}">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <div>
      <div style="font-weight:700;font-size:.95rem;color:#e2e8f0">{"⚠️" if tx else "✅"} {row["Endpoint"]}</div>
      <div style="font-size:.74rem;color:#334155;margin-top:3px">{row["Description"]}</div>
    </div>
    <div style="display:flex;align-items:center;gap:14px">
      <span class="{bc}">{row["Risk"].upper()}</span>
      <span style="font-family:JetBrains Mono,monospace;font-size:1.05rem;font-weight:700;color:{pc}">{prob_str}</span>
      <span style="font-weight:700;color:{'#f87171' if tx else '#34d399'};font-size:.84rem;min-width:80px;text-align:right">{row["Prediction"].upper()}</span>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

            # Downloads
            st.markdown("<br>", unsafe_allow_html=True)
            d1, d2, _ = st.columns([1.4, 1.6, 4])
            with d1:
                st.download_button("⬇ Download CSV", pred_df.to_csv(index=False),
                                   "toxicity_prediction.csv", "text/csv")
            with d2:
                if mol_img_b64 and props:
                    report = html_report(smiles, props, pred_df, mol_img_b64)
                    st.download_button("📄 Download HTML Report", report,
                                       f"toxiscan_{datetime.datetime.now().strftime('%H%M%S')}.html", "text/html")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — BATCH
# ══════════════════════════════════════════════════════════════════════════════
with tab_batch:
    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="sh">📦 <span>Batch Molecule Analysis</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="gc">Upload a <b>CSV file</b> with a <code>smiles</code> column (and optionally a <code>name</code> column) to screen multiple compounds at once. All 12 toxicity endpoints are evaluated per molecule.</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

    if not models:
        st.markdown('<div class="gc-amber">⚠️ Train models first — run <code>python main.py</code></div>', unsafe_allow_html=True)
    elif uploaded:
        df_up = pd.read_csv(uploaded)
        if "smiles" not in df_up.columns:
            st.error("CSV must contain a 'smiles' column."); st.stop()

        st.markdown(f'<div class="gc-green">✅ <b>{len(df_up)} molecules detected.</b> Running predictions…</div>', unsafe_allow_html=True)
        prog        = st.progress(0)
        status_text = st.empty()
        results     = []

        for i, row in df_up.iterrows():
            smi  = str(row["smiles"]).strip()
            name = str(row["name"]) if "name" in row.index and pd.notna(row.get("name")) else f"Mol-{i+1}"
            status_text.markdown(f'<div style="color:#475569;font-size:.8rem">Processing {i+1}/{len(df_up)}: {name}</div>', unsafe_allow_html=True)
            mol2 = smiles_to_mol(smi)
            if mol2 is None:
                results.append({"Name":name,"SMILES":smi,"Valid":False,"N_Toxic":None,"Mean_Prob":None,"Max_Prob":None,"Risk":"Invalid"})
            else:
                pf, _ = predict_one(smi, models, thr)
                vp = pf[pf["Prob"].notna()] if not pf.empty else pf
                if vp.empty:
                    results.append({"Name":name,"SMILES":smi,"Valid":True,"N_Toxic":None,"Mean_Prob":None,"Max_Prob":None,"Risk":"Error"})
                else:
                    mp2 = vp["Prob"].mean()
                    results.append({"Name":name,"SMILES":smi,"Valid":True,
                                    "N_Toxic":    int((vp["Prediction"]=="Toxic").sum()),
                                    "Mean_Prob":  round(mp2, 4),
                                    "Max_Prob":   round(vp["Prob"].max(), 4),
                                    "Risk": "HIGH" if mp2>.7 else ("MEDIUM" if mp2>.4 else "LOW")})
            prog.progress((i+1)/len(df_up))

        status_text.empty(); prog.empty()
        rdf = pd.DataFrame(results)

        st.markdown('<div class="sec-div"></div>', unsafe_allow_html=True)
        s1, s2, s3, s4 = st.columns(4)
        s1.markdown(f'<div class="mc"><div class="mv">{len(rdf)}</div><div class="ml">Total</div></div>', unsafe_allow_html=True)
        s2.markdown(f'<div class="mc"><div class="mv" style="background:linear-gradient(135deg,#ef4444,#dc2626);-webkit-background-clip:text;-webkit-text-fill-color:transparent">{(rdf["Risk"]=="HIGH").sum()}</div><div class="ml">High Risk</div></div>', unsafe_allow_html=True)
        s3.markdown(f'<div class="mc"><div class="mv" style="background:linear-gradient(135deg,#f59e0b,#d97706);-webkit-background-clip:text;-webkit-text-fill-color:transparent">{(rdf["Risk"]=="MEDIUM").sum()}</div><div class="ml">Medium Risk</div></div>', unsafe_allow_html=True)
        s4.markdown(f'<div class="mc"><div class="mv" style="background:linear-gradient(135deg,#10b981,#059669);-webkit-background-clip:text;-webkit-text-fill-color:transparent">{(rdf["Risk"]=="LOW").sum()}</div><div class="ml">Low Risk</div></div>', unsafe_allow_html=True)

        valid = rdf[rdf["Valid"] == True]
        if not valid.empty:
            st.markdown("<br>", unsafe_allow_html=True)
            sorted_valid = valid.sort_values("Mean_Prob", ascending=False)
            fig_b = px.bar(sorted_valid, x="Name", y="Mean_Prob", color="Risk",
                color_discrete_map={"HIGH":"#ef4444","MEDIUM":"#f59e0b","LOW":"#10b981"},
                text=[f"{v:.0%}" for v in sorted_valid["Mean_Prob"]],
                title="Mean Toxicity Probability per Compound")
            fig_b.add_hline(y=thr, line_dash="dash", line_color="#818cf8",
                            annotation_text=f"Threshold ({thr:.0%})", annotation_font_color="#818cf8")
            fig_b.update_layout(height=440,
                xaxis=dict(color="#94a3b8"),
                yaxis=dict(color="#94a3b8", gridcolor="rgba(99,102,241,.1)", tickformat=".0%"),
                legend=dict(font=dict(color="#94a3b8")),
                title_font=dict(color="#475569", size=13), **DARK)
            st.plotly_chart(fig_b, use_container_width=True)

        st.dataframe(rdf, use_container_width=True)
        st.download_button("⬇ Download Batch Results", rdf.to_csv(index=False), "batch_toxicity.csv", "text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
with tab_dash:
    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="sh">📈 <span>Model Performance Dashboard</span></div>', unsafe_allow_html=True)
    sumpath = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "model_summary.csv")

    if os.path.exists(sumpath):
        sdf2 = pd.read_csv(sumpath)

        # Top summary cards
        best_rows = sdf2[sdf2["best"] == True]
        if not best_rows.empty:
            p1, p2, p3, p4 = st.columns(4)
            p1.markdown(f'<div class="mc"><div class="mv" style="background:linear-gradient(135deg,#34d399,#10b981);-webkit-background-clip:text;-webkit-text-fill-color:transparent">{best_rows["roc_auc"].mean():.3f}</div><div class="ml">Avg ROC-AUC</div></div>', unsafe_allow_html=True)
            p2.markdown(f'<div class="mc"><div class="mv" style="background:linear-gradient(135deg,#fbbf24,#f59e0b);-webkit-background-clip:text;-webkit-text-fill-color:transparent">{best_rows["roc_auc"].max():.4f}</div><div class="ml">Best ROC-AUC</div></div>', unsafe_allow_html=True)
            p3.markdown(f'<div class="mc"><div class="mv">{len(best_rows)}</div><div class="ml">Endpoints Trained</div></div>', unsafe_allow_html=True)
            rf_wins = (best_rows["model"] == "RandomForest").sum()
            xgb_wins = (best_rows["model"] == "XGBoost").sum()
            p4.markdown(f'<div class="mc"><div class="mv" style="font-size:1.1rem;padding-top:.4rem">RF:{rf_wins} · XGB:{xgb_wins}</div><div class="ml">Best Model Wins</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        t1, t2, t3 = st.tabs(["🗺️ AUC Heatmap", "📊 Model Comparison", "🖼️ Plots Gallery"])

        with t1:
            piv = sdf2.pivot(index="task", columns="model", values="roc_auc")
            fh  = px.imshow(piv, text_auto=".3f",
                color_continuous_scale=[[0,"#0f172a"],[.5,"#4f46e5"],[1,"#34d399"]],
                zmin=.5, zmax=1., aspect="auto",
                title="ROC-AUC by Task × Model")
            fh.update_layout(height=520, **DARK,
                coloraxis_colorbar=dict(tickfont=dict(color="#94a3b8")),
                title_font=dict(color="#475569", size=13))
            fh.update_traces(textfont=dict(color="white", size=12))
            st.plotly_chart(fh, use_container_width=True)

        with t2:
            fg = px.bar(sdf2, x="task", y="roc_auc", color="model", barmode="group",
                color_discrete_map={"RandomForest":"#60a5fa","XGBoost":"#f87171","MLP":"#34d399"},
                title="ROC-AUC Comparison Across All Models")
            fg.update_layout(xaxis_tickangle=-35, height=480,
                xaxis=dict(color="#94a3b8"),
                yaxis=dict(color="#94a3b8", gridcolor="rgba(99,102,241,.1)", range=[0,1.05]),
                legend=dict(font=dict(color="#94a3b8")),
                title_font=dict(color="#475569", size=13), **DARK)
            st.plotly_chart(fg, use_container_width=True)

        with t3:
            pd2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "plots")
            if os.path.exists(pd2):
                plots = sorted([f for f in os.listdir(pd2) if f.endswith(".png")])
                if plots:
                    cols2 = st.columns(2)
                    for i, pf2 in enumerate(plots):
                        with cols2[i % 2]:
                            st.image(os.path.join(pd2, pf2),
                                     caption=pf2.replace("_"," ").replace(".png",""),
                                     use_container_width=True)
                else: st.info("No plots yet — run `python main.py`")
            else: st.info("Run `python main.py` to generate plots.")
    else:
        st.markdown('<div class="gc" style="text-align:center;padding:4rem"><div style="font-size:4rem">📭</div><div style="color:#334155;margin-top:1rem;font-size:1.05rem">No model data yet.<br>Run <code>python main.py</code> to train models and generate results.</div></div>', unsafe_allow_html=True)

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown('<div class="ft">🧬 <b>ToxiScan AI</b> · CODECURE AI Hackathon · Tox21 Dataset · RDKit + Scikit-learn + XGBoost · ECFP4 + RDKit 2D Descriptors</div>', unsafe_allow_html=True)
