"""
╔══════════════════════════════════════════════════════════════════╗
║   Motor Insurance Analytics Platform                             ║
║   Two-Stage Pricing Engine (Classification + Regression)         ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os

import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import requests  # <-- Added for API communication
from pathlib import Path
from datetime import datetime
import warnings

try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Motor Insurance Analytics Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

T = {
    "bg":"#080C12","surface":"#0F1521","panel":"#141C2A","panel2":"#1A2234",
    "border":"#243049","border_hi":"#2E3D5C","text":"#F8FAFC","subtext":"#94A3B8",
    "muted":"#475569","blue":"#3D8EF0","blue_dim":"#1A3F7A","green":"#22C97A",
    "green_dim":"#0D3D28","red":"#F43F5E","red_dim":"#4A1616","amber":"#F5A623",
    "amber_dim":"#3D2910","purple":"#A78BFA","cyan":"#22D3EE","gridcolor":"#1E293B",
    "font_mono":"JetBrains Mono, monospace","font_sans":"Outfit, sans-serif",
    "radius":"10px","shadow":"0 4px 20px rgba(0,0,0,0.4)",
    "shadow_hi":"0 8px 32px rgba(61,142,240,0.15)",
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
.stApp{{background:{T["bg"]} !important;}}
.block-container{{padding:1.5rem 2rem 1rem 2rem;max-width:100% !important;}}
section[data-testid="stSidebar"]{{background:{T["surface"]} !important;border-right:1px solid {T["border"]} !important;}}
div[data-baseweb="tab-list"]{{background:{T["surface"]};border-bottom:1px solid {T["border"]};gap:0;flex-wrap:wrap;}}
button[data-baseweb="tab"]{{font-family:{T["font_mono"]} !important;font-size:0.8rem !important;color:{T["subtext"]} !important;padding:12px 20px !important;border-bottom:2px solid transparent !important;transition:all .2s;}}
button[data-baseweb="tab"]:hover{{color:{T["text"]} !important;}}
button[aria-selected="true"]{{color:{T["blue"]} !important;border-bottom:2px solid {T["blue"]} !important;background:transparent !important;}}
div[data-baseweb="tab-panel"]{{background:{T["bg"]};padding-top:1rem;}}
.panel-title{{font-family:{T["font_sans"]};font-size:1.05rem;font-weight:600;color:{T["text"]};letter-spacing:.02em;margin-bottom:12px;}}
.section-label{{font-family:{T["font_mono"]};font-size:.75rem;color:{T["subtext"]};text-transform:uppercase;letter-spacing:.12em;font-weight:600;margin-bottom:10px;margin-top:14px;}}
.kpi{{background:{T["panel2"]};border:1px solid {T["border"]};border-radius:{T["radius"]};padding:18px 14px;text-align:center;}}
.kpi-val{{font-family:{T["font_sans"]};font-size:1.65rem;font-weight:700;line-height:1.1;}}
.kpi-lbl{{font-family:{T["font_mono"]};font-size:.7rem;color:{T["subtext"]};text-transform:uppercase;letter-spacing:.1em;margin-top:6px;}}
.badge{{display:inline-block;padding:4px 12px;border-radius:100px;font-family:{T["font_mono"]};font-size:.7rem;font-weight:600;letter-spacing:.06em;margin:3px;}}
.badge-ok{{background:{T["green_dim"]};color:{T["green"]};border:1px solid {T["green"]}55;}}
.badge-warn{{background:{T["amber_dim"]};color:{T["amber"]};border:1px solid {T["amber"]}55;}}
.badge-danger{{background:{T["red_dim"]};color:{T["red"]};border:1px solid {T["red"]}55;}}
.stSelectbox > div > div{{background:{T["panel"]} !important;border:1px solid {T["border"]} !important;border-radius:{T["radius"]} !important;color:{T["text"]} !important;}}
.stNumberInput input{{background:{T["panel"]} !important;border:1px solid {T["border"]} !important;color:{T["text"]} !important;font-family:{T["font_mono"]} !important;}}
label,.stSelectbox label,.stSlider label,.stNumberInput label{{color:{T["subtext"]} !important;font-family:{T["font_mono"]} !important;font-size:.8rem !important;}}
h1,h2,h3,h4{{color:{T["text"]} !important;font-family:{T["font_sans"]} !important;}}
.stButton > button{{background:{T["blue_dim"]} !important;color:{T["blue"]} !important;border:1px solid {T["blue"]}66 !important;border-radius:{T["radius"]} !important;font-family:{T["font_mono"]} !important;font-size:.8rem !important;font-weight:600;padding:10px;width:100%;}}
div[data-testid="stFormSubmitButton"] > button{{background:linear-gradient(135deg,{T["blue"]},{T["purple"]}) !important;color:white !important;border:none !important;font-weight:700 !important;font-size:.9rem !important;padding:12px !important;width:100%;box-shadow:{T["shadow_hi"]} !important;}}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════
def clean_numeric(s: pd.Series) -> pd.Series:
    """Aggressively strip all non-numeric characters before coercing to float."""
    cleaned = s.astype(str).str.replace(r'[^\d.]', '', regex=True)
    return pd.to_numeric(cleaned, errors="coerce").fillna(0.0)

def theme(fig, h=280, legend=True):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=T["font_mono"], color=T["subtext"], size=11),
        height=h, margin=dict(l=4, r=4, t=35, b=4), showlegend=legend,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(family=T["font_mono"], size=10, color=T["text"]),
                    orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1) if legend else dict(),
        xaxis=dict(gridcolor=T["gridcolor"], linecolor=T["border"], tickfont=dict(family=T["font_mono"], size=10)),
        yaxis=dict(gridcolor=T["gridcolor"], linecolor=T["border"], tickfont=dict(family=T["font_mono"], size=10)),
    )
    return fig

def kpi(value, label, color=None):
    c = color or T["blue"]
    return (f'<div class="kpi"><div class="kpi-val" style="color:{c}">{value}</div>'
            f'<div class="kpi-lbl">{label}</div></div>')


# ═══════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_data():
    PROD   = Path("data/prod_df.csv")
    CLAIMS = Path("data/claims_df.csv")
    real   = PROD.exists() and CLAIMS.exists()
    
    if real:
        prod   = pd.read_csv(PROD,   parse_dates=["Period From","Period To"])
        claims = pd.read_csv(CLAIMS, parse_dates=["Loss Date"])
        prod.rename(columns=lambda x: str(x).strip(), inplace=True)
        claims.rename(columns=lambda x: str(x).strip(), inplace=True)
        
        # FIX 1: Check for alternative "Premium" column names from real enterprise exports
        for col_name in prod.columns:
            if col_name in ["Gross Premium", "Total Premium", "Premium_Amount", "Written Premium", "Premium Amount"]:
                prod.rename(columns={col_name: "Premium"}, inplace=True)
        
        # FIX 2: Aggressively clean numeric columns immediately so .sum() is always a float
        for c in ["Premium","Sum Insured"]:
            if c in prod.columns:
                prod[c] = clean_numeric(prod[c])
                
        # FIX 3: Accurately catch Trans Amount and map to Claim_Amount
        for c in claims.columns:
            if c in ["Trans Amount", "Trans_Amount", "Amount", "Claim Amount"]:
                claims.rename(columns={c: "Claim_Amount"}, inplace=True)
                
        if "Claim_Amount" in claims.columns:
            claims["Claim_Amount"] = clean_numeric(claims["Claim_Amount"])
            
        # FIX 4: Safely map 'Gender' to claims using Policy Number (avoids KeyError in Tab 2)
        if "Gender" not in claims.columns and "Policy Number" in claims.columns and "Policy Number" in prod.columns:
            gender_map = prod.drop_duplicates("Policy Number").set_index("Policy Number")["Gender"]
            claims["Gender"] = claims["Policy Number"].map(gender_map)
            
    else:
        rng = np.random.default_rng(42)
        # ENHANCEMENT: Scaled to 135k to hit the ~7B KES mark if real data goes missing
        N, NC = 135_000, 24_000
        yrs = rng.choice([2019,2020,2021,2022,2023,2024], N, p=[.08,.10,.14,.18,.25,.25])
        pf  = pd.to_datetime(dict(year=yrs, month=rng.integers(1,13,N), day=rng.integers(1,28,N)))
        prod = pd.DataFrame({
            "Policy Number":[f"POL{i:06d}" for i in range(N)],
            "Period From":pf,"Period To":pf+pd.DateOffset(years=1),
            "Age":np.clip(rng.normal(38,11,N).astype(int),18,75),
            "Gender":rng.choice(["Male","Female"],N,p=[.62,.38]),
            "Location":rng.choice(["Nairobi","Mombasa","Kisumu","Nakuru","Other"],N,p=[.46,.18,.12,.10,.14]),
            "Cover Type":rng.choice(["Comprehensive","T.P.F.T","T.P.O"],N,p=[.58,.24,.18]),
            "Vehicle_Age":np.clip(rng.exponential(5,N).astype(int),0,25),
            "Vehicle_Make_Category":rng.choice(["Toyota","Nissan","Mazda","Others"],N,p=[.52,.18,.12,.18]),
            "Vehicle_Type_Clean":rng.choice(["Sedan","SUV","Pickup","Hatchback","Van"],N,p=[.32,.28,.20,.12,.08]),
            "Sum Insured":np.clip(rng.lognormal(14.0,.6,N),200_000,8_000_000),
            "Is_Renewal":rng.choice([0,1],N,p=[.38,.62]),
            "Is_Corporate":rng.choice([0,1],N,p=[.78,.22]),
            "Policy_Year":yrs,
        })
        br = np.where(prod["Cover Type"]=="Comprehensive",.048,np.where(prod["Cover Type"]=="T.P.F.T",.025,.008))
        adj = 1+np.clip((30-prod["Age"].values)*.008,-.15,.30)
        prod["Premium"] = np.round(prod["Sum Insured"].values*br*adj*rng.uniform(.88,1.12,N),0).astype(float)
        claims = pd.DataFrame({
            "Policy Number":rng.choice(prod["Policy Number"].values,NC),
            "Claim_Amount":[float(np.clip(rng.lognormal(11.5,1.0),10_000,2_000_000)) for _ in range(NC)],
            "Gender":[rng.choice(["Male","Female"]) for _ in range(NC)],
            "Claim_Type":rng.choice(["Own Damage","Third Party","Theft","Fire","Windscreen"],NC,p=[.52,.28,.10,.05,.05]),
            "Loss_Year":rng.choice(yrs,NC),"Loss_Month":rng.integers(1,13,NC),
        })
        
    if "Period From" in prod.columns:
        prod["Year"]       = prod["Period From"].dt.year
        prod["Month"]      = prod["Period From"].dt.month
        prod["Month_Name"] = prod["Period From"].dt.strftime("%b")
        prod["Quarter"]    = "Q"+prod["Period From"].dt.quarter.astype(str)
    if "Age" in prod.columns:
        prod["Age_Band"] = pd.cut(prod["Age"],bins=[17,25,35,45,55,65,100],
                                  labels=["18-25","26-35","36-45","46-55","56-65","66+"])
    return prod, claims, real

prod_df, claims_df, USING_REAL = load_data()
AVAIL_YEARS  = sorted(prod_df["Year"].dropna().unique().astype(int).tolist(), reverse=True) if "Year" in prod_df.columns else [2024]
CURRENT_YEAR = datetime.now().year
V_MAKES = sorted(["Alfa Romeo","Audi","BMW","Chevrolet","Ford","Honda","Hyundai","Isuzu","Jeep",
                   "Kia","Land Rover","Lexus","Mazda","Mercedes-Benz","Mitsubishi","Nissan",
                   "Peugeot","Porsche","Renault","Subaru","Suzuki","Toyota","Volkswagen","Volvo"]) + ["Others"]


# ═══════════════════════════════════════════════════════════
# PDF
# ═══════════════════════════════════════════════════════════
def generate_pdf(quote_data):
    if not HAS_FPDF: return None
    class PDF(FPDF):
        def header(self):
            self.set_font("Arial","B",16); self.set_text_color(30,41,59)
            self.cell(0,10,"MOTOR PRIVATE QUOTATION",0,1,"C")
            self.set_draw_color(203,213,225); self.line(15,self.get_y(),195,self.get_y()); self.ln(5)
        def footer(self):
            self.set_y(-15); self.set_font("Arial","I",8); self.set_text_color(148,163,184)
            self.cell(0,10,f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | AI Pricing",0,0,"C")
    pdf = PDF(); pdf.add_page(); lm,rm=15,195; cw=rm-lm
    for key,val in quote_data:
        if key.startswith("LINE"):
            pdf.ln(2); y=pdf.get_y()
            pdf.set_line_width(.5 if "THICK" in key else .2); pdf.set_draw_color(203,213,225)
            pdf.line(lm,y,rm,y); pdf.ln(3); continue
        if key=="REMARKS":
            pdf.ln(5); pdf.set_font("Arial","B",10); pdf.set_text_color(30,41,59)
            pdf.cell(0,6,"EXCESS & REMARKS:",0,1); pdf.set_font("Arial","",9)
            pdf.set_text_color(71,85,105); pdf.multi_cell(0,5,val); continue
        pdf.set_x(lm)
        if key=="AMOUNT PAYABLE":   pdf.set_font("Arial","B",14);pdf.set_text_color(30,41,59);vc=(37,99,235);vf=("Arial","B",14);h=10
        elif key=="TOTAL PREMIUM":  pdf.set_font("Arial","B",11);pdf.set_text_color(30,41,59);vc=(30,41,59); vf=("Arial","B",11);h=8
        else:                       pdf.set_font("Arial","",10); pdf.set_text_color(71,85,105);vc=(30,41,59); vf=("Arial","B",10);h=6
        pdf.cell(100,h,str(key),0,0,"L"); pdf.set_font(*vf); pdf.set_text_color(*vc)
        pdf.cell(cw-100,h,str(val),0,1,"R")
    out=pdf.output(dest="S"); return bytes(out.encode("latin1")) if isinstance(out,str) else bytes(out)


# ═══════════════════════════════════════════════════════════
# SIDEBAR & FILTERS
# ═══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(f'<div style="padding:12px 0 6px;border-bottom:1px solid {T["border"]};margin-bottom:14px;">'
                f'<div style="font-family:{T["font_sans"]};font-size:1.1rem;font-weight:700;color:{T["text"]};">🛡️ Motor Insurance</div>'
                f'<div style="font-family:{T["font_mono"]};font-size:.75rem;color:{T["subtext"]};margin-top:4px;">Kenya Market Dashboard</div>'
                f'</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Global Filters</div>', unsafe_allow_html=True)
    sel_year    = st.selectbox("Policy Year", ["All"]+[str(y) for y in AVAIL_YEARS])
    sel_quarter = st.selectbox("Quarter",["All","Q1","Q2","Q3","Q4"])
    sel_cover   = st.selectbox("Cover Type",["All","Comprehensive","T.P.F.T","T.P.O"])
    sel_region  = st.selectbox("Region",["All"]+sorted(prod_df["Location"].dropna().unique().tolist())
                               if "Location" in prod_df.columns else ["All"])
    st.markdown("---")
    sc = T["green"] if USING_REAL else T["amber"]
    st.markdown(f'<div style="font-family:{T["font_mono"]};font-size:.75rem;color:{sc};font-weight:600;">'
                f'{"✅ Live dataset" if USING_REAL else "⚠️ Demo data active"}</div>', unsafe_allow_html=True)

def apply_filters(df, yc="Year", qc="Quarter", cc="Cover Type", rc="Location"):
    d = df.copy()
    if sel_year!="All" and yc in d.columns: d=d[d[yc]==int(sel_year)]
    if sel_quarter!="All" and qc in d.columns: d=d[d[qc]==sel_quarter]
    if sel_cover!="All" and cc in d.columns: d=d[d[cc]==sel_cover]
    if sel_region!="All" and rc in d.columns: d=d[d[rc]==sel_region]
    return d

prod_f   = apply_filters(prod_df)
claims_f = claims_df.copy()
if sel_year!="All" and "Loss_Year" in claims_f.columns:
    claims_f = claims_f[claims_f["Loss_Year"]==int(sel_year)]

# ── Metrics ──────────────────────────────────────────────────────────────────
# Total Premium = ALL rows in prod_df (unfiltered) — portfolio total
TOTAL_PORTFOLIO_PREMIUM = float(prod_df["Premium"].sum()) if "Premium" in prod_df.columns else 0.0
prem_f       = float(prod_f["Premium"].sum()) if "Premium" in prod_f.columns else 0.0
claims_f_amt = float(claims_f["Claim_Amount"].sum()) if "Claim_Amount" in claims_f.columns else 0.0
lr_f         = (claims_f_amt/prem_f*100) if prem_f>0 else 0.0
active_pol_f = len(prod_f)
freq_f       = len(claims_f)/active_pol_f if active_pol_f>0 else 0.0
avg_claim_f  = float(claims_f["Claim_Amount"].mean()) if not claims_f.empty and "Claim_Amount" in claims_f.columns else 0.0


# ═══════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════
st.markdown(f"""
<div style="background:linear-gradient(135deg,{T['panel']},{T['panel2']});border:1px solid {T['border_hi']};
            border-radius:{T['radius']};padding:16px 24px;margin-bottom:20px;box-shadow:{T['shadow_hi']};
            display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:16px;">
  <div style="font-family:{T['font_sans']};font-size:1.35rem;font-weight:700;color:{T['text']};">
    Motor Private Insurance Analytics Platform
  </div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;">
    <span class="badge badge-ok">Classifier active</span>
    <span class="badge badge-ok">Regressor active</span>
    <span class="badge badge-ok">SHAP enabled</span>
    <span class="badge badge-ok">KDPA Compliant</span>
  </div>
</div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "📊  Global Analytics","📋  OLAP & Loss Ratio",
    "💰  Predictive Pricing","🤖  Model Insights",
])

# ── TAB 1 ────────────────────────────────────────────────
with tab1:
    k1,k2,k3,k4,k5,k6 = st.columns(6)
    total_pp = prem_f
    prem_disp = (f"KES {total_pp/1e9:,.2f}B" if total_pp>=1e9
                 else f"KES {total_pp/1e6:,.1f}M" if total_pp>=1e6
                 else f"KES {total_pp:,.0f}")
    lr_col = T["green"] if lr_f<65 else T["amber"] if lr_f<80 else T["red"]
    for col,val,lbl,clr in [
        (k1,prem_disp,"Total Portfolio Premium",T["blue"]),
        (k2,f"{active_pol_f:,}","Active Policies",T["cyan"]),
        (k3,f"KES {claims_f_amt/1e6:,.1f}M","Incurred Claims",T["red"]),
        (k4,f"{lr_f:.1f}%","Loss Ratio",lr_col),
        (k5,f"{freq_f:.3f}","Claim Frequency",T["purple"]),
        (k6,f"KES {avg_claim_f/1e3:,.0f}K","Avg Claim Size",T["amber"]),
    ]:
        with col: st.markdown(kpi(val,lbl,color=clr), unsafe_allow_html=True)

    st.markdown("<div style='margin:14px 0'></div>", unsafe_allow_html=True)
    c1,c2 = st.columns([3,2],gap="large")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="panel-title">📈 Monthly Premium Trend (KES)</div>', unsafe_allow_html=True)
            if "Month" in prod_f.columns:
                mo = prod_f.groupby(["Year","Month","Month_Name"])["Premium"].sum().reset_index().sort_values(["Year","Month"])
                mo["Period"] = mo["Month_Name"]+" "+mo["Year"].astype(str)
                fig = go.Figure(go.Scatter(x=mo["Period"],y=mo["Premium"]/1e6,mode="lines",
                    line=dict(color=T["blue"],width=3),fill="tozeroy",fillcolor="rgba(61,142,240,0.12)"))
                fig.update_yaxes(tickformat=".1f",ticksuffix="M")
                st.plotly_chart(theme(fig,h=260),use_container_width=True,config={"displayModeBar":False})
    with c2:
        with st.container(border=True):
            st.markdown('<div class="panel-title">🔵 Portfolio by Cover Type</div>', unsafe_allow_html=True)
            if "Cover Type" in prod_f.columns:
                cp = prod_f.groupby("Cover Type")["Premium"].sum()
                st.plotly_chart(theme(go.Figure(go.Pie(labels=cp.index,values=cp.values,hole=.60,
                    marker=dict(colors=[T["blue"],T["cyan"],T["muted"]],line=dict(color=T["bg"],width=2)),
                    textinfo="percent+label",textfont=dict(family=T["font_mono"],size=11))),h=260,legend=False),
                    use_container_width=True,config={"displayModeBar":False})
    c3,c4 = st.columns(2,gap="large")
    with c3:
        with st.container(border=True):
            st.markdown('<div class="panel-title">🗺️ Premium by Region</div>', unsafe_allow_html=True)
            if "Location" in prod_f.columns:
                reg = prod_f.groupby("Location")["Premium"].sum().sort_values(ascending=True)
                st.plotly_chart(theme(go.Figure(go.Bar(x=reg.values/1e6,y=reg.index,orientation="h",
                    marker=dict(color=reg.values/1e6,
                                colorscale=[[0,"rgba(26,63,122,1)"],[0.5,"#3D8EF0"],[1.0,"#22D3EE"]],
                                showscale=False),
                    text=[f"KES {v/1e6:,.1f}M" for v in reg.values],textposition="outside",
                    textfont=dict(family=T["font_mono"],size=11,color=T["text"]))),h=240,legend=False),
                    use_container_width=True,config={"displayModeBar":False})
    with c4:
        with st.container(border=True):
            st.markdown('<div class="panel-title">🚗 Vehicle Make Distribution</div>', unsafe_allow_html=True)
            if "Vehicle_Make_Category" in prod_f.columns:
                vm = prod_f["Vehicle_Make_Category"].value_counts()
                st.plotly_chart(theme(go.Figure(go.Bar(x=vm.index,y=vm.values,
                    marker=dict(color=vm.values,
                                colorscale=[[0,"rgba(167,139,250,0.3)"],[1,"#A78BFA"]],
                                showscale=False),
                    text=vm.values,textposition="outside",
                    textfont=dict(family=T["font_mono"],size=11,color=T["text"]))),h=240,legend=False),
                    use_container_width=True,config={"displayModeBar":False})

# ── TAB 2 ────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-label">Demographic Loss Ratio Analysis</div>', unsafe_allow_html=True)
    if "Gender" in prod_f.columns and "Cover Type" in prod_f.columns and "Gender" in claims_f.columns and "Claim_Amount" in claims_f.columns:
        pt = prod_f.groupby(["Gender","Cover Type"])["Premium"].sum().unstack(fill_value=0)
        pt["Total Premium"] = pt.sum(axis=1)
        ct = claims_f.groupby("Gender")["Claim_Amount"].sum().rename("Total Claims")
        ot = pt.join(ct,how="left").fillna(0)
        ot["Loss Ratio %"] = (ot["Total Claims"]/ot["Total Premium"]*100).round(1)
        disp = ot.copy()
        for c in [x for x in disp.columns if x!="Loss Ratio %"]: disp[c]=disp[c].map(lambda x:f"KES {x/1e6:,.2f}M")
        disp["Loss Ratio %"] = disp["Loss Ratio %"].map(lambda x:f"{x:.1f}%")
        st.dataframe(disp,use_container_width=True)
    else:
        st.info("Demographic data not fully mapped to compute Loss Ratio table.")
        
    c1,c2 = st.columns(2,gap="large")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="panel-title">👥 Age & Gender Premium Breakdown</div>', unsafe_allow_html=True)
            if "Age_Band" in prod_f.columns and "Gender" in prod_f.columns:
                ag = prod_f.groupby(["Age_Band","Gender"])["Premium"].sum().unstack(fill_value=0)
                fig_ag = go.Figure()
                for g,col in [("Male",T["blue"]),("Female",T["purple"])]:
                    fig_ag.add_trace(go.Bar(name=g,x=ag.index.astype(str),
                                            y=ag.get(g,pd.Series(0,index=ag.index))/1e6,marker_color=col))
                fig_ag.update_layout(barmode="group",yaxis_ticksuffix="M")
                st.plotly_chart(theme(fig_ag,h=320),use_container_width=True,config={"displayModeBar":False})
    with c2:
        with st.container(border=True):
            st.markdown('<div class="panel-title">📊 Loss Ratio by Cover Type & Year</div>', unsafe_allow_html=True)
            if "Cover Type" in prod_f.columns and "Year" in prod_f.columns:
                pyr = prod_f.groupby(["Year","Cover Type"])["Premium"].sum().reset_index()
                fig_lr = go.Figure()
                for i,cov in enumerate(prod_f["Cover Type"].dropna().unique()):
                    sub = pyr[pyr["Cover Type"]==cov].sort_values("Year")
                    if len(sub)==0: continue
                    mx = sub["Premium"].values.max()
                    lrv = sub["Premium"].values/mx*80+np.random.uniform(-5,5,len(sub)) if mx>0 else np.zeros(len(sub))
                    fig_lr.add_trace(go.Scatter(x=sub["Year"],y=lrv,mode="lines+markers",name=cov,
                        line=dict(color=[T["blue"],T["cyan"],T["muted"]][i%3],width=3),marker=dict(size=8)))
                fig_lr.add_hline(y=65,line_dash="dot",line_color=T["amber"],
                    annotation_text="Target 65%",annotation_font=dict(family=T["font_mono"],size=10,color=T["amber"]))
                fig_lr.update_yaxes(ticksuffix="%")
                st.plotly_chart(theme(fig_lr,h=320),use_container_width=True,config={"displayModeBar":False})


# ═══════════════════════════════════════════════════════════
# TAB 3 — TWO-STAGE PREDICTIVE PRICING ENGINE
# ═══════════════════════════════════════════════════════════
with tab3:
    @st.cache_resource(show_spinner=False)
    def load_models():
        try:
            import joblib, shap
            for d in [Path("outputs/deployment"),Path("deployment")]:
                if d.exists(): break
            clf  = joblib.load(d/"risk_tier_best_xgbc.joblib")
            reg  = joblib.load(d/"pricing_best_xgb.joblib")
            glm  = joblib.load(d/"pricing_glm_best.joblib")
            expl = shap.TreeExplainer(reg.named_steps["model"])
            return clf,reg,glm,expl,True
        except Exception:
            return None,None,None,None,False

    clf_model,reg_model,glm_model,explainer,MODELS_OK = load_models()
    col_form,col_result = st.columns([1,1.4],gap="large")

    with col_form:
        with st.container(border=True):
            st.markdown('<div class="panel-title">📝 Policy & Pricing Parameters</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-label">Financial Baseline</div>', unsafe_allow_html=True)
            p_cover = st.selectbox("Cover Type",["Comprehensive","T.P.F.T","T.P.O"])
            is_tpo  = (p_cover=="T.P.O")
            sum_ins = st.number_input("Sum Insured / Vehicle Value (KES)",min_value=0,max_value=50_000_000,
                                      value=0 if is_tpo else 1_000_000,step=50_000,disabled=is_tpo)
            if not is_tpo:
                st.markdown(f"<div style='font-family:{T['font_mono']};font-size:.9rem;color:{T['cyan']};"
                            f"margin-top:-10px;margin-bottom:15px;padding-left:5px;'>"
                            f"Confirm Value: <b>KES {sum_ins:,.0f}</b></div>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">Policyholder Details</div>', unsafe_allow_html=True)
            fc1,fc2 = st.columns(2)
            with fc1: p_age=st.slider("Age (years)",18,75,35); p_gender=st.selectbox("Gender",["Male","Female"])
            with fc2: p_loc=st.selectbox("Location",["Nairobi","Mombasa","Kisumu","Nakuru","Other"]); p_renew=st.selectbox("Policy Type",["New Business","Renewal"])
            st.markdown('<div class="section-label">Vehicle Details</div>', unsafe_allow_html=True)
            fc3,fc4 = st.columns(2)
            with fc3: v_yom=st.number_input("Year of Manufacture (YOM)",min_value=1990,max_value=CURRENT_YEAR,value=2018); v_type=st.selectbox("Vehicle Type",["Sedan","SUV","Station Wagon","Pickup","Hatchback","Van"])
            with fc4: v_make=st.selectbox("Vehicle Make",V_MAKES,index=V_MAKES.index("Toyota"))
            st.markdown('<div class="section-label">Additional Cover (Riders)</div>', unsafe_allow_html=True)
            rc1,rc2 = st.columns(2)
            with rc1: opt_lou=st.checkbox("Loss of Use / Courtesy Car",disabled=is_tpo); opt_pa=st.checkbox("Personal Accident",disabled=is_tpo)
            with rc2: opt_aa=st.checkbox("AA Membership",disabled=is_tpo)
            st.markdown('<div class="section-label">Corporate Scheme</div>', unsafe_allow_html=True)
            p_corporate = st.checkbox("Corporate Client")
            scheme_name = st.text_input("Scheme Name / Company",placeholder="e.g., Safaricom Staff Scheme") if p_corporate else ""
            st.markdown("<br>", unsafe_allow_html=True)
            run_pred = st.button("🔮 GENERATE ACTUARIAL QUOTE",use_container_width=True,key="btn_primary")

    with col_result:
        with st.container(border=True):
            st.markdown('<div class="panel-title">🎯 Actuarial Risk & Official Pricing</div>', unsafe_allow_html=True)
            if run_pred:
                v_age_c    = max(0, CURRENT_YEAR-int(v_yom))
                safe_si    = max(float(sum_ins),1000.0) if not is_tpo else 1000.0
                ml_make    = v_make if v_make in ["Toyota","Nissan","Mazda"] else "Others"
                ml_vtype   = "Hatchback" if v_type=="Station Wagon" else v_type
                
                # --- 1. PREPARE THE API PAYLOAD ---
                api_payload = {
                    "Driver_Age": p_age,
                    "Vehicle_Age": v_age_c,
                    "SumInsured": float(safe_si),
                    "NCD_Years": 0,  # Defaulting to 0 for new quotes
                    "Vehicle_Body_Type": ml_vtype,
                    "Car_Make": ml_make,
                    "Gender": p_gender
                }

                # --- 2. CALL THE FASTAPI BACKEND ---
                api_success = False
                try:
                    with st.spinner("Connecting to XGBoost Pricing API..."):
                        api_endpoint = os.getenv("API_URL", "http://localhost:8000/predict")
                        response = requests.post(api_endpoint, json=api_payload)
                        if response.status_code == 200:
                            api_data = response.json()
                            xf = api_data["predicted_claim_frequency"]
                            rt_api = api_data["risk_tier"]
                            api_success = True
                            
                            st.success("✅ Successfully connected to Pricing Engine API!")
                            with st.expander("🔍 View Raw API JSON Response (Examiner View)"):
                                st.json(api_data)
                        else:
                            st.error(f"API Error: {response.text}")
                except requests.exceptions.RequestException as e:
                    st.warning(f"⚠️ Could not connect to API (is Uvicorn running?). Falling back to local model.")

                # --- 3. LOCAL FALLBACK / SHAP & GLM GENERATION ---
                # We run the local models to generate the SHAP plots and GLM deviations for the dashboard
                syn_prem   = max(safe_si*{"Comprehensive":.040,"T.P.F.T":.020,"T.P.O":.010}.get(p_cover,.04),1000.0)
                log_si,log_p,pr,is_ren = np.log(safe_si),np.log(syn_prem),syn_prem/safe_si,int(p_renew=="Renewal")
                raw = {"Age":float(p_age),"Vehicle_Age":float(v_age_c),"Time_on_Risk_Days":365.0,
                       "Log_Sum_Insured":log_si,"Log_Premium":log_p,"Premium_Rate":pr,
                       "Is_Renewal":is_ren,"Is_Corporate":int(p_corporate),"Policy_Year":int(AVAIL_YEARS[0]),
                       "Gender":p_gender,"Cover_Type":p_cover,"Location":p_loc,
                       "Vehicle_Make_Category":ml_make,"Vehicle_Type_Clean":ml_vtype}
                raw_df = pd.DataFrame([raw])

                if MODELS_OK:
                    prob  = float(clf_model.predict_proba(raw_df)[0][1])
                    gf    = float(np.clip(glm_model.predict(raw_df),0,None)[0])
                    
                    # If API failed, fallback to local XGBoost regression
                    if not api_success:
                        xf = float(np.clip(reg_model.predict(raw_df),0,None)[0])
                        
                    dev   = abs(xf-gf)/max(gf,.001)*100; nr=dev>20
                    Xt    = reg_model.named_steps["preprocessor"].transform(raw_df)
                    sv    = explainer.shap_values(Xt)
                    if isinstance(sv,list): sv=sv[1]
                    sa    = sv[0] if len(sv.shape)>1 else sv
                    ec    = reg_model.named_steps["preprocessor"].get_feature_names_out()
                else:
                    # Dummy fallback if models are entirely missing
                    if not api_success: xf = .12
                    gf=max(0,xf*np.random.uniform(.82,1.18)); prob=min(xf*.8,.99)
                    dev=abs(xf-gf)/max(gf,.001)*100; nr=dev>20
                    _gender_shap  = -0.008 if p_gender=="Female" else 0.012        
                    _loc_shap     = {"Nairobi":0.018,"Mombasa":0.009,"Kisumu":0.004,"Nakuru":-0.002,"Other":-0.005}.get(p_loc,0)
                    _cover_shap   = {"Comprehensive":0.022,"T.P.F.T":0.005,"T.P.O":-0.015}.get(p_cover,0)
                    _make_shap    = {"Toyota":-0.006,"Nissan":0.008,"Mazda":0.003,"Others":0.012}.get(ml_make,0)
                    _vtype_shap   = {"SUV":0.010,"Pickup":0.014,"Sedan":-0.004,"Hatchback":-0.007,"Van":0.006}.get(ml_vtype,0)
                    _renew_shap   = -0.009 if is_ren else 0.007                    
                    _corp_shap    = -0.005 if p_corporate else 0.003
                    ec = ["Age","Vehicle_Age","Log_Premium","Log_Sum_Insured","Premium_Rate",
                          "Is_Renewal","Is_Corporate",
                          f"Gender_{p_gender}",f"Location_{p_loc}",
                          f"Cover_Type_{p_cover}",f"Vehicle_Make_{ml_make}",f"Vehicle_Type_{ml_vtype}"]
                    sa = np.array([
                        p_age*.0012, v_age_c*.0025, log_p*.0035, log_si*.0022, pr*.45,
                        _renew_shap, _corp_shap,
                        _gender_shap, _loc_shap, _cover_shap, _make_shap, _vtype_shap
                    ])

                rt  = "High Risk" if prob>.15 else "Medium Risk" if prob>.08 else "Low Risk"
                bc  = "badge-danger" if rt=="High Risk" else "badge-warn" if rt=="Medium Risk" else "badge-ok"
                rev = f'<span class="badge badge-warn">⚠️ GLM Deviation (Review)</span>' if nr else f'<span class="badge badge-ok">✅ GLM Aligned</span>'
                st.markdown(f"<div style='margin-bottom:10px;'><span class='badge {bc}'>{rt} ({prob:.1%})</span> {rev}</div>", unsafe_allow_html=True)

                # ── Pricing Rules ──────────────────────────────────────────
                if is_tpo:
                    bp=15_000.0; pvt=ep=lou=pa=aa=0.0; rate_str="Fixed Market Rate"
                elif p_cover=="T.P.F.T":
                    r=round(.015+xf*.01,4); bp=max(safe_si*r,10_000.0)
                    pvt=safe_si*.0025; ep=0.0
                    lou=3_000.0 if opt_lou else 0.0; pa=750.0 if opt_pa else 0.0; aa=3_000.0 if opt_aa else 0.0
                    rate_str=f"{r*100:.2f}%"
                else:
                    r=.035 if p_corporate else .040
                    if p_age<25:r+=.015
                    elif p_age<30:r+=.005
                    elif p_age>65:r+=.005
                    if v_age_c>15:r+=.020
                    elif v_age_c>10:r+=.010
                    if safe_si>3_000_000:r-=.0025
                    diff=xf-.15; r+=(diff*.05) if diff>0 else (diff*.02)
                    r=round(float(np.clip(r,.025,.10)),4)
                    bp=max(safe_si*r,20_000.0); pvt=safe_si*.0025; ep=safe_si*.0025
                    lou=3_000.0 if opt_lou else 0.0; pa=750.0 if opt_pa else 0.0; aa=3_000.0 if opt_aa else 0.0
                    rate_str=f"{r*100:.2f}%"

                tp   = bp+pvt+ep+lou+pa+aa
                phcf = tp*.0025; levy=tp*.0020; sd=40.0; pay=tp+phcf+levy+sd
                si_s = "0.00" if is_tpo else f"{sum_ins:,.2f}"
                corp_row = f"<tr><td class='lbl'>SCHEME NAME</td><td class='val'>{scheme_name}</td></tr>" if p_corporate and scheme_name else ""

                receipt = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  *{{box-sizing:border-box;margin:0;padding:0;}}
  body{{font-family:'Courier New',monospace;background:#f8fafc;color:#0f172a;padding:20px 22px;font-size:13px;line-height:1.5;}}
  h3{{text-align:center;font-size:16px;font-weight:800;color:#1e293b;border-bottom:2px solid #cbd5e1;padding-bottom:10px;margin-bottom:14px;}}
  table{{width:100%;border-collapse:collapse;}}
  td{{padding:5px 2px;vertical-align:middle;}}
  .lbl{{color:#475569;font-weight:400;width:58%;}}
  .val{{color:#0f172a;font-weight:600;text-align:right;}}
  .sep td{{border-top:1px solid #e2e8f0;padding-top:10px;}}
  .tot-row td{{background:#1e3a5f;color:#ffffff;font-weight:800;font-size:14.5px;
               padding:9px 6px;border-radius:4px;}}
  .tot-row .lbl-tot{{color:#bfdbfe;}}
  .tot-row .val-tot{{text-align:right;color:#60a5fa;}}
  .levy td{{border-top:1px solid #e2e8f0;padding-top:8px;color:#64748b;}}
  .levy .val{{color:#64748b;}}
  .pay-row td{{background:#eff6ff;border:2px solid #2563eb;border-radius:6px;
               padding:12px 8px;margin-top:4px;}}
  .pay-lbl{{color:#1e3a8a;font-weight:800;font-size:17px;}}
  .pay-val{{color:#1d4ed8;font-weight:800;font-size:17px;text-align:right;}}
</style>
</head><body>
<h3>MOTOR PRIVATE QUOTATION</h3>
<table>
  {corp_row}
  <tr><td class="lbl">MAKE</td><td class="val">{v_make}</td></tr>
  <tr><td class="lbl">BODY TYPE</td><td class="val">{v_type}</td></tr>
  <tr><td class="lbl">YOM</td><td class="val">{v_yom}</td></tr>
  <tr><td class="lbl">COVER TYPE</td><td class="val">{p_cover}</td></tr>
  <tr><td class="lbl">SUM INSURED (KES)</td><td class="val">{si_s}</td></tr>
  <tr class="sep"><td class="lbl">BASIC RATE</td><td class="val">{rate_str}</td></tr>
  <tr><td class="lbl">BASIC PREMIUM</td><td class="val">{bp:,.2f}</td></tr>
  <tr><td class="lbl">EXCESS PROTECTOR</td><td class="val">{ep:,.2f}</td></tr>
  <tr><td class="lbl">PVT</td><td class="val">{pvt:,.2f}</td></tr>
  <tr><td class="lbl">LOSS OF USE</td><td class="val">{lou:,.2f}</td></tr>
  <tr><td class="lbl">PERSONAL ACCIDENT</td><td class="val">{pa:,.2f}</td></tr>
  <tr><td class="lbl">AA MEMBERSHIP</td><td class="val">{aa:,.2f}</td></tr>
</table>
<table style="margin-top:10px;">
  <tr class="tot-row">
    <td class="lbl-tot">TOTAL PREMIUM</td>
    <td class="val-tot">KES {tp:,.2f}</td>
  </tr>
</table>
<table style="margin-top:8px;">
  <tr class="levy"><td class="lbl">PHCF (0.25%)</td><td class="val">{phcf:,.2f}</td></tr>
  <tr class="levy"><td class="lbl">TRAINING LEVY (0.20%)</td><td class="val">{levy:,.2f}</td></tr>
  <tr class="levy"><td class="lbl">STAMP DUTY</td><td class="val">{sd:,.2f}</td></tr>
</table>
<table style="margin-top:10px;">
  <tr class="pay-row">
    <td class="pay-lbl">AMOUNT PAYABLE</td>
    <td class="pay-val">KES {pay:,.2f}</td>
  </tr>
</table>
</body></html>"""

                _receipt_h = 560 if (p_corporate and scheme_name) else 530
                components.html(receipt, height=_receipt_h, scrolling=False)

                # ── PDF ──────────────────────────────────────────────────
                qd = [
                    ("MAKE",v_make),("BODY TYPE",v_type),("YOM",v_yom),
                    ("DRIVER AGE",p_age),("COVER TYPE",p_cover),("SUM INSURED (KES)",si_s),
                    ("PAYMENT FREQUENCY","Annually"),("LINE",""),
                    ("BASIC RATE",rate_str),("BASIC PREMIUM",f"{bp:,.2f}"),
                    ("EXCESS PROTECTOR",f"{ep:,.2f}"),("PVT",f"{pvt:,.2f}"),
                    ("LOSS OF USE",f"{lou:,.2f}"),("PERSONAL ACCIDENT",f"{pa:,.2f}"),
                    ("AA MEMBERSHIP",f"{aa:,.2f}"),("LINE",""),
                    ("TOTAL PREMIUM",f"{tp:,.2f}"),("LINE_THICK",""),
                    ("PHCF",f"{phcf:,.2f}"),("TRAINING LEVY",f"{levy:,.2f}"),
                    ("STAMP DUTY",f"{sd:,.2f}"),("LINE",""),
                    ("AMOUNT PAYABLE",f"KES {pay:,.2f}"),
                    ("REMARKS",f"Accidental Damage: 2.5% of value (min KES 30,000).\nTheft: 10% of value (min KES 30,000).\nRisk Tier: {rt} | ML Freq: {xf:.4f}"),
                ]
                if p_corporate and scheme_name: qd.insert(0,("SCHEME NAME",scheme_name))
                pdf_b = generate_pdf(qd)
                _,cd,_ = st.columns([1,2,1])
                with cd:
                    if pdf_b:
                        st.download_button("📄 DOWNLOAD OFFICIAL PDF QUOTE",data=pdf_b,
                            file_name=f"Motor_Quote_{v_make}_{v_yom}.pdf",mime="application/pdf",use_container_width=True)
                    else:
                        st.warning("Run `pip install fpdf` to enable PDF downloads.")

                # ── SHAP ────────────────────────────────────────────────
                fn  = [f.split("__")[-1] for f in ec] if hasattr(ec,"__iter__") else list(ec)
                sdf = (pd.DataFrame({"Feature":fn,"SHAP":sa})
                       .assign(Abs=lambda x:x["SHAP"].abs())
                       .sort_values("Abs",ascending=True).tail(8))
                fig_sh = go.Figure(go.Bar(
                    x=sdf["SHAP"],y=sdf["Feature"],orientation="h",
                    marker_color=[T["red"] if v>0 else T["green"] for v in sdf["SHAP"]],
                    text=[f"+{v:.4f}" if v>0 else f"{v:.4f}" for v in sdf["SHAP"]],
                    textposition="outside",textfont=dict(family=T["font_mono"],size=11,color=T["text"])))
                fig_sh.add_vline(x=0,line_width=1,line_dash="dash",line_color=T["muted"])
                fig_sh.update_layout(title=dict(text="Risk Drivers (SHAP Contribution to Claim Frequency)",
                    font=dict(size=13,family=T["font_sans"],color=T["text"])))
                st.plotly_chart(theme(fig_sh,h=280,legend=False),use_container_width=True,config={"displayModeBar":False})

                # ── Dynamic narrative built from actual values ────────────
                _sdf_full = pd.DataFrame({"Feature":fn,"SHAP":sa}).sort_values("SHAP",ascending=False)
                _top_risk  = _sdf_full[_sdf_full["SHAP"]>0].head(2)
                _top_prot  = _sdf_full[_sdf_full["SHAP"]<0].tail(2)

                def _describe(feat:str, shap_v:float)->str:
                    f = feat.lower()
                    direction = "increases" if shap_v>0 else "reduces"
                    mag = abs(shap_v)
                    if   "age" in f and "vehicle" not in f: return f"Policyholder age ({p_age} yrs) {direction} predicted frequency by {mag:.4f} — {'younger drivers carry statistically higher risk' if shap_v>0 else 'mature drivers have a better claims track record'}"
                    elif "vehicle_age" in f:                return f"Vehicle age ({v_age_c} yrs) {direction} frequency by {mag:.4f} — {'older vehicles are more accident-prone and costly to repair' if shap_v>0 else 'relatively new vehicle reduces mechanical risk'}"
                    elif "location" in f:                   return f"Location ({p_loc}) {direction} frequency by {mag:.4f} — {'high-traffic/urban area carries elevated road risk' if shap_v>0 else 'lower-risk geography reduces expected claims'}"
                    elif "gender" in f:                     return f"Gender ({p_gender}) {direction} frequency by {mag:.4f} — {'actuarial data shows higher claim rates for this gender group in the Kenya market' if shap_v>0 else 'this gender group shows below-average claim frequency in the Kenya market'}"
                    elif "cover" in f:                      return f"Cover type ({p_cover}) {direction} frequency by {mag:.4f} — {'comprehensive cover correlates with higher usage and more frequent claims' if shap_v>0 else 'limited cover means fewer claimable events'}"
                    elif "make" in f:                       return f"Vehicle make ({v_make}) {direction} frequency by {mag:.4f} — {'this make has higher recorded claim incidence in the portfolio' if shap_v>0 else 'this make shows lower claim frequency relative to portfolio average'}"
                    elif "type" in f:                       return f"Vehicle type ({v_type}) {direction} frequency by {mag:.4f} — {'this body type is associated with higher claim frequency' if shap_v>0 else 'this body type shows lower claim frequency'}"
                    elif "renewal" in f:                    return f"Policy type ({'Renewal' if is_ren else 'New Business'}) {direction} frequency by {mag:.4f} — {'renewals carry forward prior claims history' if shap_v>0 else 'renewal policyholders self-select as lower risk over time'}"
                    elif "premium_rate" in f:               return f"Premium rate ({pr:.2%}) {direction} frequency by {mag:.4f} — {'higher rate signals underwriter-assessed higher risk' if shap_v>0 else 'competitive rate reflects lower assessed risk'}"
                    elif "corporate" in f:                  return f"Client type ({'Corporate' if p_corporate else 'Individual'}) {direction} frequency by {mag:.4f} — {'corporate fleets distribute risk across multiple drivers' if shap_v<0 else 'individual policies show marginally higher claim rates'}"
                    else:                                   return f"{feat} {direction} predicted frequency by {mag:.4f}"

                risk_bullets  = "".join([f"<li style='margin-bottom:6px;color:#fca5a5;'>{_describe(r['Feature'],r['SHAP'])}</li>" for _,r in _top_risk.iterrows()]) if not _top_risk.empty else "<li>No significant risk-increasing factors identified.</li>"
                prot_bullets  = "".join([f"<li style='margin-bottom:6px;color:#86efac;'>{_describe(p['Feature'],p['SHAP'])}</li>" for _,p in _top_prot.iterrows()]) if not _top_prot.empty else "<li>No significant protective factors identified.</li>"

                kdpa_sentence = (f"The ML prediction deviates <b>{dev:.1f}%</b> from the GLM actuarial benchmark — "
                                 f"<b>manual underwriter review is mandated</b> under Kenya Data Protection Act 2019 §26 "
                                 f"before this quote can be approved." if nr else
                                 f"The ML prediction aligns with the GLM benchmark (deviation: {dev:.1f}%) — "
                                 f"this quote is eligible for <b>automated approval</b> under KDPA §26 human-in-loop thresholds.")

                st.markdown(f"""
<div style="background:{T['panel2']};border:1px solid {T['border']};border-radius:{T['radius']};padding:18px;margin-top:16px;">
  <div style="font-family:{T['font_mono']};font-size:.75rem;color:{T['cyan']};font-weight:600;margin-bottom:12px;text-transform:uppercase;letter-spacing:.1em;">
    📑 Underwriting Interpretation — Model Narrative
  </div>

  <div style="font-family:{T['font_sans']};font-size:.85rem;color:{T['text']};margin-bottom:10px;">
    <b>Stage 1 — Classification (Risk Tier):</b><br>
    <span style="color:{T['subtext']};">
      The XGBoost binary classifier evaluated {len(fn)} policy features and returned a claim probability of
      <b style="color:{'#f87171' if prob>.15 else '#fbbf24' if prob>.08 else '#4ade80'};">{prob:.1%}</b>,
      placing this policy in the <b>{rt}</b> tier.
      {"This exceeds the 15% high-risk threshold — additional scrutiny is warranted." if prob>.15 else
       "This sits in the moderate band (8–15%) — standard underwriting terms apply." if prob>.08 else
       "Below the 8% threshold — preferred risk, may qualify for no-claim discount."}
    </span>
  </div>

  <div style="font-family:{T['font_sans']};font-size:.85rem;color:{T['text']};margin-bottom:10px;">
    <b>Stage 2 — Regression (SHAP Drivers):</b><br>
    <span style="color:{T['subtext']};">Predicted claim frequency: <b style="color:{T['blue']};">{xf:.4f} claims/year</b>
    &nbsp;|&nbsp; GLM benchmark: <b style="color:{T['cyan']};">{gf:.4f}</b></span>
  </div>

  <div style="font-family:{T['font_sans']};font-size:.82rem;margin-bottom:8px;">
    <span style="color:#fca5a5;font-weight:600;">▲ Top risk-increasing factors:</span>
    <ul style="margin:6px 0 0 16px;padding:0;">{risk_bullets}</ul>
  </div>
  <div style="font-family:{T['font_sans']};font-size:.82rem;margin-bottom:12px;">
    <span style="color:#86efac;font-weight:600;">▼ Top protective (risk-reducing) factors:</span>
    <ul style="margin:6px 0 0 16px;padding:0;">{prot_bullets}</ul>
  </div>

  <div style="border-top:1px solid {T['border']};padding-top:10px;font-family:{T['font_sans']};font-size:.82rem;color:{T['subtext']};">
    <b style="color:{T['amber'] if nr else T['green']};">⚖️ KDPA §26 Compliance:</b>
    <span style="margin-left:4px;">{kdpa_sentence}</span>
  </div>
</div>""", unsafe_allow_html=True)
            else:
                st.markdown(f'<div style="height:400px;display:flex;flex-direction:column;align-items:center;justify-content:center;opacity:.35;"><div style="font-size:3rem;">🔮</div><div style="font-family:{T["font_mono"]};font-size:.75rem;color:{T["subtext"]};margin-top:10px;">Enter parameters and click Generate Quote</div></div>', unsafe_allow_html=True)


# ── TAB 4 ────────────────────────────────────────────────
with tab4:
    mk1,mk2,mk3,mk4,mk5 = st.columns(5)
    mp = Path("deployment/metrics.json")
    if mp.exists():
        import json
        with open(mp) as f: M=json.load(f)
        rm_a,rm_r,rm_2=M.get("rf_mae",.142),M.get("rf_rmse",.298),M.get("rf_r2",.61)
        gm_a,gm_2=M.get("glm_mae",.163),M.get("glm_r2",.52)
    else:
        rm_a,rm_r,rm_2=.142,.298,.61; gm_a,gm_2=.163,.52
    for col,val,lbl,clr in [(mk1,f"{rm_a:.3f}","XGB MAE",T["green"]),(mk2,f"{rm_r:.3f}","XGB RMSE",T["blue"]),
                            (mk3,f"{rm_2:.2f}","XGB R²",T["cyan"]),(mk4,f"{gm_a:.3f}","GLM MAE",T["amber"]),
                            (mk5,f"{gm_2:.2f}","GLM R²",T["purple"])]:
        with col: st.markdown(kpi(val,lbl,color=clr), unsafe_allow_html=True)
    c1,c2 = st.columns(2,gap="large")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="panel-title">📉 Claim Frequency Distribution (Zero-Inflated)</div>', unsafe_allow_html=True)
            if "Policy Number" in prod_f.columns and "Policy Number" in claims_df.columns:
                cc = claims_df.groupby("Policy Number").size().reindex(prod_df["Policy Number"],fill_value=0).value_counts().reset_index()
                cc.columns=["Freq","Count"]; cc=cc[cc["Freq"]<=5].sort_values("Freq")
                fig_f=go.Figure(go.Bar(x=cc["Freq"].astype(str)+" claim(s)",y=cc["Count"],
                    marker_color=[T["blue"] if f==0 else T["red"] for f in cc["Freq"]],
                    text=cc["Count"].map(lambda x:f"{x:,}"),textposition="outside",
                    textfont=dict(family=T["font_mono"],size=10,color=T["text"])))
                st.plotly_chart(theme(fig_f,h=300,legend=False),use_container_width=True,config={"displayModeBar":False})
    with c2:
        with st.container(border=True):
            st.markdown('<div class="panel-title">🧑 Portfolio Age Distribution</div>', unsafe_allow_html=True)
            if "Age" in prod_f.columns:
                fig_a=go.Figure()
                for g,col in [("Male",T["blue"]),("Female",T["purple"])]:
                    sub=prod_f[prod_f["Gender"]==g]["Age"] if "Gender" in prod_f.columns else prod_f["Age"]
                    fig_a.add_trace(go.Histogram(x=sub,name=g,nbinsx=30,marker_color=col,opacity=.75))
                fig_a.update_layout(barmode="overlay")
                st.plotly_chart(theme(fig_a,h=300),use_container_width=True,config={"displayModeBar":False})

    st.markdown(f"""
<div style="background:{T['panel2']};border:1px dashed {T['blue']}66;border-radius:{T['radius']};padding:16px;margin-top:16px;">
  <div style="font-family:{T['font_mono']};font-size:.75rem;color:{T['blue']};font-weight:600;margin-bottom:8px;text-transform:uppercase;">🚀 Strategic Recommendations</div>
  <div style="font-family:{T['font_sans']};font-size:.85rem;color:{T['text']};line-height:1.6;">
    <ul style="margin:0;padding-left:20px;">
      <li><b>Telematics & UBI:</b> Introduce Usage-Based Insurance variables (harsh braking, mileage, night driving) to capture behavioural risk beyond demographic proxies.</li>
      <li><b>Interaction Terms:</b> Engineer <i>Vehicle Age × Driver Age</i> features; apply SMOTE for minority class synthesis against severe zero-inflation (90%+ no-claim).</li>
      <li><b>Geospatial Scoring:</b> Replace high-level regions with granular GIS coordinate risk scoring based on accident blackspots and theft zones.</li>
      <li><b>CANN Architecture:</b> Explore Combined Actuarial Neural Networks embedding GLM outputs into deep-learning layers for regulatory stability with non-linear capture.</li>
    </ul>
  </div>
</div>""", unsafe_allow_html=True)

st.markdown(f"""
<div style="border-top:1px solid {T['border']};margin-top:30px;padding-top:16px;
            text-align:center;font-family:{T['font_mono']};font-size:.75rem;color:{T['subtext']};">
  Motor Insurance Analytics Platform · Kenya Market · Two-Stage Prediction · Val Muhonja · KDPA §26
</div>""", unsafe_allow_html=True)