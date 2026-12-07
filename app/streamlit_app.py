"""APFI — Streamlit decision support UI.   Run:  streamlit run app/streamlit_app.py"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents import db, llm  # noqa: E402
from agents.base import Context  # noqa: E402
from agents.orchestrator import ROUTES, build  # noqa: E402

INK, PAPER, TEAL, AMBER, RED, SLATE, LINE = "#14213D", "#F4F7F9", "#0F766E", "#B45309", "#B42318", "#5B6B82", "#DCE3EA"
STATUS = {"ok": TEAL, "warning": AMBER, "over": RED}

st.set_page_config(page_title="APFI · Personal finance agents", page_icon="💷", layout="wide")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label {{ font-family: 'IBM Plex Sans', sans-serif; color: {INK}; }}
.stApp {{ background: {PAPER}; }}
h1, h2, h3 {{ font-family: 'Bricolage Grotesque', sans-serif !important; color: {INK} !important; letter-spacing: -0.02em; }}
section[data-testid="stSidebar"] {{ background: {INK}; }}
section[data-testid="stSidebar"] * {{ color: #E8EEF4 !important; }}
.money {{ font-family: 'IBM Plex Mono', monospace; font-variant-numeric: tabular-nums; }}
.eyebrow {{ font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; color: {SLATE}; font-weight: 600; }}
.relay {{ display: flex; align-items: stretch; gap: 0; margin: .4rem 0 1.4rem; }}
.stage {{ flex: 1; background: white; border: 1px solid {LINE}; padding: .8rem 1rem; position: relative; }}
.stage:first-child {{ border-radius: 10px 0 0 10px; }} .stage:last-child {{ border-radius: 0 10px 10px 0; }}
.stage + .stage {{ border-left: none; }}
.stage:not(:last-child)::after {{ content: ""; position: absolute; right: -9px; top: 50%; width: 16px; height: 16px;
  background: white; border-top: 1px solid {LINE}; border-right: 1px solid {LINE}; transform: translateY(-50%) rotate(45deg); z-index: 2; }}
.stage .who {{ font-family: 'Bricolage Grotesque'; font-weight: 800; font-size: 1rem; }}
.stage .what {{ font-size: .78rem; color: {SLATE}; min-height: 2.2em; }}
.stage .num {{ font-family: 'IBM Plex Mono'; font-size: 1.5rem; font-weight: 600; color: {TEAL}; }}
.stage.off {{ opacity: .35; }}
.receipt {{ background: white; padding: 1.2rem 1.3rem 1.5rem; border: 1px solid {LINE}; border-bottom: none;
  position: relative; box-shadow: 0 6px 18px rgba(20,33,61,.06); }}
.receipt::after {{ content: ""; position: absolute; left: 0; right: 0; bottom: -10px; height: 10px;
  background: radial-gradient(circle at 6px 0, transparent 6px, white 6.5px) repeat-x; background-size: 12px 10px; }}
.receipt .big {{ font-family: 'IBM Plex Mono'; font-size: 2.6rem; font-weight: 600; line-height: 1.1; }}
.receipt .row {{ display: flex; justify-content: space-between; font-family: 'IBM Plex Mono'; font-size: .85rem;
  border-top: 1px dashed {LINE}; padding: .35rem 0; color: {SLATE}; }}
.kpi {{ background: white; border: 1px solid {LINE}; border-radius: 10px; padding: .8rem 1rem; }}
.kpi .v {{ font-family: 'IBM Plex Mono'; font-size: 1.45rem; font-weight: 600; }}
.alert {{ border-left: 4px solid; background: white; padding: .55rem .8rem; margin-bottom: .45rem; border-radius: 0 8px 8px 0; font-size: .9rem; }}
.tip {{ background: white; border: 1px solid {LINE}; border-radius: 10px; padding: .7rem .9rem; margin-bottom: .5rem; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"], .stDeployButton {{ display: none; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{ background: rgba(255,255,255,.06); border: 1px dashed rgba(255,255,255,.35); }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {{ color: {INK} !important; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button * {{ color: {INK} !important; }}
.stButton > button {{ background: {TEAL}; color: white; border: none; border-radius: 8px; font-weight: 600; }}
.stButton > button:focus-visible {{ outline: 3px solid {AMBER}; }}
@media (max-width: 800px) {{ .relay {{ flex-direction: column; }} .stage {{ border-radius: 10px !important; border: 1px solid {LINE} !important; margin-bottom: 6px; }}
  .stage::after {{ display: none; }} }}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def orchestrator():
    return build()


@st.cache_data
def demo_data():
    prof = json.loads((ROOT / "data" / "user_profile.json").read_text())
    led = pd.read_csv(ROOT / "data" / "synthetic" / "ledger_24m.csv")
    hist = led[(pd.to_datetime(led["date"]) < "2026-11-01") & (led["is_duplicate"] == 0)]
    hist = hist.rename(columns={"true_category": "category"})[["date", "description", "amount", "category"]]
    stmt = pd.read_csv(ROOT / "data" / "synthetic" / "demo_statement_nov2026.csv")
    return prof, hist, stmt


def money(x, sign=False):
    s = f"£{abs(x):,.2f}"
    return ("−" if x < 0 else "+" if sign and x > 0 else "") + s


def run(message: str, amount_override=None):
    prof = st.session_state.profile
    ctx = Context(user_id=prof["user_id"], request=message, goals=prof["goals"], limits=prof["limits"])
    payload = {"statement": st.session_state.statement, "history": st.session_state.history,
               "use_llm": st.session_state.get("use_llm", False)}
    o = orchestrator()
    o.use_llm = o.agents["budget"].use_llm = st.session_state.get("use_llm", False) and LLM_OK
    with st.spinner("Agents are working" + (" — the local AI model writes the advice (about 10–20 s)…"
                                           if o.use_llm else "…")):
        o.handle(ctx, payload)
    st.session_state.ctx = ctx
    st.session_state.run_id = db.save_run(ctx)
    return ctx


PUBLIC = os.getenv("APFI_PUBLIC") == "1" or Path("/mount/src").exists()  # /mount/src = Streamlit Cloud
if PUBLIC:  # public deployment: every visitor gets a private, temporary database
    import uuid
    st.session_state.setdefault("session_db", f"/tmp/apfi_{uuid.uuid4().hex}.db")
    db.DB = Path(st.session_state.session_db)
LLM_OK = llm.available()
prof0, hist0, stmt0 = demo_data()
st.session_state.setdefault("profile", db.load_profile(prof0["user_id"], json.loads(json.dumps(prof0))))
st.session_state.setdefault("use_llm", LLM_OK)
st.session_state.setdefault("history", hist0)
st.session_state.setdefault("statement", None)
st.session_state.setdefault("ctx", None)

with st.sidebar:
    st.markdown("### APFI")
    st.caption("Adaptive Personal Finance Intelligence — decision support. You make the money decisions.")
    page = st.radio("Go to", ["Overview", "Statement review", "Trends & forecast", "Goals & limits", "Ask",
                              "Agent trace", "Data store", "Model performance"], label_visibility="collapsed")
    st.divider()
    st.toggle("Local AI model (advice + routing)", key="use_llm", disabled=not LLM_OK,
              help="Qwen2.5-0.5B-Instruct running on this computer. Off = faster template advice."
              if LLM_OK else "Not available in this online demo (no local AI model) — template advice is used. "
                             "Run the app locally to use the AI model and voice input.")
    up = st.file_uploader("Bank statement (CSV: date, description, amount)", type=["csv"])
    c1, c2 = st.columns(2)
    if c1.button("Use demo", use_container_width=True):
        st.session_state.statement = stmt0
        run("Review my November spending")
    if up is not None and c2.button("Analyse", use_container_width=True):
        st.session_state.statement = pd.read_csv(up)
        run("Review this month")
    st.caption("Demo data is synthetic. No real personal data is used." + (
        " Online demo: your uploads stay in a temporary space for this visit only." if PUBLIC else ""))

ctx = st.session_state.ctx
R = ctx.results if ctx else {}


def need_data():
    st.markdown("## Upload a statement to start")
    st.write("Upload a CSV with date, description and amount columns, or choose **Use demo** in the sidebar "
             "to load a synthetic November 2026 statement.")
    st.stop()


def relay():
    ing, ins, ana, adv = (R.get(k) for k in ("ingestion", "advisor", "analysis", "budget"))
    plan = next((t["plan"] for t in ctx.trace if t["agent"] == "orchestrator"), [])
    stages = [
        ("Ingestion", "rows cleaned & categorised", ing and ing.output["rows_out"],
         ing and f"{ing.output['rows_in']} in · {ing.output['duplicates_removed']} duplicate(s) removed"),
        ("Advisor", "unusual transactions found", ins and len(ins.output["anomalies"]),
         ins and f"trends + forecast for {pd.Period(ins.output['month']) + 1}"),
        ("Analysis", "alerts raised", ana and len(ana.output["alerts"]), ana and "limits, goals, safe-to-spend"),
        ("Budget", "recommendations", adv and len(adv.output["advice"]), adv and f"via {adv.output['generator']}"),
    ]
    html = '<div class="eyebrow">Agent relay · this run</div><div class="relay">'
    for name, what, num, sub in stages:
        off = "" if name.lower() in plan else " off"
        html += (f'<div class="stage{off}"><div class="who">{name}</div><div class="num">{num if num is not None else "–"}'
                 f'</div><div class="what">{what}<br>{sub or "not needed for this request"}</div></div>')
    st.markdown(html + "</div>", unsafe_allow_html=True)


def limit_chart(lim: pd.DataFrame):
    lim = lim.sort_values("used_pct")
    fig = go.Figure()
    fig.add_bar(y=lim["category"], x=lim["used_pct"].clip(upper=160), orientation="h",
                marker_color=[STATUS[s] for s in lim["status"]],
                text=[f"£{s:,.0f} of £{l:,.0f}" for s, l in zip(lim["spent"], lim["limit"])], textposition="inside",
                insidetextanchor="start", textfont=dict(color="white", family="IBM Plex Mono", size=12),
                cliponaxis=False, hovertemplate="%{y}: %{x:.0f}% of limit<extra></extra>")
    fig.add_vline(x=100, line_color=INK, line_width=1.5, line_dash="dot",
                  annotation_text="limit", annotation_position="top", annotation_font_color=SLATE)
    fig.update_layout(height=70 + 40 * len(lim), margin=dict(l=0, r=90, t=24, b=10), showlegend=False,
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_family="IBM Plex Sans",
                      xaxis=dict(gridcolor=LINE, ticksuffix="%", range=[0, max(130, lim["used_pct"].max() + 25)]),
                      bargap=.42)
    return fig


# ------------------------------------------------------------------ pages
if page == "Overview":
    if not ctx:
        need_data()
    ins, ana, adv = R["advisor"].output, R["analysis"].output, R["budget"].output
    month = pd.Period(ins["month"])
    st.markdown(f'<div class="eyebrow">{month.strftime("%B %Y")} review</div>', unsafe_allow_html=True)
    st.markdown(f"## You kept {money(ins['net'])} this month" if ins["net"] >= 0
                else f"## You spent {money(-ins['net'])} more than came in")
    relay()
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        k = st.columns(3)
        for col, (lab, val) in zip(k, [("Money in", ins["income"]), ("Money out", ins["spent"]),
                                       ("Unusual items", len(ins["anomalies"]))]):
            v = money(val) if lab != "Unusual items" else str(val)
            col.markdown(f'<div class="kpi"><div class="eyebrow">{lab}</div><div class="v">{v}</div></div>',
                         unsafe_allow_html=True)
        st.markdown("#### Spending against your limits")
        st.plotly_chart(limit_chart(ana["limits"]), use_container_width=True, config={"displayModeBar": False})
    with right:
        b = ana["safe_to_spend_breakdown"]
        st.markdown(f"""<div class="receipt"><div class="eyebrow">Safe to spend in {(month + 1).strftime('%B')}</div>
        <div class="big" style="color:{TEAL if ana['safe_to_spend_next_month'] >= 0 else RED}">{money(ana['safe_to_spend_next_month'])}</div>
        <div class="row"><span>Expected income</span><span>{money(b['expected_income'])}</span></div>
        <div class="row"><span>Scheduled bills</span><span>−{money(b['scheduled_bills'])}</span></div>
        <div class="row"><span>Typical spending (forecast)</span><span>−{money(b['forecast_typical_spend'])}</span></div>
        <div class="row"><span>Goal savings</span><span>−{money(b['goal_saving'])}</span></div></div>""",
                    unsafe_allow_html=True)
        st.write("")
        st.markdown("#### What to look at")
        lv = {"high": RED, "medium": AMBER, "low": SLATE}
        order = {"high": 0, "medium": 1, "low": 2}
        for a in sorted(ana["alerts"], key=lambda a: order[a["level"]])[:7]:
            st.markdown(f'<div class="alert" style="border-color:{lv[a["level"]]}">{a["message"]}</div>',
                        unsafe_allow_html=True)
    st.markdown("#### Advice")
    for t in adv["advice"]:
        st.markdown(f'<div class="tip">{t}</div>', unsafe_allow_html=True)
    st.caption("Advice is generated only from the figures above. It is decision support, not regulated financial advice.")

elif page == "Statement review":
    if not ctx:
        need_data()
    ing = R["ingestion"].output
    st.markdown('<div class="eyebrow">Ingestion agent</div>', unsafe_allow_html=True)
    n_rev = ing["needs_review"]
    st.markdown(f"## {n_rev} categor{'y' if n_rev == 1 else 'ies'} to check" if n_rev
                else "## Every category was assigned confidently")
    st.write(f"{ing['rows_in']} rows read · {ing['invalid_rows']} invalid · {ing['duplicates_removed']} duplicate(s) "
             f"removed · average model confidence {ing['mean_confidence']:.0%}. Rows below 70% confidence are "
             "listed first. Fix any category and save — your corrections are kept for retraining.")
    tx = ing["transactions"].sort_values(["needs_review", "confidence"], ascending=[False, True])
    cats = sorted(set(orchestrator().agents["ingestion"].model.classes_) | {"Income"})
    edited = st.data_editor(
        tx[["date", "description", "amount", "category", "source", "confidence", "needs_review"]], hide_index=True,
        use_container_width=True, height=420,
        disabled=["date", "description", "amount", "source", "confidence", "needs_review"],
        column_config={"category": st.column_config.SelectboxColumn("Category", options=cats),
                       "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1,
                                                                     format="%.2f"),
                       "amount": st.column_config.NumberColumn("Amount (£)", format="%.2f"),
                       "source": st.column_config.TextColumn("Decided by", help="memory = your past confirmed "
                                                             "categories; model = trained classifier"),
                       "needs_review": st.column_config.CheckboxColumn("Review")})
    changed = edited[edited["category"] != tx["category"].values]
    if st.button(f"Save {len(changed)} correction(s)", disabled=changed.empty):
        old = tx.set_index("description")["category"]
        rows = changed[["description", "category"]].assign(old_category=changed["description"].map(old).values)
        db.add_corrections(st.session_state.profile["user_id"], rows)
        st.success(f"Saved {len(changed)} correction(s). They will be added to the next retraining run.")
    with st.expander(f"Duplicates removed ({ing['duplicates_removed']})"):
        st.dataframe(ing["removed_duplicates"][["date", "description", "amount"]], hide_index=True,
                     use_container_width=True)

elif page == "Trends & forecast":
    if not ctx:
        need_data()
    ins = R["advisor"].output
    st.markdown('<div class="eyebrow">Advisor agent · trends & forecasts</div>', unsafe_allow_html=True)
    st.markdown("## Trends, unusual spending and next month")
    mh = ins["monthly_history"].tail(12)
    fig = go.Figure()
    palette = [TEAL, INK, AMBER, "#4F86A6", "#8A6FB0", "#7C8B5A", SLATE, "#C0697A", "#3E9C8F", "#A0A9B8"]
    for i, c in enumerate(mh.sum().sort_values(ascending=False).index):
        fig.add_bar(x=mh.index.astype(str), y=mh[c], name=c, marker_color=palette[i % len(palette)])
    fig.update_layout(barmode="stack", height=360, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white",
                      paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(tickprefix="£", gridcolor=LINE),
                      legend=dict(orientation="h", y=-0.2), font_family="IBM Plex Sans")
    st.markdown("#### Monthly spending, last 12 months")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    a, b = st.columns([1.2, 1], gap="large")
    with a:
        st.markdown("#### This month vs your 3-month average")
        t = ins["trend"].reset_index().rename(columns={"index": "category"})
        st.dataframe(t, hide_index=True, use_container_width=True, column_config={
            "this_month": st.column_config.NumberColumn("This month", format="£%.0f"),
            "avg_prev_3m": st.column_config.NumberColumn("3-month avg", format="£%.0f"),
            "change_pct": st.column_config.NumberColumn("Change", format="%+.0f%%")})
    with b:
        st.markdown(f"#### Forecast for {(pd.Period(ins['month']) + 1).strftime('%B')}")
        f = pd.DataFrame({"category": list(ins["forecast_next_month"]),
                          "typical spend": list(ins["forecast_next_month"].values())})
        st.dataframe(f.sort_values("typical spend", ascending=False), hide_index=True, use_container_width=True,
                     column_config={"typical spend": st.column_config.NumberColumn(format="£%.0f")})
        st.caption(f"Plus scheduled bills of {money(ins['scheduled_bills_total'])}. Holt-Winters on your history.")
    st.markdown(f"#### Unusual transactions ({len(ins['anomalies'])})")
    an = ins["anomalies"][["date", "description", "category", "amount", "typical_for_category", "anomaly_score"]]
    st.dataframe(an, hide_index=True, use_container_width=True, column_config={
        "amount": st.column_config.NumberColumn("Amount (£)", format="%.2f"),
        "typical_for_category": st.column_config.NumberColumn("Typical", format="£%.0f")})

elif page == "Goals & limits":
    prof = st.session_state.profile
    st.markdown('<div class="eyebrow">Analysis agent settings</div>', unsafe_allow_html=True)
    st.markdown("## Your limits and goals")
    st.write("The Analysis agent compares spending with these. Change them and choose **Apply** to re-run.")
    l, g = st.columns([1, 1.2], gap="large")
    with l:
        lim = pd.DataFrame({"category": list(prof["limits"]), "monthly limit": list(prof["limits"].values())})
        lim = st.data_editor(lim, hide_index=True, use_container_width=True, num_rows="dynamic",
                             column_config={"monthly limit": st.column_config.NumberColumn(format="£%.0f")})
    with g:
        goals = st.data_editor(pd.DataFrame(prof["goals"]), hide_index=True, use_container_width=True,
                               num_rows="dynamic", column_config={
                                   "target": st.column_config.NumberColumn(format="£%.0f"),
                                   "saved": st.column_config.NumberColumn(format="£%.0f")})
        if ctx:
            for gl in R["analysis"].output["goals"]:
                st.markdown(f"**{gl['name']}** — {money(gl['saved'])} of {money(gl['target'])} · "
                            f"needs {money(gl['needed_per_month'])}/month · "
                            f"{'on track' if gl['on_track'] else 'behind'}")
                st.progress(min(gl["progress_pct"] / 100, 1.0))
    if ctx:
        st.markdown("#### What the Analysis agent's models suggest")
        lt = R["analysis"].output["limits"][["category", "limit", "suggested_limit", "overspend_risk_next_month"]]
        st.dataframe(lt, hide_index=True, use_container_width=True, column_config={
            "limit": st.column_config.NumberColumn("Your limit", format="£%.0f"),
            "suggested_limit": st.column_config.NumberColumn("Suggested limit", format="£%.0f",
                                                             help="85th percentile of your typical spending next "
                                                                  "month (trained quantile model)"),
            "overspend_risk_next_month": st.column_config.ProgressColumn(
                "Chance of going over next month", min_value=0, max_value=1, format="percent")})
        st.caption("Suggestions only — you decide. Copy any you agree with into the table above.")
    if st.button("Apply"):
        prof["limits"] = dict(zip(lim["category"], lim["monthly limit"].astype(float)))
        prof["goals"] = goals.dropna().to_dict("records")
        db.save_profile(prof["user_id"], prof)
        if st.session_state.statement is not None:
            run("Review my month")
        st.success("Limits and goals updated.")

elif page == "Ask":
    if not ctx:
        need_data()
    st.markdown('<div class="eyebrow">Orchestrator</div>', unsafe_allow_html=True)
    st.markdown("## Ask about your money")
    st.write("Try: *Can I afford a £150 jacket?* · *How is my emergency fund goal?* · *Review my November*")
    q = st.chat_input("Ask a question")
    if LLM_OK and hasattr(st, "audio_input"):
        audio = st.audio_input("Or ask by voice (transcribed on this computer by Whisper-tiny)")
        if audio is not None and st.session_state.get("last_audio") != audio.getvalue()[:64]:
            st.session_state.last_audio = audio.getvalue()[:64]
            with st.spinner("Transcribing…"):
                q = llm.transcribe(audio.getvalue())
            st.caption(f"Heard: “{q}”")
    if q:
        c = run(q)
        o = c.trace[0]
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.caption(f"Understood as **{o['intent'].replace('_', ' ')}** ({o['intent_confidence']:.0%}, "
                       f"{o.get('decided_by', 'trained classifier')}) · "
                       f"route: {' → '.join(o['plan'])}")
            aff = c.results["analysis"].output.get("affordability")
            if aff:
                col = {"comfortable": TEAL, "tight": AMBER, "not_affordable": RED}[aff["verdict"]]
                st.markdown(f'<div class="receipt"><div class="eyebrow">{aff["item"]}</div>'
                            f'<div class="big" style="color:{col}">{aff["verdict"].replace("_", " ")}</div>'
                            f'<div class="row"><span>Safe to spend now</span><span>{money(aff["safe_to_spend_before"])}</span></div>'
                            f'<div class="row"><span>After this purchase</span><span>{money(aff["safe_to_spend_after"])}</span></div></div>',
                            unsafe_allow_html=True)
                st.write("")
            for t in c.results["budget"].output["advice"]:
                st.markdown(f'<div class="tip">{t}</div>', unsafe_allow_html=True)

elif page == "Agent trace":
    if not ctx:
        need_data()
    st.markdown('<div class="eyebrow">Explainability</div>', unsafe_allow_html=True)
    st.markdown(f"## How the agents handled “{ctx.request}”")
    for i, t in enumerate(ctx.trace):
        with st.container(border=True):
            if t["agent"] == "orchestrator":
                st.markdown(f"**Step {i} · Orchestrator** — intent `{t['intent']}` "
                            f"({t['intent_confidence']:.0%}, decided by {t.get('decided_by', 'classifier')}), "
                            f"plan: {' → '.join(t['plan'])}")
                if t["extracted"].get("amount"):
                    st.caption(f"Extracted amount £{t['extracted']['amount']:,.2f} · item: {t['extracted']['item']}")
                continue
            r = R[t["agent"]]
            st.markdown(f"**Step {i} · {t['agent'].title()} agent** · {t['elapsed_ms']} ms")
            st.caption("Input: " + ", ".join(k for k in t["input_keys"] if k != "use_llm"))
            if t["agent"] == "budget" and "llm_rewrites" in r.output:
                st.caption(f"Local LLM: {r.output['llm_seconds']} s · rewrites accepted {r.output['llm_accepted']}"
                           f" / rejected {r.output['llm_rejected']}")
                st.dataframe(pd.DataFrame(r.output["llm_rewrites"]), hide_index=True, use_container_width=True)
            for n in r.notes:
                st.markdown(f"- {n}")
            with st.expander("Output"):
                for k, v in r.output.items():
                    if isinstance(v, pd.DataFrame):
                        st.markdown(f"`{k}` ({len(v)} rows)")
                        st.dataframe(v.head(10), use_container_width=True)
                    else:
                        st.markdown(f"`{k}`")
                        st.json(v, expanded=False) if isinstance(v, (dict, list)) else st.write(v)

elif page == "Data store":
    st.markdown('<div class="eyebrow">Tools & data layer</div>', unsafe_allow_html=True)
    st.markdown("## What the system has stored")
    st.write(f"SQLite database `{db.DB.name}` — every run, the cleaned transactions, your "
             "corrections (used for retraining and the merchant memory) and your profile.")
    cnt = db.counts()
    k = st.columns(4)
    for col, (name, n) in zip(k, cnt.items()):
        col.markdown(f'<div class="kpi"><div class="eyebrow">{name}</div><div class="v">{n:,}</div></div>',
                     unsafe_allow_html=True)
    st.markdown("#### Recent agent runs")
    st.dataframe(db.table("runs", 20)[["created_at", "request", "intent", "decided_by", "plan", "total_ms"]],
                 hide_index=True, use_container_width=True)
    st.markdown("#### Your corrections")
    st.dataframe(db.table("corrections", 20), hide_index=True, use_container_width=True)
    with st.expander("Latest stored transactions"):
        st.dataframe(db.table("transactions", 30), hide_index=True, use_container_width=True)

elif page == "Model performance":
    st.markdown('<div class="eyebrow">Evaluation</div>', unsafe_allow_html=True)
    st.markdown("## How well each trained component works")
    res = ROOT / "results"
    cm = json.loads((res / "categoriser_metrics.json").read_text())
    ins = json.loads((res / "insight_metrics.json").read_text())
    it = json.loads((res / "intent_metrics.json").read_text())
    ad = cm.get("adaptive", {})
    rows = [["Categoriser (in-domain test)", "Macro-F1", cm["baseline"]["test"]["macro_f1"],
             ad.get("adapted_lr", {}).get("in_domain_test", cm["test"])["macro_f1"]],
            ["Categoriser (real-format bank text)", "Macro-F1", cm["baseline"]["external"]["macro_f1"],
             cm.get("deployed_refit_check", {}).get("external_holdout",
                                                    ad.get("adapted_lr", {}).get("external_holdout", cm["external"]))["macro_f1"]],
            ["Duplicate detection", "F1", ins["deduplication"]["baseline_exact_match"]["f1"],
             ins["deduplication"]["fuzzy_window_agent"]["f1"]],
            ["Anomaly detection", "F1", ins["anomaly"]["baseline_fixed_over_100_test"]["f1"],
             ins["anomaly"]["hybrid_iforest_or_merchant_ratio_test"]["f1"]],
            ["Monthly forecast", "MAPE % (lower better)", ins["forecast"]["monthly_total_holdout_6m"]["naive"]["MAPE_pct"],
             ins["forecast"]["monthly_total_holdout_6m"]["holt"]["MAPE_pct"]],
            ["Intent routing (unseen paraphrases)", "Accuracy", it.get("baseline_keyword_router_accuracy"),
             it["test_accuracy"]]]
    an = json.loads((res / "analysis_metrics.json").read_text()) if (res / "analysis_metrics.json").exists() else None
    if an:
        lr, rk = an["limit_recommender"]["test_unseen_users"], an["overspend_risk"]["test_unseen_users"]
        agent_rk = next(v for k, v in rk.items() if "agent" in k)
        rows += [["Limit recommender (unseen users)", "Pinball loss (lower better)",
                  lr["baseline_3m_mean_plus_1sd"]["pinball_loss"], lr["quantile_gbr (agent)"]["pinball_loss"]],
                 ["Limit recommender (unseen users)", "Coverage (target 0.85)",
                  lr["baseline_3m_mean_x1.1"]["coverage"], lr["quantile_gbr (agent)"]["coverage"]],
                 ["Overspend early warning (unseen users)", "ROC-AUC",
                  rk["baseline_linear_projection"]["auc"], agent_rk["auc"]]]
    lm = json.loads((res / "llm_metrics.json").read_text()) if (res / "llm_metrics.json").exists() else None
    if lm:
        ro = lm["routing"]
        rows.append(["Orchestrator: hybrid classifier + local LLM (40 phrases)", "Accuracy",
                     ro["keyword_router"]["accuracy"], ro["hybrid (agent)"]["accuracy"]])
        bs = {r["generator"]: r for r in lm["budget_advice"]["summary"]}
        rows.append(["Budget agent: sentences that change meaning (per answer)", "lower better (unchecked LLM vs agent)",
                     bs["llm_unchecked"]["sentences_failing_checks"], bs["llm_checked (agent)"]["sentences_failing_checks"]])
    vm = json.loads((res / "voice_metrics.json").read_text()) if (res / "voice_metrics.json").exists() else None
    if vm:
        rows.append(["Voice → intent (24 spoken clips)", "Accuracy", None, vm["intent_accuracy_from_speech"]])
    st.dataframe(pd.DataFrame(rows, columns=["Component", "Metric", "Baseline", "APFI agent"]),
                 hide_index=True, use_container_width=True, height=36 * (len(rows) + 1) + 4)
    if (res / "ablation.json").exists():
        ab = json.loads((res / "ablation.json").read_text())
        st.markdown("#### Ablation — remove one capability at a time (last 6 months of the user's ledger)")
        c = ab["categorisation_last_6_months"]
        st.dataframe(pd.DataFrame([
            ["Categorisation accuracy", "keywords only", c["keywords_only"]["accuracy"]],
            ["Categorisation accuracy", "trained model, no personal memory", c["trained_model_only (no memory)"]["accuracy"]],
            ["Categorisation accuracy", "full agent (model + memory)", c["full_agent (model + memory)"]["accuracy"]],
            ["Spend overstated by duplicates (£)", "no de-duplication", ab["deduplication"]["overstated_spend_without_dedup_gbp"]],
            ["Spend overstated by duplicates (£)", "with Ingestion agent", ab["deduplication"]["overstated_spend_with_agent_gbp"]],
            ["Monthly forecast MAPE (%)", "no anomaly screening", ab["forecasting"]["without_anomaly_screening"]["monthly_MAPE_pct_vs_typical_spend"]],
            ["Monthly forecast MAPE (%)", "with Advisor agent screening", ab["forecasting"]["with_anomaly_screening"]["monthly_MAPE_pct_vs_typical_spend"]],
        ], columns=["Measure", "Configuration", "Value"]), hide_index=True, use_container_width=True)
    if (res / "categoriser_metrics.json").exists() and "adaptive" in cm:
        curve = cm["adaptive"]["learning_curve_external_f1_by_corrections"]
        fig = go.Figure(go.Scatter(x=[int(k) for k in curve], y=list(curve.values()), mode="lines+markers",
                                   line=dict(color=TEAL, width=3)))
        fig.update_layout(height=260, margin=dict(l=0, r=0, t=30, b=0), plot_bgcolor="white",
                          paper_bgcolor="rgba(0,0,0,0)", title="Adaptation: macro-F1 on real bank text vs labelled corrections",
                          xaxis_title="corrections added", yaxis=dict(range=[0, 1], gridcolor=LINE))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    if lm:
        st.markdown("#### Budget agent advice: template vs local LLM (15 scenarios)")
        st.dataframe(pd.DataFrame(lm["budget_advice"]["summary"]), hide_index=True, use_container_width=True)
        st.caption(f"The local LLM rewrites each fact; {lm['budget_advice']['rewrite_acceptance_rate']:.0%} of "
                   f"{lm['budget_advice']['rewrites_total']} rewrites passed the checks. Rejected ones (changed "
                   "numbers, drifted meaning, added words like 'over'/'within') are replaced by the original fact.")
    c1, c2 = st.columns(2)
    for col, img, cap in [(c1, "confusion_test.png", "Categoriser confusion matrix — in-domain test set"),
                          (c2, "forecast_food.png", "Weekly forecast comparison — Food & Dining (Holt-Winters deployed; see metrics)"),
                          (c1, "overspend_warning_f1.png", "Analysis agent: overspend early warning by check-in day")]:
        if (res / img).exists():
            col.image(str(res / img), caption=cap, use_container_width=True)
