"""Run with: streamlit run app/streamlit_app.py"""
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gapscout.cli import slug, study  # noqa: E402
from gapscout.config import Config  # noqa: E402

st.set_page_config(page_title="gapscout", layout="wide")
st.title("gapscout")
st.caption("Unmet needs in a market, backed by quotes from real users.")

cfg = Config.from_env()
runs = sorted((cfg.data_dir / "runs").glob("*/run.json"), key=lambda p: p.stat().st_mtime, reverse=True)

with st.sidebar:
    market = st.text_input("Market", placeholder="AI code review tools")
    cfg.competitors = st.slider("Products to study", 2, 10, cfg.competitors)
    start = st.button("Run study", type="primary", disabled=not market.strip())
    previous = st.selectbox("Previous runs", runs, format_func=lambda p: p.parent.name,
                            index=0 if runs else None)

if start:
    messages: list[str] = []
    with st.status("Running...", expanded=True) as status:
        box = st.empty()
        try:
            # Research branches log from worker threads, so only append there and
            # draw from this thread after each graph step.
            state, out, _ = study(cfg, market.strip(), log=messages.append,
                                  on_step=lambda: box.code("\n".join(messages)))
        except RuntimeError as exc:
            status.update(label="Failed", state="error")
            st.error(str(exc))
            st.stop()
        status.update(label="Done", state="complete", expanded=False)
    previous = cfg.data_dir / "runs" / slug(market.strip()) / "run.json"

if previous is None:
    st.info("Enter a market and run a study.")
    st.stop()

run = json.loads(Path(previous).read_text())
stats = run["stats"]
complaints = {c["id"]: c for c in run["complaints"]}

st.header(run["market"])
columns = st.columns(4)
columns[0].metric("Documents", stats["documents"])
columns[1].metric("Verified quotes", stats["verified"])
columns[2].metric("Rejected", len(run["rejected"]))
columns[3].metric("Gaps with evidence", stats["gaps_passed"])

found_tab, rejected_tab, stats_tab = st.tabs(["Gaps", "Rejected quotes", "Run details"])

with found_tab:
    for gap in run["gaps"]:
        label = f"{gap['title']} · score {gap['score']}" if gap["passed"] else f"{gap['title']} · weak signal"
        with st.expander(label, expanded=gap["passed"]):
            st.write(gap["description"])
            unmet = f"{gap['unmet']:.2f}" if gap.get("checked") else "not checked"
            st.caption(f"reach {gap['reach']:.2f} · severity {gap['severity']:.2f} · unmet {unmet}")
            for cid in gap["complaint_ids"]:
                c = complaints[cid]
                st.markdown(f"**{c['competitor']}**: “{c['quote']}” ([{c['source']}]({c['url']}))")
            for claim in gap["claims"]:
                st.warning(f"{claim['competitor']} says it solves this: “{claim['quote']}”")

with rejected_tab:
    for item in run["rejected"]:
        c = item["complaint"]
        st.markdown(f"**{c['competitor']}**: “{c['quote']}”")
        st.caption(item["reason"])

with stats_tab:
    st.json(stats)
    st.download_button("Download run.json", Path(previous).read_text(), "run.json")
