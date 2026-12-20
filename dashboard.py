"""Streamlit client. All predictions and metrics come from FastAPI."""
import base64
import os
from html import escape
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

from addresslab.batch import MAX_LENGTH, MAX_ROWS, MAX_UPLOAD_MB, check_address, parse_upload, results_csv

ROOT = Path(__file__).parent
API = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
DOCS = os.getenv("DOCS_URL", "http://127.0.0.1:8000/docs")
LABELS = {
    "flat": "Flat", "houseorplot": "House or plot", "landparcel": "Land parcel",
    "commercial unit": "Commercial unit", "others": "Other",
}
EXAMPLES = {
    "Flat": "Flat 204, Cedar Heights, Lakeview Road",
    "Villa": "Villa 14, Silver Oak Colony",
    "Shop": "Shop 12, Coral Market, West Grove",
    "Land": "Survey 72, Maple Village, Fern Hill",
    "Unclear": "Unit 12, Pine Square",
}
ICONS = {
    "brand": "M2 6l6-3 8 3 6-3v15l-6 3-8-3-6 3z M8 3v15 M16 6v15",
    "flat": "M4 21V4h11v17M15 9h5v12M2 21h20 M8 8h3M8 12h3M8 16h3",
    "houseorplot": "M2 11l10-9 10 9M5 9v12h14V9M10 21v-7h4v7",
    "landparcel": "M2 12l10-6 10 6-10 6z M2 16l10 6 10-6 M12 10V2 M9 5l3 3 3-3",
    "commercial unit": "M3 10l2-6h14l2 6M3 10a3 3 0 006 0 3 3 0 006 0 3 3 0 006 0M5 14v7h14v-7M10 21v-6h4v6",
    "others": "M12 22s8-8 8-13a8 8 0 10-16 0c0 5 8 13 8 13z M9 9a3 3 0 106 0 3 3 0 10-6 0",
}
st.set_page_config(page_title="Address Lab", page_icon=":material/pin_drop:", layout="wide")


def icon(name):
    ink = "#ffffff" if name == "brand" else "#077463"
    size = 22 if name == "brand" else 27
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
           f'stroke="{ink}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
           f'<path d="{ICONS[name]}"/></svg>')
    data = base64.b64encode(svg.encode()).decode()
    return f'<img alt="" width="{size}" height="{size}" src="data:image/svg+xml;base64,{data}">'


def request(path, **kwargs):
    try:
        method = "POST" if kwargs else "GET"
        response = httpx.request(method, API + path, timeout=30 if kwargs else 3,
                                 trust_env=False, **kwargs)
        if response.status_code in (413, 422):
            detail = response.json()["detail"]
            raise ValueError(detail if isinstance(detail, str) else detail[0]["msg"])
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError as exc:
        raise ValueError("The API is unavailable. Start the backend and retry.") from exc


def header(mode):
    online = mode is not None
    badge = {"synthetic": "SYNTHETIC DATA DEMO", "local": "LOCAL MODEL", None: "OFFLINE"}
    st.html(f"<style>{(ROOT / 'ui/style.css').read_text(encoding='utf-8')}</style>")
    art = base64.b64encode((ROOT / "ui/map.svg").read_bytes()).decode()
    st.html(f"""
    <div class="mast">
      <div class="brand"><span class="logo">{icon('brand')}</span>Address Lab</div>
      <div class="status">
        <span class="alive"><i class="dot {'' if online else 'down'}"></i>API {'online' if online else 'offline'}</span>
        <a href="{escape(DOCS)}" target="_blank" rel="noopener noreferrer">API docs ↗</a>
      </div>
    </div>""")
    st.html(f"""
    <section class="hero">
      <img class="map" alt="" src="data:image/svg+xml;base64,{art}">
      <div class="tagline">{badge[mode]}</div>
      <h1>Property classifier</h1>
      <div class="sub">Identify the property type from one address or a CSV of addresses.</div>
    </section>""")


def heading(title, caption=""):
    h = f'<div class="headline">{escape(title)}</div>'
    if caption:
        h += f'<div class="hint">{escape(caption)}</div>'
    st.html(h)


def stats(values):
    cards = "".join(f'<div class="stat"><small>{label}</small><b>{value}</b></div>'
                    for label, value in values)
    st.html(f'<div class="stats">{cards}</div>')


def score_card(result, threshold):
    if not result:
        st.html(f"""<div class="score-card placeholder">
        <div class="tile">{icon("others")}</div><div class="headline">Ready to classify</div>
        <div class="hint">Enter an address and select Classify address to see the five scores.</div></div>""")
        return
    category = result["categories"]
    low = result["needs_review"]
    flag = f'<div class="flag">Review suggested. The top score is below {threshold:.0%}.</div>' if low else ""
    bars = []
    for key, value in sorted(result["probabilities"].items(), key=lambda pair: -pair[1]):
        bars.append(f"""
          <div class="prob {'winner' if key == category else ''}">
            <div>{LABELS[key]}</div><div class="track"><i style="width:{value:.3%}"></i></div>
            <div class="num">{value:.1%}</div>
          </div>""")
    terms = "".join(f"<span>{escape(word)}</span>" for word in result["signals"])
    st.html(f"""
    <section class="score-card" aria-label="Prediction">
      <div class="score-head">
        <div class="confidence"><div class="tile">{icon(category)}</div>
        <div><small>Predicted type</small><strong>{LABELS[category]}</strong></div></div>
        <div class="big {'low' if low else ''}"><small>Confidence</small><strong>{result['confidence']:.1%}</strong></div>
      </div>
      <div class="probs">{''.join(bars)}</div>
      {flag}
      <div class="support">Supporting words {terms or '· No strong word match'}</div>
    </section>""")


def choose_example(address):
    st.session_state.address = address
    st.session_state.pending = True


def single(report):
    state = st.session_state
    if "address" not in state:
        choose_example(EXAMPLES["Flat"])
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="entry"):
        heading("Property address", "Use a fictional address or try one of the examples.")
        address = st.text_area("Property address", key="address", height=110,
                               placeholder="Enter a street, building or plot…",
                               max_chars=MAX_LENGTH, label_visibility="collapsed")
        classify = st.button("Classify address", key="submit", type="primary", width="stretch",
                             icon=":material/arrow_forward:", icon_position="right")
        st.html('<div class="subtle">Try an example</div>')
        with st.container(horizontal=True, key="examples", gap="small"):
            for label, sample in EXAMPLES.items():
                st.button(label, key="sample_" + label, on_click=choose_example, args=(sample,))

        if address != state.get("previous"):
            state.pop("prediction", None)
        pending = state.pop("pending", False)
        if classify or pending:
            try:
                check_address(address)
                state.prediction = request("/predict", json={"property_address": address})
                state.previous = address
            except ValueError as exc:
                state.pop("prediction", None)
                st.error(str(exc))
    with right:
        score_card(state.get("prediction"), report["review_threshold"])
    st.html(f"""<div class="note"><b>Reading the scores.</b> Confidence is the model's top probability.
    Scores below {report["review_threshold"]:.0%} are flagged for review. Supporting words favor the top
    choice over the runner-up.</div>""")


def reset_batch():
    st.session_state.pop("batch", None)


def check_upload():
    """Clear the old result and flag a bad replacement before the user submits it."""
    reset_batch()
    state = st.session_state
    state.upload_rows = 0
    state.upload_error = None
    if state.upload_file is not None:
        try:
            state.upload_rows = len(parse_upload(state.upload_file.getvalue()))
        except ValueError as exc:
            state.upload_error = str(exc)


def bulk():
    sample = (ROOT / "examples/addresses.csv").read_bytes()
    left, right = st.columns([1.15, 1], gap="medium")
    with left, st.container(key="upload"):
        heading("Upload a CSV", f"UTF-8 · up to {MAX_ROWS:,} rows · {MAX_UPLOAD_MB} MB per file")
        upload = st.file_uploader("Upload addresses", type="csv", label_visibility="collapsed",
                                  key="upload_file", on_change=check_upload)
        count = st.session_state.get("upload_rows", 0)
        if st.session_state.get("upload_error"):
            st.error(st.session_state.upload_error)
        elif count:
            st.caption(f"Ready to classify · {count:,} {'row' if count == 1 else 'rows'}")
        run_upload = st.button("Classify file", type="primary", disabled=not count or upload is None,
                               width="stretch", icon=":material/upload_file:")
    with right, st.container(key="downloads"):
        heading("Try the sample", "Include id and property_address. Quote addresses with commas.")
        st.code('id,property_address\n001,"Flat 204, Cedar Heights"', language="csv")
        with st.container(horizontal=True, gap="small"):
            use_sample = st.button("Run sample", icon=":material/play_arrow:")
            st.download_button("Sample CSV", sample, "addresses.csv", "text/csv",
                               on_click="ignore", icon=":material/download:")
    if run_upload or use_sample:
        reset_batch()
        data = sample if use_sample else upload.getvalue()
        name = "Sample CSV" if use_sample else upload.name
        try:
            with st.spinner("Classifying addresses…"):
                result = request("/predict/batch", files={"file": ("input.csv", data, "text/csv")})
            st.session_state.batch = name, result
            st.session_state.review_only = False
        except ValueError as exc:
            st.error(str(exc))
    if "batch" not in st.session_state:
        return
    name, response = st.session_state.batch
    rows = response["rows"]
    avg = sum(r["confidence"] for r in rows) / len(rows)
    stats([("Addresses", f"{len(rows):,}"), ("Mean score", f"{avg:.1%}"),
           ("For review", f"{response['review_count']:,}")])
    with st.container(key="batchTable"):
        heading("Batch results", name)
        only_review = st.toggle("Show only rows for review", key="review_only")
        visible = [row for row in rows if not only_review or row["needs_review"]]
        if visible:
            frame = pd.DataFrame({
                "ID": [r["id"] for r in visible],
                "Property type": [LABELS[r["categories"]] for r in visible],
                "Confidence": [round(100 * r["confidence"], 1) for r in visible],
                "Review": ["Check" if r["needs_review"] else "—" for r in visible],
            })
            st.dataframe(frame, hide_index=True, width="stretch", height=min(364, 39 + 35 * len(frame)),
                         column_config={"Confidence": st.column_config.ProgressColumn(
                             "Confidence", format="%.1f%%", min_value=0, max_value=100)})
        else:
            st.info("No rows need review.")
        with st.container(horizontal=True):
            st.download_button("Download all results", results_csv(rows), "predictions.csv",
                               "text/csv", type="primary", on_click="ignore", icon=":material/download:")
            st.download_button("Labels only", results_csv(rows, labels_only=True), "labels.csv",
                               "text/csv", on_click="ignore")


def model_card(report):
    if report["confusion_matrix"] is None:
        st.info("Your local pipeline is active. Add reports/confusion_matrix.csv to its folder "
                "and restart the API to display its evaluation.")
        return
    local = report["data"] == "local"
    first = ("Holdout rows", f"{report['test_rows']:,}") if local else (
        "Synthetic training rows", f"{report['train_rows']:,}")
    accuracy = f"{report['accuracy']:.2%}" if local else f"{report['accuracy']:.1%}"
    f1 = f"{report['macro_f1']:.4f}" if local else f"{report['macro_f1']:.3f}"
    stats([first, ("Holdout accuracy" if local else "Test accuracy", accuracy), ("Macro F1", f1)])
    left, right = st.columns([1.35, 1], gap="medium")
    with left, st.container(key="matrix"):
        source = "held-out" if local else "fictional"
        heading("Confusion matrix", f"Rows show actual types. Columns show predictions on {report['test_rows']:,} {source} addresses.")
        names = ["Flat", "House / plot", "Land", "Commercial", "Other"]
        head = "".join(f"<th>{x}</th>" for x in names)
        lines = []
        for i, row in enumerate(report["confusion_matrix"]):
            cells = "".join(f'<td class="{"correct" if i == j else "miss" if x else ""}">{x}</td>'
                            for j, x in enumerate(row))
            lines.append(f"<tr><th>{names[i]}</th>{cells}</tr>")
        st.html(f'<div class="mtable"><table><thead><tr><th>Actual</th>{head}</tr></thead>'
                f'<tbody>{"".join(lines)}</tbody></table></div>')
        st.caption("Green cells are correct predictions. Amber cells show errors.")
    with right, st.container(key="about"):
        heading("About this model")
        if local:
            st.html("""<div class="model-copy">
              <div><b>Source</b><br>Predictions use your saved local pipeline. Its training data stays outside the app.</div>
              <div><b>Evaluation</b><br>These scores come from your saved confusion matrix. They describe the earlier evaluation run.</div>
              <div><b>Supporting words</b><br>The app temporarily removes each of up to 20 words and checks whether the winning score loses ground to the runner-up.</div>
            </div>""")
            return
        st.html(f"""<div class="model-copy">
          <div><b>Method</b><br>Logistic regression uses word and character TF-IDF features after Unicode cleanup.</div>
          <div><b>Evaluation</b><br>The test uses different wording and place names.
          The {report['review_threshold']:.0%} rule flagged {report['flagged_rows']} rows,
          catching {report['flagged_errors']} of {report['errors']} errors.</div>
          <div><b>Limits</b><br>Synthetic scores do not establish real-world accuracy.
          A landmark can be mistaken for the target property.</div></div>""")


try:
    metrics = request("/model")
except ValueError:
    header(None)
    st.warning("Start FastAPI first, then reconnect. With the complete project you can run python run.py.")
    if st.button("Reconnect", type="primary"):
        st.rerun()
    st.stop()

header(metrics["data"])
one, many, about = st.tabs([":material/location_on: Single address", ":material/upload_file: Batch CSV",
                            ":material/analytics: Model report"])
with one:
    single(metrics)
with many:
    bulk()
with about:
    model_card(metrics)
