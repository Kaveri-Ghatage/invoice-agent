"""Invoice Agent - Streamlit screen.  Run with:  streamlit run app.py"""
import json
import os
import time

import pandas as pd
import streamlit as st

import engine as E

st.set_page_config(page_title="Invoice Agent", page_icon="🧾", layout="wide")
E.init_db()

ICON = {"pending": "⚪", "running": "⏳", "ok": "✅", "warn": "⚠️", "fail": "❌", "info": "ℹ️", "skip": "⏭️"}
BANNER = {"APPROVED": st.success, "NEEDS REVIEW": st.warning, "NEEDS INFO": st.info, "REJECTED": st.error}


def stage_markdown(state: list[dict]) -> str:
    out = []
    for i, name in enumerate(E.STAGES):
        s = state[i]
        detail = f" - {s['detail']}" if s["detail"] else ""
        out.append(f"{ICON[s['status']]} **{i + 1}. {name}**{detail}")
    return "\n\n".join(out)


def blank_state() -> list[dict]:
    return [{"status": "pending", "detail": ""} for _ in E.STAGES]


def show_result(r: E.Result) -> None:
    BANNER[r.decision](f"**{r.decision}**  \n{r.headline}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Vendor", r.vendor or r.data.get("vendor_name") or "-")
    c2.metric("Invoice no.", r.data.get("invoice_number") or "(missing)")
    c3.metric("Total", E.inr(r.total) if r.total is not None else "-")
    c4.metric("Purchase order", r.matched_po or r.suggested_po or "-")

    st.markdown(f"**Next step:** {r.next_step}")
    if r.reasons and r.decision != "APPROVED":
        st.markdown("**Why:**")
        for x in r.reasons:
            st.markdown(f"- {x}")
    elif r.decision == "APPROVED":
        st.markdown(f"**Why:** {r.reasons[0]}")

    if r.po:
        with st.expander("Purchase order balance", expanded=False):
            st.table(
                pd.DataFrame(
                    {
                        "PO total": [E.inr(r.po["po_total"])],
                        "Approved before": [E.inr(r.po["billed_before"])],
                        "Balance before": [E.inr(r.po["remaining"])],
                        "This invoice": [E.inr(r.total)],
                        "Over (+) / under (-)": [f"{r.po.get('over_pct', 0):+.1f}%"],
                    }
                )
            )
    if r.vendor_message:
        st.text_area("Draft message to the vendor (a person reviews it before sending)", r.vendor_message, height=260)

    with st.expander("What the reader extracted", expanded=False):
        st.caption(f"Read with: {r.source}")
        flat = {k: v for k, v in r.data.items() if k != "line_items"}
        st.table(pd.DataFrame({"field": list(flat.keys()), "value": [str(v) if v is not None else "(missing)" for v in flat.values()]}))
        if r.data.get("line_items"):
            st.dataframe(pd.DataFrame(r.data["line_items"]), hide_index=True)
    with st.expander("All checks (audit trail)", expanded=False):
        for line in r.evidence:
            st.markdown(f"- {line}")


# ----------------------------------------------------------------- sidebar
st.sidebar.title("🧾 Invoice Agent")
page = st.sidebar.radio("Go to", ["Run an invoice", "Dashboard", "How it works"])
has_key = bool(os.getenv("GEMINI_API_KEY"))
st.sidebar.divider()
use_ai = st.sidebar.checkbox("Use AI reader (Gemini)", value=has_key, disabled=not has_key)
slow = st.sidebar.checkbox("Slow mode (easier to watch in a demo)", value=True)
if not has_key:
    st.sidebar.warning("No GEMINI_API_KEY found in .env. Only the offline reader will work (text PDFs).")

# ----------------------------------------------------------------- page 1
if page == "Run an invoice":
    st.title("Run an invoice")
    st.caption("Pick a sample or upload a PDF. Watch each stage run, then read the decision and the reasons.")

    mode = st.radio("Input", ["Pick a sample invoice", "Upload a PDF"], horizontal=True)
    path, name = None, None
    if mode == "Pick a sample invoice":
        if not E.INVOICE_DIR.exists():
            st.error(f"Sample folder not found: {E.INVOICE_DIR}. Keep the test_data folder next to app.py.")
        else:
            files = sorted(p.name for p in E.INVOICE_DIR.glob("*.pdf"))
            name = st.selectbox("Sample invoice", files)
            path = E.INVOICE_DIR / name if name else None
    else:
        up = st.file_uploader("Invoice PDF", type=["pdf"])
        if up is not None:
            name = up.name
            path = E.UPLOAD_DIR / name
            path.write_bytes(up.getvalue())

    if st.button("▶ Run process", type="primary", disabled=path is None):
        state = blank_state()
        st.subheader("Live run")
        box = st.empty()
        box.markdown(stage_markdown(state))
        result = None
        for event in E.process_invoice(path, filename=name, use_ai=use_ai):
            if event.get("final"):
                result = event["result"]
                break
            state[event["i"]] = {"status": event["status"], "detail": event["detail"]}
            box.markdown(stage_markdown(state))
            if slow:
                time.sleep(0.45 if event["status"] == "running" else 0.25)
        st.session_state["last_result"] = result
        st.session_state["last_state"] = state
        st.rerun()

    if st.session_state.get("last_result") is not None:
        st.subheader("Live run (last)")
        st.markdown(stage_markdown(st.session_state["last_state"]))
        st.subheader("Decision")
        show_result(st.session_state["last_result"])

# ----------------------------------------------------------------- page 2
elif page == "Dashboard":
    st.title("Dashboard")
    df = E.load_runs()
    total_runs = 0 if df.empty else len(df)
    counts = {} if df.empty else df["decision"].value_counts().to_dict()
    cols = st.columns(5)
    cols[0].metric("Invoices processed", total_runs)
    for col, label in zip(cols[1:], ["APPROVED", "NEEDS REVIEW", "NEEDS INFO", "REJECTED"]):
        col.metric(label.title(), counts.get(label, 0))

    if not df.empty:
        # ---- business impact (all numbers come from the runs above; minutes are adjustable assumptions)
        auto = int(counts.get("APPROVED", 0) + counts.get("REJECTED", 0))
        human = int(counts.get("NEEDS REVIEW", 0) + counts.get("NEEDS INFO", 0))
        with st.expander("Assumptions behind the time-saved figure (change them)"):
            a1, a2 = st.columns(2)
            manual_min = a1.number_input("Minutes an AP person needs per invoice by hand", 1.0, 60.0, 6.0, 0.5)
            review_min = a2.number_input("Minutes to review a flagged invoice with the agent's notes", 0.5, 60.0, 2.0, 0.5)
        saved = auto * manual_min + human * max(manual_min - review_min, 0)
        blocked = float(df.loc[df["decision"] == "REJECTED", "total"].fillna(0).sum())
        waiting = float(df.loc[df["decision"].isin(["NEEDS REVIEW", "NEEDS INFO"]), "total"].fillna(0).sum())
        dups = int(df["headline"].fillna("").str.contains("Duplicate: invoice", regex=False).sum())
        st.subheader("Business impact")
        k = st.columns(4)
        k[0].metric("Handled without a human", f"{auto} of {total_runs}", f"{round(100 * auto / total_runs)}%", delta_color="off")
        k[1].metric("AP time saved (est.)", f"{saved:,.0f} min")
        k[2].metric("Payments blocked", f"Rs. {blocked:,.0f}")
        k[3].metric("Duplicates caught", dups)
        st.caption(
            f"Rs. {waiting:,.0f} is waiting for a human decision. 'Handled without a human' means approved or rejected "
            "automatically; flagged invoices go to a person with the reasons already written. Time saved is an estimate "
            "from the assumptions above, not a measurement."
        )

    if df.empty:
        st.info("No runs yet. Go to 'Run an invoice', or use the self-test below.")
    else:
        left, right = st.columns([1, 2])
        with left:
            st.subheader("Decisions")
            st.bar_chart(pd.Series(counts, name="invoices"))
        with right:
            st.subheader("History")
            view = df[["id", "run_time", "file_name", "vendor", "invoice_no", "total", "matched_po", "decision", "headline"]]
            f = st.multiselect("Filter by decision", sorted(df["decision"].unique()), default=sorted(df["decision"].unique()))
            st.dataframe(view[view["decision"].isin(f)], hide_index=True, width="stretch")
            st.download_button("Download history (CSV)", view.to_csv(index=False), "invoice_history.csv", "text/csv")

    st.divider()
    st.subheader("Self-test")
    st.caption("Clears the history, runs all 9 sample invoices in order, and compares each result with the expected answer.")
    if st.button("Run all 9 samples"):
        with st.spinner("Running..."):
            st.session_state["selftest"] = E.run_all_samples(use_ai=use_ai)
        st.rerun()
    if "selftest" in st.session_state:
        t = st.session_state["selftest"]
        st.metric("Matches expected", f"{int(t['match'].sum())} / {len(t)}")
        st.dataframe(t, hide_index=True, width="stretch")

    st.divider()
    with st.expander("Reset history"):
        if st.checkbox("Yes, delete all runs (use before rehearsing the demo)"):
            if st.button("Delete history"):
                E.reset_db()
                st.session_state.pop("selftest", None)
                st.session_state.pop("last_result", None)
                st.rerun()

# ----------------------------------------------------------------- page 3
else:
    st.title("How it works")
    st.markdown(
        f"""
**Idea:** the AI model only *reads* the invoice. Every approve / reject decision comes from simple, visible rules.

**Stages**
1. Receive the PDF.
2. Read it: a text PDF is read directly; a scanned image goes to the AI reader as a picture.
3. Extract fields (vendor, invoice number, date, PO number, tax, total, line items).
4. Completeness: invoice number, date, vendor and total must exist, otherwise **NEEDS INFO** and a message to the vendor is drafted.
5. Vendor must be on the approved list, otherwise **REJECTED**.
6. Duplicate check (same vendor and invoice number) otherwise **REJECTED**.
7. Match a purchase order. No PO number: suggest one by vendor and amount, but send to **NEEDS REVIEW**, never auto-approve.
8. Amount check against the PO's *remaining balance* (so split invoices work).
9. Decide, explain, and save to history.

**Amount rules (edit at the top of `engine.py`)**

| Invoice vs PO balance | Decision |
|---|---|
| up to {E.OK_TOLERANCE_PCT:.0f}% above (or below) | APPROVED |
| {E.OK_TOLERANCE_PCT:.0f}% to {E.REVIEW_TOLERANCE_PCT:.0f}% above | NEEDS REVIEW |
| more than {E.REVIEW_TOLERANCE_PCT:.0f}% above | REJECTED |

**Assumptions:** all inputs are made-up test data; amounts include 18% GST; currency is INR; PO balance counts only invoices that were APPROVED.

**Limits (honest):** no email inbox connection yet, no human approve button, and the offline reader only handles clean text PDFs.
"""
    )
