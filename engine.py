"""
Invoice engine: read -> extract -> check -> decide.

Design rule (say this in your demo):
  * The AI model only READS the invoice (turns a PDF/scan into fields).
  * Every approve / reject decision comes from plain Python rules below.
    That makes the decision predictable, testable and easy to explain.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd
import pdfplumber
import pymupdf
from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")

# Sample data: normally in test_data/, but also accepted flat next to app.py.
DATA_DIR = BASE / "test_data" if (BASE / "test_data").exists() else BASE
INVOICE_DIR = next(
    (p for p in (DATA_DIR / "invoices", BASE / "invoices", DATA_DIR) if p.exists() and any(p.glob("inv_*.pdf"))),
    DATA_DIR / "invoices",
)

# The database, AI-read cache and uploads live outside OneDrive (if possible)
# so OneDrive sync never locks the database file.
_local = os.getenv("LOCALAPPDATA")
STATE_DIR = (Path(_local) / "invoice-agent") if _local else (BASE / "state")
CACHE_DIR = STATE_DIR / "cache"
UPLOAD_DIR = STATE_DIR / "uploads"
for _d in (STATE_DIR, CACHE_DIR, UPLOAD_DIR):
    _d.mkdir(parents=True, exist_ok=True)
DB_PATH = STATE_DIR / "invoice_agent.db"

# ---------------------------------------------------------------- business rules
OK_TOLERANCE_PCT = 2.0        # invoice up to 2% above the PO balance -> auto approve
REVIEW_TOLERANCE_PCT = 10.0   # 2% to 10% above -> human review; above 10% -> reject
VENDOR_NAME_MATCH = 0.90      # how close a vendor name must be to the approved list
MATH_TOLERANCE = 1.0          # subtotal + tax may differ from total by Rs 1 (rounding)

REQUIRED = [
    ("vendor_name", "vendor name"),
    ("invoice_number", "invoice number"),
    ("invoice_date", "invoice date"),
    ("total", "total amount"),
]

STAGES = [
    "Receive file",
    "Read document",
    "Extract fields",
    "Check completeness",
    "Check vendor",
    "Check duplicate",
    "Match purchase order",
    "Check amount",
    "Decide and save",
]

DECISION_STATUS = {
    "APPROVED": "ok",
    "NEEDS REVIEW": "warn",
    "NEEDS INFO": "info",
    "REJECTED": "fail",
}


def inr(x) -> str:
    try:
        return f"Rs. {float(x):,.2f}"
    except (TypeError, ValueError):
        return "n/a"


# ---------------------------------------------------------------- database
def _query(sql: str, params=()) -> list[sqlite3.Row]:
    with closing(sqlite3.connect(DB_PATH, timeout=15)) as c:
        c.row_factory = sqlite3.Row
        return c.execute(sql, params).fetchall()


def _exec(sql: str, params=()) -> int:
    with closing(sqlite3.connect(DB_PATH, timeout=15)) as c:
        with c:
            cur = c.execute(sql, params)
            return cur.lastrowid


def init_db() -> None:
    _exec(
        """CREATE TABLE IF NOT EXISTS runs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_time TEXT, file_name TEXT, vendor TEXT, invoice_no TEXT,
            invoice_date TEXT, po_ref TEXT, matched_po TEXT, total REAL,
            decision TEXT, headline TEXT, reasons TEXT, extracted TEXT, source TEXT)"""
    )
    # human-review columns (added later, so older databases are upgraded in place)
    have = {r["name"] for r in _query("PRAGMA table_info(runs)")}
    for col in ("final_decision", "reviewer", "review_note", "reviewed_at", "suggested_po"):
        if col not in have:
            _exec(f"ALTER TABLE runs ADD COLUMN {col} TEXT")


def reset_db() -> None:
    init_db()
    _exec("DELETE FROM runs")
    _exec("DELETE FROM sqlite_sequence WHERE name = 'runs'")


def load_runs() -> pd.DataFrame:
    init_db()
    rows = _query("SELECT *, COALESCE(final_decision, decision) AS final_status FROM runs ORDER BY id DESC")
    return pd.DataFrame([dict(r) for r in rows])


def find_duplicate(vendor: str, invoice_no: str):
    key = norm_inv(invoice_no)
    for r in _query(
        "SELECT * FROM runs WHERE vendor = ? AND COALESCE(final_decision, decision) IN ('APPROVED','NEEDS REVIEW') ORDER BY id",
        (vendor,),
    ):
        if norm_inv(r["invoice_no"]) == key:
            return r
    return None


def po_billed(po_number: str) -> float:
    rows = _query(
        "SELECT COALESCE(SUM(total),0) AS s FROM runs WHERE matched_po = ? AND COALESCE(final_decision, decision) = 'APPROVED'",
        (po_number,),
    )
    return float(rows[0]["s"]) if rows else 0.0


def save_run(r: "Result") -> int:
    init_db()
    d = r.data or {}
    return _exec(
        """INSERT INTO runs(run_time,file_name,vendor,invoice_no,invoice_date,po_ref,matched_po,
           total,decision,headline,reasons,extracted,source,final_decision,suggested_po)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            r.file_name,
            r.vendor or d.get("vendor_name"),
            d.get("invoice_number"),
            d.get("invoice_date"),
            d.get("po_reference"),
            r.matched_po or None,
            r.total,
            r.decision,
            r.headline,
            json.dumps(r.reasons),
            json.dumps(d),
            r.source,
            r.decision,
            r.suggested_po or None,
        ),
    )


def record_review(run_id: int, action: str, reviewer: str, note: str) -> str:
    """A person decides a flagged invoice. The agent's own decision stays on record; the final status changes."""
    init_db()
    reviewer, note = (reviewer or "").strip(), (note or "").strip()
    if action not in ("APPROVED", "REJECTED"):
        raise ValueError("Action must be APPROVED or REJECTED.")
    if not reviewer or not note:
        raise ValueError("Please enter your name and a short reason.")
    rows = _query("SELECT * FROM runs WHERE id = ?", (run_id,))
    if not rows:
        raise ValueError("That run was not found.")
    r = rows[0]
    if r["decision"] not in ("NEEDS REVIEW", "NEEDS INFO"):
        raise ValueError("Only flagged invoices need a person's decision.")
    if r["reviewer"]:
        raise ValueError("This invoice was already decided by a person.")
    if action == "APPROVED" and r["decision"] != "NEEDS REVIEW":
        raise ValueError("An invoice with missing information cannot be approved. Ask the vendor for a corrected invoice.")
    po = r["matched_po"] or (r["suggested_po"] if action == "APPROVED" else None)
    _exec(
        "UPDATE runs SET final_decision = ?, reviewer = ?, review_note = ?, reviewed_at = ?, matched_po = ? WHERE id = ?",
        (action, reviewer, note, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), po, run_id),
    )
    tail = f" It now counts against {po}." if action == "APPROVED" and po else ""
    return f"Run #{run_id} marked {action} by {reviewer}.{tail}"


# ---------------------------------------------------------------- master data
def load_vendors() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "vendors.csv", dtype=str)


def load_pos() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "purchase_orders.csv", dtype={"po_number": str, "vendor_name": str})
    df["po_total_incl_gst"] = df["po_total_incl_gst"].astype(float)
    return df


def norm_inv(s) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s or "").upper())


def norm_name(s) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", str(s or "").lower())
    s = re.sub(r"\b(pvt|private|ltd|limited|llp|co|company|inc|the)\b", " ", s)
    return " ".join(s.split())


def match_vendor(name: str, vendors: pd.DataFrame):
    best, best_score = None, 0.0
    for _, v in vendors.iterrows():
        score = difflib.SequenceMatcher(None, norm_name(name), norm_name(v["vendor_name"])).ratio()
        if score > best_score:
            best, best_score = v, score
    if best is not None and best_score >= VENDOR_NAME_MATCH:
        return best, best_score
    return None, best_score


# ---------------------------------------------------------------- reading + extraction
class LineItem(BaseModel):
    description: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = None


class InvoiceData(BaseModel):
    vendor_name: Optional[str] = None
    vendor_gstin: Optional[str] = None
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    po_reference: Optional[str] = None
    currency: Optional[str] = None
    subtotal: Optional[float] = None
    tax: Optional[float] = None
    total: Optional[float] = None
    line_items: list[LineItem] = Field(default_factory=list)


PROMPT = """You are an accounts-payable assistant. Read this vendor invoice and return its fields as JSON.
Rules:
- Use null for anything that is missing, blank or unreadable. Never guess an invoice number, date or PO number.
- invoice_date must be in YYYY-MM-DD format.
- Amounts are plain numbers (no currency symbol, no commas). total is the final amount payable including tax.
- po_reference is the purchase order number printed on the invoice, or null if there is none.
- vendor_name is the company that issued the invoice (not the company it is billed to).
"""


def read_document(path: Path):
    text = ""
    with pdfplumber.open(path) as pdf:
        pages = len(pdf.pages)
        for p in pdf.pages:
            text += (p.extract_text() or "") + "\n"
    scanned = len(text.strip()) < 40
    return text, scanned, pages


def page_images(path: Path, dpi: int = 150, max_pages: int = 2) -> list[bytes]:
    doc = pymupdf.open(path)
    try:
        return [doc[i].get_pixmap(dpi=dpi).tobytes("png") for i in range(min(max_pages, len(doc)))]
    finally:
        doc.close()


def _num(x):
    if x is None or x == "":
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = re.sub(r"[^0-9.\-]", "", str(x))
    try:
        return float(s)
    except ValueError:
        return None


def _clean(data: dict) -> dict:
    out = {
        "vendor_name": (data.get("vendor_name") or None),
        "vendor_gstin": (data.get("vendor_gstin") or None),
        "invoice_number": (str(data.get("invoice_number")).strip() if data.get("invoice_number") else None),
        "invoice_date": (data.get("invoice_date") or None),
        "po_reference": (str(data.get("po_reference")).strip().upper() if data.get("po_reference") else None),
        "currency": data.get("currency") or "INR",
        "subtotal": _num(data.get("subtotal")),
        "tax": _num(data.get("tax")),
        "total": _num(data.get("total")),
        "line_items": [],
    }
    for li in data.get("line_items") or []:
        out["line_items"].append(
            {
                "description": li.get("description"),
                "quantity": _num(li.get("quantity")),
                "unit_price": _num(li.get("unit_price")),
                "amount": _num(li.get("amount")),
            }
        )
    return out


_MODEL_CACHE: list[str] = []


def candidate_models(client) -> list[str]:
    """Pick Gemini Flash models that this key can use. Newest first."""
    if _MODEL_CACHE:
        return _MODEL_CACHE
    forced = os.getenv("GEMINI_MODEL", "").strip()
    found: list[tuple[float, str]] = []
    try:
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            actions = getattr(m, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue
            if "flash" not in name or any(w in name for w in ("lite", "image", "tts", "live", "audio", "embed", "exp", "thinking")):
                continue
            ver = re.search(r"gemini-(\d+(?:\.\d+)?)-flash", name)
            found.append((float(ver.group(1)) if ver else 0.0, name))
    except Exception:
        pass
    found.sort(reverse=True)
    names = [forced] if forced else []
    names += [n for _, n in found[:3]]  # models Google says this key can use, newest first
    if not found:  # model list unavailable: fall back to common names
        names += ["gemini-2.5-flash"]
    seen, ordered = set(), []
    for n in names:
        if n and n not in seen:
            seen.add(n)
            ordered.append(n)
    _MODEL_CACHE.extend(ordered)
    return _MODEL_CACHE


def gemini_extract(text: str, images: list[bytes], scanned: bool):
    from google import genai
    from google.genai import types

    key = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=100000))
    if scanned:
        parts = [PROMPT] + [types.Part.from_bytes(data=b, mime_type="image/png") for b in images]
    else:
        parts = [PROMPT, "INVOICE TEXT:\n" + text]
    cfg = types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=InvoiceData, temperature=0
    )
    last_err: Exception | None = None
    all_errs: list[str] = []
    for model in candidate_models(client):
        for attempt in range(2):
            try:
                resp = client.models.generate_content(model=model, contents=parts, config=cfg)
                return json.loads(resp.text), model
            except Exception as e:  # try next model, or retry once on rate limit
                last_err = RuntimeError(f"[{model}] {str(e)[:150]}")
                all_errs.append(f"[{model}] {str(e)[:110]}")
                msg = str(e)
                if "RESOURCE_EXHAUSTED" in msg or "429" in msg or "404" in msg or "NOT_FOUND" in msg:
                    break  # no quota / retired model: go to the next model straight away
                if "504" in msg or "DEADLINE" in msg or "503" in msg or "UNAVAILABLE" in msg or "timed out" in msg.lower():
                    time.sleep(2)
                    continue  # slow or busy: try the same model once more
                break
    raise RuntimeError(" || ".join(all_errs)[:700] if all_errs else "unknown AI error")


def regex_extract(text: str) -> dict:
    """Offline fallback for clean text PDFs only. Scanned files need the AI reader."""

    def g(pat):
        m = re.search(pat, text, re.I)
        return (m.group(1).strip() if m and m.group(1).strip() else None)

    lines = [l.strip() for l in text.splitlines() if l.strip()]
    d = {
        "vendor_name": lines[0] if lines else None,
        "vendor_gstin": g(r"GSTIN:\s*([0-9A-Z]{15})"),
        "invoice_number": g(r"Invoice No[:.]?[ \t]*(\S*)"),
        "invoice_date": g(r"Invoice Date[:.]?[ \t]*(\d{4}-\d{2}-\d{2})"),
        "po_reference": g(r"PO Reference[:.]?[ \t]*(\S*)"),
        "subtotal": g(r"Subtotal[^\d\n]*([\d,]+\.\d{2})"),
        "tax": g(r"GST\s*@\s*\d+%[^\d\n]*([\d,]+\.\d{2})"),
        "total": g(r"(?<![A-Za-z])TOTAL(?: DUE)?[^\d\n]*([\d,]+\.\d{2})"),
        "line_items": [],
    }
    return _clean(d)


def _confident(d: dict) -> bool:
    """True only if every key field was found AND subtotal + tax equals the total."""
    need = ("vendor_name", "invoice_number", "invoice_date", "total", "subtotal", "tax")
    if any(d.get(k) in (None, "") for k in need):
        return False
    return abs(d["subtotal"] + d["tax"] - d["total"]) <= MATH_TOLERANCE


def extract_fields(path: Path, text: str, scanned: bool, images_fn, use_ai: bool = True):
    """Returns (data or None, source label, note)."""
    h = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    cache_file = CACHE_DIR / f"{h}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text()), "saved copy of an earlier AI read", ""
    note = ""
    if use_ai and os.getenv("GEMINI_API_KEY"):
        if not scanned and not os.getenv("ALWAYS_USE_AI"):
            quick = regex_extract(text)  # fast path: clean text PDF that the rules read with full confidence
            if _confident(quick):
                return quick, "rule-based reader (clean text PDF, AI not needed)", ""
        try:
            raw, model = gemini_extract(text, images_fn() if scanned else [], scanned)
            data = _clean(raw)
            cache_file.write_text(json.dumps(data))
            return data, f"Gemini AI reader ({model})", ""
        except Exception as e:
            note = f"AI reader failed: {e}"
    else:
        note = "AI reader is off or no GEMINI_API_KEY was found."
    if not scanned:
        return regex_extract(text), "offline rule-based reader", note
    return None, "unreadable", note + " A scanned file needs the AI reader."


# ---------------------------------------------------------------- result object
@dataclass
class Result:
    file_name: str
    decision: str = ""
    headline: str = ""
    reasons: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    next_step: str = ""
    vendor_message: str = ""
    data: dict = field(default_factory=dict)
    vendor: str = ""
    matched_po: str = ""
    suggested_po: str = ""
    po: dict = field(default_factory=dict)
    source: str = ""
    total: Optional[float] = None
    run_id: Optional[int] = None
    missing: list = field(default_factory=list)


def ev(i: int, status: str, detail: str = "") -> dict:
    return {"i": i, "stage": STAGES[i], "status": status, "detail": detail}


def _explain(r: Result) -> None:
    d = r.data or {}
    no = d.get("invoice_number") or "(no number)"
    who = r.vendor or d.get("vendor_name") or "unknown vendor"
    first = r.reasons[0] if r.reasons else ""
    if r.decision == "APPROVED":
        r.headline = f"Approved: invoice {no} from {who} for {inr(r.total)} fits {r.matched_po}."
        r.next_step = "Queue for payment on the due date."
    elif r.decision == "REJECTED":
        r.headline = f"Rejected: {first}"
        r.next_step = "Do not pay. Notify the vendor and the buyer."
    elif r.decision == "NEEDS REVIEW":
        r.headline = f"Needs a human look: {first}"
        r.next_step = "Send to an AP reviewer with these notes. Nothing is paid until they decide."
    else:
        r.headline = f"Needs more information from the vendor: {first}"
        r.next_step = "Send the message below to the vendor and wait for a corrected invoice."
        r.vendor_message = (
            f"Subject: Invoice {no} from {who} - information needed\n\n"
            f"Hello {who},\n\n"
            "Thank you for your invoice. We could not process it yet because this is missing:\n"
            + "\n".join(f"  - {x}" for x in r.missing)
            + "\n\nPlease reply with a corrected invoice (PDF) that shows these details clearly. "
            "Once we receive it, we will process it right away.\n\n"
            "Regards,\nAccounts Payable\nMeridian Retail Pvt Ltd"
        )


def _finish(r: Result, next_stage: int, save: bool = True) -> Iterator[dict]:
    for j in range(next_stage, 8):
        yield ev(j, "skip", "Not needed - a decision was already made")
    yield ev(8, "running")
    _explain(r)
    if save:
        r.run_id = save_run(r)
    yield ev(8, DECISION_STATUS[r.decision], f"{r.decision} (saved as run #{r.run_id})" if save else r.decision)
    yield {"final": True, "result": r}


# ---------------------------------------------------------------- the pipeline
def process_invoice(path, filename: str | None = None, use_ai: bool = True, save: bool = True) -> Iterator[dict]:
    path = Path(path)
    r = Result(file_name=filename or path.name)
    flags: list[str] = []
    init_db()

    # 1 receive
    yield ev(0, "running")
    size_kb = path.stat().st_size / 1024
    msg = f"{r.file_name} ({size_kb:.0f} KB)"
    r.evidence.append(msg)
    yield ev(0, "ok", msg)

    # 2 read
    yield ev(1, "running")
    try:
        text, scanned, pages = read_document(path)
    except Exception as e:
        r.decision, r.reasons = "NEEDS REVIEW", [f"The file could not be opened as a PDF ({str(e)[:80]})."]
        yield ev(1, "warn", r.reasons[0])
        yield from _finish(r, 2, save)
        return
    kind = "scanned image (no text layer)" if scanned else "text PDF"
    msg = f"{pages} page(s), {kind}"
    r.evidence.append(msg)
    yield ev(1, "ok", msg)

    # 3 extract
    yield ev(2, "running")
    data, source, note = extract_fields(path, text, scanned, lambda: page_images(path), use_ai)
    r.source = source
    if data is None:
        r.decision, r.reasons = "NEEDS REVIEW", ["The document could not be read automatically. " + note]
        yield ev(2, "warn", note)
        yield from _finish(r, 3, save)
        return
    r.data, r.total = data, data.get("total")
    found = [lbl for k, lbl in REQUIRED if data.get(k)] + (["PO reference"] if data.get("po_reference") else [])
    msg = f"Read with: {source}. Found: {', '.join(found) if found else 'nothing'}."
    r.evidence.append(msg)
    yield ev(2, "ok" if not note else "warn", msg + (f" ({note})" if note else ""))

    # 4 completeness
    yield ev(3, "running")
    missing = [lbl for k, lbl in REQUIRED if not data.get(k)]
    if missing:
        r.missing = missing
        r.decision, r.reasons = "NEEDS INFO", ["Missing " + ", ".join(missing) + "."]
        yield ev(3, "info", r.reasons[0])
        r.evidence.append(r.reasons[0])
        yield from _finish(r, 4, save)
        return
    sub, tax, tot = data.get("subtotal"), data.get("tax"), data.get("total")
    if sub is not None and tax is not None and abs(sub + tax - tot) > MATH_TOLERANCE:
        flags.append(f"Subtotal {inr(sub)} + tax {inr(tax)} does not equal total {inr(tot)}.")
        yield ev(3, "warn", flags[-1])
    else:
        yield ev(3, "ok", "Vendor, invoice number, date and total are all present; the arithmetic adds up.")
    r.evidence.append("Required fields present")

    # 5 vendor
    yield ev(4, "running")
    vrow, score = match_vendor(data["vendor_name"], load_vendors())
    if vrow is None:
        r.decision = "REJECTED"
        r.reasons = [f"Vendor '{data['vendor_name']}' is not on the approved vendor list."]
        yield ev(4, "fail", r.reasons[0])
        r.evidence.append(r.reasons[0])
        yield from _finish(r, 5, save)
        return
    r.vendor = vrow["vendor_name"]
    msg = f"'{data['vendor_name']}' matches approved vendor {r.vendor}."
    status = "ok"
    g_inv, g_master = (data.get("vendor_gstin") or "").strip(), str(vrow["gstin"]).strip()
    if g_inv and g_inv != g_master:
        flags.append(f"GSTIN on the invoice ({g_inv}) differs from the vendor record ({g_master}).")
        msg, status = flags[-1], "warn"
    r.evidence.append(msg)
    yield ev(4, status, msg)

    # 6 duplicate
    yield ev(5, "running")
    dup = find_duplicate(r.vendor, data["invoice_number"])
    if dup is not None:
        r.decision = "REJECTED"
        r.reasons = [
            f"Duplicate: invoice {data['invoice_number']} from {r.vendor} was already processed "
            f"on {dup['run_time']} (run #{dup['id']}, {dup['decision']})."
        ]
        yield ev(5, "fail", r.reasons[0])
        r.evidence.append(r.reasons[0])
        yield from _finish(r, 6, save)
        return
    msg = f"No earlier invoice {data['invoice_number']} from {r.vendor}."
    r.evidence.append(msg)
    yield ev(5, "ok", msg)

    # 7 purchase order
    yield ev(6, "running")
    pos = load_pos()
    po_by_no = {row.po_number.upper(): row for row in pos.itertuples()}
    ref = (data.get("po_reference") or "").upper()
    total = data["total"]
    po_row = po_by_no.get(ref) if ref else None

    if po_row is not None and po_row.vendor_name != r.vendor:
        r.decision = "NEEDS REVIEW"
        r.reasons = [f"{ref} belongs to {po_row.vendor_name}, not {r.vendor}."] + flags
        yield ev(6, "warn", r.reasons[0])
        r.evidence.append(r.reasons[0])
        yield from _finish(r, 7, save)
        return

    if po_row is None:
        best, best_gap = None, None
        for row in pos[pos["vendor_name"] == r.vendor].itertuples():
            remaining = row.po_total_incl_gst - po_billed(row.po_number)
            if remaining <= 0:
                continue
            gap = abs(total - remaining) / remaining * 100
            if gap <= OK_TOLERANCE_PCT and (best_gap is None or gap < best_gap):
                best, best_gap = row, gap
        if ref:
            why = f"PO reference {ref} was not found in the purchase order list."
        else:
            why = "The invoice has no PO number."
        if best is not None:
            r.suggested_po = best.po_number
            why += f" Suggested match: {best.po_number} (same vendor, balance {inr(best.po_total_incl_gst - po_billed(best.po_number))} equals the invoice total). Not auto-approved."
        else:
            why += " No open PO for this vendor matches the amount."
        r.decision, r.reasons = "NEEDS REVIEW", [why] + flags
        yield ev(6, "warn", why)
        r.evidence.append(why)
        yield from _finish(r, 7, save)
        return

    billed = po_billed(po_row.po_number)
    remaining = po_row.po_total_incl_gst - billed
    r.matched_po = po_row.po_number
    r.po = {
        "po_number": po_row.po_number,
        "po_total": po_row.po_total_incl_gst,
        "billed_before": billed,
        "remaining": remaining,
    }
    msg = (
        f"Matched {po_row.po_number} ({po_row.description}). PO total {inr(po_row.po_total_incl_gst)}, "
        f"already approved {inr(billed)}, balance {inr(remaining)}."
    )
    r.evidence.append(msg)
    yield ev(6, "ok", msg)

    # 8 amount
    yield ev(7, "running")
    if remaining <= 0:
        r.decision = "REJECTED"
        r.reasons = [f"{po_row.po_number} is already fully billed (balance {inr(remaining)})."]
        yield ev(7, "fail", r.reasons[0])
        r.evidence.append(r.reasons[0])
        yield from _finish(r, 8, save)
        return
    over = (total - remaining) / remaining * 100
    r.po["over_pct"] = round(over, 2)
    r.po["balance_after"] = remaining - total
    if over > REVIEW_TOLERANCE_PCT:
        r.decision = "REJECTED"
        r.reasons = [
            f"Invoice total {inr(total)} is {over:.1f}% above the PO balance {inr(remaining)} "
            f"(limit {REVIEW_TOLERANCE_PCT:.0f}%)."
        ]
        yield ev(7, "fail", r.reasons[0])
    elif over > OK_TOLERANCE_PCT:
        r.decision = "NEEDS REVIEW"
        r.reasons = [
            f"Invoice total {inr(total)} is {over:.1f}% above the PO balance {inr(remaining)} "
            f"(auto-approve limit {OK_TOLERANCE_PCT:.0f}%)."
        ] + flags
        yield ev(7, "warn", r.reasons[0])
    else:
        part = total / po_row.po_total_incl_gst * 100
        msg = f"{inr(total)} is within the PO balance {inr(remaining)} ({part:.0f}% of the full PO). Balance after: {inr(remaining - total)}."
        if flags:
            r.decision, r.reasons = "NEEDS REVIEW", flags[:]
            yield ev(7, "warn", msg + " But: " + flags[0])
        else:
            r.decision, r.reasons = "APPROVED", [msg]
            yield ev(7, "ok", msg)
    r.evidence.append(r.reasons[0])
    yield from _finish(r, 8, save)


def run_to_end(path, filename=None, use_ai=True, save=True) -> Result:
    res = None
    for e in process_invoice(path, filename, use_ai, save):
        if e.get("final"):
            res = e["result"]
    return res


def run_all_samples(use_ai: bool = True) -> pd.DataFrame:
    """Self-test: clear history, run all sample invoices in order, compare with expected answers."""
    reset_db()
    exp = pd.read_csv(DATA_DIR / "expected_results.csv", dtype=str)
    rows = []
    for _, e in exp.iterrows():
        res = run_to_end(INVOICE_DIR / e["file"], use_ai=use_ai)
        want = str(e["expected_decision"]).split(" (")[0].strip()
        rows.append(
            {
                "file": e["file"],
                "expected": e["expected_decision"],
                "actual": res.decision,
                "match": want == res.decision,
                "why (actual)": res.reasons[0] if res.reasons else "",
            }
        )
    return pd.DataFrame(rows)
