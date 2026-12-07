"""Index Fidelity Results dashboard.

Visualizes the MySQL index-request fidelity benchmark (cells A-F).
Run with:  streamlit run app.py
Reads from ./results (aggregated/summary.csv, raw/<run_id>_telemetry.csv,
raw/<run_id>_meta.json). Every file may be missing or partial.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(layout="wide", page_title="Index Fidelity Results")

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "aggregated" / "summary.csv"
RAW_DIR = RESULTS_DIR / "raw"

SUMMARY_COLS = ["cell_id", "metric", "phase", "median", "ci95_low",
                "ci95_high", "n_repeats", "runs", "sources"]
TELEMETRY_COLS = ["run_id", "phase_no", "t_rel_s", "qps_read", "tps_write",
                  "lat_avg_ms", "lat_p95_ms", "rows_modified",
                  "ahi_hash_searches", "ahi_btree_searches"]

CELL_INFO = {  # cell: (engine, requested index, AHI)
    "A": ("InnoDB", "BTREE", "off"),
    "B": ("InnoDB", "BTREE", "on"),
    "C": ("InnoDB", "HASH", "off"),
    "D": ("InnoDB", "HASH", "on"),
    "E": ("MEMORY", "BTREE", "n/a"),
    "F": ("MEMORY", "HASH", "n/a"),
}
AHI_CELLS = {"B", "D"}

# Okabe-Ito colour-blind-safe palette, one fixed colour per cell.
CELL_COLORS = {
    "A": "#0072B2", "B": "#E69F00", "C": "#009E73",
    "D": "#D55E00", "E": "#CC79A7", "F": "#56B4E9",
}
_FALLBACK_COLORS = ["#999999", "#F0E442", "#000000", "#8C564B"]
_fallback_assigned: dict[str, str] = {}

DEFAULT_READ_PCT = {1: 95, 2: 10, 3: 95}
PHASE_FILL = {1: "#8ecae6", 2: "#ffb703", 3: "#8ecae6"}

METRIC_LABELS = {
    "Fs": "Fs (structural fidelity)",
    "Uh": "Uh (effective hash coverage)",
    "lat_avg_ms": "Average latency (ms)",
    "lat_p95_ms": "p95 latency (ms)",
    "qps_read": "Read QPS",
    "tps_write": "Write TPS",
    "rows_modified": "Rows modified",
}

# Streamlit renamed use_container_width -> width="stretch" in 1.50.
try:
    _VER = tuple(int(x) for x in st.__version__.split(".")[:2])
except Exception:  # pragma: no cover
    _VER = (0, 0)
STRETCH = {"width": "stretch"} if _VER >= (1, 50) else {"use_container_width": True}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def cell_color(cell: str) -> str:
    if cell in CELL_COLORS:
        return CELL_COLORS[cell]
    if cell not in _fallback_assigned:
        _fallback_assigned[cell] = _FALLBACK_COLORS[
            len(_fallback_assigned) % len(_FALLBACK_COLORS)]
    return _fallback_assigned[cell]


def to_bool(x):
    """Return True/False, or None when unknown."""
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return None if pd.isna(x) else bool(x)
    s = str(x).strip().lower()
    if s in ("true", "1", "yes", "y", "t"):
        return True
    if s in ("false", "0", "no", "n", "f"):
        return False
    return None


def metric_label(m: str) -> str:
    return METRIC_LABELS.get(m, m)


def phase_label(p, read_pct: dict | None = None) -> str:
    try:
        p = int(p)
    except (TypeError, ValueError):
        return str(p)
    if p == 0:
        return "Overall"
    pct = (read_pct or DEFAULT_READ_PCT).get(p, DEFAULT_READ_PCT.get(p))
    return f"Phase {p} ({pct}% read)" if pct is not None else f"Phase {p}"


def fmt(v, spec: str, suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{v:{spec}}{suffix}"


def show_plot(fig, key: str):
    st.plotly_chart(fig, key=key, **STRETCH)


def show_df(data, **kwargs):
    st.dataframe(data, **STRETCH, **kwargs)


def style_map(styler, func, **kwargs):
    """Styler.map (pandas >= 2.1) with a fallback to applymap."""
    return (styler.map if hasattr(styler, "map") else styler.applymap)(func, **kwargs)


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# --------------------------------------------------------------------------
# Loaders (cached). Each returns (data, warnings) so warnings survive caching.
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_summary(path: str):
    p = Path(path)
    empty = pd.DataFrame(columns=SUMMARY_COLS)
    if not p.exists():
        return empty, []
    try:
        df = pd.read_csv(p, encoding="utf-8-sig")
    except Exception as exc:  # empty / corrupt file
        return empty, [f"Could not read {p.name}: {exc}"]
    warns = []
    for col in SUMMARY_COLS:
        if col not in df.columns:
            warns.append(f"{p.name}: missing column '{col}'")
            df[col] = np.nan
    df["cell_id"] = df["cell_id"].astype(str).str.strip()
    df["metric"] = df["metric"].astype(str).str.strip()
    for col in ("phase", "median", "ci95_low", "ci95_high", "n_repeats"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["phase"] = df["phase"].fillna(0).astype(int)
    df = df[~df["cell_id"].isin(["nan", ""]) & ~df["metric"].isin(["nan", ""])]
    return df.reset_index(drop=True), warns


def timeline_axis(df: pd.DataFrame) -> pd.Series:
    """Continuous time axis. If t_rel_s restarts at each phase, stitch them."""
    t = pd.to_numeric(df.get("t_rel_s"), errors="coerce") if "t_rel_s" in df else None
    if t is None or t.isna().all():
        return pd.Series(np.arange(len(df), dtype=float), index=df.index)
    if "phase_no" in df and (t.diff().dropna() < 0).any():
        out = pd.Series(np.nan, index=df.index, dtype=float)
        block = (df["phase_no"] != df["phase_no"].shift()).cumsum()
        offset = 0.0
        for _, idx in df.groupby(block).groups.items():
            seg = t.loc[idx]
            if seg.isna().all():
                continue
            shifted = seg - seg.min() + offset
            out.loc[idx] = shifted
            offset = float(shifted.max()) + 1.0
        return out
    return t.astype(float)


@st.cache_data(show_spinner=False)
def load_telemetry(path: str):
    p = Path(path)
    try:
        df = pd.read_csv(p, encoding="utf-8-sig")
    except Exception as exc:
        return pd.DataFrame(), [f"Could not read {p.name}: {exc}"]
    warns = []
    missing = [c for c in TELEMETRY_COLS if c not in df.columns]
    if missing:
        warns.append(f"{p.name}: missing column(s) {', '.join(missing)}")
    for col in TELEMETRY_COLS:
        if col != "run_id" and col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.reset_index(drop=True)
    df["t_plot"] = timeline_axis(df)
    # Cumulative AHI counters -> per-second deltas (negative = counter reset).
    for src, dst in (("ahi_hash_searches", "ahi_hash_rate"),
                     ("ahi_btree_searches", "ahi_btree_rate")):
        if src in df.columns:
            d = df[src].diff()
            df[dst] = d.where(d >= 0)
    if "ahi_hash_rate" in df.columns and "ahi_btree_rate" in df.columns:
        total = df["ahi_hash_rate"] + df["ahi_btree_rate"]
        df["ahi_hit_ratio"] = (df["ahi_hash_rate"] / total).where(total > 0)
    return df, warns


@st.cache_data(show_spinner=False)
def load_meta(path: str):
    p = Path(path)
    try:
        with open(p, encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except Exception as exc:
        return {}, [f"Could not read {p.name}: {exc}"]
    if not isinstance(data, dict):
        return {}, [f"{p.name}: expected a JSON object"]
    return data, []


def discover_runs() -> dict:
    """run_id -> {'telemetry': Path|None, 'meta': Path|None} from results/raw."""
    runs: dict[str, dict] = {}
    if not RAW_DIR.exists():
        return runs
    for p in sorted(RAW_DIR.glob("*_telemetry.csv")):
        runs.setdefault(p.name[: -len("_telemetry.csv")], {"telemetry": None, "meta": None})["telemetry"] = p
    for p in sorted(RAW_DIR.glob("*_meta.json")):
        runs.setdefault(p.name[: -len("_meta.json")], {"telemetry": None, "meta": None})["meta"] = p
    return runs


def run_cell(run_id: str, meta: dict | None) -> str:
    if meta and meta.get("cell"):
        return str(meta["cell"]).strip()
    return run_id.split("_")[0]


def run_repeat(run_id: str, meta: dict | None) -> str:
    if meta and meta.get("repeat") not in (None, ""):
        return f"r{meta['repeat']}" if str(meta["repeat"]).isdigit() else str(meta["repeat"])
    parts = run_id.split("_", 1)
    return parts[1] if len(parts) > 1 else "?"


def mismatch_flag(row: dict) -> bool:
    """True if the built index differs from the requested one."""
    tm = to_bool(row.get("type_match"))
    if tm is not None:
        return not tm
    req, built = str(row.get("requested_type") or "").upper(), str(row.get("built_type") or "").upper()
    return bool(req and built and req != built)


def build_runs_df(runs: dict, metas: dict) -> pd.DataFrame:
    rows = []
    for rid in sorted(runs):
        meta = metas.get(rid) or {}
        audit = meta.get("audit_record")
        audit = audit if isinstance(audit, dict) else {}
        adapt = meta.get("adaptation_times")
        adapt = adapt if isinstance(adapt, list) else []
        cont = meta.get("continuity_warnings")
        cont = cont if isinstance(cont, list) else []
        row = {
            "run_id": rid,
            "cell": run_cell(rid, meta),
            "repeat": run_repeat(rid, meta),
            "status": str(meta.get("status", "no meta")).lower() if meta else "no meta",
            "retries": meta.get("retries"),
            "rows": meta.get("rows"),
            "Fs": pd.to_numeric(meta.get("Fs", audit.get("Fs")), errors="coerce"),
            "Uh": pd.to_numeric(meta.get("Uh"), errors="coerce"),
            "adaptation_times_s": ", ".join(f"{a:.1f}" for a in adapt if isinstance(a, (int, float))),
            "continuity_warnings": len(cont),
            "dataset_fallback": meta.get("dataset_fallback"),
            "has_telemetry": runs[rid]["telemetry"] is not None,
            "has_meta": runs[rid]["meta"] is not None,
        }
        for k in ("requested_type", "built_type", "requested_columns", "built_columns",
                  "requested_unique", "built_unique", "type_match", "columns_match",
                  "unique_match", "explain_key", "index_usage_confirmed", "engine",
                  "notes", "sources_agree"):
            v = audit.get(k)
            row[k] = ", ".join(map(str, v)) if isinstance(v, list) else v
        row["mismatch"] = mismatch_flag(row) if audit else False
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def compute_bands(df: pd.DataFrame, meta: dict | None):
    """[(x0, x1, label, fill)] for each phase present in the telemetry."""
    if "phase_no" not in df.columns or df["phase_no"].isna().all():
        return []
    read_pct = dict(DEFAULT_READ_PCT)
    for ph in (meta or {}).get("phase_timestamps") or []:
        try:
            read_pct[int(ph["phase_no"])] = ph["read_pct"]
        except (KeyError, TypeError, ValueError):
            pass
    bands = []
    for ph, seg in df.dropna(subset=["phase_no", "t_plot"]).groupby("phase_no"):
        ph = int(ph)
        bands.append([float(seg["t_plot"].min()), float(seg["t_plot"].max()), ph])
    bands.sort()
    out = []
    for i, (x0, x1, ph) in enumerate(bands):
        if i + 1 < len(bands):          # make bands contiguous
            x1 = bands[i + 1][0]
        pct = read_pct.get(ph)
        label = f"{pct}% read" if pct is not None else f"Phase {ph}"
        out.append((x0, x1, label, PHASE_FILL.get(ph, "#cccccc")))
    return out


def timeline_chart(df, ycol, ylabel, color, bands, smooth, key, y_range=None):
    y = df[ycol].rolling(smooth, min_periods=1).mean() if smooth > 1 else df[ycol]
    fig = go.Figure(go.Scatter(x=df["t_plot"], y=y, mode="lines",
                               line=dict(color=color, width=2), name=ylabel))
    for x0, x1, label, fill in bands:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=fill, opacity=0.18, line_width=0,
                      layer="below", annotation_text=label,
                      annotation_position="top left", annotation_font_size=11)
    fig.update_layout(title=ylabel, xaxis_title="Time since run start (s)",
                      yaxis_title=ylabel, height=320, showlegend=False,
                      margin=dict(l=10, r=10, t=50, b=10))
    if y_range:
        fig.update_yaxes(range=y_range)
    show_plot(fig, key)


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def summary_value(summary: pd.DataFrame, cell: str, metric: str, phase: int):
    sub = summary[(summary["cell_id"] == cell) & (summary["metric"] == metric)
                  & (summary["phase"] == phase)]
    if sub.empty or sub["median"].isna().all():
        return None, None, None
    r = sub.iloc[0]
    return float(r["median"]), r["ci95_low"], r["ci95_high"]


def page_overview(summary, runs_df, cells):
    st.subheader("Cell status")
    if runs_df.empty:
        st.info("No raw runs found in results/raw, so there is no run-level status to show.")
    else:
        grid = (runs_df[runs_df["cell"].isin(cells)]
                .pivot_table(index="cell", columns="repeat", values="status",
                             aggfunc="first").fillna(""))
        if grid.empty:
            st.info("No runs for the selected cells.")
        else:
            def colour(v):
                v = str(v).lower()
                if v == "success":
                    return "background-color: #d4edda; color: #155724"
                if v in ("failed", "failure", "error"):
                    return "background-color: #f8d7da; color: #721c24"
                if v:
                    return "background-color: #fff3cd; color: #856404"
                return ""
            show_df(style_map(grid.style, colour))
            st.caption("Green = success, red = failed, yellow = other / no meta file, blank = no such run.")
    summary_only = [c for c in cells if c in set(summary["cell_id"])
                    and (runs_df.empty or c not in set(runs_df["cell"]))]
    if summary_only:
        st.caption(f"Cells present only in summary.csv (no raw runs): {', '.join(summary_only)}")

    st.subheader("Key metrics")
    if not cells:
        return
    cell = st.selectbox("Cell", cells, key="overview_cell")
    engine, req, ahi = CELL_INFO.get(cell, ("?", "?", "?"))
    st.caption(f"Cell {cell}: {engine}, requested {req}, AHI {ahi}")

    fs, fs_lo, fs_hi = summary_value(summary, cell, "Fs", 0)
    uh, uh_lo, uh_hi = summary_value(summary, cell, "Uh", 0)
    if fs is None or uh is None:  # fall back to per-run meta values
        sub = runs_df[runs_df["cell"] == cell] if not runs_df.empty else runs_df
        if fs is None and not sub.empty and sub["Fs"].notna().any():
            fs = float(sub["Fs"].mean())
        if uh is None and not sub.empty and sub["Uh"].notna().any():
            uh = float(sub["Uh"].mean())
    qps, qps_lo, qps_hi = summary_value(summary, cell, "qps_read", 1)
    p95, p95_lo, p95_hi = summary_value(summary, cell, "lat_p95_ms", 1)

    def ci(lo, hi, spec):
        if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
            return None
        return f"95% CI: {lo:{spec}} to {hi:{spec}}"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fs (structural fidelity)", fmt(fs, ".3f"), help=ci(fs_lo, fs_hi, ".3f"))
    c2.metric("Uh (hash coverage)", fmt(uh, ".3f"), help=ci(uh_lo, uh_hi, ".3f"))
    c3.metric("Read QPS (phase 1)", fmt(qps, ",.0f"), help=ci(qps_lo, qps_hi, ",.0f"))
    c4.metric("p95 latency (phase 1)", fmt(p95, ".2f", " ms"), help=ci(p95_lo, p95_hi, ".2f"))

    with st.expander("Study design (cells A-F)"):
        design = pd.DataFrame(
            [{"Cell": c, "Engine": e, "Requested index": r, "AHI": a}
             for c, (e, r, a) in CELL_INFO.items()])
        show_df(design, hide_index=True)
        st.caption("InnoDB silently replaces HASH indexes with BTREE, so cells C and D "
                   "should show a requested/built mismatch (see the Index audit tab).")


def page_compare(summary, cells):
    st.subheader("Compare cells")
    sub_all = summary[summary["cell_id"].isin(cells)]
    metrics = sorted(sub_all["metric"].dropna().unique())
    if not metrics:
        st.info("summary.csv has no data for the selected cells.")
        return
    default = metrics.index("qps_read") if "qps_read" in metrics else 0
    metric = st.selectbox("Metric", metrics, index=default, format_func=metric_label,
                          key="compare_metric")
    sub = sub_all[sub_all["metric"] == metric].copy()
    sub = sub.dropna(subset=["median"])
    if sub.empty:
        st.warning(f"No values for metric '{metric}' in the selected cells.")
        return
    sub["phase_label"] = sub["phase"].map(phase_label)
    sub["err_plus"] = (sub["ci95_high"] - sub["median"]).clip(lower=0).fillna(0)
    sub["err_minus"] = (sub["median"] - sub["ci95_low"]).clip(lower=0).fillna(0)
    if sub["ci95_low"].isna().all() and sub["ci95_high"].isna().all():
        st.caption("No confidence intervals available for this metric.")
    phase_order = [phase_label(p) for p in sorted(sub["phase"].unique())]
    chart_tab, table_tab = st.tabs(["Chart", "Table"])
    with chart_tab:
        fig = px.bar(
            sub, x="phase_label", y="median", color="cell_id", barmode="group",
            error_y="err_plus", error_y_minus="err_minus",
            color_discrete_map={c: cell_color(c) for c in cells},
            category_orders={"phase_label": phase_order, "cell_id": list(cells)},
            labels={"phase_label": "Phase", "median": metric_label(metric), "cell_id": "Cell"},
            hover_data={"n_repeats": True, "ci95_low": True, "ci95_high": True,
                        "err_plus": False, "err_minus": False},
        )
        fig.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10))
        show_plot(fig, "compare_chart")
        st.caption("Bars = median across repeats; error bars = 95% confidence interval.")
    with table_tab:
        cols = [c for c in SUMMARY_COLS if c in sub.columns]
        table = sub.sort_values(["cell_id", "phase"])[cols]
        show_df(table, hide_index=True)
        st.download_button("Download table (CSV)", csv_bytes(table),
                           f"compare_{metric}.csv", "text/csv", key="dl_compare")


def page_timeline(runs, metas, cells):
    st.subheader("Run timeline")
    options = [rid for rid, f in runs.items()
               if f["telemetry"] is not None and run_cell(rid, metas.get(rid)) in cells]
    if not options:
        st.info("No telemetry files for the selected cells.")
        return
    rid = st.selectbox("Run", options, key="timeline_run")
    meta = metas.get(rid)
    cell = run_cell(rid, meta)
    df, warns = load_telemetry(str(runs[rid]["telemetry"]))
    for w in warns:
        st.warning(w)
    if df.empty:
        st.warning("This telemetry file is empty or unreadable.")
        return
    smooth = st.slider("Smoothing window (seconds)", 1, 30, 1, key="timeline_smooth")
    bands = compute_bands(df, meta)
    if not bands:
        st.warning("No phase_no information in this file, so phase bands are not shown.")
    color = cell_color(cell)

    if meta:
        bits = [f"status: {meta.get('status', 'unknown')}", f"retries: {meta.get('retries', 'n/a')}"]
        adapt = meta.get("adaptation_times")
        if isinstance(adapt, list) and adapt:
            bits.append("adaptation times (s): " + ", ".join(f"{a:.1f}" for a in adapt
                                                             if isinstance(a, (int, float))))
        st.caption(f"Cell {cell} | " + " | ".join(bits))
        cont = meta.get("continuity_warnings")
        if isinstance(cont, list) and cont:
            with st.expander(f"{len(cont)} continuity warning(s)"):
                for c in cont:
                    st.write(f"- {c}")
    else:
        st.caption(f"Cell {cell} | no meta file for this run")

    for col, label in (("qps_read", "Read QPS"), ("tps_write", "Write TPS"),
                       ("lat_p95_ms", "p95 latency (ms)")):
        if col not in df.columns or df[col].isna().all():
            st.warning(f"Column '{col}' is missing or empty; skipping the {label} chart.")
            continue
        timeline_chart(df, col, label, color, bands, smooth, f"tl_{rid}_{col}")

    st.markdown("#### AHI hash-hit ratio")
    if cell not in AHI_CELLS:
        st.info(f"The AHI hash-hit ratio is only meaningful for cells B and D "
                f"(InnoDB with the Adaptive Hash Index on). This run is in cell {cell}.")
    elif "ahi_hit_ratio" not in df.columns or df["ahi_hit_ratio"].isna().all():
        st.warning("AHI counters are missing or have no searches in this run, "
                   "so the hit ratio cannot be computed.")
    else:
        timeline_chart(df, "ahi_hit_ratio", "hash / (hash + btree) searches", color,
                       bands, smooth, f"tl_{rid}_ahi", y_range=[0, 1.02])
        st.caption("Computed from per-second deltas (.diff()) of the cumulative AHI counters.")


def page_audit(runs_df, cells):
    st.subheader("Index audit: requested vs built")
    if runs_df.empty or not runs_df["has_meta"].any():
        st.info("No meta.json files found, so there are no audit records to show.")
        return
    df = runs_df[runs_df["has_meta"] & runs_df["cell"].isin(cells)].copy()
    if df.empty:
        st.info("No audit records for the selected cells.")
        return
    df["substitution"] = np.where(
        df["mismatch"], df["requested_type"].astype(str) + " -> " + df["built_type"].astype(str), "")
    n_bad = int(df["mismatch"].sum())
    hash_to_btree = df[df["mismatch"] & (df["requested_type"].astype(str).str.upper() == "HASH")
                       & (df["built_type"].astype(str).str.upper() == "BTREE")]
    if n_bad:
        by_cell = hash_to_btree.groupby("cell").size().to_dict()
        st.error(f"{n_bad} of {len(df)} runs built a different index than requested. "
                 f"HASH -> BTREE substitutions by cell: "
                 f"{', '.join(f'{c}: {n}' for c, n in sorted(by_cell.items())) or 'none'}.")
    else:
        st.success(f"All {len(df)} audited runs built the index type that was requested.")

    st.markdown("##### Requested vs built, by cell")
    by = (df.groupby(["cell", "engine", "requested_type", "built_type"], dropna=False)
            .size().reset_index(name="runs"))
    by["match"] = by["requested_type"].astype(str).str.upper() == by["built_type"].astype(str).str.upper()
    show_df(style_map(by.style, lambda v: "background-color: #f8d7da; color: #721c24"
                      if v is False or v is np.False_ else "", subset=["match"]),
            hide_index=True)

    st.markdown("##### Every run")
    cols = ["run_id", "cell", "engine", "requested_type", "built_type", "substitution",
            "type_match", "columns_match", "unique_match", "explain_key",
            "index_usage_confirmed", "Fs", "sources_agree", "notes"]
    cols = [c for c in cols if c in df.columns]
    table = df[cols + ["mismatch"]].reset_index(drop=True)

    def row_style(row):
        css = "background-color: #f8d7da; color: #721c24" if row["mismatch"] else ""
        return [css] * len(row)

    styled = table.style.apply(row_style, axis=1).hide(subset=["mismatch"], axis="columns")
    show_df(styled, hide_index=True)
    st.download_button("Download audit table (CSV)", csv_bytes(table.drop(columns="mismatch")),
                       "index_audit.csv", "text/csv", key="dl_audit")


def page_raw(summary, runs, metas, cells):
    st.subheader("Raw data")
    with st.expander("aggregated/summary.csv"):
        if summary.empty:
            st.info("summary.csv is missing or empty.")
        else:
            show_df(summary, hide_index=True)
            st.download_button("Download summary.csv", csv_bytes(summary), "summary.csv",
                               "text/csv", key="dl_summary")
    for rid, files in runs.items():
        if run_cell(rid, metas.get(rid)) not in cells:
            continue
        if files["telemetry"] is not None:
            with st.expander(f"raw/{files['telemetry'].name}"):
                df, warns = load_telemetry(str(files["telemetry"]))
                for w in warns:
                    st.warning(w)
                if df.empty:
                    st.info("Empty or unreadable file.")
                else:
                    show_df(df, hide_index=True)
                    st.download_button("Download CSV", csv_bytes(df), files["telemetry"].name,
                                       "text/csv", key=f"dl_tel_{rid}")
        if files["meta"] is not None:
            with st.expander(f"raw/{files['meta'].name}"):
                meta = metas.get(rid)
                if not meta:
                    st.info("Empty or unreadable file.")
                else:
                    flat = pd.json_normalize(meta, sep=".")
                    flat = flat.astype(str).T.reset_index()
                    flat.columns = ["field", "value"]
                    show_df(flat, hide_index=True)
                    st.download_button("Download CSV", csv_bytes(flat),
                                       files["meta"].name.replace(".json", ".csv"),
                                       "text/csv", key=f"dl_meta_{rid}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def show_empty_message():
    st.info(
        "No results found yet. Expected files in `results/`:\n\n"
        "- `results/aggregated/summary.csv`\n"
        "- `results/raw/<run_id>_telemetry.csv` and `results/raw/<run_id>_meta.json`\n\n"
        "Generate them by running the study:\n\n"
        "```\n.\\run.bat\n```\n"
        "or rebuild the report from existing runs:\n\n"
        "```\npython -m src.cli report --results results\n```\n"
        "Then click **Reload results** in the sidebar."
    )


def main():
    st.title("Index-request fidelity results")
    warnings_: list[str] = []

    summary, w = load_summary(str(SUMMARY_PATH))
    warnings_ += w
    runs = discover_runs()
    metas: dict[str, dict] = {}
    for rid, files in runs.items():
        if files["meta"] is not None:
            meta, w = load_meta(str(files["meta"]))
            warnings_ += w
            if meta:
                metas[rid] = meta
    runs_df = build_runs_df(runs, metas)

    all_cells = sorted(set(summary["cell_id"]) | (set(runs_df["cell"]) if not runs_df.empty else set()))

    with st.sidebar:
        st.header("Controls")
        if st.button("Reload results"):
            st.cache_data.clear()
            st.rerun()
        st.caption(f"Reading from `{RESULTS_DIR}`")
        cells = st.multiselect("Cells", all_cells, default=all_cells, key="cells")
        if all_cells:
            st.markdown("**Cell colours**")
            for c in all_cells:
                engine, req, ahi = CELL_INFO.get(c, ("?", "?", "?"))
                st.markdown(
                    f"<span style='display:inline-block;width:12px;height:12px;"
                    f"background:{cell_color(c)};border-radius:2px;margin-right:6px'></span>"
                    f"**{c}**: {engine} / {req} / AHI {ahi}",
                    unsafe_allow_html=True)

    if not all_cells:
        show_empty_message()
        for w in warnings_:
            st.sidebar.warning(w)
        return
    if not cells:
        st.info("Select at least one cell in the sidebar.")
        return

    summary_f = summary[summary["cell_id"].isin(cells)]
    runs_f = runs_df[runs_df["cell"].isin(cells)] if not runs_df.empty else runs_df

    tabs = st.tabs(["Overview", "Compare cells", "Run timeline", "Index audit", "Raw data"])
    pages = [
        lambda: page_overview(summary_f, runs_f, cells),
        lambda: page_compare(summary_f, cells),
        lambda: page_timeline(runs, metas, cells),
        lambda: page_audit(runs_f, cells),
        lambda: page_raw(summary_f, runs, metas, cells),
    ]
    for tab, render in zip(tabs, pages):
        with tab:
            try:
                render()
            except Exception as exc:  # never crash the whole dashboard
                st.error(f"This page hit an unexpected problem and was skipped: {exc}")

    if warnings_:
        with st.sidebar.expander(f"Data warnings ({len(warnings_)})"):
            for w in warnings_:
                st.write(f"- {w}")


main()
