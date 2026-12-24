"""Generate Supplementary Table S5 (tab_cost.tex) directly from rev3_cost_isolated.csv."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "revision_klogs" / "rev3-cost-isolated" / "rev3_cost_isolated.csv"
OUTS = [ROOT / "paper" / "tables" / "tab_cost.tex"]


def fmt_mb(b: str) -> str:
    mb = float(b) / (1024 * 1024)
    return f"{mb / 1024:.2f}\\,GB" if mb >= 1000 else f"{mb:.2f}\\,MB"


def fmt_ms(us: str) -> str:
    v = float(us)
    return f"{v / 1000:.2f}\\,ms" if v >= 1000 else f"{v:.0f}\\,$\\mu$s"


def fmt_fps(v: str) -> str:
    f = float(v)
    return f"{f / 1000:.1f}k" if f >= 1000 else f"{f:.0f}"


def main() -> None:
    with SRC.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    lines = [
        r"{\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{llr rrr rrr}",
        (
            r"\caption{\textbf{Isolated-Subprocess CPU Cost, Memory Footprint, and End-to-End "
            r"Latency/Throughput (RQ6, \texttt{rev3-cost-isolated}).} Every row runs in a fresh Python "
            r"subprocess (\texttt{Intel(R) Xeon(R) CPU @ 2.20GHz}) on \texttt{run0} models and raw test "
            r"DataFrames ($3\times 200$ single-flow E2E timings; $10$-rep batch throughput on $10{,}000$ flows "
            r"with 95\% percentile CI). No preprocessing times are approximated and all 1T/4T cells are measured "
            r"directly. Memory reports true per-process loaded-model RSS delta (\texttt{rss\_after\_load - "
            r"rss\_baseline}) and end-of-process RSS (\texttt{rss\_end}); Linux \texttt{ru\_maxrss} is omitted "
            r"because \texttt{fork+exec} inherits parent high-water marks.}\\"
        ),
        r"\label{tab:cost}\\",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Learner} & \textbf{T} & \textbf{Disk Size} & \textbf{Load $\Delta$RSS} & \textbf{End RSS} & \textbf{Mod Lat.} & \textbf{E2E Lat. (IQR)} & \textbf{E2E Batch f/s [95\% CI]} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{9}{c}{{\bfseries Table \thetable\ continued}} \\\toprule",
        r"\textbf{Dataset} & \textbf{Learner} & \textbf{T} & \textbf{Disk Size} & \textbf{Load $\Delta$RSS} & \textbf{End RSS} & \textbf{Mod Lat.} & \textbf{E2E Lat. (IQR)} & \textbf{E2E Batch f/s [95\% CI]} \\\midrule\endhead",
        r"\bottomrule\endlastfoot",
    ]

    prev_ds = None
    for r in rows:
        ds = r["dataset"]
        if prev_ds is not None and ds != prev_ds:
            lines.append(r"\midrule")
        prev_ds = ds
        ds_tex = ds.replace("_", r"\_")
        lnr_tex = r["learner"].replace("_", r"\_")
        t = r["threads"]
        disk = fmt_mb(r["model_disk_bytes"])
        d_rss = f"{float(r['loaded_model_rss_delta_mb']):.1f}\\,MB"
        e_rss = f"{float(r['rss_end_mb']):.1f}\\,MB"
        mlat = fmt_ms(r["single_mod_median_us"])
        elat = f"{fmt_ms(r['single_e2e_median_us'])} ({float(r['single_e2e_iqr_us']) / 1000:.2f})"
        bfps = f"{fmt_fps(r['batch_e2e_median_fps'])} [{fmt_fps(r['batch_e2e_ci_lo_fps'])}, {fmt_fps(r['batch_e2e_ci_hi_fps'])}]"
        lines.append(f"{ds_tex} & {lnr_tex} & {t} & {disk} & {d_rss} & {e_rss} & {mlat} & {elat} & {bfps} \\\\")

    lines.extend([r"\end{longtable}", r"}"])
    out_text = "\n".join(lines) + "\n"
    for out in OUTS:
        out.write_text(out_text, encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {len(OUTS)} tab_cost.tex targets")


if __name__ == "__main__":
    main()
