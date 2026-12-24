"""Summarize rev3-fair-and-clean outputs and generate Supplementary Table S10 (tab_supp_rev3.tex)."""
import csv
import json
import collections
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results" / "revision_klogs" / "rev3-fair-and-clean"
OUTS = [ROOT / "paper" / "tables" / "tab_supp_rev3.tex"]


def load_csv(name: str):
    with (BASE / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    print("=== 1. UNSW-OFF CLEAN HPO ===")
    print((BASE / "rev3_unsw_clean_hpo.json").read_text(encoding="utf-8"))

    print("=== 2. UNSW-OFF SPLIT/SEED DECOMP ===")
    decomp = load_csv("rev3_unsw_split_seed_decomp.csv")
    for r in decomp:
        print(
            f"  {r['test_variant']:<18} {r['topology']:<6} {r['learner']:<9} {r['weighting']:<9} "
            f"mean={float(r['overall_mean']):.4f} sd10={float(r['overall_sd_10runs']):.4f} "
            f"bet_spl={float(r['between_split_sd']):.4f} w_seed={float(r['within_split_seed_sd']):.4f}"
        )

    print("\n=== 3. UNSW-OFF TEST BOOTSTRAP (1000 resamples) ===")
    boot = load_csv("rev3_unsw_test_bootstrap.csv")
    for r in boot:
        print(
            f"  {r['test_variant']:<18} {r['comparison']:<24} diff={float(r['point_diff_run0']):+.4f} "
            f"CI95=[{float(r['boot_ci95_lo']):+.4f},{float(r['boot_ci95_hi']):+.4f}] p={float(r['p_boot_2sided']):.4f}"
        )

    print("\n=== 4. EDGE CONSISTENT (max_delta_step=2.0) ===")
    edge_by = collections.defaultdict(list)
    edge_fpr = collections.defaultdict(list)
    for r in load_csv("rev3_edge_consistent.csv"):
        key = (r["topology"], r["weighting"], r["beta"])
        edge_by[key].append(float(r["rare_macro_f1"]))
        edge_fpr[key].append(float(r["benign_fpr"]) * 100.0)
    for k in sorted(edge_by):
        v, fp = edge_by[k], edge_fpr[k]
        print(
            f"  {k[0]:<6} {k[1]:<9} beta={k[2]:<7} n={len(v)} "
            f"F1={statistics.mean(v):.4f}+/-{statistics.stdev(v):.4f} min={min(v):.4f} "
            f"FPR={statistics.mean(fp):.2f}%"
        )

    print("\n=== 5. BOT-IOT FOLD DIAGNOSTICS ===")
    bdiag = load_csv("rev3_botiot_fold_diagnostics.csv")
    ncals = [int(r["n_cal_benign"]) for r in bdiag]
    smax = sum(1 for r in bdiag if r["sample_max_collapse"] == "True")
    exf = [int(r["test_exfiltration_count"]) for r in bdiag]
    print(f"  n_cal_benign: min={min(ncals)} mean={statistics.mean(ncals):.1f} max={max(ncals)} vals={ncals}")
    print(f"  sample_max_collapse: {smax}/10 | test_exfil_counts: {exf}")

    print("\n=== 6. BOT-IOT EX-SINGLETON ===")
    byb = collections.defaultdict(lambda: ([], [], []))
    for r in load_csv("rev3_botiot_ex_singleton.csv"):
        byb[r["weighting"]][0].append(float(r["rare_f1_all_4cls"]))
        byb[r["weighting"]][1].append(float(r["rare_f1_ex_exfil_3cls"]))
        byb[r["weighting"]][2].append(float(r["benign_fpr"]) * 100.0)
    for k in sorted(byb):
        v4, v3, fp = byb[k]
        print(
            f"  {k:<9} 4cls={statistics.mean(v4):.4f}+/-{statistics.stdev(v4):.4f} | "
            f"3cls_no_exfil={statistics.mean(v3):.4f}+/-{statistics.stdev(v3):.4f} | FPR={statistics.mean(fp):.2f}%"
        )

    print("\n=== 7. FAIR LEARNERS (OHE + same 90/10 split + 20t HPO) ===")
    byf = collections.defaultdict(list)
    byf_rec = collections.defaultdict(list)
    byf_fpr = collections.defaultdict(list)
    for r in load_csv("rev3_fair_learners.csv"):
        k = (r["dataset"], r["learner"])
        byf[k].append(float(r["rare_macro_f1"]))
        byf_rec[k].append(float(r["rare_macro_recall"]))
        byf_fpr[k].append(float(r["benign_fpr"]) * 100.0)
    for k in sorted(byf):
        v, rec, fp = byf[k], byf_rec[k], byf_fpr[k]
        print(
            f"  {k[0]:<12} {k[1]:<18} n={len(v)} F1={statistics.mean(v):.4f}+/-{statistics.stdev(v):.4f} "
            f"Rec={statistics.mean(rec):.4f} FPR={statistics.mean(fp):.2f}%"
        )

    # Emit compact Supplementary Table S10 (tab_supp_rev3.tex)
    lines = [
        r"{\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{lll rrr l}",
        (
            r"\caption{\textbf{Consolidated Zero-Leakage, Consistent-Protocol, Diagnostic, and Fair-Learner "
            r"Controls (\texttt{rev3-fair-and-clean}).} (A) 100\% train-only HPO and train-only $\beta^*$ on "
            r"\texttt{unsw\_official} (5 splits $\times$ 2 seeds, full and 10.4\%-overlap-purged, with "
            r"split/seed SD decomposition and 1,000-resample paired test-set bootstrap CIs); "
            r"(B) Edge-IIoTset single consistent protocol (\texttt{max\_delta\_step=2.0} across all topologies); "
            r"(C) Bot-IoT sensitivity excluding the 6-row \textit{Theft-Data\_Exfiltration} class; and "
            r"(D) matched-split (identical 90/10 nested early stopping), matched-OHE, 20-trial Optuna learner "
            r"comparison on \texttt{unsw\_random} and \texttt{ciciot} ($J=5$ paired folds).}\\"
        ),
        r"\label{tab:supp_rev3}\\",
        r"\toprule",
        r"\textbf{Audit Block} & \textbf{Protocol / Variant} & \textbf{Model / Contrast} & \textbf{Mean / Diff} & \textbf{SD / CI$_{95}$} & \textbf{Seed / FPR / $p$} & \textbf{Notes} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{7}{c}{{\bfseries Table \thetable\ continued}} \\\toprule",
        r"\textbf{Audit Block} & \textbf{Protocol / Variant} & \textbf{Model / Contrast} & \textbf{Mean / Diff} & \textbf{SD / CI$_{95}$} & \textbf{Seed / FPR / $p$} & \textbf{Notes} \\\midrule\endhead",
        r"\bottomrule\endlastfoot",
    ]

    for r in decomp:
        lines.append(
            f"A: UNSW-Off. Clean & {r['test_variant'].replace('_', r'\_')} & "
            f"{r['topology']}-{r['learner']} (\\texttt{{{r['weighting'].replace('_', r'\_')}}}) & "
            f"{float(r['overall_mean']):.4f} & {float(r['overall_sd_10runs']):.4f} & "
            f"spl={float(r['between_split_sd']):.4f}, sd={float(r['within_split_seed_sd']):.4f} & "
            f"Train-only HPO+$\\beta^*$ \\\\"
        )
    lines.append(r"\midrule")
    for r in boot:
        lines.append(
            f"A: Test Bootstrap & {r['test_variant'].replace('_', r'\_')} & "
            f"{r['comparison'].replace('_', r'\_')} & {float(r['point_diff_run0']):+.4f} & "
            f"[{float(r['boot_ci95_lo']):+.4f}, {float(r['boot_ci95_hi']):+.4f}] & "
            f"$p={float(r['p_boot_2sided']):.4f}$ & 1,000 resamples (run 0) \\\\"
        )
    lines.append(r"\midrule")
    for k in sorted(edge_by):
        v, fp = edge_by[k], edge_fpr[k]
        bstr = "--" if float(k[2]) < 0 else k[2]
        lines.append(
            f"B: Edge Consistent & $\\beta={bstr}$ & "
            f"{k[0]}-LGBM (\\texttt{{{k[1].replace('_', r'\_')}}}) & "
            f"{statistics.mean(v):.4f} & {statistics.stdev(v):.4f} & "
            f"FPR={statistics.mean(fp):.2f}\\% & \\texttt{{max\\_delta\\_step=2.0}} \\\\"
        )
    lines.append(r"\midrule")
    for k in sorted(byb):
        v4, v3, fp = byb[k]
        lines.append(
            f"C: Bot-IoT Ex-Exfil & 4 cls vs.\\ 3 cls & "
            f"flat-LGBM (\\texttt{{{k}}}) & "
            f"{statistics.mean(v3):.4f} & {statistics.stdev(v3):.4f} & "
            f"4cls={statistics.mean(v4):.4f} & $n_{{\\mathrm{{cal,0}}}}={statistics.mean(ncals):.1f}$ ({smax}/10 max) \\\\"
        )
    lines.append(r"\midrule")
    for k in sorted(byf):
        v, rec, fp = byf[k], byf_rec[k], byf_fpr[k]
        lines.append(
            f"D: Fair Learners & {k[0].replace('_', r'\_')} & "
            f"\\texttt{{{k[1].replace('_', r'\_')}}} & "
            f"{statistics.mean(v):.4f} & {statistics.stdev(v):.4f} & "
            f"FPR={statistics.mean(fp):.2f}\\% & Same 90/10 + OHE + 20t \\\\"
        )

    lines.extend([r"\end{longtable}", r"}"])
    out_text = "\n".join(lines) + "\n"
    for out in OUTS:
        out.write_text(out_text, encoding="utf-8")
    print(f"\nWrote tab_supp_rev3.tex to {len(OUTS)} targets")


if __name__ == "__main__":
    main()
