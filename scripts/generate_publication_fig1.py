"""
scripts/generate_publication_fig1.py
Generates a publication-grade, pristine vector diagram for Figure 1:
"Experimental Factorial Architecture and Anti-Leakage Separation Protocol"
for Scientific Reports (Nature Portfolio).
Strictly planar zero-crossing layout with white-backed badges and annotations.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = ROOT / "paper" / "figures" / "fig1_pipeline_schematic.pdf"
OUT_PNG = ROOT / "paper" / "figures" / "fig1_pipeline_schematic.png"

def create_fig1():
    # 15.6 x 8.4 inches at 300 DPI
    fig, ax = plt.subplots(figsize=(15.6, 8.4), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]

    # =========================================================================
    # 1. THREE PRIMARY SWIMLANE PANELS (COLUMNS)
    # =========================================================================
    panels = [
        (
            1.5, 2.0, 25.0, 96.0,
            "1. ANTI-LEAKAGE DATA PROTOCOL",
            "Disjoint Group-Aware Partitions (StratifiedGroupKFold)",
            "#f8fafc", "#cbd5e1", "#0284c7"
        ),
        (
            29.5, 2.0, 33.0, 96.0,
            "2. FACTORIAL MODEL ARCHITECTURES",
            "Weighting Schemes (W) × Sequential Topologies (T)",
            "#f8fafc", "#cbd5e1", "#0f766e"
        ),
        (
            67.0, 2.0, 31.5, 96.0,
            "3. TWO-STAGE CALIBRATED INFERENCE",
            "Distribution-Free Gate (R) → Attack Assignment (A)",
            "#f8fafc", "#cbd5e1", "#4338ca"
        ),
    ]

    for px, py, pw, ph, title, subtitle, bg_c, border_c, hbg_c in panels:
        # Outer card
        card = FancyBboxPatch(
            (px, py), pw, ph,
            boxstyle="round,pad=0.0,rounding_size=1.2",
            fc=bg_c, ec=border_c, lw=1.2, zorder=1
        )
        ax.add_patch(card)

        # Header banner
        header_h = 6.2
        header = FancyBboxPatch(
            (px, py + ph - header_h), pw, header_h,
            boxstyle="round,pad=0.0,rounding_size=1.2",
            fc=hbg_c, ec=border_c, lw=1.0, zorder=2
        )
        ax.add_patch(header)
        rect_fix = patches.Rectangle(
            (px, py + ph - header_h), pw, 1.5,
            fc=hbg_c, ec="none", zorder=3
        )
        ax.add_patch(rect_fix)

        # Header text
        ax.text(
            px + pw / 2.0, py + ph - 2.3, title,
            ha="center", va="center", fontsize=9.6, weight="bold",
            color="#ffffff", zorder=4
        )
        ax.text(
            px + pw / 2.0, py + ph - 4.6, subtitle,
            ha="center", va="center", fontsize=7.2,
            color="#e2e8f0", zorder=4
        )

    # =========================================================================
    # HELPER: DRAW IMMACULATE CARD WITH DEDICATED BADGE POSITIONING
    # =========================================================================
    def draw_card(cx, cy, cw, ch, title, lines, fc, ec, title_c="#0f172a", badge=None, badge_c="#3b82f6", title_fs=8.4, z=5):
        box = FancyBboxPatch(
            (cx, cy), cw, ch,
            boxstyle="round,pad=0.0,rounding_size=0.8",
            fc=fc, ec=ec, lw=1.1, zorder=z
        )
        ax.add_patch(box)

        # Title on left
        ax.text(cx + 1.2, cy + ch - 2.2, title, fontsize=title_fs, weight="bold", color=title_c, va="center", zorder=z+1)

        # Badge on right
        if badge:
            bx = cx + cw - 1.2
            by = cy + ch - 2.2
            ax.text(bx, by, badge, fontsize=6.2, weight="bold", color="#ffffff",
                    ha="right", va="center",
                    bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.4", fc=badge_c, ec="none"),
                    zorder=z+2)

        # Body text lines
        cur_y = cy + ch - 4.5
        for line in lines:
            if isinstance(line, tuple):
                bullet, txt = line
                ax.text(cx + 1.4, cur_y, bullet, fontsize=7.0, weight="bold", color=badge_c, va="center", zorder=z+1)
                ax.text(cx + 2.8, cur_y, txt, fontsize=7.0, color="#334155", va="center", zorder=z+1)
            else:
                ax.text(cx + 1.4, cur_y, line, fontsize=7.0, color="#334155", va="center", zorder=z+1)
            cur_y -= 2.45
        return (cx, cy, cw, ch)

    # =========================================================================
    # 2. COLUMN 1: ANTI-LEAKAGE DATA PARTITIONS
    # =========================================================================
    draw_card(
        2.6, 74.0, 22.8, 15.0,
        "Development Set",
        [
            ("•", "Quarantined 10% slice (used once)"),
            ("•", "Optuna TPE (100 trials, 10-fold CV)"),
            ("•", "Freezes leaves, trees, lr, and β"),
            ("•", "Strict isolation from CV test folds"),
        ],
        fc="#eff6ff", ec="#60a5fa", title_c="#1e40af",
        badge="10% (Frozen)", badge_c="#2563eb"
    )

    draw_card(
        2.6, 54.5, 22.8, 16.5,
        "Training Partition",
        [
            ("•", "Fits tree & neural base classifiers"),
            ("•", "Loss Weighting: none, balanced, cb, cb_pow"),
            ("•", "Class-Balanced loss: (1-β)/(1-β^n)"),
            ("•", "StratifiedGroupKFold feature-isolation"),
        ],
        fc="#f0fdf4", ec="#4ade80", title_c="#166534",
        badge="60% (Fitted)", badge_c="#16a34a"
    )

    draw_card(
        2.6, 32.5, 22.8, 19.0,
        "Calibration Partition",
        [
            ("•", "Disjoint exchangeable holdout D_cal"),
            ("•", "Computes benign scores S = 1 - P(Benign)"),
            ("•", "Estimates conformal threshold q_{1-α}"),
            ("•", "Derives PAC order statistic k_PAC"),
            ("•", "Calibrates post-gate rules (τ_k, t*)"),
        ],
        fc="#fdf4ff", ec="#e879f9", title_c="#86198f",
        badge="20% (Holdout)", badge_c="#c026d3"
    )

    draw_card(
        2.6, 10.0, 22.8, 19.5,
        "Test Partition",
        [
            ("•", "Held-out unseen network flows x"),
            ("•", "Exact feature-identical group hashing"),
            ("•", "Evaluates Rare Macro-F1 & Benign FPR"),
            ("•", "Zero duplicate-group test leakage"),
            ("•", "Validated across 5 benchmark suites"),
        ],
        fc="#fff1f2", ec="#fb7185", title_c="#9f1239",
        badge="20% (Eval)", badge_c="#e11d48"
    )

    # =========================================================================
    # 3. COLUMN 2: FACTORIAL TOPOLOGIES & INDUCTIVE BIASES
    # =========================================================================
    draw_card(
        30.8, 68.0, 30.4, 21.0,
        "Topology 1: Flat Multiclass",
        [
            ("▶", "Direct competition over all K classes in shared logit space"),
            ("▶", "Preserves per-subclass loss upweighting in softmax"),
            ("▶", "Learners: LightGBM, XGBoost, RF, MLP, SMOTE, BRF"),
            ("▶", "Global feature split selection (no early pruning)"),
            ("★", "Top performer: Rare Macro-F1 up to +0.060 over cascades"),
        ],
        fc="#ffffff", ec="#0d9488", title_c="#115e59",
        badge="Recommended", badge_c="#0d9488"
    )

    draw_card(
        30.8, 42.0, 30.4, 23.0,
        "Topology 2: 2-Tier Cascade",
        [
            ("▶", "Level 0: Binary Classifier (Benign vs Pooled Attack)"),
            ("▶", "Level 1: Attack Subclass Classifier (for flagged flows)"),
            ("⚠", "Binary Weight Collapse: Attack pooling saturates (1-β)"),
            ("⚠", "Strikes rare non-volumetric attacks with 64–79% L0 loss"),
            ("⚠", "Decoupled Optimization: Subclasses isolated from L0"),
            ("▶", "Soft-routing ablation confirms failure is decoupled loss"),
        ],
        fc="#ffffff", ec="#f59e0b", title_c="#b45309",
        badge="2-Tier Hard/Soft", badge_c="#d97706"
    )

    draw_card(
        30.8, 11.0, 30.4, 26.5,
        "Topology 3: 3-Tier Cascade",
        [
            ("▶", "Level 0: Binary Filter (Benign vs Attack)"),
            ("▶", "Level 1: Attack Family Router (7 Coarse Macro-Families)"),
            ("▶", "Level 2: Leaf Classifiers (Intra-Family Subclasses)"),
            ("⚠", "Compounding Errors: Early routing mistakes are irreversible"),
            ("⚠", "L1 Misrouting: 69.8% of MITM, 41.1% of SqlInjection lost"),
            ("⚠", "Systems Cost: Worst-case flows traverse 3 models in series"),
            ("⚠", "Memory Multiplication: 78.4 MB across 9 model binaries"),
        ],
        fc="#ffffff", ec="#e11d48", title_c="#be123c",
        badge="3-Tier Compounding", badge_c="#e11d48"
    )

    # =========================================================================
    # 4. COLUMN 3: TWO-STAGE INFERENCE (PLANAR DUAL-TRACK ARCHITECTURE)
    # =========================================================================
    # Stage 1 Gate
    draw_card(
        68.2, 69.5, 29.0, 19.5,
        "Stage 1: False-Alarm Gate",
        [
            ("•", "Non-Conformity: S(x) = 1 - P(Benign | x)"),
            ("•", "R0: Ungated argmax (Benign FPR surges up to 41.9%)"),
            ("•", "R1: Empirical percentile thresholding"),
            ("•", "R2: Split-conformal (E[FPR] <= α finite guarantee)"),
            ("•", "R3: PAC gate (P(FPR <= α) >= 1-δ; requires large n_cal)"),
            ("•", "Recalibration: Restores nominal ceiling under drift"),
        ],
        fc="#ffffff", ec="#2563eb", title_c="#1e40af",
        badge="Rules R0-R3", badge_c="#2563eb"
    )

    # Left Track: Stage 2 Attack Attribution (x=68.2 to 82.2, w=14.0)
    draw_card(
        68.2, 41.5, 14.0, 23.0,
        "Stage 2: Attack Class",
        [
            ("•", "Condition: S(x) > q_{1-α}"),
            ("•", "Flagged intrusion alert"),
            ("•", "A0: Plain Argmax"),
            ("•", "A1: τ_k Threshold Scaling"),
            ("•", "A2: Logit Adjustment"),
            ("•", "In-training cb loss selects"),
            ("  ", "t* = 0 (A2 redundant)"),
        ],
        fc="#faf5ff", ec="#8b5cf6", title_c="#5b21b6",
        badge="A0, A1, A2", badge_c="#7c3aed", title_fs=7.4
    )

    # Right Track: Early Exit Benign (x=83.2 to 97.2, w=14.0)
    draw_card(
        83.2, 41.5, 14.0, 23.0,
        "Early Exit (Normal)",
        [
            ("•", "Condition: S(x) <= q_{1-α}"),
            ("•", "Decision: BENIGN"),
            ("•", "Guaranteed FPR <= α"),
            ("•", "Suppressed false alarm"),
            ("•", "Sub-400 μs line-rate CPU"),
            ("•", "Zero stage-2 cost"),
        ],
        fc="#ecfdf5", ec="#10b981", title_c="#065f46",
        badge="Benign", badge_c="#059669", title_fs=7.4
    )

    # Final Decision & Metric Audit
    draw_card(
        68.2, 8.5, 29.0, 27.5,
        "Final Decision & Metric Audit",
        [
            ("•", "Output: Predicted Class Y_hat in {0, 1, ..., K}"),
            ("•", "Benign flows: Verified false-alarm ceiling (FPR <= α)"),
            ("•", "Attack flows: Recovered rare classes with high precision"),
            ("•", "Rigorous 10-Fold CV with Nadeau-Bengio CIs"),
            ("•", "TOST Formal Equivalence Testing (|Δ| <= 0.02)"),
            ("•", "Holm Step-Down FWER Adjustment across hypothesis families"),
            ("•", "Full Traceability: Lost at L0, Lost at L1, Correct"),
        ],
        fc="#f8fafc", ec="#334155", title_c="#0f172a",
        badge="10-Fold CV Audit", badge_c="#334155"
    )

    # =========================================================================
    # 5. STRICTLY PLANAR CONNECTORS & CLEAN ANNOTATIONS
    # =========================================================================
    def arrow(start, end, color="#475569", style="->", lw=1.3, ls="-", rad=0.0, z=10):
        patch = FancyArrowPatch(
            start, end,
            arrowstyle=style,
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            lw=lw,
            ls=ls,
            mutation_scale=11,
            zorder=z
        )
        ax.add_patch(patch)

    # 1. Dev Set -> Topology 1 (Frozen HPO)
    arrow((25.4, 81.5), (30.8, 81.5), color="#0284c7", ls="--", lw=1.4)
    ax.text(28.1, 82.5, "Optuna HPO\nFrozen Params", ha="center", va="bottom", fontsize=6.5, color="#0284c7", weight="bold")

    # 2. Training Partition -> Topologies (Data flow to fit models)
    arrow((25.4, 62.75), (27.5, 62.75), color="#16a34a", lw=1.4)
    arrow((27.5, 62.75), (30.8, 74.0), color="#16a34a", lw=1.3, rad=-0.12)
    arrow((27.5, 62.75), (30.8, 53.5), color="#16a34a", lw=1.3)
    arrow((27.5, 62.75), (30.8, 24.25), color="#16a34a", lw=1.3, rad=0.18)
    ax.text(27.4, 64.0, "Train 60%\n(Loss W)", ha="center", va="bottom", fontsize=6.5, color="#16a34a", weight="bold")

    # 3. Topologies -> Stage 1 Gate (Unified Green Bus at x=63.6)
    ax.plot([61.2, 63.6], [78.5, 78.5], color="#0f766e", lw=1.4, zorder=8)
    ax.plot([61.2, 63.6], [53.5, 53.5], color="#0f766e", lw=1.4, zorder=8)
    ax.plot([61.2, 63.6], [24.25, 24.25], color="#0f766e", lw=1.4, zorder=8)
    # Vertical trunk
    ax.plot([63.6, 63.6], [24.25, 78.5], color="#0f766e", lw=1.4, zorder=8)
    # Entry arrow into Stage 1 Gate
    arrow((63.6, 78.5), (68.2, 78.5), color="#0f766e", lw=1.5)
    ax.text(65.9, 81.0, "Model Scores\nP(Y|x)", ha="center", va="bottom", fontsize=6.6, color="#0f766e", weight="bold")

    # 4. Calibration Bus (D_cal -> Stage 1 Gate & Stage 2 Assignment)
    # Corridor at y=39.0 between Topo 2 and Topo 3
    cal_pts = [
        (25.4, 42.0),
        (27.8, 42.0),
        (27.8, 39.0),
        (65.6, 39.0),
    ]
    for i in range(len(cal_pts)-1):
        ax.plot([cal_pts[i][0], cal_pts[i+1][0]], [cal_pts[i][1], cal_pts[i+1][1]],
                color="#c026d3", ls="--", lw=1.3, zorder=8)
    
    # Branch A: Upwards along x=65.6 directly into Stage 1 Gate at (68.2, 72.0)
    ax.plot([65.6, 65.6], [39.0, 72.0], color="#c026d3", ls="--", lw=1.3, zorder=8)
    arrow((65.6, 72.0), (68.2, 72.0), color="#c026d3", ls="--", lw=1.3)
    ax.text(65.6, 56.5, "D_cal Benign\n→ q_{1-α}", ha="center", va="center", fontsize=6.3, color="#c026d3", weight="bold",
            bbox=dict(boxstyle="round,pad=0.20", fc="#ffffff", ec="#c026d3", lw=0.7), zorder=12)

    # Branch B: Enters Stage 2 directly on the LEFT (x=68.2, y=48.0)
    arrow((65.6, 39.0), (68.2, 48.0), color="#c026d3", ls="--", lw=1.3, rad=-0.10)
    ax.text(65.6, 37.5, "D_cal Holdout\n→ Tunes τ_k, t*", ha="center", va="top", fontsize=6.3, color="#c026d3", weight="bold",
            bbox=dict(boxstyle="round,pad=0.20", fc="#ffffff", ec="#c026d3", lw=0.7), zorder=12)

    # 5. Held-Out Test Flows (Test Partition -> Final Decision)
    test_pts = [
        (25.4, 19.75),
        (27.8, 19.75),
        (27.8, 4.5),
        (65.5, 4.5),
        (68.2, 14.5)
    ]
    for i in range(len(test_pts)-2):
        ax.plot([test_pts[i][0], test_pts[i+1][0]], [test_pts[i][1], test_pts[i+1][1]],
                color="#e11d48", ls=":", lw=1.5, zorder=8)
    arrow(test_pts[-2], test_pts[-1], color="#e11d48", ls=":", lw=1.5, rad=-0.15)
    ax.text(46.5, 5.7, "Unseen Held-Out Test Flows x (Group-Isolated)",
            ha="center", va="bottom", fontsize=7.2, color="#e11d48", weight="bold")

    # 6. Inside Column 3: Natural Parallel Dual-Track Flow (Zero Crossings!)
    # Left Branch: Flagged Attack -> Stage 2 (x = 75.2)
    arrow((75.2, 69.5), (75.2, 64.5), color="#7c3aed", lw=1.6)
    ax.text(74.6, 67.0, "S(x) > q_{1-α}\n(Alert)", ha="right", va="center", fontsize=6.6, color="#7c3aed", weight="bold")

    # Right Branch: Normal Flow -> Early Exit (x = 90.2)
    arrow((90.2, 69.5), (90.2, 64.5), color="#059669", lw=1.6)
    ax.text(90.8, 67.0, "S(x) <= q_{1-α}\n(Normal)", ha="left", va="center", fontsize=6.6, color="#059669", weight="bold")

    # 7. Merge to Final Evaluation:
    # Stage 2 (bottom y=41.5) -> Final Decision (top y=36.0) at x=75.2
    arrow((75.2, 41.5), (75.2, 36.0), color="#7c3aed", lw=1.5)
    ax.text(74.6, 38.75, "Assigned\nAttack", ha="right", va="center", fontsize=6.5, color="#7c3aed", weight="bold")

    # Early-Exit Benign (bottom y=41.5) -> Final Decision (top y=36.0) at x=90.2
    arrow((90.2, 41.5), (90.2, 36.0), color="#059669", lw=1.5)
    ax.text(90.8, 38.75, "Benign\nDecision", ha="left", va="center", fontsize=6.5, color="#059669", weight="bold")

    # =========================================================================
    # 6. POLISHING & SAVING
    # =========================================================================
    plt.tight_layout()
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PDF, bbox_inches="tight", facecolor="#ffffff", edgecolor="none")
    plt.savefig(OUT_PNG, bbox_inches="tight", dpi=300, facecolor="#ffffff", edgecolor="none")
    plt.close()
    print(f"[Done] Generated pristine Figure 1:\n  PDF: {OUT_PDF}\n  PNG: {OUT_PNG}")

if __name__ == "__main__":
    create_fig1()
