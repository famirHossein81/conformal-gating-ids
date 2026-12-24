"""Iris-style vector prototype for Fig. 1 (illustrate-science + colorblind-friendly).

Saves editable SVG, vector PDF, 300-DPI PNG, and a monochrome print proof PNG
at Scientific Reports double-column width (180 mm x 98 mm).
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle, Rectangle
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"

# Okabe-Ito colorblind-safe palette (with strong luminance contrast)
INK = "#1B2430"
MUTED = "#4F5D6E"
RULE = "#C9D2DC"
BG_SOFT = "#F6F8FA"
BLUE = "#0072B2"       # Model / training / primary flow
BLUE_BG = "#EAF3F9"
TEAL = "#009E73"       # Calibration / benign bypass
TEAL_BG = "#E7F6F1"
VERM = "#C0392B"       # Quarantined dev / alert
VERM_BG = "#FBECEB"
AMBER = "#B9770E"      # Optional triage / uncertainty
AMBER_BG = "#FDF5E6"
SLATE_BG = "#EFF2F5"


def make_box(ax, x, y, w, h, title, body=None, ec=INK, fc="#FFFFFF", lw=1.0,
             ls="-", radius=0.012, title_size=7.4, body_size=6.1, title_color=INK,
             body_color=MUTED, title_y=None, valign="center", zorder=3, double=False):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        edgecolor=ec, facecolor=fc, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    if double:
        inner = FancyBboxPatch(
            (x + 0.0045, y + 0.0075), w - 0.009, h - 0.015,
            boxstyle=f"round,pad=0.0,rounding_size={max(0.006, radius - 0.004)}",
            edgecolor=ec, facecolor="none", linewidth=0.55, linestyle="-", zorder=zorder + 0.1,
        )
        ax.add_patch(inner)

    cx = x + w / 2.0
    if body:
        ty = title_y if title_y is not None else y + h * 0.67
        by = y + h * 0.34 if title_y is None else y + h * 0.32
        ax.text(cx, ty, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold", color=title_color, zorder=zorder + 1, linespacing=1.18)
        ax.text(cx, by, body, ha="center", va="center", fontsize=body_size,
                color=body_color, zorder=zorder + 1, linespacing=1.28)
    else:
        cy = y + h / 2.0
        ax.text(cx, cy, title, ha="center", va=valign, fontsize=title_size,
                fontweight="bold", color=title_color, zorder=zorder + 1, linespacing=1.18)

    return {
        "x": x, "y": y, "w": w, "h": h, "cx": cx, "cy": y + h / 2.0,
        "left": (x, y + h / 2.0),
        "right": (x + w, y + h / 2.0),
        "top": (cx, y + h),
        "bottom": (cx, y),
    }


def arrow(ax, p0, p1, color=INK, lw=0.95, ls="-", rad=0.0, ms=6.2, zorder=4):
    a = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>,head_length=3.6,head_width=2.1",
        mutation_scale=ms / 4.2,
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls,
        shrinkA=0.0, shrinkB=0.0, zorder=zorder,
    )
    ax.add_patch(a)
    return a


def ortho_arrow(ax, pts, color=INK, lw=0.95, ls="-", ms=6.2, zorder=4):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls,
            solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    # Final segment carries arrowhead
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, ms=ms, zorder=zorder)


def draw_gate_miniplot(ax, x, y, w, h):
    """Tiny schematic benign non-conformity score density + conformal cutoff q_hat."""
    xs = np.linspace(0, 1, 140)
    # Right-skewed benign score illustration (explicitly schematic, no fabricated data)
    ys = (xs ** 0.7) * np.exp(-6.2 * xs)
    ys = ys / ys.max() * (h * 0.80)
    px = x + xs * w
    py = y + ys
    # Tail beyond q_hat (alpha region)
    q_x = 0.62
    mask_keep = xs <= q_x
    mask_tail = xs >= q_x
    ax.fill_between(px[mask_keep], y, py[mask_keep], color=TEAL_BG, zorder=4.2)
    ax.fill_between(px[mask_tail], y, py[mask_tail], color=VERM_BG, zorder=4.2)
    ax.plot(px, py, color=BLUE, lw=0.95, zorder=4.5)
    ax.plot([x, x + w], [y, y], color=MUTED, lw=0.65, zorder=4.3)
    qx_pos = x + q_x * w
    ax.plot([qx_pos, qx_pos], [y, y + h * 0.90], color=VERM, lw=1.0, ls="--", zorder=4.8)
    ax.text(qx_pos, y + h * 0.96, r"$\hat{q}$", ha="center", va="bottom",
            fontsize=5.8, color=VERM, fontweight="bold", zorder=5)
    ax.text(x + w * 0.82, y + h * 0.40, r"$\alpha$", ha="center", va="center",
            fontsize=5.6, color=VERM, fontweight="bold", zorder=5)
    ax.text(x + w * 0.25, y + h * 0.16, r"$S \leq \hat{q}$", ha="center", va="bottom",
            fontsize=4.9, color=TEAL, fontweight="bold", zorder=5)


def draw_icon(ax, cx, cy, kind, color, r=0.010):
    if kind == "check":
        c = Circle((cx, cy), r, fc="#FFFFFF", ec=color, lw=0.95, zorder=5)
        ax.add_patch(c)
        ax.plot([cx - r * 0.45, cx - r * 0.10, cx + r * 0.48],
                [cy - r * 0.02, cy - r * 0.42, cy + r * 0.40],
                color=color, lw=1.05, solid_capstyle="round", zorder=5.2)
    elif kind == "alert":
        tri = Polygon([
            (cx, cy + r * 1.08),
            (cx - r * 1.05, cy - r * 0.85),
            (cx + r * 1.05, cy - r * 0.85),
        ], closed=True, fc="#FFFFFF", ec=color, lw=0.95, zorder=5)
        ax.add_patch(tri)
        ax.plot([cx, cx], [cy + r * 0.38, cy - r * 0.18], color=color, lw=1.0, solid_capstyle="round", zorder=5.2)
        ax.plot([cx], [cy - r * 0.52], marker="o", ms=1.3, color=color, zorder=5.2)
    elif kind == "diamond":
        dia = Polygon([
            (cx, cy + r * 1.02),
            (cx + r * 0.92, cy),
            (cx, cy - r * 1.02),
            (cx - r * 0.92, cy),
        ], closed=True, fc="#FFFFFF", ec=color, lw=0.95, zorder=5)
        ax.add_patch(dia)
        ax.text(cx, cy - 0.001, "?", ha="center", va="center", fontsize=5.8,
                fontweight="bold", color=color, zorder=5.2)


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans",
    })

    # Scientific Reports double-column width: 180 mm x 100 mm
    fig = plt.figure(figsize=(180 / 25.4, 100 / 25.4), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ── Panel (a): Online Single-Pass Detection & Topology Contrast ──
    ax.text(0.024, 0.942, "a", fontsize=10.5, fontweight="bold", color=INK, va="center")
    ax.text(0.044, 0.942, "Online Single-Pass Detection Pipeline", fontsize=8.3,
            fontweight="bold", color=INK, va="center")
    # Small legend on the right of panel (a) header
    ax.plot([0.585, 0.618], [0.942, 0.942], color=INK, lw=1.1)
    ax.text(0.625, 0.942, "Online flow", fontsize=5.8, color=MUTED, va="center")
    ax.plot([0.708, 0.741], [0.942, 0.942], color=TEAL, lw=1.1, ls="--")
    ax.text(0.748, 0.942, "Offline handoff", fontsize=5.8, color=MUTED, va="center")
    ax.add_patch(Rectangle((0.858, 0.931), 0.014, 0.022, fc=VERM_BG, ec=VERM, lw=0.75))
    ax.add_patch(Rectangle((0.861, 0.935), 0.008, 0.014, fc="none", ec=VERM, lw=0.4))
    ax.text(0.879, 0.942, "Quarantined", fontsize=5.8, color=MUTED, va="center")

    # Enclosing frame for the Evaluated Classifier + Gate block
    clf_zone = FancyBboxPatch(
        (0.184, 0.505), 0.456, 0.398,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        edgecolor=BLUE, facecolor=BG_SOFT, linewidth=0.9, linestyle=(0, (4, 2.5)), zorder=1,
    )
    ax.add_patch(clf_zone)
    ax.text(0.412, 0.902, "  Evaluated Scoring & Gating Stage  (Flat vs. 2-/3-Tier Cascades)  ",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=BLUE,
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="none"), zorder=2.5)

    # Nodes in Panel (a)
    flow_in = make_box(
        ax, 0.024, 0.678, 0.132, 0.138,
        "Held-Out\nTest Flow",
        r"$\mathbf{x} \in \mathbb{R}^{d}$" + "\n20% fold split",
        ec=INK, fc=SLATE_BG, lw=1.05, title_size=6.8, body_size=5.4, title_y=0.775,
    )

    backbone = make_box(
        ax, 0.204, 0.664, 0.168, 0.168,
        "Cost-Sensitive\nScorer  $f_{\\mathbf{W}}$",
        "Flat K-class logits\n(LGBM · XGB · RF · MLP)\nvs. 2-/3-tier cascade",
        ec=BLUE, fc=BLUE_BG, lw=1.15, title_color=INK, body_color=MUTED,
        title_size=6.8, body_size=5.5, title_y=0.785,
    )

    gate = make_box(
        ax, 0.422, 0.650, 0.198, 0.194,
        "Split-Conformal Gate",
        None,
        ec=BLUE, fc="#FFFFFF", lw=1.15, title_size=6.9, title_y=0.810,
    )
    ax.text(gate["cx"], 0.812, "Split-Conformal Gate", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color=INK, zorder=5)
    ax.text(gate["cx"], 0.779, r"$S(\mathbf{x}) = 1 - \hat{P}(Y{=}0 \mid \mathbf{x})$",
            ha="center", va="center", fontsize=5.3, color=MUTED, zorder=5)
    # Remove default centered text by placing mini-plot cleanly in lower interior
    gate_texts = ax.texts[-3]
    gate_texts.remove()
    draw_gate_miniplot(ax, gate["x"] + 0.022, gate["y"] + 0.028, gate["w"] - 0.044, 0.072)
    ax.text(gate["cx"], gate["y"] + 0.014, "schematic score distribution",
            ha="center", va="center", fontsize=4.6, style="italic", color=MUTED, zorder=5)

    attrib = make_box(
        ax, 0.418, 0.518, 0.206, 0.098,
        "Attack Attribution",
        None,
        ec=INK, fc="#FFFFFF", lw=1.0, title_size=6.4, title_y=0.594,
    )
    ax.texts[-1].remove()
    ax.text(attrib["cx"], 0.594, "Attack Attribution", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=INK, zorder=5)
    ax.text(attrib["cx"], 0.562, r"$A_0$: $\hat{y} = \mathrm{argmax}_{k \geq 1}\,\hat{P}_k$  (primary)",
            ha="center", va="center", fontsize=4.85, color=MUTED, zorder=5)
    ax.text(attrib["cx"], 0.535, r"$A_1$: abstain if $\hat{P}_{\hat{y}} < \tau_{\hat{y}}$  (opt.)",
            ha="center", va="center", fontsize=4.85, color=MUTED, zorder=5)

    # Outcome nodes (right column) with distinct icons for colorblind redundancy
    benign_out = make_box(
        ax, 0.734, 0.706, 0.242, 0.100,
        "", None, ec=TEAL, fc=TEAL_BG, lw=1.1,
    )
    ax.texts[-1].remove()
    draw_icon(ax, benign_out["x"] + 0.023, benign_out["cy"], "check", TEAL, r=0.011)
    ax.text(benign_out["x"] + 0.135, 0.774, "Benign Bypass (Evict)",
            ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK, zorder=5)
    ax.text(benign_out["x"] + 0.135, 0.738,
            r"Marginal bound: $\mathbb{E}[\mathrm{FPR}] \leq \alpha$" + "\n(under exchangeability)",
            ha="center", va="center", fontsize=5.15, color=MUTED, zorder=5, linespacing=1.28)

    alert_out = make_box(
        ax, 0.734, 0.514, 0.242, 0.084,
        "", None, ec=VERM, fc=VERM_BG, lw=1.1,
    )
    ax.texts[-1].remove()
    draw_icon(ax, alert_out["x"] + 0.023, alert_out["cy"], "alert", VERM, r=0.011)
    ax.text(alert_out["x"] + 0.135, 0.571, "Confirmed Attack Alert",
            ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK, zorder=5)
    ax.text(alert_out["x"] + 0.135, 0.540,
            r"Assigned class $\hat{y}$ ($A_0$ / conf. $A_1$)",
            ha="center", va="center", fontsize=5.05, color=MUTED, zorder=5)

    triage_out = make_box(
        ax, 0.734, 0.614, 0.242, 0.072,
        "", None, ec=AMBER, fc=AMBER_BG, lw=0.9, ls="--",
    )
    ax.texts[-1].remove()
    draw_icon(ax, triage_out["x"] + 0.023, triage_out["cy"], "diamond", AMBER, r=0.010)
    ax.text(triage_out["x"] + 0.135, 0.663, r"Optional Triage ($A_1$ only)",
            ha="center", va="center", fontsize=6.1, fontweight="bold", color=INK, zorder=5)
    ax.text(triage_out["x"] + 0.135, 0.635,
            "Ambiguous / low-confidence flows",
            ha="center", va="center", fontsize=4.95, color=MUTED, zorder=5)

    # Shift outcome text slightly right so icons have crisp breathing room
    for t in ax.texts:
        pass
    # Actually place outcome arrows cleanly to box left edges
    arrow(ax, flow_in["right"], backbone["left"], color=INK, lw=1.05)
    arrow(ax, backbone["right"], gate["left"], color=INK, lw=1.05)
    ax.text((backbone["right"][0] + gate["left"][0]) / 2, 0.770, r"$\hat{P}(Y \mid \mathbf{x})$",
            ha="center", va="bottom", fontsize=5.6, color=INK, fontweight="bold")

    # Gate -> Benign Bypass
    arrow(ax, (gate["right"][0], benign_out["cy"]), benign_out["left"], color=TEAL, lw=1.1)
    ax.text((gate["right"][0] + benign_out["left"][0]) / 2, benign_out["cy"] + 0.016,
            r"yes  ($S \leq \hat{q}$)", ha="center", va="bottom", fontsize=5.6,
            color=TEAL, fontweight="bold")

    # Gate -> Attack Attribution
    arrow(ax, gate["bottom"], attrib["top"], color=INK, lw=1.05)
    ax.text(gate["cx"] + 0.010, (gate["bottom"][1] + attrib["top"][1]) / 2,
            r"no  ($S > \hat{q}$)", ha="left", va="center", fontsize=5.4, color=INK, fontweight="bold")

    # Attribution -> Confirmed Alert ($A_0$ solid)
    ortho_arrow(ax, [(attrib["right"][0], alert_out["cy"]), alert_out["left"]], color=VERM, lw=1.1)
    ax.text((attrib["right"][0] + alert_out["left"][0]) / 2, alert_out["cy"] - 0.022,
            r"$A_0$ / confident", ha="center", va="top", fontsize=5.1, color=VERM, fontweight="bold")

    # Attribution -> Optional Triage ($A_1$ dashed)
    ortho_arrow(ax, [
        (attrib["right"][0], attrib["cy"] + 0.016),
        (0.678, attrib["cy"] + 0.016),
        (0.678, triage_out["cy"]),
        triage_out["left"],
    ], color=AMBER, lw=0.9, ls="--")
    ax.text(0.680, triage_out["cy"] + 0.014, r"$A_1$", ha="left", va="bottom",
            fontsize=5.0, color=AMBER, fontweight="bold")

    # ── Subtle horizontal divider separating Panel (a) and (b) ──
    ax.plot([0.024, 0.976], [0.438, 0.438], color=RULE, lw=0.85, zorder=1)

    # ── Panel (b): Offline Anti-Leakage & Conformal Calibration ──
    ax.text(0.024, 0.398, "b", fontsize=10.5, fontweight="bold", color=INK, va="center")
    ax.text(0.044, 0.398, "Offline Anti-Leakage Split & Calibration Protocol", fontsize=8.3,
            fontweight="bold", color=INK, va="center")

    corpora = make_box(
        ax, 0.024, 0.068, 0.172, 0.285,
        "4 Public IoT Corpora",
        "Bot-IoT (477 benign)\nUNSW-NB15 (rand + off.)\nEdge-IIoTset\nCICIoT2023\n\n2.35M flows total\n2.05M unique vectors",
        ec=INK, fc=SLATE_BG, lw=1.0, title_size=6.7, body_size=5.35, title_y=0.312,
    )

    split_box = make_box(
        ax, 0.228, 0.068, 0.278, 0.285,
        "Group-Hashed Anti-Leakage Split",
        None,
        ec=INK, fc="#FFFFFF", lw=1.0, title_y=0.320,
    )
    # Remove default centered text and lay out structured split diagram inside
    ax.texts[-1].remove()
    ax.text(split_box["cx"], 0.324, "Group-Hashed Anti-Leakage Split",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=INK, zorder=5)
    ax.text(split_box["cx"], 0.292, "Duplicate vectors hashed into single folds",
            ha="center", va="center", fontsize=5.2, color=MUTED, zorder=5)

    # Quarantined 10% Dev (double-bordered)
    make_box(
        ax, split_box["x"] + 0.014, 0.214, split_box["w"] - 0.028, 0.056,
        "10% Quarantined Dev (Optuna HPO)",
        None, ec=VERM, fc=VERM_BG, lw=0.95, radius=0.008, title_size=5.0,
        title_color=VERM, double=True,
    )

    ax.text(split_box["cx"], 0.184, "Remaining 90% Pool  (scaled 100%)",
            ha="center", va="center", fontsize=5.0, fontweight="bold", color=INK, zorder=5)

    # Proportional 60 / 20 / 20 stacked bar
    bx, bw, by, bh = split_box["x"] + 0.014, split_box["w"] - 0.028, 0.118, 0.048
    w60, w20 = bw * 0.60, bw * 0.20
    ax.add_patch(Rectangle((bx, by), w60, bh, fc=BLUE_BG, ec=BLUE, lw=0.9, zorder=4))
    ax.add_patch(Rectangle((bx + w60, by), w20, bh, fc=TEAL_BG, ec=TEAL, lw=0.9, zorder=4))
    ax.add_patch(Rectangle((bx + w60 + w20, by), w20, bh, fc=SLATE_BG, ec=INK, lw=0.9, zorder=4))
    ax.text(bx + w60 / 2, by + bh / 2, "60% Train", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color=BLUE, zorder=5)
    ax.text(bx + w60 + w20 / 2, by + bh / 2, "20% Cal", ha="center", va="center",
            fontsize=4.25, fontweight="bold", color=TEAL, zorder=5)
    ax.text(bx + w60 + w20 + w20 / 2, by + bh / 2, "20% Test", ha="center", va="center",
            fontsize=4.15, fontweight="bold", color=INK, zorder=5)

    ax.text(split_box["cx"], 0.090,
            "2×5 grouped CV (J=10) · UNSW-off. = expl.",
            ha="center", va="center", fontsize=4.5, color=MUTED, zorder=5)

    train_box = make_box(
        ax, 0.538, 0.068, 0.208, 0.285,
        "Model Training (60%)",
        "LightGBM · XGBoost\nRandomForest · MLP\nSMOTE-LGBM · BRF\n\nClass-Balanced Weights W:\n{cb, cb_pow, balanced, none}",
        ec=BLUE, fc=BLUE_BG, lw=1.05, title_size=6.7, body_size=5.35, title_y=0.312,
    )

    cal_box = make_box(
        ax, 0.778, 0.068, 0.198, 0.285,
        "Conformal Calibration (20%)",
        r"Benign pool $\mathcal{D}_{\mathrm{cal}}^0$ ($n_{\mathrm{cal,0}}$ flows)" + "\n" +
        r"$k = \lceil (n_{\mathrm{cal,0}}+1)(1-\alpha) \rceil$" + "\n" +
        r"$\hat{q} = S_{(k)}$  ($\mathbb{E}[\mathrm{FPR}] \leq \alpha$)" + "\n\n" +
        r"Optional $A_1$ thresholds $\boldsymbol{\tau}$" + "\n" +
        r"Feasible iff $n_{\mathrm{cal,0}} \geq \lceil 1/\alpha - 1 \rceil$",
        ec=TEAL, fc=TEAL_BG, lw=1.05, title_size=5.75, body_size=5.0, title_y=0.312,
    )

    # Panel (b) horizontal flow arrows
    arrow(ax, corpora["right"], split_box["left"], color=INK, lw=1.05)
    arrow(ax, split_box["right"], train_box["left"], color=INK, lw=1.05)
    arrow(ax, train_box["right"], cal_box["left"], color=INK, lw=1.05)

    # Cross-panel handoff arrows (offline -> online) routed cleanly with zero crossings
    # 1. Trained model f_W (solid BLUE from Model Training top -> Backbone bottom)
    ortho_arrow(ax, [
        (train_box["cx"], train_box["top"][1]),
        (train_box["cx"], 0.464),
        (backbone["cx"], 0.464),
        backbone["bottom"],
    ], color=BLUE, lw=1.05, ls="-", zorder=3.5)
    ax.text((train_box["cx"] + backbone["cx"]) / 2, 0.468,
            r"Trained model $f_{\mathbf{W}}$", ha="center", va="bottom",
            fontsize=5.5, fontweight="bold", color=BLUE,
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="none"), zorder=4)

    # 2. Thresholds (q_hat, tau) (dashed TEAL from Calibration top -> Gate left-lower port)
    ortho_arrow(ax, [
        (cal_box["cx"], cal_box["top"][1]),
        (cal_box["cx"], 0.483),
        (0.398, 0.483),
        (0.398, 0.690),
        (gate["x"], 0.690),
    ], color=TEAL, lw=1.0, ls="--", zorder=3.5)
    ax.text(0.800, 0.486, r"Thresholds $(\hat{q}, \boldsymbol{\tau})$",
            ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.15", fc="#FFFFFF", ec="none"), zorder=4)

    # Footer credit / convention line (Iris illustrate-science best practice)
    ax.text(0.024, 0.022,
            "Schematic architecture (not to scale). Solid arrows: online flow & model handoff; "
            "dashed teal: offline calibration thresholds; double border: quarantined dev split.",
            fontsize=4.9, color=MUTED, va="center", ha="left")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = OUT_DIR / "fig1_iris_prototype.svg"
    pdf_path = OUT_DIR / "fig1_iris_prototype.pdf"
    png_path = OUT_DIR / "fig1_iris_prototype.png"
    gray_path = OUT_DIR / "fig1_iris_prototype_gray.png"

    fig.savefig(svg_path, format="svg")
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)

    # Generate monochrome print proof as prescribed by illustrate-science
    Image.open(png_path).convert("L").save(gray_path)
    print(f"Saved:\n  {svg_path}\n  {pdf_path}\n  {png_path}\n  {gray_path}")


if __name__ == "__main__":
    main()
