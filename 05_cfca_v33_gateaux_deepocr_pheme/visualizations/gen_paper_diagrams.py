import os
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#F8FAFC", ec="#334155", title_color="#0F172A", sub_color="#334155", fontsize=9.5, subsize=8.0, lw=1.3, bold=True):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.014",
                         facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold" if bold else "normal", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=subsize, color=sub_color, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold" if bold else "normal", color=title_color, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.4, style="-|>", rad=0.0, ls="-"):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          connectionstyle=f"arc3,rad={rad}",
                          arrowstyle=style, mutation_scale=12,
                          linewidth=lw, linestyle=ls, color=color, zorder=2)
    ax.add_patch(arr)


def make_architecture():
    fig, ax = plt.subplots(figsize=(15, 9.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.968, "CFCA-I V3.3 Architecture (GateAuxVis + DeepOCR + Decoupled LoRA-KD)",
            ha="center", va="center", fontsize=15.0, fontweight="bold", color="#0F172A")
    ax.text(0.5, 0.935, "Claim-Focused Fine-Grained Alignment, Sigmoid Aux-Vision Gating, Deep Post-vs-OCR Inconsistency & LoRA Distillation",
            ha="center", va="center", fontsize=9.8, color="#475569")

    for y0, h0, lbl, bg in [
        (0.765, 0.142, "1. MULTIMODAL INPUTS & ZERO-LEAKAGE FEATURE CACHE", "#EFF6FF"),
        (0.545, 0.195, "2. BACKBONE ENCODERS, SIGMOID AUX-VISION GATING & DUAL STREAMS", "#F8FAFC"),
        (0.275, 0.245, "3. FINE-GRAINED ALIGNMENT, DEEP OCR INCONSISTENCY & BOUNDED DCL", "#F0FDF4"),
        (0.030, 0.220, "4. UNCERTAINTY-GATED FUSION, KL DISTILLATION & OUTPUT HEADS", "#FEFCE8"),
    ]:
        p = FancyBboxPatch((0.02, y0), 0.96, h0, boxstyle="round,pad=0.005,rounding_size=0.012",
                           facecolor=bg, edgecolor="#CBD5E1", linewidth=1.0, zorder=1)
        ax.add_patch(p)
        ax.text(0.032, y0 + h0 - 0.013, lbl, ha="left", va="center", fontsize=8.3, fontweight="bold", color="#334155", zorder=5)

    draw_box(ax, 0.04, 0.78, 0.21, 0.088, "Social Post Text", "CN-CLIP L=160 | RoBERTa L=160", fc="#DBEAFE", ec="#2563EB", subsize=7.3)
    draw_box(ax, 0.28, 0.78, 0.22, 0.088, "Post Images (<=9 / post)", "Fixed LND ViT-H/14 + Swin + ViT", fc="#DBEAFE", ec="#2563EB", subsize=7.3)
    draw_box(ax, 0.53, 0.78, 0.22, 0.088, "In-Image OCR Extraction", "RapidOCR (Weibo 85% / PHEME 27%)", fc="#E0F2FE", ec="#0284C7", subsize=7.3)
    draw_box(ax, 0.78, 0.78, 0.18, 0.088, "Protocol / Split Control", "Tier 1: 0 Meta | Tier 2: +2D Hour", fc="#F1F5F9", ec="#64748B", subsize=7.3)

    draw_box(ax, 0.04, 0.562, 0.21, 0.132, "CN-CLIP / CLIP Text", "Tokens [L, d] + CLS [d]\n(Weibo 1024-d / PHEME 512-d)", fc="#FFFFFF", ec="#1D4ED8", subsize=7.6)
    draw_box(ax, 0.28, 0.562, 0.22, 0.132, "Gated Multi-Backbone Visual", "CLIP ViT Patches [49, d] + CLS\n+ Sigmoid-Gated Swin & ViT (g_0~0.15)", fc="#FFFFFF", ec="#1D4ED8", subsize=7.4)
    draw_box(ax, 0.53, 0.562, 0.22, 0.132, "Deep OCR Semantic Encoder", "OCR Tokens + CLS -> proj_ocr_c\n+ z_text Residual (ocr_z_scale)", fc="#FFFFFF", ec="#0284C7", subsize=7.5)
    draw_box(ax, 0.78, 0.562, 0.18, 0.132, "Rank-4 LoRA-RoBERTa", "Weibo: Decoupled LoRA (147k)\nPHEME: Joint RoBERTa Stream", fc="#FEF3C7", ec="#D97706", subsize=7.4)

    draw_arrow(ax, 0.145, 0.775, 0.145, 0.70, "#2563EB")
    draw_arrow(ax, 0.19, 0.775, 0.84, 0.70, "#D97706", rad=-0.06, ls="--")
    draw_arrow(ax, 0.39, 0.775, 0.39, 0.70, "#2563EB")
    draw_arrow(ax, 0.64, 0.775, 0.64, 0.70, "#0284C7")

    draw_box(ax, 0.04, 0.292, 0.28, 0.185, "CFCA-I Gated Cross-Attention",
             "4-Head Bidirectional (Text <-> Patches)\nClaim & Region Importance a_i, b_j\nWordDrop (p=0.1) + PatchMask (k=3)\n-> Attended Summaries (T_c, I_c)",
             fc="#DCFCE7", ec="#15803D", subsize=7.5)
    draw_box(ax, 0.345, 0.292, 0.22, 0.185, "Fine-Grained + Deep OCR Loss",
             "Dual-Max S_c + S_ocr + L_FG\nInconsistency Head L_inc (Text<->Img)\n+ L_inc_ocr (Post Claim<->OCR)",
             fc="#DCFCE7", ec="#15803D", subsize=7.5)
    draw_box(ax, 0.59, 0.292, 0.175, 0.185, "Bounded DCL Space",
             "z_text (+OCR res), z_image\nSupCon Loss (L_sample)\nModal Consistency (L_modal)\nLearnable Bounded tau",
             fc="#E0E7FF", ec="#4338CA", subsize=7.4)
    draw_box(ax, 0.785, 0.292, 0.175, 0.185, "Aux LoRA-Swin Stream",
             "RoBERTa Tok <-> Swin Patches\nDual-Max Alignment S_r\nDecoupled Head clf_rob\n(Curbs Event Overfit)",
             fc="#FEF3C7", ec="#B45309", subsize=7.5)

    draw_arrow(ax, 0.145, 0.557, 0.145, 0.483, "#15803D")
    draw_arrow(ax, 0.36, 0.557, 0.23, 0.483, "#15803D")
    draw_arrow(ax, 0.45, 0.557, 0.65, 0.483, "#4338CA")
    draw_arrow(ax, 0.64, 0.557, 0.48, 0.483, "#0284C7")
    draw_arrow(ax, 0.87, 0.557, 0.87, 0.483, "#B45309")
    draw_arrow(ax, 0.43, 0.557, 0.82, 0.483, "#B45309", ls=":")

    draw_box(ax, 0.04, 0.048, 0.26, 0.155, "CLIP+OCR+GatedAux (clf_clip)",
             "LayerNorm MLP on Global+Local+OCR\n[c_tc, T_c, c_ic, I_c, g*s_ic, g*v_ic, f_inc_ocr]\nDeep Supervision -> p_clip",
             fc="#FFFFFF", ec="#0F766E", subsize=7.3)
    draw_box(ax, 0.325, 0.048, 0.26, 0.155, "Joint Fusion Head (clf_joint)",
             "LayerNorm MLP + EMA (decay=0.995)\nFuses CFCA + OCR + Inconsistency\nCosine Warmup LR -> p_joint",
             fc="#FFFFFF", ec="#0F766E", subsize=7.4)
    draw_box(ax, 0.61, 0.048, 0.19, 0.155, "Uncertainty Gate + KD",
             "Mutual KL Distill (L_KD, T=2)\nEntropy Gate w_rob(H_clip, H_rob)\nBlends p_joint, p_clip, p_rob",
             fc="#FEF3C7", ec="#D97706", subsize=7.4)
    draw_box(ax, 0.82, 0.048, 0.14, 0.155, "Final Prediction",
             "Fake / Real\nWeibo Clean: 91.16%\nPHEME JointOCR: 88.35%",
             fc="#0F172A", ec="#0F172A", title_color="#FFFFFF", sub_color="#CBD5E1", subsize=7.3)

    draw_arrow(ax, 0.18, 0.287, 0.17, 0.208, "#0F766E")
    draw_arrow(ax, 0.45, 0.287, 0.24, 0.208, "#0F766E")
    draw_arrow(ax, 0.46, 0.287, 0.45, 0.208, "#0F766E")
    draw_arrow(ax, 0.67, 0.287, 0.49, 0.208, "#4338CA")
    draw_arrow(ax, 0.87, 0.287, 0.72, 0.208, "#B45309")
    draw_arrow(ax, 0.30, 0.125, 0.325, 0.125, "#475569")
    draw_arrow(ax, 0.585, 0.125, 0.61, 0.125, "#D97706")
    draw_arrow(ax, 0.80, 0.125, 0.82, 0.125, "#0F172A", lw=1.8)
    draw_arrow(ax, 0.965, 0.775, 0.955, 0.208, "#64748B", rad=-0.04, ls="--")

    fig.savefig(os.path.join(OUT_DIR, "architecture_cfca_v33.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig1():
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.9), dpi=300)

    ax = axes[0]
    models_t1 = [
        "M0a Clean\nMFND-DCL",
        "CFCA-I V3.2\n(Fixed)",
        "+ In-Image\nOCR",
        "V3.2 Best\nOCR+LoRA",
        "V3.3 GroupVal\n(Peak 91.83)",
        "V3.3 GateAux\n(Best Clean)",
        "V3.3 GateAux\n(5-Seed Ens.*)"
    ]
    means_t1 = [89.25, 89.83, 90.60, 90.93, 91.14, 91.16, 91.98]
    stds_t1 = [0.39, 0.60, 0.30, 0.27, 0.49, 0.30, 0.0]
    cols_t1 = ["#64748B", "#93C5FD", "#38BDF8", "#0284C7", "#0369A1", "#1D4ED8", "#0F172A"]
    x = np.arange(len(models_t1))
    ax.bar(x, means_t1, yerr=stds_t1, capsize=3.5, color=cols_t1, edgecolor="#1E293B", linewidth=0.9, width=0.62, zorder=3)
    ax.axhline(89.25, color="#64748B", ls="--", lw=1.0, zorder=2)
    ax.set_ylim(87.0, 93.4)
    ax.set_xticks(x)
    ax.set_xticklabels(models_t1, fontsize=7.8)
    ax.set_ylabel("Test Accuracy (%) — 5 Seeds", fontsize=10, fontweight="bold")
    ax.set_title("Tier 1: Strict Clean Multimodal (0 Meta, 0 Leak)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(axis="y", ls=":", alpha=0.5, zorder=1)
    for i, (m, s) in enumerate(zip(means_t1, stds_t1)):
        lbl = f"{m:.2f}%" if s == 0 else f"{m:.2f}%\n(±{s:.2f})"
        ax.text(i, m + s + 0.14, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold" if i >= 5 else "normal", color="#0F172A")
    ax.annotate("+1.91% vs M0a\n(4/5 Holm sig, p=2e-4)", xy=(5, 91.65), xytext=(2.2, 92.68),
                arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.2, connectionstyle="arc3,rad=-0.18"), fontsize=8.2, fontweight="bold", color="#1D4ED8",
                bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#93C5FD"))

    ax = axes[1]
    models_t2 = [
        "Qian et al.\n(Paper*)",
        "M0 Repro.\n(Val Split)",
        "V3.2 Clean\n+ Meta",
        "V3.2 + OCR\n+ Meta",
        "V3.2 LoRA\n+ Meta",
        "V3.3 Meta\n(Ours Best)",
        "V3.2 Meta\n(5-Seed Ens.*)"
    ]
    means_t2 = [95.50, 95.97, 96.13, 96.27, 96.56, 96.69, 96.99]
    stds_t2 = [0.0, 0.37, 0.54, 0.47, 0.15, 0.19, 0.0]
    cols_t2 = ["#DC2626", "#94A3B8", "#6EE7B7", "#34D399", "#10B981", "#047857", "#064E3B"]
    x2 = np.arange(len(models_t2))
    ax.bar(x2, means_t2, yerr=stds_t2, capsize=3.5, color=cols_t2, edgecolor="#1E293B", linewidth=0.9, width=0.62, zorder=3)
    ax.axhline(95.50, color="#DC2626", ls="--", lw=1.1, zorder=2)
    ax.set_ylim(94.2, 97.9)
    ax.set_xticks(x2)
    ax.set_xticklabels(models_t2, fontsize=7.8)
    ax.set_ylabel("Test Accuracy (%) — 5 Seeds", fontsize=10, fontweight="bold")
    ax.set_title("Tier 2: Base Paper +2D Hour Protocol (Zero Test Leak)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(axis="y", ls=":", alpha=0.5, zorder=1)
    for i, (m, s) in enumerate(zip(means_t2, stds_t2)):
        lbl = f"{m:.2f}%" if s == 0 else f"{m:.2f}%\n(±{s:.2f})"
        ax.text(i, m + s + 0.09, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold" if i >= 5 else "normal", color="#0F172A")
    ax.annotate("+1.19% vs Paper\n+0.72% vs M0 (boot p=0.041)", xy=(5, 97.02), xytext=(1.5, 97.36),
                arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2, connectionstyle="arc3,rad=-0.16"), fontsize=8.2, fontweight="bold", color="#047857",
                bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#6EE7B7"))

    fig.suptitle("Weibo Multimodal Benchmark: Two-Tier Honest Comparison vs. Base Paper (MFND-DCL)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.text(0.5, -0.02, "*Base Paper (Qian et al., 2026) evaluated single seed 129 with test-set early stopping. 5-Seed Ensembles reported separately from single-model Mean ± Std (ddof=1).",
             ha="center", fontsize=8.2, color="#475569")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_weibo_two_tier_comparison.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=300)

    ax = axes[0]
    labels_a = ["M0a Base", "V3.2 Fixed", "LoRA-KD", "OCR", "V3.2 Best", "V3.3 NoAux", "V3.3 DeepOCR", "V3.3 GroupVal", "V3.3 GateAux"]
    vals_a = [89.25, 89.83, 90.26, 90.60, 90.93, 90.80, 90.98, 91.14, 91.16]
    errs_a = [0.39, 0.60, 0.42, 0.30, 0.27, 0.13, 0.28, 0.49, 0.30]
    cols_a = ["#94A3B8", "#93C5FD", "#60A5FA", "#38BDF8", "#0EA5E9", "#64748B", "#0284C7", "#0369A1", "#1D4ED8"]
    y_pos = np.arange(len(labels_a))
    ax.barh(y_pos, vals_a, xerr=errs_a, capsize=3.0, color=cols_a, edgecolor="#1E293B", height=0.64, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=8.2)
    ax.set_xlim(87.5, 92.85)
    ax.set_xlabel("Weibo Clean Test Acc (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(A) V3.2 -> V3.3 Component Ablations", fontsize=11, fontweight="bold")
    ax.grid(axis="x", ls=":", alpha=0.5, zorder=1)
    for i, (v, e) in enumerate(zip(vals_a, errs_a)):
        ax.text(v + e + 0.08, i, f"{v:.2f}±{e:.2f}%", va="center", fontsize=7.6, fontweight="bold" if i >= 7 else "normal")

    ax = axes[1]
    lbl_b = ["M0a\nBase", "V3.2\nFixed", "V3.2\nBest", "V3.3\nGateAux", "V3.3\nDeepOCR"]
    disj = [87.75, 88.51, 89.91, 90.07, 90.10]
    ovlp = [91.85, 92.12, 92.69, 93.05, 92.50]
    xb = np.arange(len(lbl_b))
    w = 0.36
    ax.bar(xb - w/2, disj, width=w, color="#1D4ED8", edgecolor="#1E293B", label="Strict Disjoint (N=1,265)", zorder=3)
    ax.bar(xb + w/2, ovlp, width=w, color="#CBD5E1", edgecolor="#1E293B", label="Near-Duplicate (N=731)", zorder=3)
    ax.set_ylim(85.5, 95.3)
    ax.set_xticks(xb)
    ax.set_xticklabels(lbl_b, fontsize=8.3)
    ax.set_ylabel("Accuracy (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(B) Event-Disjoint Generalization", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(axis="y", ls=":", alpha=0.5, zorder=1)
    for i, (dv, ov) in enumerate(zip(disj, ovlp)):
        ax.text(i - w/2, dv + 0.14, f"{dv:.2f}", ha="center", fontsize=7.4, fontweight="bold", color="#1D4ED8")
        ax.text(i + w/2, ov + 0.14, f"{ov:.2f}", ha="center", fontsize=7.4, color="#475569")
    ax.annotate("+2.36% on\nunseen events", xy=(4 - w/2, 90.45), xytext=(1.55, 93.9),
                arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.1, connectionstyle="arc3,rad=-0.18"), fontsize=8.0, fontweight="bold", color="#1D4ED8",
                bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#93C5FD"))

    ax = axes[2]
    metrics_p = ["Accuracy (%)", "Fake F1 (%)", "Macro F1 (%)"]
    base_p = [85.63, 79.83, 84.34]
    base_e = [0.62, 0.59, 0.57]
    v32_p = [88.04, 81.85, 86.46]
    v32_e = [0.26, 0.37, 0.28]
    v33_p = [88.35, 82.28, 86.80]
    v33_e = [0.37, 0.49, 0.39]
    xp = np.arange(len(metrics_p))
    w3 = 0.26
    ax.bar(xp - w3, base_p, yerr=base_e, capsize=3.0, width=w3, color="#94A3B8", edgecolor="#1E293B", label="MFND-DCL Clean", zorder=3)
    ax.bar(xp, v32_p, yerr=v32_e, capsize=3.0, width=w3, color="#14B8A6", edgecolor="#1E293B", label="PHEME_Unified", zorder=3)
    ax.bar(xp + w3, v33_p, yerr=v33_e, capsize=3.0, width=w3, color="#0F766E", edgecolor="#1E293B", label="PHEME_V33_JointOCR", zorder=3)
    ax.set_ylim(76.0, 91.5)
    ax.set_xticks(xp)
    ax.set_xticklabels(metrics_p, fontsize=8.8)
    ax.set_ylabel("Score (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(C) PHEME Zero-Overlap (N=1,112)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax.grid(axis="y", ls=":", alpha=0.5, zorder=1)
    for i, (bv, be, ov, oe) in enumerate(zip(base_p, base_e, v33_p, v33_e)):
        ax.text(i - w3, bv + be + 0.2, f"{bv:.1f}", ha="center", fontsize=7.2, color="#334155")
        ax.text(i + w3, ov + oe + 0.2, f"{ov:.2f}\n(+{ov-bv:.2f})", ha="center", fontsize=7.3, fontweight="bold", color="#0F766E")

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_ablation_and_pheme.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=300)
    seeds = [42, 123, 129, 2024, 3407]
    xs = np.arange(len(seeds))

    ax = axes[0]
    s_m0a = [89.33, 89.58, 89.63, 88.98, 88.73]
    s_v32 = [91.13, 91.13, 90.48, 90.88, 91.03]
    s_gv  = [91.83, 90.88, 91.43, 90.98, 90.58]
    s_ga  = [91.43, 91.48, 90.78, 90.98, 91.13]
    ax.plot(xs, s_m0a, "o--", color="#64748B", lw=1.6, label="M0a Base (89.25±0.39)")
    ax.plot(xs, s_v32, "s--", color="#0284C7", lw=1.6, label="V3.2 Best (90.93±0.27)")
    ax.plot(xs, s_gv,  "^-",  color="#7C3AED", lw=1.7, label="V3.3 GroupVal (91.14±0.49)")
    ax.plot(xs, s_ga,  "D-",  color="#0F172A", lw=2.2, label="V3.3 GateAux (91.16±0.30)")
    ax.set_xticks(xs); ax.set_xticklabels(seeds)
    ax.set_ylim(88.2, 92.3)
    ax.set_xlabel("Random Seed", fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)", fontweight="bold")
    ax.set_title("Weibo Tier 1 Clean Stability\n(GateAux beats V3.2 on 5/5 seeds)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.4, loc="lower left")
    ax.grid(ls=":", alpha=0.5)

    ax = axes[1]
    s_m0 = [95.59, 95.54, 96.24, 96.29, 96.19]
    s_v32m = [96.79, 96.44, 96.49, 96.44, 96.64]
    s_v33m = [96.84, 96.54, 96.49, 96.94, 96.64]
    ax.axhline(95.50, color="#DC2626", ls=":", lw=1.4, label="Base Paper (95.50, s129)")
    ax.plot(xs, s_m0, "o--", color="#64748B", lw=1.6, label="M0 +Meta (95.97±0.37)")
    ax.plot(xs, s_v32m, "s--", color="#10B981", lw=1.6, label="V3.2+Meta (96.56±0.15)")
    ax.plot(xs, s_v33m, "D-", color="#065F46", lw=2.2, label="V3.3+Meta (96.69±0.19)")
    ax.set_xticks(xs); ax.set_xticklabels(seeds)
    ax.set_ylim(95.1, 97.3)
    ax.set_xlabel("Random Seed", fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)", fontweight="bold")
    ax.set_title("Weibo Tier 2 +Meta Stability\n(boot p=0.041 < 0.05 vs M0)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(ls=":", alpha=0.5)

    ax = axes[2]
    s_pb = [85.61, 85.88, 85.25, 86.51, 84.89]
    s_pu = [88.13, 88.40, 87.95, 87.68, 88.04]
    s_pj = [88.31, 88.31, 88.76, 87.77, 88.58]
    ax.plot(xs, s_pb, "o--", color="#64748B", lw=1.7, label="MFND-DCL Clean (85.63±0.62)")
    ax.plot(xs, s_pu, "s--", color="#14B8A6", lw=1.7, label="PHEME_Unified (88.04±0.26)")
    ax.plot(xs, s_pj, "D-", color="#0F766E", lw=2.2, label="PHEME_V33_JointOCR (88.35±0.37)")
    ax.fill_between(xs, s_pb, s_pj, color="#CCFBF1", alpha=0.50)
    ax.set_xticks(xs); ax.set_xticklabels(seeds)
    ax.set_ylim(84.2, 89.4)
    ax.set_xlabel("Random Seed", fontweight="bold")
    ax.set_ylabel("Test Accuracy (%)", fontweight="bold")
    ax.set_title("PHEME Zero-Overlap Stability\n(Holm sig: 4/5 seeds, boot p=8.0e-4)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.3, loc="lower left")
    ax.grid(ls=":", alpha=0.5)

    fig.suptitle("5-Seed Reproducibility Across All Three Clean & +Meta Benchmarks (V3.3)", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_per_seed_stability.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig4():
    fig = plt.figure(figsize=(15.5, 8.2), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.9], hspace=0.40, wspace=0.28)

    cms = [
        ("Weibo Clean: M0a -> V3.3 GateAuxVis", np.array([[918.0, 78.0], [98.4, 901.6]]), "Baseline M0a Err: 214.6 -> Ours: 176.4 (-17.8%)", "Blues"),
        ("Weibo +Meta: M0 -> V3.3 +Meta", np.array([[953.4, 42.6], [23.4, 976.6]]), "Baseline M0 Err: 80.4 -> Ours: 66.0 (-17.9%)", "Greens"),
        ("PHEME 0-Overlap: Base -> V3.3 JointOCR", np.array([[681.6, 65.4], [64.2, 300.8]]), "Baseline Err: 159.8 -> Ours: 129.6 (-18.9%)", "PuBuGn"),
    ]

    for idx, (title, cm, sub, cmap) in enumerate(cms):
        ax = fig.add_subplot(gs[0, idx])
        tot = cm.sum()
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=cm.max() * 1.15)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred Real", "Pred Fake"], fontsize=9, fontweight="bold")
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True Real", "True Fake"], fontsize=9, fontweight="bold")
        ax.set_title(f"{title}\n{sub}", fontsize=9.8, fontweight="bold", pad=8)
        for r in range(2):
            for c in range(2):
                val = cm[r, c]
                pct = val * 100.0 / tot
                txt_col = "white" if val > cm.max() * 0.55 else "#0F172A"
                ax.text(c, r, f"{val:.1f}\n({pct:.1f}%)", ha="center", va="center", fontsize=10, fontweight="bold", color=txt_col)

    ax_b = fig.add_subplot(gs[1, :])
    cats = ["Weibo Clean (N=1,996)", "Weibo +Meta (N=1,996)", "PHEME Zero-Overlap (N=1,112)"]
    base_err = [214.6, 80.4, 159.8]
    ours_err = [176.4, 66.0, 129.6]
    xb = np.arange(len(cats))
    w = 0.30
    ax_b.bar(xb - w/2, base_err, width=w, color="#94A3B8", edgecolor="#1E293B", label="MFND-DCL Baseline (Mean 5-Seed Errors)", zorder=3)
    ax_b.bar(xb + w/2, ours_err, width=w, color="#1D4ED8", edgecolor="#1E293B", label="Proposed CFCA-I V3.3 Model (Mean 5-Seed Errors)", zorder=3)
    ax_b.set_ylim(0, 265)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cats, fontsize=10.5, fontweight="bold")
    ax_b.set_ylabel("Mean Misclassified Test Posts", fontsize=10, fontweight="bold")
    ax_b.set_title("5-Seed Mean Test Errors & Relative Error Reduction vs. MFND-DCL Baseline", fontsize=11.5, fontweight="bold")
    ax_b.legend(loc="upper right", fontsize=9.5)
    ax_b.grid(axis="y", ls=":", alpha=0.5, zorder=1)
    for i, (be, oe) in enumerate(zip(base_err, ours_err)):
        rel = (oe - be) * 100.0 / be
        ax_b.text(i - w/2, be + 5, f"{be:.1f}", ha="center", fontsize=9.5, color="#334155", fontweight="bold")
        ax_b.text(i + w/2, oe + 5, f"{oe:.1f} ({rel:.1f}%)", ha="center", fontsize=9.5, color="#1D4ED8", fontweight="bold")

    fig.suptitle("Verified 5-Seed Mean Confusion Matrices & Error Reduction Across All Benchmarks (V3.3)", fontsize=13.5, fontweight="bold", y=0.98)
    fig.savefig(os.path.join(OUT_DIR, "fig4_confusion_matrices_and_error_reduction.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_architecture()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 5 DIAGRAMS GENERATED CLEANLY!")
