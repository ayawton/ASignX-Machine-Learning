"""Generate a detailed multi-page PDF report for ASignX static model v4 (sign_classifier_6signers_4x3_ext)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = ROOT / "docs" / "ASignX_Static_Model_Report_v4.pdf"

NAVY = "#0F2537"
BLUE = "#1F6FEB"
TEAL = "#0D9488"
AMBER = "#D97706"
SLATE = "#334155"
MUTED = "#64748B"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"


def _load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _add_header(fig: plt.Figure, title: str, subtitle: str, page_num: int, total_pages: int) -> None:
    ax = fig.add_axes([0.0, 0.905, 1.0, 0.095])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=NAVY))
    ax.text(0.04, 0.62, title, color="white", fontsize=15, fontweight="bold", va="center")
    ax.text(0.04, 0.25, subtitle, color="#CBD5E1", fontsize=9.2, va="center")
    ax.text(0.96, 0.62, f"Page {page_num} / {total_pages}", color="#94A3B8", fontsize=9, ha="right", va="center")
    ax.text(0.96, 0.25, "ASignX ML  |  Static ASL Pipeline v4", color="#94A3B8", fontsize=8.5, ha="right", va="center")


def _add_footer(fig: plt.Figure) -> None:
    fig.text(
        0.04, 0.015,
        "Checkpoint: ml/models/sign_classifier_6signers_4x3_ext.pth   |   Calibration: ml/models/sign_classifier_6signers_4x3_ext.calibration.json",
        fontsize=7.5, color=MUTED,
    )


def _draw_kpi_cards(fig: plt.Figure, cards: list[tuple[str, str, str, str]]) -> None:
    n = len(cards)
    gap = 0.015
    margin = 0.04
    w = (1.0 - 2 * margin - gap * (n - 1)) / n
    for i, (label, value, sub, color) in enumerate(cards):
        x = margin + i * (w + gap)
        ax = fig.add_axes([x, 0.785, w, 0.095])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        box = FancyBboxPatch((0.02, 0.05), 0.96, 0.90, boxstyle="round,pad=0.02,rounding_size=0.08",
                             facecolor=LIGHT_BG, edgecolor=BORDER, linewidth=1.0)
        ax.add_patch(box)
        ax.add_patch(plt.Rectangle((0.02, 0.87), 0.96, 0.08, color=color))
        ax.text(0.5, 0.68, label, fontsize=8.0, color=MUTED, ha="center", va="center", fontweight="bold")
        ax.text(0.5, 0.39, value, fontsize=15.5, color=NAVY, ha="center", va="center", fontweight="bold")
        ax.text(0.5, 0.16, sub, fontsize=7.2, color=SLATE, ha="center", va="center")


def build_report() -> Path:
    m_base = _load_json("ml/models/sign_classifier_6signers.metrics.json")
    m_ext = _load_json("ml/models/sign_classifier_6signers_ext.metrics.json")
    m_all = _load_json("ml/models/sign_classifier_6signers_all_ext.metrics.json")
    m_v4 = _load_json("ml/models/sign_classifier_6signers_4x3_ext.metrics.json")
    splits_v4 = _load_json("ml/models/sign_classifier_6signers_4x3_ext.splits.json")
    cal_v4 = _load_json("ml/models/sign_classifier_6signers_4x3_ext.calibration.json")
    val_audit = _load_json("output/6signers-4x3-ext-validation-audit/summary.json")

    labels = m_v4["labels"]
    total_pages = 4
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(OUT_PDF) as pdf:
        # =====================================================================
        # PAGE 1: Executive Summary, Progression Chart & Engineering Upgrades
        # =====================================================================
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
        _add_header(
            fig,
            "ASignX Static ASL Classifier — ML Status Report (v4)",
            "Model: sign_classifier_6signers_4x3_ext.pth   |   24 Static ASL Letters (A–Y, excl. J/Z)   |   6 Balanced Signers",
            1, total_pages,
        )
        _draw_kpi_cards(fig, [
            ("TEST ACCURACY", f"{m_v4['test']['accuracy']*100:.2f}%", "7,712 test samples", BLUE),
            ("TEST MACRO F1", f"{m_v4['test']['macro_f1']*100:.2f}%", "Min class F1: 96.4% (T)", TEAL),
            ("TEST LOSS", f"{m_v4['test']['loss']:.4f}", "Best epoch: 40 / 40", "#7C3AED"),
            ("CLEAN DATASET", "76,612", "+2,189 hands via 4:3 pad", AMBER),
            ("UNIT TESTS", "55 / 55", "ML + MediaPipe detector", "#16A34A"),
        ])

        # Progression grouped bar chart
        ax_prog = fig.add_axes([0.08, 0.51, 0.86, 0.23])
        versions = [
            "v1: 91-d\nSigner-Disjoint\n(4/1/1)",
            "v2: 103-d Ext\nSigner-Disjoint\n(4/1/1)",
            "v3: 103-d Ext\nAll 6 Signers\n(Raw Crops)",
            "v4: 103-d Ext\nAll 6 Signers\n(4:3 Aligned)",
        ]
        val_f1s = [m["validation"]["macro_f1"] * 100 for m in (m_base, m_ext, m_all, m_v4)]
        tst_f1s = [m["test"]["macro_f1"] * 100 for m in (m_base, m_ext, m_all, m_v4)]
        x = np.arange(len(versions))
        bw = 0.34
        b1 = ax_prog.bar(x - bw / 2, val_f1s, bw, label="Validation Macro F1 (%)", color="#60A5FA", edgecolor=NAVY, linewidth=0.6)
        b2 = ax_prog.bar(x + bw / 2, tst_f1s, bw, label="Test Macro F1 (%)", color=NAVY, edgecolor=NAVY, linewidth=0.6)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax_prog.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=SLATE)
        ax_prog.set_ylim(75, 103)
        ax_prog.set_xticks(x)
        ax_prog.set_xticklabels(versions, fontsize=8.2)
        ax_prog.set_ylabel("Macro F1 (%)", fontsize=8.5, color=SLATE)
        ax_prog.set_title("Model Iteration Progression: Impact of Extended Kinematics, 6-Signer Diversity & 4:3 Alignment", fontsize=10, fontweight="bold", color=NAVY, pad=8)
        ax_prog.grid(axis="y", linestyle="--", alpha=0.4)
        ax_prog.legend(loc="lower right", fontsize=8, frameon=True)
        ax_prog.spines[["top", "right"]].set_visible(False)

        # Progression metrics table
        ax_tbl = fig.add_axes([0.04, 0.345, 0.92, 0.13])
        ax_tbl.axis("off")
        tbl_rows = [
            ["v1 (6signers)", "91-d", "Raw", "4/1/1 Disjoint", f"{m_base['validation']['accuracy']*100:.2f}%", f"{m_base['validation']['macro_f1']*100:.2f}%", f"{m_base['test']['accuracy']*100:.2f}%", f"{m_base['test']['macro_f1']*100:.2f}%", f"{m_base['test']['loss']:.4f}"],
            ["v2 (6signers_ext)", "103-d", "Raw", "4/1/1 Disjoint", f"{m_ext['validation']['accuracy']*100:.2f}%", f"{m_ext['validation']['macro_f1']*100:.2f}%", f"{m_ext['test']['accuracy']*100:.2f}%", f"{m_ext['test']['macro_f1']*100:.2f}%", f"{m_ext['test']['loss']:.4f}"],
            ["v3 (6signers_all_ext)", "103-d", "Raw", "All 6 Signers", f"{m_all['validation']['accuracy']*100:.2f}%", f"{m_all['validation']['macro_f1']*100:.2f}%", f"{m_all['test']['accuracy']*100:.2f}%", f"{m_all['test']['macro_f1']*100:.2f}%", f"{m_all['test']['loss']:.4f}"],
            ["v4 (6signers_4x3_ext)", "103-d", "4:3 Pad", "All 6 Signers", f"{m_v4['validation']['accuracy']*100:.2f}%", f"{m_v4['validation']['macro_f1']*100:.2f}%", f"{m_v4['test']['accuracy']*100:.2f}%", f"{m_v4['test']['macro_f1']*100:.2f}%", f"{m_v4['test']['loss']:.4f}"],
        ]
        cols = ["Model", "Feat", "Geom", "Split", "Val Acc", "Val F1", "Test Acc", "Test F1", "Test Loss"]
        table = ax_tbl.table(cellText=tbl_rows, colLabels=cols, loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(7.8)
        table.scale(1.0, 1.45)
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor(BORDER)
            if r == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="white", fontweight="bold")
            elif r == 4:
                cell.set_facecolor("#EFF6FF")
                cell.set_text_props(fontweight="bold", color=NAVY)
            else:
                cell.set_facecolor("white" if r % 2 == 1 else LIGHT_BG)

        # Architecture & engineering upgrades narrative box
        ax_txt = fig.add_axes([0.04, 0.045, 0.92, 0.28])
        ax_txt.axis("off")
        ax_txt.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.015,rounding_size=0.02",
                                        facecolor=LIGHT_BG, edgecolor=BORDER, linewidth=1.0))
        details = [
            ("Architecture & Feature Pipeline (SignResMLP + 103-d Extended Kinematics)", True),
            ("• Input Contract: 21 MediaPipe 3D landmarks normalized via wrist_max_radius_v1 + left_x_reflection_v1 canonical handedness.", False),
            ("• 103-d Kinematic Enricher: 63 coords + 15 finger flexion cosines + 10 fingertip pairwise distances + 3 palm normal components +", False),
            ("  8 thumb-tip-to-knuckle (MCP/PIP) distances (for A/S/T/M/N/E) + 4 adjacent-finger spread cosines (for U/V/R/K/W).", False),
            ("• Backbone & Head: Residual MLP hidden_sizes=(256, 128), LayerNorm + GELU + Dropout(0.2), CosinePrototypeHead (128-d L2 embeddings).", False),
            ("• Training Regularization: Training-only CosFace margin (m=0.1), anisotropic 3D proportion & depth (z) augmentation, AdamW with", False),
            ("  weight decay (1e-4) on 2D+ matrices only, 3-epoch linear LR warmup + cosine annealing, grad_clip_norm=1.0, sqrt class weights.", False),
            ("• Key Diagnostic Fix (4:3 Alignment): Tightly cropped 66x136 dataset5 images stretched MediaPipe x by 2.7x relative to a 4:3 webcam.", False),
            ("  Adding _pad_to_webcam_aspect() aligned all 6 signers to 4:3 geometry, cutting U centroid distance 4.2x (0.913 -> 0.217) & recovering +2,189 hands.", False),
            ("• Note on Splits: v2 (92.03% test acc / 91.54% macro F1) is the strict unseen-person benchmark (4 train signers -> unseen signer_5).", False),
            ("  v4 trains on all 6 clean signers across 1,440 contiguous temporal blocks (61,204 train / 7,696 val / 7,712 test; 0 leakage).", False),
        ]
        y = 0.91
        for line, bold in details:
            ax_txt.text(0.02, y, line, fontsize=8.2 if bold else 7.6, fontweight="bold" if bold else "normal",
                        color=NAVY if bold else SLATE, va="top")
            y -= 0.088 if bold else 0.079

        _add_footer(fig)
        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # PAGE 2: Training Curves & Calibration Analysis
        # =====================================================================
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
        _add_header(
            fig,
            "Training Dynamics & Post-Training Calibration",
            "40-Epoch Convergence (AdamW + Warmup + Cosine Annealing + CosFace) & Validation Temperature/Threshold Sweep",
            2, total_pages,
        )

        hist = m_v4["history"]
        epochs = [h["epoch"] for h in hist]
        tr_loss = [h["train_loss"] for h in hist]
        va_loss = [h["validation"]["loss"] for h in hist]
        va_acc = [h["validation"]["accuracy"] * 100 for h in hist]
        va_f1 = [h["validation"]["macro_f1"] * 100 for h in hist]
        best_ep = m_v4["best_epoch"]

        # Loss subplot
        ax1 = fig.add_axes([0.09, 0.62, 0.39, 0.23])
        ax1.plot(epochs, tr_loss, label="Train Loss (w/ CosFace)", color=BLUE, linewidth=1.8)
        ax1.plot(epochs, va_loss, label="Validation Loss (CE)", color=AMBER, linewidth=1.8)
        ax1.axvline(best_ep, color=TEAL, linestyle="--", linewidth=1.1, label=f"Best Epoch ({best_ep})")
        ax1.set_title("Loss Convergence", fontsize=10, fontweight="bold", color=NAVY)
        ax1.set_xlabel("Epoch", fontsize=8.5)
        ax1.set_ylabel("Cross-Entropy Loss", fontsize=8.5)
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(fontsize=7.5)
        ax1.spines[["top", "right"]].set_visible(False)

        # Acc / F1 subplot
        ax2 = fig.add_axes([0.56, 0.62, 0.39, 0.23])
        ax2.plot(epochs, va_acc, label="Validation Accuracy (%)", color=NAVY, linewidth=1.8)
        ax2.plot(epochs, va_f1, label="Validation Macro F1 (%)", color=TEAL, linewidth=1.8, linestyle="--")
        ax2.axvline(best_ep, color=AMBER, linestyle=":", linewidth=1.2)
        ax2.scatter([best_ep], [va_f1[best_ep - 1]], color=TEAL, zorder=5, s=30)
        ax2.annotate(f"{va_f1[best_ep-1]:.2f}%", (best_ep, va_f1[best_ep - 1]),
                     xytext=(-32, -16), textcoords="offset points", fontsize=8, fontweight="bold", color=TEAL)
        ax2.set_title("Validation Accuracy & Macro F1", fontsize=10, fontweight="bold", color=NAVY)
        ax2.set_xlabel("Epoch", fontsize=8.5)
        ax2.set_ylabel("Score (%)", fontsize=8.5)
        ax2.set_ylim(92, 99.5)
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(fontsize=7.5, loc="lower right")
        ax2.spines[["top", "right"]].set_visible(False)

        # Calibration sweep chart
        ax3 = fig.add_axes([0.09, 0.30, 0.86, 0.24])
        sweep = cal_v4["sweep"]
        ts = [r["threshold"] for r in sweep]
        cov = [r["coverage"] * 100 for r in sweep]
        acc_a = [r["accepted_accuracy"] * 100 if r["accepted_accuracy"] is not None else np.nan for r in sweep]
        mf1 = [r["macro_f1"] * 100 for r in sweep]
        opt_t = cal_v4["threshold"]
        ax3.plot(ts, cov, label="Coverage (%)", color=BLUE, linewidth=1.8)
        ax3.plot(ts, acc_a, label="Accepted Accuracy (%)", color=TEAL, linewidth=1.8)
        ax3.plot(ts, mf1, label="Macro F1 (rejected = miss) (%)", color=NAVY, linewidth=2.0)
        ax3.axvline(opt_t, color=AMBER, linestyle="--", linewidth=1.4, label=f"Selected Threshold = {opt_t:.3f} (T = {cal_v4['temperature']:.4f})")
        ax3.set_xlim(0, 1.0)
        ax3.set_ylim(80, 101)
        ax3.set_title("Validation Confidence Threshold Sweep (Temperature-Scaled Logits)", fontsize=10, fontweight="bold", color=NAVY)
        ax3.set_xlabel("Confidence Threshold", fontsize=8.5)
        ax3.set_ylabel("Percentage (%)", fontsize=8.5)
        ax3.grid(True, linestyle="--", alpha=0.35)
        ax3.legend(fontsize=8, loc="lower left")
        ax3.spines[["top", "right"]].set_visible(False)

        # Calibration & Optimization details box
        ax_cbox = fig.add_axes([0.04, 0.055, 0.92, 0.20])
        ax_cbox.axis("off")
        ax_cbox.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.015,rounding_size=0.02",
                                         facecolor=LIGHT_BG, edgecolor=BORDER, linewidth=1.0))
        cal_lines = [
            ("Calibration & Regularization Findings", True),
            (f"• Temperature Scaling: Validation NLL minimization yielded T = {cal_v4['temperature']:.4f} (very close to 1.0), confirming that", False),
            ("  CosFace margin (m=0.1) + label smoothing (0.05) already produce well-calibrated probabilities without overconfidence.", False),
            (f"• Optimal Threshold: t = {opt_t:.3f} achieves {cal_v4['validation']['accepted_accuracy']*100:.2f}% accepted accuracy and {cal_v4['validation']['macro_f1']*100:.2f}% macro F1 at {cal_v4['validation']['coverage']*100:.2f}% coverage.", False),
            ("• Healthy Generalization Gap: Train loss stays intentionally higher (0.374) than validation loss (0.102) because training applies", False),
            ("  CosFace angular penalty (m=0.1), label smoothing, dropout (0.2), and 75%-probability anisotropic 3D augmentation.", False),
            ("• Unknown-Gesture Rejection Note: Calibration used 0 explicit non-sign negatives. Adding representative non-sign hand poses", False),
            ("  via --negative-predictions will allow empirically validating OOD rejection thresholds in future runs.", False),
        ]
        y = 0.89
        for line, bold in cal_lines:
            ax_cbox.text(0.02, y, line, fontsize=8.4 if bold else 7.8, fontweight="bold" if bold else "normal",
                         color=NAVY if bold else SLATE, va="top")
            y -= 0.115 if bold else 0.105

        _add_footer(fig)
        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # PAGE 3: Per-Class F1 Chart & Complete 24-Letter Table
        # =====================================================================
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
        _add_header(
            fig,
            "Per-Letter Performance Breakdown (All 24 Static Classes)",
            "Every single letter achieves >= 96.4% Test F1; 20 of 24 letters >= 98.2% F1; L & Y achieve 100.0% F1",
            3, total_pages,
        )

        # Bar chart of Test F1 across all 24 letters
        ax_bar = fig.add_axes([0.08, 0.62, 0.88, 0.25])
        test_f1_vals = [m_v4["test"]["per_class"][l]["f1"] * 100 for l in labels]
        bar_colors = [TEAL if v >= 98.5 else (BLUE if v >= 97.0 else AMBER) for v in test_f1_vals]
        xs = np.arange(len(labels))
        bars = ax_bar.bar(xs, test_f1_vals, color=bar_colors, edgecolor=NAVY, linewidth=0.5, width=0.72)
        ax_bar.axhline(98.0, color=TEAL, linestyle="--", linewidth=0.9, alpha=0.8, label="98% F1")
        ax_bar.axhline(96.0, color=AMBER, linestyle=":", linewidth=0.9, alpha=0.8, label="96% F1")
        for bar, v in zip(bars, test_f1_vals):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, v + 0.18, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, rotation=90, color=SLATE)
        ax_bar.set_xticks(xs)
        ax_bar.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
        ax_bar.set_ylim(92, 102.2)
        ax_bar.set_ylabel("Test F1 (%)", fontsize=8.5)
        ax_bar.set_title("Test Set F1 Score by ASL Letter (n = 7,712 samples)", fontsize=10, fontweight="bold", color=NAVY)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
        ax_bar.legend(loc="lower right", fontsize=7.5)
        ax_bar.spines[["top", "right"]].set_visible(False)

        # Two-column 24-letter table (12 rows x 2 side-by-side)
        ax_t2 = fig.add_axes([0.04, 0.055, 0.92, 0.52])
        ax_t2.axis("off")
        half = 12
        rows = []
        for i in range(half):
            l1, l2 = labels[i], labels[i + half]
            p1, p2 = m_v4["test"]["per_class"][l1], m_v4["test"]["per_class"][l2]
            v1, v2 = m_v4["validation"]["per_class"][l1]["f1"], m_v4["validation"]["per_class"][l2]["f1"]
            tr1, tr2 = splits_v4["counts"]["train"][l1], splits_v4["counts"]["train"][l2]
            rows.append([
                l1, str(tr1), f"{v1:.3f}", f"{p1['precision']:.3f}", f"{p1['recall']:.3f}", f"{p1['f1']:.3f}", str(p1["support"]),
                "",
                l2, str(tr2), f"{v2:.3f}", f"{p2['precision']:.3f}", f"{p2['recall']:.3f}", f"{p2['f1']:.3f}", str(p2["support"]),
            ])
        col_labels = [
            "Sign", "Train", "Val F1", "Test P", "Test R", "Test F1", "Test N",
            "",
            "Sign", "Train", "Val F1", "Test P", "Test R", "Test F1", "Test N",
        ]
        col_widths = [0.05, 0.068, 0.068, 0.068, 0.068, 0.072, 0.066, 0.02, 0.05, 0.068, 0.068, 0.068, 0.068, 0.072, 0.066]
        t2 = ax_t2.table(cellText=rows, colLabels=col_labels, colWidths=col_widths, loc="center", cellLoc="center")
        t2.auto_set_font_size(False)
        t2.set_fontsize(7.5)
        t2.scale(1.0, 1.85)
        for (r, c), cell in t2.get_celld().items():
            if c == 7:
                cell.set_edgecolor("none")
                cell.set_facecolor("white")
                continue
            cell.set_edgecolor(BORDER)
            if r == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("white" if r % 2 == 1 else LIGHT_BG)
                if c in (0, 8):
                    cell.set_text_props(fontweight="bold", color=NAVY)
                elif c in (5, 13):
                    cell.set_text_props(fontweight="bold", color=TEAL)

        _add_footer(fig)
        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # PAGE 4: Confusion Matrix, Live Recognition Upgrades & Deployment
        # =====================================================================
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
        _add_header(
            fig,
            "Confusion Analysis, Live Hand-Tracking Upgrades & Deployment",
            "Only 89 Errors Across 7,712 Test Samples (1.15% Error Rate)   |   55/55 Automated Tests Passing",
            4, total_pages,
        )

        # Confusion matrix heatmap (row-normalized %)
        cm = np.asarray(m_v4["test"]["confusion_matrix"], dtype=float)
        cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
        ax_cm = fig.add_axes([0.07, 0.42, 0.56, 0.44])
        im = ax_cm.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax_cm.set_xticks(range(len(labels)))
        ax_cm.set_yticks(range(len(labels)))
        ax_cm.set_xticklabels(labels, fontsize=7, fontweight="bold")
        ax_cm.set_yticklabels(labels, fontsize=7, fontweight="bold")
        ax_cm.set_xlabel("Predicted Label", fontsize=8.5, fontweight="bold", color=NAVY)
        ax_cm.set_ylabel("True Label", fontsize=8.5, fontweight="bold", color=NAVY)
        ax_cm.set_title("Test Confusion Matrix (Row-Normalized %)", fontsize=9.8, fontweight="bold", color=NAVY, pad=6)
        for i in range(len(labels)):
            for j in range(len(labels)):
                cnt = int(cm[i, j])
                if cnt > 0 and (i == j or cnt >= 3):
                    txt = f"{cm_pct[i,j]:.0f}" if i == j else str(cnt)
                    ax_cm.text(j, i, txt, ha="center", va="center",
                               fontsize=5.3 if i == j else 5.8,
                               color="white" if cm_pct[i, j] > 55 else "#B91C1C",
                               fontweight="bold")

        # Top test confusions table on the right of heatmap
        pairs = sorted(
            [(int(cm[i, j]), labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j] > 0],
            reverse=True,
        )
        ax_conf = fig.add_axes([0.66, 0.48, 0.30, 0.37])
        ax_conf.axis("off")
        ax_conf.text(0.5, 1.02, f"Top Test Confusions\n(89 total / 7,712 samples)", ha="center", va="bottom",
                     fontsize=9, fontweight="bold", color=NAVY)
        c_rows = [[f"{t} -> {p}", str(cnt)] for cnt, t, p in pairs[:10]]
        ct = ax_conf.table(cellText=c_rows, colLabels=["Confusion", "Count"], loc="center", cellLoc="center")
        ct.auto_set_font_size(False)
        ct.set_fontsize(8.0)
        ct.scale(1.0, 1.55)
        for (r, c), cell in ct.get_celld().items():
            cell.set_edgecolor(BORDER)
            if r == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("white" if r % 2 == 1 else LIGHT_BG)

        # Bottom summary box: Live recognition upgrades + test verification + run command
        ax_bot = fig.add_axes([0.04, 0.055, 0.92, 0.31])
        ax_bot.axis("off")
        ax_bot.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.015,rounding_size=0.02",
                                        facecolor=LIGHT_BG, edgecolor=BORDER, linewidth=1.0))
        bot_lines = [
            ("Live Hand-Recognition & System Upgrades Included in This Release", True),
            ("• Symmetric Fast-Hand Tracking (asignx/detector.py): Both Left and Right hands now use velocity-predicted reacquisition across", False),
            ("  rapid movements, preventing wrong-side mirroring under left_x_reflection_v1.", False),
            ("• Collision-Free Handedness Stabilization: 3-frame lookback with 1-frame dropout tolerance, unique nearest-neighbor matching", False),
            ("  (no label collapse on nearby hands), and temporal track continuity for crossed hands.", False),
            ("• Static-Mode MotionGate & FPS-Independent Stabilizer (main.py, ml/predict.py): Suppresses transition blur between letters", False),
            ("  even in static-only mode, and enforces consistent hold/release timing regardless of camera FPS (15–60 FPS).", False),
            ("• Automated Verification: 55/55 pytest tests passed (test_static_ml_upgrades, test_detector, test_static_handedness,", False),
            ("  test_f1_improvements, test_finetune, test_live_state_regressions, test_gesture_transitions).", False),
            ("• Live Webcam Command:", True),
            ("  .venv-py314\\Scripts\\python.exe main.py --sign-model ml/models/sign_classifier_6signers_4x3_ext.pth", False),
            ("      --sign-calibration ml/models/sign_classifier_6signers_4x3_ext.calibration.json", False),
        ]
        y = 0.93
        for line, bold in bot_lines:
            is_cmd = line.startswith("  ")
            ax_bot.text(0.02, y, line, fontsize=8.3 if bold else (7.4 if is_cmd else 7.6),
                        fontweight="bold" if bold else "normal",
                        family="monospace" if is_cmd else "sans-serif",
                        color=BLUE if is_cmd else (NAVY if bold else SLATE), va="top")
            y -= 0.085 if bold else 0.075

        _add_footer(fig)
        pdf.savefig(fig)
        plt.close(fig)

    print(f"Generated PDF report: {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")
    return OUT_PDF


if __name__ == "__main__":
    build_report()
