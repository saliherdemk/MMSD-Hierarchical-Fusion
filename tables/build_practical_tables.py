"""Build the numeric LaTeX tables used by practical_report.tex.

Reads the saved seed summaries (JSON) in the repository and writes:
  tables/practical_results.tex
  tables/practical_no_ocr.tex
Run from the repository root: python tables/build_practical_tables.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "tables"

MODELS = [
    ("Text only BiLSTM", "text_only/summary.json"),
    ("Concat2, fine tuned image", "concat_models/concat2/summary.json"),
    ("Concat3, ImageNet image", "concat_models/concat3_base_model/summary.json"),
    ("Concat3, fine tuned image", "concat_models/concat3_paper/summary.json"),
    ("HFM, COCO attributes", "fusion_original/summary.json"),
    ("HFM, CLIP attributes", "fusion_clip/results/runs/hierarchical_finetuned_clip_sentiment_packed/summary.json"),
]


def cell(block, fmt="{:.2f}"):
    return f"${fmt.format(block['mean'] * 100)}\\pm{fmt.format(block['std'] * 100)}$"


def build_results():
    rows = []
    for label, path in MODELS:
        summary = json.loads((ROOT / path).read_text())
        rows.append((label, *(cell(summary[key]) for key in ("precision", "recall", "f1", "accuracy"))))
    final = json.loads((ROOT / "fusion_ocr/result/summary.json").read_text())
    rows.append((
        r"\textbf{HFM + OCR + COCO attrs (final)}",
        *(cell(final[key]) for key in ("precision", "recall", "f1", "accuracy")),
    ))
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model & Precision & Recall & F1 & Accuracy \\",
        r"\midrule",
        *(f"{label} & {' & '.join(values)} \\\\" for label, *values in rows),
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    (TABLES / "practical_results.tex").write_text("\n".join(lines))


def build_no_ocr():
    final = json.loads((ROOT / "fusion_ocr/result/summary.json").read_text())
    changes = [seed["no_ocr_prediction_changes"] for seed in final["seeds"]]
    no_ocr_text = f"{sum(changes) / len(changes):.0f} ({'/'.join(map(str, changes))})"
    keys = ("precision", "recall", "f1", "accuracy")

    def delta(key):
        return (final[key]["mean"] - final["no_ocr"][key]["mean"]) * 100

    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Test input & Precision & Recall & F1 & Accuracy & Changed \\",
        r"\midrule",
        f"With OCR & {' & '.join(cell(final[k]) for k in keys)} & -- \\\\",
        f"OCR zeroed & {' & '.join(cell(final['no_ocr'][k]) for k in keys)} & {no_ocr_text} \\\\",
        f"$\\Delta$ & {' & '.join(f'+{delta(k):.2f}' for k in keys)} & \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    (TABLES / "practical_no_ocr.tex").write_text("\n".join(lines))


if __name__ == "__main__":
    build_results()
    build_no_ocr()
    print("Wrote tables/practical_results.tex and tables/practical_no_ocr.tex")
