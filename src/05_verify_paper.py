"""Verify BibTeX citations, figure assets, and numeric consistency between metrics.json and the manuscript."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parent.parent
RES_DIR = ROOT_DIR / "results"
FIG_DIR = RES_DIR / "figures"
PAPER_DIR = ROOT_DIR / "paper"


def main() -> None:
    failures: list[str] = []

    tex_path = PAPER_DIR / "paper.tex"
    bib_path = PAPER_DIR / "references.bib"
    pdf_path = PAPER_DIR / "paper.pdf"
    metrics = json.loads((RES_DIR / "metrics.json").read_text(encoding="utf-8"))

    tex_text = tex_path.read_text(encoding="utf-8")
    bib_text = bib_path.read_text(encoding="utf-8")
    reader = PdfReader(str(pdf_path))
    pdf_pages = len(reader.pages)
    pdf_text = "\n".join((p.extract_text() or "") for p in reader.pages)
    pdf_norm = re.sub(r"\s+", " ", re.sub(r"-\s*\n\s*", "-", pdf_text))
    print(f"[PDF] Pages={pdf_pages}, Extracted chars={len(pdf_text):,}, Size={pdf_path.stat().st_size:,} bytes")

    if pdf_pages < 8 or pdf_pages > 30:
        failures.append(f"Unexpected PDF page count: {pdf_pages}")

    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))
    cite_groups = re.findall(r"\\cite[pt]?\{([^}]+)\}", tex_text)
    cited_keys = {k.strip() for grp in cite_groups for k in grp.split(",")}
    if cited_keys - bib_keys:
        failures.append(f"Missing BibTeX keys: {sorted(cited_keys - bib_keys)}")
    if bib_keys - cited_keys:
        failures.append(f"Uncited BibTeX keys: {sorted(bib_keys - cited_keys)}")
    print(f"[BIB] Total entries={len(bib_keys)}, Cited in paper.tex={len(cited_keys)}")

    for i, stem in [
        (1, "fig1_auroc_vs_calibration"),
        (2, "fig2_calibrator_shift_curves"),
        (3, "fig3_natural_tail_shift"),
        (4, "fig4_selective_and_conformal"),
        (5, "fig5_reliability_and_bias"),
        (6, "fig6_collapse_predictors"),
    ]:
        png = FIG_DIR / f"{stem}.png"
        pdf_f = FIG_DIR / f"{stem}.pdf"
        if not png.exists() or png.stat().st_size < 10_000:
            failures.append(f"Missing/tiny PNG: {png}")
        if not pdf_f.exists() or pdf_f.stat().st_size < 5_000:
            failures.append(f"Missing/tiny PDF: {pdf_f}")
        if stem not in tex_text:
            failures.append(f"Figure {stem} not referenced in paper.tex")

    h = metrics["headline"]
    must_appear = [
        "Mbesa Lephoto",
        "https://github.com/ilikeapplesandbananas",
        f"{metrics['cohort']['n_total_eval_rows']:,}",
        f"{h['tail_nll_iso']:.4f}",
        f"{h['tail_iso_boundary_sat_pct']:.2f}%",
        f"{h['noise1_conf_cov_90_temp']:.2f}%",
        f"{h['id_conf_cov_90_temp']:.2f}%",
        "TabResNet",
        "Isotonic",
    ]
    for tok in must_appear:
        if tok not in pdf_norm:
            failures.append(f"Token {tok!r} missing from paper.pdf")
        tex_tok = tok.replace("%", "\\%")
        if tok not in tex_text and tex_tok not in tex_text:
            failures.append(f"Token {tok!r} missing from paper.tex")

    for bad in ["nan", "NaN", "Traceback"]:
        if re.search(rf"\b{bad}\b", pdf_text):
            failures.append(f"Artifact token {bad!r} found in paper.pdf")

    if failures:
        print("\n[CHECK FAILED]")
        for f in failures:
            print("  FAIL:", f)
        sys.exit(1)

    print(
        f"[CHECK PASSED] BibTeX citations matched ({len(cited_keys)}/{len(bib_keys)}), "
        "6/6 figures verified, and manuscript metrics consistent with metrics.json."
    )


if __name__ == "__main__":
    main()
