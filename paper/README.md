# MM-TTCL Top-Venue Paper Package

**Title:** *When Does Oracle-Free Self-Evolution Work? Capacity–Purity–Horizon Phase Transitions in Multimodal Test-Time Continual Learning*

This directory contains the complete, Overleaf/TeXLive-ready English LaTeX manuscript, bibliography, and reproducible publication-grade vector figures (`PDF` + 300-DPI `PNG`) for **MM-TTCL**, backed by $N = 2{,}100$ cryptographically audited zero-leakage evaluations on branch `MM-TTCL`.

## Directory Structure

```text
paper/
├── main.tex                          # Root LaTeX document (standard packages only; compiles out-of-the-box)
├── references.bib                    # 100% verified BibTeX citations
├── README.md                         # Build guide & extension slots (Options A & B)
├── scripts/
│   └── generate_figures.py           # Reproducible matplotlib script for all 4 figures
├── figures/
│   ├── fig1_phase_transition.{pdf,png}
│   ├── fig2_consensus_purity.{pdf,png}
│   ├── fig3_causal_intervention.{pdf,png}
│   └── fig4_scaled_n600_and_order.{pdf,png}
└── sections/
    ├── 01_intro.tex
    ├── 02_related.tex
    ├── 03_method.tex
    ├── 04_setup.tex
    ├── 05_results.tex
    ├── 06_discussion.tex
    └── 07_appendix.tex
```

## Regenerating Figures

```bash
python3 paper/scripts/generate_figures.py
```

All 4 figures are saved simultaneously as vector `.pdf` (embedded in `main.tex`) and 300-DPI `.png` (for quick visual inspection).

## Compiling the PDF (Overleaf or Local TeXLive)

- **Overleaf:** Zip the `paper/` folder, upload as a new Overleaf project, set `main.tex` as the main document, and compile with `pdfLaTeX`.
- **Local TeXLive / MacTeX:**
  ```bash
  cd paper
  pdflatex main.tex
  bibtex main
  pdflatex main.tex
  pdflatex main.tex
  ```

## Clean Extension Hooks for Planned Follow-Ups (Options A & B)

Section 6.2 (`sections/06_discussion.tex`) and Appendix D (`sections/07_appendix.tex`) are structured so two planned follow-up experiments drop in cleanly before camera-ready submission:
1. **Option A (Second Positive Continual / Multi-Step Agent Domain):** Add a new Table 6 + Panel in `sections/05_results.tex` demonstrating `Recurrent > Shuffled` and `MM-TTCL > SC@10` on a second recurring visual or multi-step multimodal agent benchmark (e.g., clustered chart/document workflows or visual tool/GUI trajectories).
2. **Option B (Non-Qwen VLM Backbone Family):** Add a 4th column to Table 2 (`sections/05_results.tex`) and a 4th point to Figure 1/2 (`scripts/generate_figures.py`) once a non-Qwen family (e.g., InternVL3 / Llama-3.2-Vision / Pixtral) is served on an updated runtime.
