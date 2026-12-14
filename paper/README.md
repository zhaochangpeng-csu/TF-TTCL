# MM-TTCL Top-Venue Paper Package (English + Synchronized Chinese)

**English Title:** *When Does Oracle-Free Self-Evolution Work? Capacity–Purity–Horizon Phase Transitions in Multimodal Test-Time Continual Learning*  
**中文标题：** 《无真值自进化何时有效？多模态测试时持续学习中的容量–纯度–流长相变定律》

This directory contains both the **English top-venue LaTeX manuscript** (`main.tex` -> `main.pdf`) and its **synchronized Chinese manuscript** (`main_zh.tex` -> `main_zh.pdf`), along with reproducible publication-grade vector figures (`PDF` + 300-DPI `PNG`), backed by $N = 2{,}100$ cryptographically audited zero-leakage evaluations on branch `MM-TTCL`.

## Directory Structure

```text
paper/
├── main.tex                          # English LaTeX root (pdfLaTeX)
├── main.pdf                          # Compiled English PDF
├── main_zh.tex                       # Synchronized Chinese LaTeX root (XeLaTeX + ctex/fandol)
├── main_zh.pdf                       # Compiled Chinese PDF
├── references.bib                    # 100% verified shared BibTeX citations
├── README.md                         # Build guide & extension slots (Options A & B)
├── scripts/
│   └── generate_figures.py           # Reproducible matplotlib script for all 4 figures
├── figures/
│   ├── fig1_phase_transition.{pdf,png}
│   ├── fig2_consensus_purity.{pdf,png}
│   ├── fig3_causal_intervention.{pdf,png}
│   └── fig4_scaled_n600_and_order.{pdf,png}
├── sections/                         # English sections (01_intro.tex .. 07_appendix.tex)
└── sections_zh/                      # Synchronized Chinese sections (01_intro.tex .. 07_appendix.tex)
```

## Regenerating Figures

```bash
python3 paper/scripts/generate_figures.py
```

## Compiling Both PDFs (TinyTeX / TeXLive / MiKTeX / Overleaf)

- **English PDF (`pdfLaTeX`):**
  ```bash
  cd paper
  pdflatex -interaction=nonstopmode main.tex
  bibtex main
  pdflatex -interaction=nonstopmode main.tex
  pdflatex -interaction=nonstopmode main.tex
  ```
- **Chinese PDF (`XeLaTeX`):**
  ```bash
  cd paper
  xelatex -interaction=nonstopmode main_zh.tex
  bibtex main_zh
  xelatex -interaction=nonstopmode main_zh.tex
  xelatex -interaction=nonstopmode main_zh.tex
  ```
- **Overleaf:** Zip the `paper/` folder, upload as a new project; use `pdfLaTeX` for `main.tex`, or switch compiler to `XeLaTeX` for `main_zh.tex`.

## Clean Extension Hooks for Planned Follow-Ups (Options A & B)

Section 6.2 (`sections/06_discussion.tex`, `sections_zh/06_discussion.tex`) and Appendix D (`sections/07_appendix.tex`, `sections_zh/07_appendix.tex`) reserve clean slots for:
1. **Option A (Second Positive Continual / Multi-Step Agent Domain):** Add a new Table 6 + figure panel validating `Recurrent > Shuffled` and `MM-TTCL > SC@10` on a second recurring visual or multi-step multimodal agent benchmark.
2. **Option B (Non-Qwen VLM Backbone Family):** Add a 4th column to Table 2 and a 4th point to Figures 1–2 once a non-Qwen family (e.g., InternVL3 / Llama-3.2-Vision / Pixtral) is served on an updated runtime.
