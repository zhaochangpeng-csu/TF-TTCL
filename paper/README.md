# MM-TTCL ICML 2026 Paper Package (English + Synchronized Chinese)

**English Title:** *MM-TTCL for Selective Rule Transfer in Vision-Language Models*  
**中文标题：** 《MM-TTCL：视觉语言模型测试时的选择性规则迁移》

Formatted using the official **ICML 2026** two-column LaTeX style (`icml2026.sty`, `icml2026.bst`, strict 8-page main body, mandatory Impact Statement, one-column Appendices).
- **English PDF (`main.pdf`)**: Strict 8-page main body + References + Appendices (`pdfLaTeX + bibtex`), 0 errors, 0 undefined references/citations, 0 overfull hboxes.
- **Chinese PDF (`main_zh.pdf`)**: Synchronized bilingual edition (`XeLaTeX + ctex/fandol + bibtex`), 0 errors, 0 undefined references/citations, 0 overfull hboxes.

## Directory Structure

```text
paper/
├── main.tex                          # English LaTeX root (pdfLaTeX)
├── main.pdf                          # Compiled English PDF (strict 8-page main body)
├── main_zh.tex                       # Synchronized Chinese LaTeX root (XeLaTeX + ctex/fandol)
├── main_zh.pdf                       # Compiled Chinese PDF
├── references.bib                    # Verified shared BibTeX citations (2019–2026)
├── README.md                         # Build guide
├── scripts/
│   ├── make_fig1_arch.py             # Architecture & information isolation schematic (Figure 1)
│   └── generate_figures_pathA.py     # Data-driven Figures 2–4 from machine-audited JSON
├── figures/
│   ├── fig1_mmttcl_architecture.{pdf,png}
│   ├── fig2_cost_frontier_and_forest.{pdf,png}
│   ├── fig3_causal_replay_and_ablation.{pdf,png}
│   └── fig4_confounds_and_visconv.{pdf,png}
├── sections/                         # English sections (01_intro.tex .. 07_appendix.tex)
└── sections_zh/                      # Synchronized Chinese sections (01_intro.tex .. 07_appendix.tex)
```

## Regenerating Figures

```bash
python3 paper/scripts/make_fig1_arch.py
python3 paper/scripts/generate_figures_pathA.py --p0 <p0_full_audit.json> --pathA <pathA_p1_p2_scores.json>
```

## Compiling Both PDFs (TeX Live / TinyTeX / MiKTeX / Overleaf)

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
