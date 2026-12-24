# MM-TTCL ICML 2026 Paper Package (English + Synchronized Chinese)

**English Title:** *When Does Oracle-Free Self-Evolution Beat Stateless Inference? A Causal Decomposition and Preregistered Study in VLMs*  
**中文标题：** 《无真值自进化何时超越无状态推理？视觉语言模型测试时持续学习的因果分解与预注册实证研究》

Formatted using the official **ICML 2026** two-column LaTeX style (`icml2026.sty`, `icml2026.bst`, strict 8-page main body, mandatory Impact Statement, one-column Appendices A–D).
- **English PDF (`main.pdf`)**: 15 pages total (**strict 8-page main body**, Page 9 References, Pages 10–15 Appendices A–D), 0 errors, 0 undefined references/citations, 0 overfull hboxes.
- **Chinese PDF (`main_zh.pdf`)**: 17 pages total (synchronized bilingual edition, XeLaTeX + `ctex`/`fandol`), 0 errors, 0 undefined references/citations, 0 overfull hboxes.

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
│   └── generate_figures.py           # Reproducible matplotlib script for all 4 figures
├── figures/
│   ├── fig1_crossfamily_regimes.{pdf,png}
│   ├── fig2_causal_5cell.{pdf,png}
│   ├── fig3_confirmatory_n1200.{pdf,png}
│   └── fig4_confounds_and_gui.{pdf,png}
├── sections/                         # English sections (01_intro.tex .. 07_appendix.tex)
└── sections_zh/                      # Synchronized Chinese sections (01_intro.tex .. 07_appendix.tex)
```

## Regenerating Figures

```bash
python3 paper/scripts/generate_figures.py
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
- **Overleaf:** Zip the `paper/` folder and upload as a new project; use `pdfLaTeX` for `main.tex` or `XeLaTeX` for `main_zh.tex`.
