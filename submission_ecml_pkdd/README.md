# ECML-PKDD 2027 Journal Track Submission Bundle (DMKD / DAMI)

Self-contained LaTeX source bundle for:

> **Beating Flat Conformal Prediction Is Not Enough: Matched Calendar Controls for State-Conditional Conformal Intervals**
> Emanuele Nardone (`emanuele.nardone@uef.fi`), Department of Physics and Mathematics, University of Eastern Finland (UEF)

## Venue & Format Compliance (`docs/ecml-pkdd.pdf`)

- **Template:** Official Springer Nature LaTeX template (`sn-jnl.cls`, Dec 2024 release) with `sn-basic.bst` author-year bibliography (`\documentclass[pdflatex,sn-basic]{sn-jnl}`).
- **Review mode:** Single-blind (author name, affiliation, and email included).
- **Single-file PDF:** Main paper + mandatory Springer `Declarations` + `References` + Appendices S1–S10 compiled into a single `main.pdf`.
- **Page budget:** Main text + Declarations + References fit strictly within the 21-page ECML-PKDD Journal Track limit (Appendix S1 starts on page 22 after `\clearpage`).
- **Self-containment:** Full atom-safe proof of Proposition 1 appears in Main Section 3.3 (`sections/03_method.tex`), and paired strong-forecaster results for both ECL and Solar (36 homogeneous NVIDIA H100 runs) appear in Main Tables 4 and 5 and Main Figure 2.
- **Keywords:** 5 general + 5 specific keywords.

## Directory Layout

- `main.tex`, `main.pdf` — Top-level Springer `sn-jnl` document and compiled single-file submission PDF
- `sn-jnl.cls`, `sn-basic.bst` — Official Springer Nature class and BibTeX style
- `refs.bib` — Complete bibliography (full-paper verified entries including `ResCP`, `KOWCPI`, `CT-SSF`, `RareCP`)
- `sections/` — Main manuscript sections (`01_introduction.tex` – `09_conclusion.tex`)
- `appendix/` — Narrative appendix sections (`a_model_and_loss.tex` – `f_secondary_and_phase6.tex`)
- `tables/` — All programmatically generated LaTeX tables
- `generated/` — All programmatically generated numeric/CI/count LaTeX macros (zero hardcoded numbers)
- `figures/` — All vector PDF figures (`fig_protocol_dag.pdf`, `fig_stability_and_decomp.pdf`, and Appendix S1–S11 figures)

## Compilation

From inside `submission_ecml_pkdd/`:

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
