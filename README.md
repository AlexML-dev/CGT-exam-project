# CGT Exam Project

Reproduction of *Learning to Cooperate in Multi-Agent Social Dilemmas* (Munoz de Cote et al., AAMAS 2006).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The work is in `reproduction.ipynb`.

### Experiment Results
We  keep experimetn results in */results* as .npz files, So they don't ned recomputing.

### Report
The LaTeX report lives in `report/` (ACM `acmart` course template). Build it with `cd report && latexmk -pdf -outdir=build LD-CGT-MAIN-report.tex`, or save in VS Code with the LaTeX Workshop extension. The PDF ends up in `report/build/`. 
- `report/skeleton/` only holds suggested subsections and TODOs for reference.
- Working report file is LD-CGT-MAIN-report.tex
