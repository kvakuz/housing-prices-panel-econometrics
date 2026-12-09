# What drives housing prices in Poland's largest cities? A panel data analysis

Panel econometrics project: average price per m² of residential units in **37 Polish cities (2010–2024, 555 observations)**, explained by wages, unemployment, housing completions and net migration. Data come from Statistics Poland (GUS, Local Data Bank / BDL).

The full report (in Polish) is in [`raport.pdf`](raport.pdf); all computations live in [`raport.qmd`](raport.qmd) (Quarto + Python).

## What the project covers

- **Model choice:** pooled OLS, one-way and two-way fixed and random effects, selected with F, Breusch–Pagan LM, Hausman and Mundlak tests. The tests pick two-way fixed effects.
- **Diagnostics:** Wooldridge serial correlation test, modified Wald test for groupwise heteroskedasticity, Jarque–Bera, Pesaran CD.
- **Remedies:** FGLS with an AR(1) transformation and groupwise weights; Arellano (clustered) and Driscoll–Kraay standard errors.
- **Dynamic model:** Arellano–Bond difference GMM, written from scratch in NumPy (two-step, Windmeijer correction, collapsed instruments, AR(1)/AR(2) and Hansen tests). It was checked against simulated data and compared with OLS, FE and Anderson–Hsiao.

## Main findings

- Housing prices are driven mostly by **fixed city effects and a nationwide price cycle** (R² with effects 0.988). Within-city variation explained by local variables is small (within R² 0.028).
- The ~0.95 wage elasticity seen in one-way models is **spurious**: it disappears once common time effects are included, because only 0.7% of wage variance remains after two-way demeaning.
- Static model: +1 pp unemployment is associated with about **−0.6%** in price per m².
- Dynamic model: strong price persistence (**γ ≈ 0.68**). Wage elasticity is **≈ 0.21 in the short run** and **≈ 0.67 in the long run**.

## How to reproduce

```bash
pip install -r requirements.txt
quarto render raport.qmd --to pdf    # needs Quarto and LaTeX (e.g. `quarto install tinytex`)
```

## Repository layout

```
raport.qmd                         # report + all code
raport.pdf                         # rendered report (Polish)
data/dane_miasta_2010_2024.xlsx    # panel data, GUS BDL
requirements.txt
```

Data source: GUS, Bank Danych Lokalnych, https://bdl.stat.gov.pl
