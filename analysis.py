#| label: setup
import warnings
warnings.filterwarnings("ignore")

import re
from types import SimpleNamespace

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from IPython.display import Markdown, display
from linearmodels.iv import IV2SLS
from linearmodels.panel import PanelOLS, PooledOLS
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

# wczytanie
DATA = "dane_EDP.xlsx"
ALPHA = 0.10  # poziom istotności przy doborze zmiennych

# ---- wygląd wykresów ----
BLUE, ORANGE, AQUA, YELLOW, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
mpl.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 150, "lines.linewidth": 2,
})


# ---- pomocnicze funkcje formatowania (polski zapis liczb) ----
def pl(x, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",").replace("-", "\u2212")
    return s


def plm(x, d=3):
    return pl(x, d).replace(",", "{,}")


def pv(p):
    return "< 0,001" if p < 0.001 else pl(p, 3)


def pt(p):
    return "p < 0,001" if p < 0.001 else "p = " + pl(p, 3)


def stars(p):
    return "\\*\\*\\*" if p < 0.01 else "\\*\\*" if p < 0.05 else "\\*" if p < 0.10 else ""


def _nb(c):
    """Liczby w tabelach: spacje niełamliwe, żeby liczba nie dzieliła się między wiersze."""
    c = str(c)
    return c.replace(" ", "\u00a0") if re.fullmatch(r"[\u2212\-\d ,.()<*\\]+", c) else c


def show(d, index=True):
    display(Markdown(d.map(_nb).to_markdown(index=index, disable_numparse=True)))


NAZWY = {
    "const": "stała",
    "L1.ln_cena": "ln cena$_{t-1}$",
    "ln_cena": "ln cena m$^2$",
    "ln_wyn": "ln wynagrodzenie",
    "cena_m2": "cena m$^2$ [zł]",
    "wynagrodzenie": "wynagrodzenie [zł]",
    "bezrobocie": "bezrobocie [%]",
    "mieszk_na_1000": "mieszk. oddane /1000",
    "saldo_migr_na_1000": "saldo migr. /1000",
}

# ---- dane ----
df = pd.read_excel(DATA).sort_values(["miasto", "rok"]).reset_index(drop=True)
df["ln_cena"] = np.log(df["cena_m2"])
df["ln_wyn"] = np.log(df["wynagrodzenie"])
p = df.set_index(["miasto", "rok"])
N = p.index.get_level_values(0).nunique()
T = p.index.get_level_values(1).nunique()
NT = len(p)
Y = "ln_cena"
X_ALL = ["ln_wyn", "bezrobocie", "mieszk_na_1000", "saldo_migr_na_1000"]


# %%
#| label: tbl-zmienne
#| tbl-colwidths: [22, 14, 64]
#| tbl-cap: "Zmienne wykorzystane w badaniu"
zm = pd.DataFrame([
    ["cena_m2", "zależna", "Średnia cena 1 m$^2$ lokali mieszkalnych sprzedanych w transakcjach rynkowych [zł]"],
    ["wynagrodzenie", "objaśniająca", "Przeciętne miesięczne wynagrodzenie brutto [zł] (podmioty powyżej 9 pracujących)"],
    ["bezrobocie", "objaśniająca", "Stopa bezrobocia rejestrowanego [%]"],
    ["mieszk_na_1000", "objaśniająca", "Mieszkania oddane do użytkowania na 1000 mieszkańców"],
    ["saldo_migr_na_1000", "objaśniająca", "Saldo migracji na pobyt stały na 1000 mieszkańców"],
], columns=["Zmienna", "Rola", "Opis"])
show(zm, index=False)


# %%
d_lud = df.groupby("miasto")["ludnosc"].pct_change() * 100
skok = df.assign(d=d_lud)
s2020 = skok[skok.rok == 2020]["d"]
zg = skok[(skok.miasto == "Zielona Góra") & (skok.rok == 2015)]["d"].iloc[0]
op = skok[(skok.miasto == "Opole") & (skok.rok == 2017)]["d"].iloc[0]


# %%
#| label: tbl-opisowe
#| tbl-colwidths: [17, 10, 10, 10, 10, 10, 10, 10, 13]
#| tbl-cap: "Statystyki opisowe (N = 37 miast, T = 15 lat). Odchylenie standardowe rozłożono na część międzyobiektową (między miastami) i wewnątrzobiektową (w czasie, w obrębie miasta). V – współczynnik zmienności (nie liczono go dla salda migracji, które przyjmuje wartości ujemne)."
rows = []
for v in ["cena_m2", "wynagrodzenie", "bezrobocie", "mieszk_na_1000", "saldo_migr_na_1000"]:
    s = p[v]
    within = s - s.groupby(level=0).transform("mean") + s.mean()
    d = 0 if s.abs().max() > 1000 else 2
    cv = pl(s.std() / s.mean() * 100, 1) if s.min() > 0 else "–"
    rows.append([NAZWY[v], pl(s.mean(), d), pl(s.median(), d), pl(s.std(), d),
                 pl(s.groupby(level=0).mean().std(), d), pl(within.std(), d),
                 pl(s.min(), d), pl(s.max(), d), cv])
show(pd.DataFrame(rows, columns=["Zmienna", "Średnia", "Mediana", "SD ogółem", "SD między",
                                 "SD wewnątrz", "Min", "Max", "V [%]"]), index=False)


# %%
c = df.pivot(index="rok", columns="miasto", values="cena_m2")
med10, med24 = c.loc[2010].median(), c.loc[2024].median()
wzrost_med = (med24 / med10 - 1) * 100
w = df.pivot(index="rok", columns="miasto", values="wynagrodzenie")
wzrost_wyn = (w.loc[2024].median() / w.loc[2010].median() - 1) * 100
top24 = c.loc[2024].idxmax(); bot24 = c.loc[2024].idxmin()
b = df.pivot(index="rok", columns="miasto", values="bezrobocie")
gr = (c.loc[2024] / c.loc[2010] - 1) * 100


# %%
sm_ = df.groupby("miasto")["saldo_migr_na_1000"].mean().sort_values()
dod = sm_[sm_ > 0].sort_values(ascending=False).index.tolist()


# %%
#| label: fig-ceny
#| fig-cap: "Średnia cena 1 m$^2$ mieszkania w 37 miastach w latach 2010–2024. Szare linie – pozostałe miasta, czarna przerywana – mediana."
fig, ax = plt.subplots()
for m_ in c.columns:
    ax.plot(c.index, c[m_], color="#c8c8c8", lw=0.8, zorder=1)
hl = {"Warszawa": BLUE, "Kraków": ORANGE, "Gdańsk": AQUA, "Bytom": RED}
for m_, col in hl.items():
    ax.plot(c.index, c[m_], color=col, lw=2, zorder=3)
    ax.annotate(m_, (2024.2, c.loc[2024, m_]), color=INK, fontsize=8, va="center")
ax.plot(c.index, c.median(axis=1), color=INK, lw=1.6, ls="--", zorder=2)
ax.annotate("mediana", (2024.2, c.loc[2024].median()), color=INK, fontsize=8, va="center")
ax.set_xlim(2010, 2026.3); ax.set_ylabel("zł za m²")
ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
plt.tight_layout(); plt.show()


# %%
#| label: fig-korelacje
#| fig-cap: "Współczynniki korelacji liniowej Pearsona między zmiennymi (wszystkie 555 obserwacji)."
from matplotlib.colors import LinearSegmentedColormap
vv = ["cena_m2", "wynagrodzenie", "bezrobocie", "mieszk_na_1000", "saldo_migr_na_1000", "ln_cena", "ln_wyn"]
lab = ["cena m²", "wynagrodzenie", "bezrobocie", "mieszk./1000", "saldo migr./1000", "ln cena", "ln wynagr."]
R = p[vv].corr()
cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#efefef", RED])
fig, ax = plt.subplots(figsize=(5.6, 4.2))
im = ax.imshow(R.values, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(vv)), lab, rotation=40, ha="right"); ax.set_yticks(range(len(vv)), lab)
ax.grid(False)
for i in range(len(vv)):
    for j in range(len(vv)):
        ax.text(j, i, pl(R.values[i, j], 2), ha="center", va="center", fontsize=7.5, color=INK)
fig.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout(); plt.show()


# %%
def tw(s):
    """Odchylenia od średnich obiektowych i czasowych (transformacja dwukierunkowa)."""
    return s - s.groupby(level=0).transform("mean") - s.groupby(level=1).transform("mean") + s.mean()

r_w = p[[Y] + X_ALL].apply(tw).corr()[Y]


# %%
#| label: fig-scatter
#| fig-cap: "Zależność ln ceny 1 m$^2$ od ln wynagrodzenia. Kolor oznacza rok (jaśniejszy – wcześniejszy)."
fig, ax = plt.subplots(figsize=(6.3, 3.4))
cm = LinearSegmentedColormap.from_list("seq", ["#b6d5f8", "#0e3d7e"])
sc = ax.scatter(p.ln_wyn, p.ln_cena, c=p.index.get_level_values(1), cmap=cm, s=14,
                edgecolor="white", linewidth=0.5)
cb = fig.colorbar(sc, ax=ax); cb.set_label("rok")
ax.set_xlabel("ln wynagrodzenie"); ax.set_ylabel("ln cena m²")
plt.tight_layout(); plt.show()


# %%
def r2_panel(y, X, b):
    """R^2 ogólny i wewnątrzobiektowy liczone z części Xb (bez efektów)."""
    xb = X.values @ b
    r2o = np.corrcoef(y, xb)[0, 1] ** 2
    dm = lambda s: s - s.groupby(level=0).transform("mean")
    r2w = np.corrcoef(dm(y), dm(pd.Series(xb, index=y.index)))[0, 1] ** 2
    return r2o, r2w


def re_gls(xs, effect, data=None):
    """Model z efektami losowymi (UMNK), effect: 'i', 't' lub 'it'.
    Komponenty wariancji metodą Amemiyi (na podstawie reszt estymatora within)."""
    data = p if data is None else data
    y, X = data[Y], data[xs]
    n_ = X.index.get_level_values(0).nunique(); t_ = X.index.get_level_values(1).nunique()
    K = len(xs)
    fe = PanelOLS(y, X, entity_effects=effect in ("i", "it"),
                  time_effects=effect in ("t", "it")).fit()
    dfr = {"i": n_ * t_ - n_ - K, "t": n_ * t_ - t_ - K, "it": (n_ - 1) * (t_ - 1) - K}[effect]
    s_nu = fe.resid_ss / dfr
    u = y - X.values @ fe.params.values
    u = u - u.mean()
    s1 = t_ * (u.groupby(level=0).mean() ** 2).sum() / (n_ - 1)
    s2 = n_ * (u.groupby(level=1).mean() ** 2).sum() / (t_ - 1)
    s_mu = max((s1 - s_nu) / t_, 0) if effect in ("i", "it") else 0.0
    s_la = max((s2 - s_nu) / n_, 0) if effect in ("t", "it") else 0.0
    th1 = 1 - np.sqrt(s_nu / (t_ * s_mu + s_nu))
    th2 = 1 - np.sqrt(s_nu / (n_ * s_la + s_nu))
    th3 = th1 + th2 + np.sqrt(s_nu / (t_ * s_mu + n_ * s_la + s_nu)) - 1
    Z = sm.add_constant(X)
    trf = lambda s: (s - th1 * s.groupby(level=0).transform("mean")
                     - th2 * s.groupby(level=1).transform("mean") + th3 * s.mean())
    m = sm.OLS(trf(y).values, Z.apply(trf).values).fit()
    par = pd.Series(m.params, index=Z.columns)
    cov = pd.DataFrame(m.cov_params(), index=Z.columns, columns=Z.columns)
    se = np.sqrt(np.diag(cov))
    return SimpleNamespace(params=par, std_errors=pd.Series(se, index=Z.columns),
                           pvalues=pd.Series(m.pvalues, index=Z.columns), cov=cov,
                           sigma_nu=s_nu, sigma_mu=s_mu, sigma_la=s_la, theta=(th1, th2))


def fit_static(xs, data=None):
    data = p if data is None else data
    y, X = data[Y], data[xs]
    Xc = sm.add_constant(X)
    m = {
        "Pooled": PooledOLS(y, Xc).fit(),
        "FE-i": PanelOLS(y, Xc, entity_effects=True).fit(),
        "FE-t": PanelOLS(y, Xc, time_effects=True).fit(),
        "FE-it": PanelOLS(y, Xc, entity_effects=True, time_effects=True).fit(),
        "RE-i": re_gls(xs, "i", data),
        "RE-t": re_gls(xs, "t", data),
        "RE-it": re_gls(xs, "it", data),
    }
    return m


def tab_models(models, rows, extra=None, names=NAZWY):
    """Tabela porównawcza: oszacowanie z gwiazdkami, pod spodem błąd standardowy."""
    out = []
    for v in rows:
        r1, r2 = [names.get(v, v)], [""]
        for m in models.values():
            if v in m.params.index:
                r1.append(pl(m.params[v], 4) + stars(m.pvalues[v]))
                r2.append("(" + pl(m.std_errors[v], 4) + ")")
            else:
                r1.append(""); r2.append("")
        out += [r1, r2]
    if extra:
        for k, vals in extra.items():
            out.append([k] + vals)
    return pd.DataFrame(out, columns=["Zmienna"] + list(models.keys()))


M = fit_static(X_ALL)
r2 = {k: r2_panel(p[Y], p[X_ALL], m.params[X_ALL].values) for k, m in M.items()}


# %%
#| label: tbl-modele
#| tbl-colwidths: [16, 12, 12, 12, 12, 12, 12, 12]
#| tbl-cap: "Oszacowania siedmiu wariantów modelu (zmienna zależna: ln cena 1 m$^2$). W nawiasach klasyczne błędy standardowe; \\*\\*\\* p < 0,01, \\*\\* p < 0,05, \\* p < 0,10. R$^2$ liczone dla części $\\mathbf{x}_{it}'\\hat{\\boldsymbol\\beta}$ (bez efektów)."
show(tab_models(M, ["const"] + X_ALL, extra={
    "R$^2$ ogólny": [pl(r2[k][0], 3) for k in M],
    "R$^2$ within": [pl(r2[k][1], 3) for k in M],
}), index=False)


# %%
K = len(X_ALL)
rss = {k: float(M[k].resid_ss) for k in ["Pooled", "FE-i", "FE-t", "FE-it"]}


def ftest(r_r, r_u, q, dfu):
    F = ((r_r - r_u) / q) / (r_u / dfu)
    return F, 1 - stats.f.cdf(F, q, dfu), f"F({q}, {dfu})"


tests = []
F_i = ftest(rss["Pooled"], rss["FE-i"], N - 1, NT - N - K)
F_t = ftest(rss["Pooled"], rss["FE-t"], T - 1, NT - T - K)
F_it = ftest(rss["Pooled"], rss["FE-it"], N + T - 2, (N - 1) * (T - 1) - K)
F_t_i = ftest(rss["FE-i"], rss["FE-it"], T - 1, (N - 1) * (T - 1) - K)
F_i_t = ftest(rss["FE-t"], rss["FE-it"], N - 1, (N - 1) * (T - 1) - K)

e = M["Pooled"].resids.values.reshape(N, T)
S = (e ** 2).sum()
LM_i = NT / (2 * (T - 1)) * ((e.sum(1) ** 2).sum() / S - 1) ** 2
LM_t = NT / (2 * (N - 1)) * ((e.sum(0) ** 2).sum() / S - 1) ** 2
LM_it = LM_i + LM_t


def hausman(fe, re, xs):
    d = (fe.params[xs] - re.params[xs]).values
    V = (fe.cov.loc[xs, xs] - re.cov.loc[xs, xs]).values
    H = float(d @ np.linalg.pinv(V) @ d)
    return H, (1 - stats.chi2.cdf(H, len(xs))) if H >= 0 else np.nan


H_i = hausman(M["FE-i"], M["RE-i"], X_ALL)
H_t = hausman(M["FE-t"], M["RE-t"], X_ALL)
H_it = hausman(M["FE-it"], M["RE-it"], X_ALL)


def mundlak(xs, time=False):
    q = p.copy()
    means = []
    for v in xs:
        q["m_" + v] = q.groupby(level=0)[v].transform("mean"); means.append("m_" + v)
    Z = q[xs + means]
    if time:
        yd = pd.get_dummies(q.index.get_level_values(1), prefix="r", drop_first=True).astype(float)
        yd.index = q.index
        Z = pd.concat([Z, yd], axis=1)
    m = PooledOLS(q[Y], sm.add_constant(Z)).fit(cov_type="clustered", cluster_entity=True)
    w = m.wald_test(formula=", ".join(f"{c_} = 0" for c_ in means))
    return float(w.stat), float(w.pval), len(means)


MU_i = mundlak(X_ALL, time=False)
MU_it = mundlak(X_ALL, time=True)


def row(nazwa, h0, stat, pval, rozkl, wniosek):
    return [nazwa, h0, pl(stat, 2) if not np.isnan(stat) else "–", pv(pval) if not np.isnan(pval) else "–", rozkl, wniosek]


dec = lambda pval, a, b: a if pval < 0.05 else b
T_rows = [
    row("F: efekty indyw. (Pooled vs FE-i)", "$\\mu_i$ = 0", *F_i[:2], F_i[2], dec(F_i[1], "FE-i", "Pooled")),
    row("F: efekty czasowe (Pooled vs FE-t)", "$\\lambda_t$ = 0", *F_t[:2], F_t[2], dec(F_t[1], "FE-t", "Pooled")),
    row("F: oba efekty (Pooled vs FE-it)", "$\\mu_i = \\lambda_t$ = 0", *F_it[:2], F_it[2], dec(F_it[1], "FE-it", "Pooled")),
    row("F: ef. czasowe przy indyw. (FE-i vs FE-it)", "$\\lambda_t$ = 0", *F_t_i[:2], F_t_i[2], dec(F_t_i[1], "FE-it", "FE-i")),
    row("F: ef. indyw. przy czasowych (FE-t vs FE-it)", "$\\mu_i$ = 0", *F_i_t[:2], F_i_t[2], dec(F_i_t[1], "FE-it", "FE-t")),
    row("LM B-P: efekty indywidualne", "$\\sigma^2_\\mu$ = 0", LM_i, 1 - stats.chi2.cdf(LM_i, 1), "$\\chi^2$(1)", dec(1 - stats.chi2.cdf(LM_i, 1), "RE-i", "Pooled")),
    row("LM B-P: efekty czasowe", "$\\sigma^2_\\lambda$ = 0", LM_t, 1 - stats.chi2.cdf(LM_t, 1), "$\\chi^2$(1)", dec(1 - stats.chi2.cdf(LM_t, 1), "RE-t", "Pooled")),
    row("LM B-P: oba efekty", "$\\sigma^2_\\mu = \\sigma^2_\\lambda$ = 0", LM_it, 1 - stats.chi2.cdf(LM_it, 2), "$\\chi^2$(2)", dec(1 - stats.chi2.cdf(LM_it, 2), "RE-it", "Pooled")),
    row("Hausman: FE-i vs RE-i", "RE zgodny", *H_i, f"$\\chi^2$({K})", "nieinterpretowalny" if np.isnan(H_i[1]) else dec(H_i[1], "FE-i", "RE-i")),
    row("Hausman: FE-t vs RE-t", "RE zgodny", *H_t, f"$\\chi^2$({K})", "nieinterpretowalny" if np.isnan(H_t[1]) else dec(H_t[1], "FE-t", "RE-t")),
    row("Hausman: FE-it vs RE-it", "RE zgodny", *H_it, f"$\\chi^2$({K})", "nieinterpretowalny" if np.isnan(H_it[1]) else dec(H_it[1], "FE-it", "RE-it")),
    row("Mundlak: jednokierunkowy", "RE zgodny", MU_i[0], MU_i[1], f"$\\chi^2$({MU_i[2]})", dec(MU_i[1], "FE-i", "RE-i")),
    row("Mundlak: dwukierunkowy", "RE zgodny", MU_it[0], MU_it[1], f"$\\chi^2$({MU_it[2]})", dec(MU_it[1], "FE-it", "RE-it")),
]


# %%
#| label: tbl-testy
#| tbl-colwidths: [31, 19, 12, 10, 11, 17]
#| tbl-cap: "Testy wyboru postaci modelu (wnioski przy poziomie istotności 0,05)"
show(pd.DataFrame(T_rows, columns=["Test", "H$_0$", "Statystyka", "p", "Rozkład", "Wskazanie"]), index=False)


# %%
share = {v: tw(p[v]).var() / p[v].var() * 100 for v in [Y] + X_ALL}


# %%
Xr = sm.add_constant(p[X_ALL]).values
vif_raw = [variance_inflation_factor(Xr, i) for i in range(1, K + 1)]
Xw = sm.add_constant(p[X_ALL].apply(tw)).values
vif_tw = [variance_inflation_factor(Xw, i) for i in range(1, K + 1)]


# %%
#| label: tbl-vif
#| tbl-cap: "Współczynniki inflacji wariancji (VIF) dla zmiennych objaśniających"
show(pd.DataFrame({"Zmienna": [NAZWY[v] for v in X_ALL],
                   "VIF (dane pierwotne)": [pl(v, 2) for v in vif_raw],
                   "VIF (po transformacji dwukierunkowej)": [pl(v, 2) for v in vif_tw]}), index=False)


# %%
xs = X_ALL.copy(); steps = []; k_ = 1
while True:
    m = PanelOLS(p[Y], p[xs], entity_effects=True, time_effects=True).fit()
    pmax = m.pvalues.max(); vmax = m.pvalues.idxmax()
    steps.append([str(k_), ", ".join(NAZWY[v] for v in xs),
                  "; ".join(f"{NAZWY[v]}: {pv(m.pvalues[v])}" for v in xs),
                  NAZWY[vmax] if pmax > ALPHA else "– (koniec)"])
    if pmax <= ALPHA or len(xs) == 1:
        break
    xs.remove(vmax); k_ += 1
FIN = xs


# %%
#| label: tbl-krokowa
#| tbl-cap: "Kolejne kroki eliminacji zmiennych w modelu FE-it (klasyczne błędy standardowe)"
show(pd.DataFrame(steps, columns=["Krok", "Zmienne w modelu", "p-value", "Usunięta zmienna"]), index=False)


# %%
m_fin = PanelOLS(p[Y], p[FIN], entity_effects=True, time_effects=True).fit()
e_fin = m_fin.resids
E = e_fin.values.reshape(N, T)

# --- test Wooldridge'a autokorelacji (regresja w pierwszych różnicach) ---
def wooldridge_test(data, xs):
    d = data[[Y] + xs].groupby(level=0).diff().dropna()
    yd = pd.get_dummies(d.index.get_level_values(1), drop_first=True).astype(float)
    yd.index = d.index
    fd = sm.OLS(d[Y], sm.add_constant(pd.concat([d[xs], yd], axis=1))).fit()
    u = fd.resid; ul = u.groupby(level=0).shift(1); ok = ul.notna()
    g = pd.factorize(u[ok].index.get_level_values(0))[0]
    w = sm.OLS(u[ok].values, ul[ok].values).fit(cov_type="cluster", cov_kwds={"groups": g})
    n_ = len(np.unique(g))
    F = ((w.params[0] + 0.5) / w.bse[0]) ** 2
    return w.params[0], F, 1 - stats.f.cdf(F, 1, n_ - 1), n_


delta, F_wool, p_wool, n_w = wooldridge_test(p, FIN)


# --- test autokorelacji reszt within (H0: rho = -1/(T-1)) ---
def within_ar_test(e, Tn):
    el = e.groupby(level=0).shift(1); ok = el.notna()
    g = pd.factorize(e[ok].index.get_level_values(0))[0]
    a = sm.OLS(e[ok].values, sm.add_constant(el[ok].values)).fit(cov_type="cluster", cov_kwds={"groups": g})
    z = (a.params[1] + 1 / (Tn - 1)) / a.bse[1]
    return a.params[1], z, 2 * (1 - stats.norm.cdf(abs(z)))


rho_w, z_war, p_war = within_ar_test(e_fin, T)


# --- zmodyfikowany test Walda (heteroskedastyczność grupowa) ---
def mod_wald(Emat):
    n_, t_ = Emat.shape
    si = (Emat ** 2).mean(1); s = (Emat ** 2).mean()
    Vi = ((Emat ** 2 - si[:, None]) ** 2).sum(1) / (t_ * (t_ - 1))
    W = ((si - s) ** 2 / Vi).sum()
    return W, 1 - stats.chi2.cdf(W, n_), n_


W_het, p_het, _ = mod_wald(E)
bp = het_breuschpagan(e_fin.values, sm.add_constant(p[FIN]).values)
sd_i = pd.Series(np.sqrt((E ** 2).mean(1)), index=p.index.get_level_values(0).unique())

# --- normalność ---
jb = stats.jarque_bera(e_fin.values)
sk, ku = stats.skew(e_fin.values), stats.kurtosis(e_fin.values, fisher=False)
sw = stats.shapiro(e_fin.values)


# --- test Pesarana CD ---
def pesaran_cd(Emat):
    n_, t_ = Emat.shape
    Rm = np.corrcoef(Emat); iu = np.triu_indices(n_, 1)
    CD = np.sqrt(2 * t_ / (n_ * (n_ - 1))) * Rm[iu].sum()
    return CD, 2 * (1 - stats.norm.cdf(abs(CD))), np.abs(Rm[iu]).mean()


CD, p_cd, abs_r = pesaran_cd(E)


# %%
#| label: tbl-diag
#| tbl-colwidths: [27, 31, 14, 12, 16]
#| tbl-cap: "Testy diagnostyczne reszt modelu FE-it"
diag = pd.DataFrame([
    ["Wooldridge (pierwsze różnice)", "brak autokorelacji", pl(F_wool, 2), pv(p_wool), f"F(1, {n_w - 1})"],
    ["Wooldridge (reszty within)", "brak autokorelacji", pl(z_war, 2), pv(p_war), "N(0, 1)"],
    ["Zmodyfikowany test Walda", "homoskedastyczność między miastami", pl(W_het, 1), pv(p_het), f"$\\chi^2$({N})"],
    ["Breusch–Pagan (Koenker)", "wariancja niezależna od X", pl(bp[0], 2), pv(bp[1]), f"$\\chi^2$({len(FIN)})"],
    ["Jarque–Bera", "normalność reszt", pl(jb.statistic, 2), pv(jb.pvalue), "$\\chi^2$(2)"],
    ["Shapiro–Wilk", "normalność reszt", pl(sw.statistic, 4), pv(sw.pvalue), "–"],
    ["Pesaran CD", "brak korelacji między miastami", pl(CD, 2), pv(p_cd), "N(0, 1)"],
], columns=["Test", "H$_0$", "Statystyka", "p", "Rozkład"])
show(diag, index=False)


# %%
#| label: fig-reszty
#| fig-cap: "Rozkład reszt modelu FE-it: histogram z gęstością rozkładu normalnego (lewy) i wykres kwantyl–kwantyl (prawy)."
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.8))
a1.hist(e_fin, bins=35, density=True, color=BLUE, edgecolor="white", linewidth=0.6)
xx = np.linspace(e_fin.min(), e_fin.max(), 200)
a1.plot(xx, stats.norm.pdf(xx, e_fin.mean(), e_fin.std()), color=INK, lw=1.5)
a1.set_xlabel("reszta"); a1.set_ylabel("gęstość")
(osm, osr), (sl, ic, _) = stats.probplot(e_fin.values, dist="norm")
a2.scatter(osm, osr, s=8, color=BLUE, edgecolor="white", linewidth=0.3)
a2.plot(osm, sl * osm + ic, color=INK, lw=1.2)
a2.set_xlabel("kwantyle teoretyczne N(0,1)"); a2.set_ylabel("kwantyle empiryczne")
plt.tight_layout(); plt.show()


# %%
rho = 1 + 2 * delta
q = p[[Y] + FIN]
qs = (q - rho * q.groupby(level=0).shift(1)).dropna()
m_co = PanelOLS(qs[Y], qs[FIN], entity_effects=True, time_effects=True).fit()
E_co = m_co.resids.values.reshape(N, T - 1)
wgt = pd.Series(np.repeat(1 / (E_co ** 2).mean(1), T - 1), index=qs.index)
m_fgls = PanelOLS(qs[Y], qs[FIN], entity_effects=True, time_effects=True, weights=wgt).fit()
m_fgls_c = PanelOLS(qs[Y], qs[FIN], entity_effects=True, time_effects=True, weights=wgt).fit(
    cov_type="clustered", cluster_entity=True)
e_fgls = m_fgls.resids * np.sqrt(wgt)
rho_after, z_after, p_after = within_ar_test(e_fgls, T - 1)
W_after, pW_after, _ = mod_wald(e_fgls.values.reshape(N, T - 1))

BW = int(np.floor(4 * (T / 100) ** (2 / 9)))
fits = {
    "klasyczne": m_fin,
    "White": PanelOLS(p[Y], p[FIN], entity_effects=True, time_effects=True).fit(cov_type="robust"),
    "Arellano (klastry)": PanelOLS(p[Y], p[FIN], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True),
    "Driscoll–Kraay": PanelOLS(p[Y], p[FIN], entity_effects=True, time_effects=True).fit(
        cov_type="kernel", kernel="bartlett", bandwidth=BW),
    "FGLS AR(1)+wagi": m_fgls,
    "FGLS, SE klastr.": m_fgls_c,
}


# %%
#| label: tbl-korekty
#| tbl-colwidths: [16, 14, 14, 14, 14, 14, 14]
#| tbl-cap: "Model FE-it: porównanie estymatorów i błędów standardowych (w nawiasach błędy standardowe)"
show(tab_models(fits, FIN), index=False)


# %%
#| label: tbl-pofgls
#| tbl-cap: "Testy reszt po transformacji AR(1) i ważeniu (FGLS)"
show(pd.DataFrame([
    ["Wooldridge (reszty within), H$_0$: brak autokorelacji", pl(z_after, 2), pv(p_after)],
    ["Zmodyfikowany test Walda, H$_0$: homoskedastyczność", pl(W_after, 2), pv(pW_after)],
], columns=["Test", "Statystyka", "p"]), index=False)


# %%
m_dk = fits["Driscoll–Kraay"]; m_cl = fits["Arellano (klastry)"]
lsdv = smf.ols(f"{Y} ~ " + " + ".join(FIN) + " + C(miasto) + C(rok)", data=df).fit()
b1, b2 = m_dk.params[FIN[0]], m_dk.params[FIN[1]]


# %%
#| output: asis
def term(b, se, name):
    sign = "-" if b < 0 else "+"
    return f"{sign} \\underset{{({plm(se, 4)})}}{{{plm(abs(b), 4)}}}\\,\\text{{{name}}}_{{it}}"
print("$$\n\\widehat{\\ln \\text{cena}}_{it} = \\hat\\mu_i + \\hat\\lambda_t "
      + term(b1, m_dk.std_errors[FIN[0]], "bezrobocie") + " "
      + term(b2, m_dk.std_errors[FIN[1]], "mieszk\\_na\\_1000") + ",\n$$")


# %%
#| label: tbl-final
#| tbl-colwidths: [20, 13, 14, 10, 13, 15, 15]
#| tbl-cap: "Ostateczny model statyczny FE-it (błędy standardowe Driscolla–Kraaya; dla porównania p-value z błędami Arellano)"
fin_tab = pd.DataFrame({
    "Zmienna": [NAZWY[v] for v in FIN],
    "Parametr": [pl(m_dk.params[v], 4) for v in FIN],
    "Błąd std. (D–K)": [pl(m_dk.std_errors[v], 4) for v in FIN],
    "t": [pl(m_dk.tstats[v], 2) for v in FIN],
    "p (D–K)": [pv(m_dk.pvalues[v]) for v in FIN],
    "p (Arellano)": [pv(m_cl.pvalues[v]) for v in FIN],
    "Efekt [%]": [pl((np.exp(m_dk.params[v]) - 1) * 100, 2) for v in FIN],
})
show(fin_tab, index=False)


# %%
r2_within = m_dk.rsquared; r2_incl = m_dk.rsquared_inclusive


# %%
#| label: fig-efekty
#| fig-cap: "Oszacowane efekty ustalone: wspólny efekt czasowy (lewy, zmiana ceny względem 2010 r. przy stałych zmiennych objaśniających) i efekty miast (prawy, odchylenie od średniej, wybrane miasta)."
yr = [0.0] + [lsdv.params[f"C(rok)[T.{r}]"] for r in range(2011, 2025)]
eff_t = (np.exp(pd.Series(yr, index=range(2010, 2025))) - 1) * 100
cty = {cname: 0.0 for cname in sorted(df.miasto.unique())}
for k_, v_ in lsdv.params.items():
    if k_.startswith("C(miasto)"):
        cty[k_.split("[T.")[1].rstrip("]")] = v_
eff_i = pd.Series(cty); eff_i = (np.exp(eff_i - eff_i.mean()) - 1) * 100
sel = pd.concat([eff_i.sort_values().head(5), eff_i.sort_values().tail(5)])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 3.0), gridspec_kw={"width_ratios": [1, 1.1]})
a1.plot(eff_t.index, eff_t.values, color=BLUE, marker="o", ms=3.5)
a1.set_ylabel("% względem 2010"); a1.set_xticks([2010, 2014, 2018, 2022])
cols = [RED if v < 0 else BLUE for v in sel.values]
a2.barh(sel.index, sel.values, color=cols, height=0.7)
a2.axvline(0, color=INK2, lw=0.8); a2.set_xlabel("% względem średniej"); a2.grid(axis="y", visible=False)
a2.tick_params(axis="y", labelsize=7.5)
plt.tight_layout(); plt.show()


# %%
#| label: tbl-odpornosc
#| tbl-cap: "Odporność wyników na zmiany granic administracyjnych (FE-it, błędy Driscolla–Kraaya)"
pr = p.drop(index=["Zielona Góra", "Opole"], level=0)
m_rob = PanelOLS(pr[Y], pr[FIN], entity_effects=True, time_effects=True).fit(
    cov_type="kernel", kernel="bartlett", bandwidth=BW)
show(tab_models({"Pełna próba (37 miast)": m_dk, "Bez Zielonej Góry i Opola (35)": m_rob}, FIN), index=False)


# %%
#| label: gmm-funkcja
def ab_gmm(data, y, exog, endog, id_="miasto", t_="rok", ylags=(2, 4), elags=(2, 3)):
    """Estymator GMM Arellano-Bonda (różnicowy), jedno- i dwukrokowy.
    Zwinięte instrumenty, zmienne zero-jedynkowe dla lat w równaniu w różnicach,
    korekta Windmeijera, testy AR(1)/AR(2) Arellano-Bonda, test Hansena."""
    data = data.sort_values([id_, t_])
    ids = data[id_].unique(); years = np.sort(data[t_].unique()); est_years = years[2:]
    Xs, Ys, Zs = [], [], []
    for i in ids:
        g = data[data[id_] == i].set_index(t_)
        rx, ry, rz = [], [], []
        for t in est_years:
            dums = [1.0 if t == s else 0.0 for s in est_years]
            rx.append([g.at[t - 1, y] - g.at[t - 2, y]]
                      + [g.at[t, v] - g.at[t - 1, v] for v in exog + endog] + dums)
            ry.append(g.at[t, y] - g.at[t - 1, y])
            z = [g.at[t - l, y] if (t - l) in g.index else 0.0 for l in range(ylags[0], ylags[1] + 1)]
            for v in endog:
                z += [g.at[t - l, v] if (t - l) in g.index else 0.0 for l in range(elags[0], elags[1] + 1)]
            z += [g.at[t, v] - g.at[t - 1, v] for v in exog] + dums
            rz.append(z)
        Xs.append(np.array(rx)); Ys.append(np.array(ry)); Zs.append(np.array(rz))
    names = ["L1." + y] + exog + endog + [f"rok{s}" for s in est_years]
    Ti = len(est_years); K_ = Xs[0].shape[1]; L_ = Zs[0].shape[1]
    H = 2 * np.eye(Ti) - np.eye(Ti, k=1) - np.eye(Ti, k=-1)
    ZX = sum(Z.T @ X for Z, X in zip(Zs, Xs)); Zy = sum(Z.T @ yy for Z, yy in zip(Zs, Ys))

    def est(A):
        Mi = np.linalg.inv(ZX.T @ A @ ZX)
        return Mi @ ZX.T @ A @ Zy, Mi

    A1 = np.linalg.pinv(sum(Z.T @ H @ Z for Z in Zs))
    b1, M1 = est(A1)
    u1 = [yy - X @ b1 for yy, X in zip(Ys, Xs)]
    S1 = sum(Z.T @ np.outer(u, u) @ Z for Z, u in zip(Zs, u1))
    V1r = M1 @ ZX.T @ A1 @ S1 @ A1 @ ZX @ M1
    A2 = np.linalg.pinv(S1)
    b2, M2 = est(A2)
    u2 = [yy - X @ b2 for yy, X in zip(Ys, Xs)]
    g2 = sum(Z.T @ u for Z, u in zip(Zs, u2))
    D = np.zeros((K_, K_))
    for k in range(K_):
        dW = -sum(Z.T @ (np.outer(X[:, k], u) + np.outer(u, X[:, k])) @ Z for Z, X, u in zip(Zs, Xs, u1))
        D[:, k] = -M2 @ ZX.T @ A2 @ dW @ A2 @ g2
    V2 = M2 + D @ M2 + M2 @ D.T + D @ V1r @ D.T  # korekta Windmeijera
    J = float(g2 @ A2 @ g2)

    def ar_test(j):
        num = s1 = 0.0; wX = np.zeros(K_); wZu = np.zeros(L_)
        for Z, X, u in zip(Zs, Xs, u2):
            w = np.r_[np.zeros(j), u[:-j]]
            num += w @ u; s1 += (w @ u) ** 2; wX += w @ X; wZu += Z.T @ u * (w @ u)
        z = num / np.sqrt(s1 - 2 * wX @ M2 @ ZX.T @ A2 @ wZu + wX @ V2 @ wX)
        return z, 2 * (1 - stats.norm.cdf(abs(z)))

    se = np.sqrt(np.diag(V2))
    return SimpleNamespace(
        params=pd.Series(b2, index=names), std_errors=pd.Series(se, index=names),
        pvalues=pd.Series(2 * (1 - stats.norm.cdf(np.abs(b2 / se))), index=names),
        cov=pd.DataFrame(V2, index=names, columns=names),
        J=J, dfJ=L_ - K_, pJ=1 - stats.chi2.cdf(J, L_ - K_), ar1=ar_test(1), ar2=ar_test(2),
        n_instr=L_, nobs=len(ids) * Ti)


# %%
# --- estymatory odniesienia: MNK i FE z opóźnioną zmienną zależną ---
dq = p.copy()
dq["L1.ln_cena"] = dq.groupby(level=0)[Y].shift(1)
dq = dq.dropna(subset=["L1.ln_cena"])
XD = ["L1.ln_cena"] + X_ALL
m_ols_d = PanelOLS(dq[Y], sm.add_constant(dq[XD]), time_effects=True).fit(cov_type="clustered", cluster_entity=True)
m_fe_d = PanelOLS(dq[Y], dq[XD], entity_effects=True, time_effects=True).fit(cov_type="clustered", cluster_entity=True)

# --- Anderson-Hsiao: pierwsze różnice, instrument ln cena_{t-2} ---
ah = p[[Y] + X_ALL].copy()
ah["L1"] = ah.groupby(level=0)[Y].shift(1); ah["L2"] = ah.groupby(level=0)[Y].shift(2)
dah = ah[[Y] + X_ALL + ["L1"]].groupby(level=0).diff()
dah["L2"] = ah["L2"]; dah = dah.dropna()
yd = pd.get_dummies(dah.index.get_level_values(1), prefix="r").astype(float); yd.index = dah.index
m_ah = IV2SLS(dah[Y], pd.concat([dah[X_ALL], yd], axis=1), dah[["L1"]].rename(columns={"L1": "L1.ln_cena"}),
              dah[["L2"]]).fit(cov_type="clustered", clusters=pd.Series(pd.factorize(dah.index.get_level_values(0))[0], index=dah.index))

# --- GMM Arellano-Bonda: model ogólny i eliminacja zmiennych ---
EXOG0 = ["ln_wyn", "bezrobocie", "saldo_migr_na_1000"]; ENDOG0 = ["mieszk_na_1000"]
g_full = ab_gmm(df, Y, EXOG0, ENDOG0)
ex, en = EXOG0.copy(), ENDOG0.copy(); gsteps = []; g_cur = g_full; k_ = 1
while True:
    vv_ = ex + en
    pmax = g_cur.pvalues[vv_].max(); vmax = g_cur.pvalues[vv_].idxmax()
    gsteps.append([str(k_), ", ".join(NAZWY[v] for v in vv_),
                   "; ".join(f"{NAZWY[v]}: {pv(g_cur.pvalues[v])}" for v in vv_),
                   NAZWY[vmax] if pmax > ALPHA else "– (koniec)"])
    if pmax <= ALPHA or len(vv_) == 1:
        break
    (ex if vmax in ex else en).remove(vmax)
    g_cur = ab_gmm(df, Y, ex, en); k_ += 1
g_fin = g_cur; DFIN = ex + en


# %%
#| label: tbl-dyn-kroki
#| tbl-cap: "Eliminacja zmiennych nieistotnych w modelu GMM Arellano–Bonda (dwukrokowy, błędy Windmeijera)"
show(pd.DataFrame(gsteps, columns=["Krok", "Zmienne (poza ln cena$_{t-1}$)", "p-value", "Usunięta zmienna"]), index=False)


# %%
#| label: tbl-dyn
#| tbl-colwidths: [20, 16, 16, 16, 16, 16]
#| tbl-cap: "Oszacowania modelu dynamicznego (zmienna zależna: ln cena 1 m$^2$; we wszystkich modelach efekty czasowe). W nawiasach błędy standardowe: dla MNK, FE i A–H grupowane po miastach, dla GMM dwukrokowe z korektą Windmeijera."
mods = {"MNK": m_ols_d, "FE": m_fe_d, "Anderson–Hsiao": m_ah, "GMM A–B ogólny": g_full, "GMM A–B końcowy": g_fin}
extra = {
    "Liczba obserwacji": [str(int(m_ols_d.nobs)), str(int(m_fe_d.nobs)), str(int(m_ah.nobs)), str(g_full.nobs), str(g_fin.nobs)],
    "Liczba instrumentów": ["–", "–", "1", str(g_full.n_instr), str(g_fin.n_instr)],
    "AR(1): z (p)": ["–", "–", "–", f"{pl(g_full.ar1[0], 2)} ({pv(g_full.ar1[1])})", f"{pl(g_fin.ar1[0], 2)} ({pv(g_fin.ar1[1])})"],
    "AR(2): z (p)": ["–", "–", "–", f"{pl(g_full.ar2[0], 2)} ({pv(g_full.ar2[1])})", f"{pl(g_fin.ar2[0], 2)} ({pv(g_fin.ar2[1])})"],
    "Hansen J (p)": ["–", "–", "–", f"{pl(g_full.J, 2)} ({pv(g_full.pJ)})", f"{pl(g_fin.J, 2)} ({pv(g_fin.pJ)})"],
}
show(tab_models(mods, XD, extra=extra), index=False)


# %%
gam = g_fin.params["L1.ln_cena"]; bw = g_fin.params["ln_wyn"]
lr = bw / (1 - gam)
grad = np.array([bw / (1 - gam) ** 2, 1 / (1 - gam)])
Vg = g_fin.cov.loc[["L1.ln_cena", "ln_wyn"], ["L1.ln_cena", "ln_wyn"]].values
se_lr = float(np.sqrt(grad @ Vg @ grad)); p_lr = 2 * (1 - stats.norm.cdf(abs(lr / se_lr)))
half = np.log(0.5) / np.log(gam)


# %%
#| output: asis
print("$$\n\\widehat{\\ln\\text{cena}}_{it} = "
      f"\\underset{{({plm(g_fin.std_errors['L1.ln_cena'], 3)})}}{{{plm(gam, 3)}}}\\,\\ln\\text{{cena}}_{{i,t-1}} + "
      f"\\underset{{({plm(g_fin.std_errors['ln_wyn'], 3)})}}{{{plm(bw, 3)}}}\\,\\ln\\text{{wyn}}_{{it}} + \\hat\\mu_i + \\hat\\lambda_t.\n$$")
