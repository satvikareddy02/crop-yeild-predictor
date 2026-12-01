import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# Load Liberation Serif if available on the system; otherwise use default serif font
font_loaded = False
for s in ("Regular", "Bold", "Italic"):
    font_path = f"/usr/share/fonts/truetype/liberation/LiberationSerif-{s}.ttf"
    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
        font_loaded = True

plt.rcParams.update({
    "font.family": "Liberation Serif" if font_loaded else "serif",
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BLUE, RED, GREEN, GREY = "#1F4E9C", "#C0392B", "#2E7D32", "#7F7F7F"
OUT = "/tmp/cy/"
os.makedirs(OUT, exist_ok=True)


def banner(text):
    print("\n" + "=" * 64)
    print(text)
    print("=" * 64)


# ---------------------------------------------------------------- STEP 1
def make_dataset(n=200, seed=42):
    """Simulated seasonal records: rainfall (mm), mean temperature (C), yield (t/ha)."""
    rng = np.random.default_rng(seed)
    rain = rng.uniform(300, 1500, n)
    temp = np.clip(rng.normal(24, 4.0, n) + 0.002 * (rain - 900), 15, 33)
    y = (
        8.0
        - 5.0e-6 * (rain - 950) ** 2
        - 0.030 * (temp - 24) ** 2
        - 0.00025 * (rain - 950) * (temp - 24)
        + rng.normal(0, 0.45, n)
    )
    return pd.DataFrame({
        "rainfall_mm": rain.round(1),
        "temp_c": temp.round(1),
        "yield_tha": y.round(2),
    })


banner("STEP 1: LOAD AND SUMMARISE THE DATASET")
df = make_dataset()
df.to_csv(os.path.join(OUT, "crop_data.csv"), index=False)
print(f"Records: {len(df)}   Columns: {list(df.columns)}\n")
print(df.head(6).to_string(index=False))
print("\nSummary statistics:")
print(df.describe().loc[["mean", "std", "min", "max"]].round(2).to_string())

r_rain = np.corrcoef(df.rainfall_mm, df.yield_tha)[0, 1]
r_temp = np.corrcoef(df.temp_c, df.yield_tha)[0, 1]
print(f"\nLinear correlation  rainfall vs yield    : r = {r_rain:6.3f}")
print(f"Linear correlation  temperature vs yield : r = {r_temp:6.3f}")
print("(weak linear r hides a strong curved relationship - see Step 2)")

# ---------------------------------------------------------------- STEP 2
banner("STEP 2: SCATTER PLOT - LOOK FOR NON-LINEAR TRENDS")
bins = [300, 500, 700, 900, 1100, 1300, 1500]
df["band"] = pd.cut(df.rainfall_mm, bins, include_lowest=True)
tab = df.groupby("band", observed=True).yield_tha.agg(["count", "mean"]).round(2)

print("Mean yield by rainfall band:")
print(f"{'Rainfall band (mm)':<22}{'Records':>8}{'Mean yield (t/ha)':>20}")
for band, row in tab.iterrows():
    print(f"{str(band):<22}{int(row['count']):>8}{row['mean']:>20.2f}")

peak = tab["mean"].idxmax()
print(f"\nHighest mean yield is in the {peak} mm band; yield falls on both sides.")
df = df.drop(columns="band")

fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
sc = ax.scatter(df.rainfall_mm, df.yield_tha, c=df.temp_c, cmap="viridis", s=22, edgecolor="none")
m, c = np.polyfit(df.rainfall_mm, df.yield_tha, 1)
xs = np.linspace(300, 1500, 100)
ax.plot(xs, m * xs + c, color=RED, lw=2, label="Straight-line fit")
ax.set_xlabel("Rainfall (mm)")
ax.set_ylabel("Yield (tonnes per hectare)")
cb = fig.colorbar(sc, ax=ax)
cb.set_label("Mean temperature (°C)")
ax.legend(frameon=False)
fig.savefig(os.path.join(OUT, "fig_scatter_rain.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
ax.scatter(df.temp_c, df.yield_tha, color=BLUE, s=20, alpha=0.8, edgecolor="none")
ax.set_xlabel("Mean temperature (°C)")
ax.set_ylabel("Yield (tonnes per hectare)")
fig.savefig(os.path.join(OUT, "fig_scatter_temp.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved: fig_scatter_rain.png, fig_scatter_temp.png")

# ---------------------------------------------------------------- STEP 3
X = df[["rainfall_mm", "temp_c"]].values
y = df.yield_tha.values
n = len(y)


def build(degree, interaction=True):
    return make_pipeline(
        PolynomialFeatures(degree, include_bias=False, interaction_only=not interaction),
        StandardScaler(),
        LinearRegression(),
    )


def metrics(model, X, y):
    model.fit(X, y)
    pred = model.predict(X)
    p = model.named_steps["polynomialfeatures"].n_output_features_
    sse = np.sum((y - pred) ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    r2 = 1 - sse / sst
    adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    rmse = np.sqrt(sse / n)
    cv = cross_val_score(
        build(model.named_steps["polynomialfeatures"].degree),
        X,
        y,
        cv=KFold(5, shuffle=True, random_state=1),
        scoring="r2",
    ).mean()
    return dict(p=p, r2=r2, adj=adj, rmse=rmse, cv=cv, pred=pred, sse=sse, model=model)


banner("STEP 3: POLYNOMIAL REGRESSION - R-SQUARED vs ADJUSTED R-SQUARED")
res = {}
for d in (1, 2, 3, 4):
    res[d] = metrics(build(d), X, y)

print(f"{'Degree':<8}{'Terms':>6}{'R2':>9}{'Adj R2':>10}{'RMSE':>9}{'CV R2':>9}{'R2-AdjR2':>11}")
for d, r in res.items():
    print(
        f"{d:<8}{r['p']:>6}{r['r2']:>9.4f}{r['adj']:>10.4f}"
        f"{r['rmse']:>9.4f}{r['cv']:>9.4f}{r['r2'] - r['adj']:>11.4f}"
    )

# Parsimony rule fixed in advance: accept a higher degree only if Adj R2 rises by > 0.005
best = 2
if res[3]["adj"] - res[2]["adj"] > 0.005 and res[3]["cv"] >= res[2]["cv"]:
    best = 3

print("\nR2 never decreases when terms are added, so it cannot judge the model alone.")
print("Adjusted R2 penalises extra terms and cross-validated R2 tests unseen data.")
for d in (2, 3, 4):
    dadj = res[d]["adj"] - res[d - 1]["adj"]
    verdict = "IMPROVES" if dadj > 0.005 else "no real gain"
    print(f"Degree {d - 1} -> {d}: change in Adj R2 = {dadj:+.4f}  ({verdict})")
print(f"\nSelected model (simplest degree 2 or 3 that clearly improves Adj R2): DEGREE {best}")

fig, ax = plt.subplots(figsize=(6.2, 3.9), dpi=200)
ds = list(res)
ax.plot(ds, [res[d]["r2"] for d in ds], "o-", color=BLUE, lw=2, label="R²")
ax.plot(ds, [res[d]["adj"] for d in ds], "s-", color=RED, lw=2, label="Adjusted R²")
ax.plot(ds, [res[d]["cv"] for d in ds], "^--", color=GREEN, lw=2, label="5-fold CV R²")
ax.set_xticks(ds)
ax.set_xlabel("Polynomial degree")
ax.set_ylabel("Score")
ax.legend(frameon=False, loc="lower right")
fig.savefig(os.path.join(OUT, "fig_r2.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- STEP 4
banner("STEP 4: INTERACTION EFFECT (RAINFALL x TEMPERATURE)")
rain_c = (df.rainfall_mm - df.rainfall_mm.mean()) / df.rainfall_mm.std()
temp_c = (df.temp_c - df.temp_c.mean()) / df.temp_c.std()
names = ["Intercept", "rainfall", "temp", "rainfall^2", "rainfall x temp", "temp^2"]
Z = np.column_stack([np.ones(n), rain_c, temp_c, rain_c ** 2, rain_c * temp_c, temp_c ** 2])

beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
resid_q = y - Z @ beta
dof = n - Z.shape[1]
s2 = resid_q @ resid_q / dof
se = np.sqrt(np.diag(s2 * np.linalg.inv(Z.T @ Z)))
tval = beta / se
pval = 2 * stats.t.sf(np.abs(tval), dof)

print("Degree-2 model on standardised inputs:")
print(f"{'Term':<18}{'Coefficient':>12}{'Std error':>11}{'t':>9}{'p-value':>11}")
for nm, b, s_, t_, p_ in zip(names, beta, se, tval, pval):
    pv = "<0.0001" if p_ < 1e-4 else f"{p_:.4f}"
    print(f"{nm:<18}{b:>12.4f}{s_:>11.4f}{t_:>9.2f}{pv:>11}")

Zr = Z[:, [0, 1, 2, 3, 5]]
br, *_ = np.linalg.lstsq(Zr, y, rcond=None)
sse_r = np.sum((y - Zr @ br) ** 2)
sse_f = resid_q @ resid_q
F = (sse_r - sse_f) / (sse_f / dof)
pF = stats.f.sf(F, 1, dof)
r2_r = 1 - sse_r / np.sum((y - y.mean()) ** 2)

print(f"\nPartial F-test for the interaction term: F(1,{dof}) = {F:.2f}, p = {pF:.4g}")
print(f"R2 without interaction = {r2_r:.4f}   R2 with interaction = {res[2]['r2']:.4f}")
print("Interaction is significant." if pF < 0.05 else "Interaction is not significant.")

# ---------------------------------------------------------------- STEP 5
banner("STEP 5: RESIDUAL ANALYSIS OF THE SELECTED MODEL")
mdl = res[best]["model"]
fitted = res[best]["pred"]
e = y - fitted

sw = stats.shapiro(e)
dw = np.sum(np.diff(e) ** 2) / np.sum(e ** 2)
aux = np.column_stack([np.ones(n), fitted, fitted ** 2])
g, *_ = np.linalg.lstsq(aux, e ** 2, rcond=None)
r2_aux = 1 - np.sum((e ** 2 - aux @ g) ** 2) / np.sum((e ** 2 - (e ** 2).mean()) ** 2)
lm = n * r2_aux
p_bp = stats.chi2.sf(lm, 2)
rho, p_rho = stats.spearmanr(np.abs(e), fitted)

print(f"Mean of residuals            : {e.mean():10.5f}   (should be about 0)")
print(f"Std. deviation of residuals  : {e.std(ddof=1):10.4f}")
print(f"Smallest / largest residual  : {e.min():8.3f} / {e.max():.3f}")
print(
    f"Shapiro-Wilk normality test  : W = {sw.statistic:.4f}, p = {sw.pvalue:.4f}  -> "
    f"{'residuals look normal' if sw.pvalue > 0.05 else 'normality doubtful'}"
)
print(f"Durbin-Watson statistic      : {dw:.3f}  (about 2 = no autocorrelation)")
print(
    f"Breusch-Pagan style LM test  : LM = {lm:.3f}, p = {p_bp:.4f}  -> "
    f"{'constant variance' if p_bp > 0.05 else 'variance changes'}"
)
print(f"Spearman |resid| vs fitted   : rho = {rho:.3f}, p = {p_rho:.4f}")
within = np.mean(np.abs(e) < 2 * e.std(ddof=1)) * 100
print(f"Residuals within 2 std. dev. : {within:.1f}%")
print(
    "\nConclusion: errors are randomly scattered around zero."
    if (sw.pvalue > 0.05 and p_bp > 0.05)
    else "\nConclusion: some structure remains in the errors - review the model."
)

fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), dpi=200)
axs[0, 0].scatter(fitted, e, s=14, color=BLUE, alpha=0.8, edgecolor="none")
axs[0, 0].axhline(0, color=RED, lw=1.5)
axs[0, 0].set_xlabel("Fitted yield (t/ha)")
axs[0, 0].set_ylabel("Residual")
axs[0, 0].set_title("(a) Residuals vs fitted")

axs[0, 1].hist(e, bins=18, color=BLUE, alpha=0.85, edgecolor="white")
axs[0, 1].set_xlabel("Residual")
axs[0, 1].set_ylabel("Frequency")
axs[0, 1].set_title("(b) Histogram of residuals")

(osm, osr), (sl, ic, _) = stats.probplot(e, dist="norm")
axs[1, 0].scatter(osm, osr, s=14, color=BLUE, edgecolor="none")
axs[1, 0].plot(osm, sl * np.asarray(osm) + ic, color=RED, lw=1.5)
axs[1, 0].set_xlabel("Theoretical quantiles")
axs[1, 0].set_ylabel("Sample quantiles")
axs[1, 0].set_title("(c) Normal Q-Q plot")

axs[1, 1].scatter(df.rainfall_mm, e, s=14, color=BLUE, alpha=0.8, edgecolor="none")
axs[1, 1].axhline(0, color=RED, lw=1.5)
axs[1, 1].set_xlabel("Rainfall (mm)")
axs[1, 1].set_ylabel("Residual")
axs[1, 1].set_title("(d) Residuals vs rainfall")

fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_residuals.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)

# Fitted curves (temperature held at its mean)
xs = np.linspace(300, 1500, 200)
tm = df.temp_c.mean()
grid = np.column_stack([xs, np.full_like(xs, tm)])

fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
ax.scatter(df.rainfall_mm, y, s=14, color=GREY, alpha=0.6, edgecolor="none", label="Observed")
for d, col, ls in ((1, RED, "--"), (2, GREEN, "-"), (3, BLUE, "-.")):
    ax.plot(xs, res[d]["model"].predict(grid), color=col, ls=ls, lw=2, label=f"Degree {d}")
ax.set_xlabel("Rainfall (mm), temperature held at mean")
ax.set_ylabel("Yield (tonnes per hectare)")
ax.legend(frameon=False)
fig.savefig(os.path.join(OUT, "fig_fit.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)

# Actual vs Predicted plot
fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=200)
ax.scatter(y, fitted, s=14, color=BLUE, alpha=0.8, edgecolor="none")
lim = [min(y.min(), fitted.min()) - 0.2, max(y.max(), fitted.max()) + 0.2]
ax.plot(lim, lim, color=RED, lw=1.5)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("Actual yield (t/ha)")
ax.set_ylabel("Predicted yield (t/ha)")
fig.savefig(os.path.join(OUT, "fig_pred_actual.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)

# Contour response surface
rg, tg = np.meshgrid(np.linspace(300, 1500, 120), np.linspace(14, 34, 120))
zg = mdl.predict(np.column_stack([rg.ravel(), tg.ravel()])).reshape(rg.shape)

fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=200)
cs = ax.contourf(rg, tg, zg, levels=14, cmap="YlGn")
fig.colorbar(cs, ax=ax).set_label("Predicted yield (t/ha)")
ax.contour(rg, tg, zg, levels=14, colors="k", linewidths=0.3)
ax.set_xlabel("Rainfall (mm)")
ax.set_ylabel("Mean temperature (°C)")
fig.savefig(os.path.join(OUT, "fig_surface.png"), bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- STEP 6
banner("STEP 6: PREDICTIONS WITH THE FINAL MODEL")
cases = [(450, 20), (700, 22), (950, 24), (1200, 26), (1450, 30), (950, 32)]
print(f"{'Rainfall (mm)':>14}{'Temp (C)':>10}{'Predicted yield (t/ha)':>26}")
for rr, tt in cases:
    print(f"{rr:>14}{tt:>10}{mdl.predict([[rr, tt]])[0]:>26.2f}")

i = np.argmax(zg)
print(
    f"\nBest predicted yield on the grid: {zg.flat[i]:.2f} t/ha at "
    f"{rg.flat[i]:.0f} mm rainfall and {tg.flat[i]:.1f} C"
)
sub = mdl.predict(np.column_stack([xs, np.full_like(xs, 24.0)]))
print(f"At 24 C the yield peaks near {xs[np.argmax(sub)]:.0f} mm and falls beyond it (diminishing returns).")
print("\nDone.")