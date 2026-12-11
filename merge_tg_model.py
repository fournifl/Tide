import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from datetime import timedelta
from scipy.optimize import minimize_scalar


def compute_time_shift(overlap):
    # lags = np.arange(0, 1, 0.1)  # hours
    m = overlap['model']
    g = overlap['tg'] - delta_model_tg
    t = ((overlap.index - overlap.index[0]).total_seconds() / 3600).values   # hours
    cs = CubicSpline(t, g)

    def rmse(lag_h):
        # compare model(t) with gauge(t - lag); positive lag = model late
        ok = (t - lag_h >= t[0]) & (t - lag_h <= t[-1])
        r = m[ok] - cs(t[ok] - lag_h)
        r = r - r.mean()                  # absorbs any remaining datum offset
        return np.sqrt(np.mean(r**2))

    # coarse scan first, to avoid a local minimum
    scan = np.arange(-90, 91, 1)          # minutes
    best0 = scan[np.argmin([rmse(x / 60) for x in scan])]

    res = minimize_scalar(rmse, bounds=((best0 - 5) / 60, (best0 + 5) / 60), method="bounded")
    print(f"lag = {res.x * 60:.1f} min, RMSE = {res.fun:.4f} m, RMSE at 0 lag = {rmse(0):.4f} m")

    return res


def correct_model_overlap_from_time_shift(overlap, res):

    lag_min = res.x * 60          # from the optimizer, in minutes (positive = model late)

    s = overlap["model"].dropna()    # hourly UTC series, tz-aware index
    t = (s.index - s.index[0]).total_seconds().values / 3600   # hours since start
    cs = CubicSpline(t, s.values)

    # Target times: the gauge timestamps (or any regular grid you want)
    target = overlap.index
    tt = (target - s.index[0]).total_seconds().values / 3600

    # Evaluate the model at t + lag, only inside the model's time range
    tq = tt + lag_min / 60
    ok = (tq >= t[0]) & (tq <= t[-1])

    model_shifted = pd.Series(np.where(ok, cs(np.clip(tq, t[0], t[-1])), np.nan),
                              index=target, name="model_shifted")

    return model_shifted


def correct_model_from_time_shift(df_model, lag_h, col="zos"):
    """
    Shift the model by lag_h hours (positive = model was late, so we pull it back)
    and return a copy of df_model with a new column f"{col}_shifted" on the same timestamps.
    """
    df = df_model.sort_values("time").reset_index(drop=True)
    t0 = df["time"].iloc[0]

    valid = df[["time", col]].dropna()
    t = (valid["time"] - t0).dt.total_seconds().values / 3600     # hours since start
    cs = CubicSpline(t, valid[col].values)

    tt = (df["time"] - t0).dt.total_seconds().values / 3600
    tq = tt + lag_h                                               # corrected(t) = model(t + lag)
    ok = (tq >= t[0]) & (tq <= t[-1])

    out = df.copy()
    out[f"{col}_shifted"] = np.where(ok, cs(np.clip(tq, t[0], t[-1])), np.nan)
    return out



# read tg data
df_tg = pd.read_csv('cascais_tg.csv')
df_tg['time'] = pd.to_datetime(df_tg['time'])

# convert tg data relative to ZH
df_tg['value'] = df_tg['value'] + 2.0

# read model data
df_model = pd.read_csv('caparica_ssh_model.csv')
df_model['time'] = pd.to_datetime(df_model['time']).dt.tz_localize("UTC")

# keep only the overlap
a = df_tg.set_index("time")["value"]
b = df_model.set_index("time")["zos"]

overlap = pd.concat([a.rename("tg"), b.rename("model")], axis=1, join="inner")

# vertical delta
mean_tg = np.mean(a)
mean_model = np.mean(b)
delta_model_tg = mean_model - mean_tg

# compute time shift
res = compute_time_shift(overlap)

# apply time shift to model on overlaps (just to compute then statstics of diff)
model_shifted = correct_model_overlap_from_time_shift(overlap, res)
d = (model_shifted - overlap["tg"]).dropna()
print('sanity check \n', np.sqrt(((d - d.mean())**2).mean()))   # should be close to res.fun

# apply time shift to model (this is the one used then by the merging og tg and model water level)
df_model_shifted = correct_model_from_time_shift(df_model, res.x)

# apply vertical correction to model
df_model_shifted["zos_shifted"] -= delta_model_tg

# merge data: take tide gauge data if available, model otherwise
g = df_tg.set_index("time")["value"].rename("tg")                 # already in ZH, UTC
m = df_model_shifted.set_index("time")["zos_shifted"].rename("model")
merged = pd.concat([g, m], axis=1, join="outer").sort_index()
merged["merge"] = merged["tg"].fillna(merged["model"])
merged["source"] = np.where(merged["tg"].notna(), "tg", "model")
print(merged["source"].value_counts())

# save to csv
merged.to_csv("caparica_merge_tg_model_details.csv")

# rename column merge, and time index
merged = merged.rename(columns={
    "merge": "value",
})
merged = merged.rename_axis("date")
merged.index = merged.index.tz_localize(None)   
merged.to_csv("caparica_merge_tg_model.csv", columns=['value'])



fig, ax = plt.subplots(2, 1, figsize=(22, 10))
ax[0].plot(df_tg['time'], df_tg['value'], 'c', label='tg', linewidth=2.5)
ax[0].plot(df_model['time'], df_model['zos'] - delta_model_tg, 'b', label='model')
# ax[0].plot(df_model['time'] - timedelta(res.x /24), df_model['zos'] - delta_model_tg, 'b--', label='model phase t corrected', linewidth=1)
# ax[0].plot(model_shifted.index, model_shifted, 'm', label='scvfdc')
ax[0].plot(df_model_shifted["time"], df_model_shifted["zos_shifted"], "b--", label="model shifted")
# ax.plot(merged.index, merged["value"], "m-.", label="merge")
ax[0].set_ylabel('Sea level relative to ZH (m)')
ax[0].legend()
ax[0].grid(True)
ax[0].set_title("Water level from Caparica's tide gauge and from the CMEMS product 'Atlantic-Iberian Biscay Irish- Ocean Physics Analysis and Forecast'")

ax[1].plot(df_tg['time'], df_tg['value'], 'c', label='tg', linewidth=2.5)
ax[1].plot(df_model['time'], df_model['zos'] - delta_model_tg, 'b', label='model')
ax[1].plot(df_model_shifted["time"], df_model_shifted["zos_shifted"], "b--", label="model shifted")
ax[1].set_ylabel('Sea level relative to ZH (m)')
ax[1].set_title("Zoom between 2026/03/19 anf 2026/03/21")
ax[1].set_xlim([datetime(2026, 3, 19), datetime(2026, 3, 21)])
ax[1].legend()
ax[1].grid(True)



plt.show()
