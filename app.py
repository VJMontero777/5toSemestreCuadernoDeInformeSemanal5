from flask import Flask, render_template, request, url_for
import pandas as pd, numpy as np, joblib, json, os, time
import matplotlib
matplotlib.use("Agg")  # backend sin GUI
import matplotlib.pyplot as plt

app = Flask(__name__)

# === Cargar artefactos entrenados ===
model  = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
feature_cols = json.load(open("feature_config.json"))["feature_cols"]

# --------- Utilidades ---------
def detect_cols(df):
    df.columns = [c.strip() for c in df.columns]
    low = [c.lower() for c in df.columns]
    t_idx = next(i for i, c in enumerate(low) if ("date" in c) or ("time" in c) or ("datetime" in c))
    y_idx = next(i for i, c in enumerate(low) if c.endswith("_mw") or c in ["mw","load","consumption","value"])
    return df.columns[t_idx], df.columns[y_idx]

def load_and_prepare(csv_path):
    df = pd.read_csv(csv_path)
    TIME_COL, Y_COL = detect_cols(df)
    ds = pd.to_datetime(df[TIME_COL], errors="coerce", utc=True).dt.tz_localize(None)
    df = pd.DataFrame({"ds": ds, "y": pd.to_numeric(df[Y_COL], errors="coerce")}).dropna()
    df = df.groupby("ds", as_index=False)["y"].mean().sort_values("ds")
    df = df.set_index("ds").resample("H").mean()
    df["y"] = df["y"].interpolate(limit_direction="both")
    return df.reset_index()[["ds","y"]]

def _ensure_all_features_exist(d):
    for c in feature_cols:
        if c not in d.columns:
            d[c] = 0.0
    return d

def build_features_like_training(dframe):
    d = dframe.copy()
    if "hour"  in feature_cols: d["hour"]  = d["ds"].dt.hour
    if "dow"   in feature_cols: d["dow"]   = d["ds"].dt.dayofweek
    if "month" in feature_cols: d["month"] = d["ds"].dt.month

    for col in feature_cols:
        if col.startswith("lag_"):
            try:
                L = int(col.split("_", 1)[1])
                d[col] = d["y"].shift(L)
            except Exception:
                d[col] = np.nan

    for col in feature_cols:
        if col.startswith("roll_mean_"):
            try:
                W = int(col.split("_", 2)[2])
                d[col] = d["y"].shift(1).rolling(W, min_periods=1).mean()
            except Exception:
                d[col] = np.nan

    for col in feature_cols:
        if col.startswith("roll_") and not col.startswith("roll_mean_"):
            try:
                W = int(col.split("_", 1)[1])
                d[col] = d["y"].shift(1).rolling(W, min_periods=1).mean()
            except Exception:
                d[col] = np.nan

    d[feature_cols] = d[feature_cols].ffill().bfill()
    d = _ensure_all_features_exist(d)
    return d[["ds","y"] + feature_cols]

def forecast_next_24(df):
    last = df.copy()
    preds = []
    for _ in range(24):
        feats = build_features_like_training(last)
        row = feats.iloc[[-1]]
        Xs = scaler.transform(row[feature_cols])
        yhat = float(model.predict(Xs)[0])
        next_time = last["ds"].iloc[-1] + pd.Timedelta(hours=1)
        preds.append({"ds": next_time, "yhat": yhat})
        last = pd.concat([last, pd.DataFrame([{"ds": next_time, "y": yhat}])], ignore_index=True)
        last = last.set_index("ds").asfreq("H").reset_index()
    return pd.DataFrame(preds)

# --------- Rutas ---------
@app.route("/", methods=["GET","POST"])
def index():
    msg = None
    plot_url = None
    ver = int(time.time())

    if request.method == "POST":
        f = request.files.get("file")
        if f:
            path = "sample.csv"
            f.save(path)
            try:
                df = load_and_prepare(path)
                fcst = forecast_next_24(df)

                last_real = df.tail(24)
                os.makedirs("static", exist_ok=True)
                plt.figure(figsize=(10,4))
                plt.plot(last_real["ds"], last_real["y"], label="Últimas 24h (real)")
                plt.plot(fcst["ds"], fcst["yhat"], label="Próximas 24h (pred)")
                plt.legend(); plt.tight_layout()
                plt.savefig("static/out.png", dpi=120); plt.close()

                # >>> clave para que el HTML muestre la imagen
                plot_url = url_for("static", filename="out.png", v=ver)

                msg = "Pronóstico generado."
            except Exception as e:
                msg = f"Error: {e}"

    return render_template("index.html", msg=msg, ver=ver, plot_url=plot_url)

if __name__ == "__main__":
    app.run(debug=True)
