import os
import json
import warnings
import requests
import numpy as np
import pandas as pd
from datetime import timedelta
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

print("=== STARTING DAILY UPDATE PIPELINE (ARIMA(1,1,1) Primary Model) ===")

# พิกัดสนามกีฬาจังหวัดพะเยา
LAT, LON = 19.1665, 99.9019
HISTORY_CSV = "dataset_final_features.csv"
OUTPUT_JSON = "forecast_output.json"

# ค่า RMSE และ MAE รายวันจากการประเมินโมเดลหลัก ARIMA(1, 1, 1) บนชุดทดสอบ 80/20
ARIMA_HORIZON_RMSE = {1: 8.69, 2: 12.15, 3: 14.72, 4: 17.44, 5: 20.00, 6: 22.02, 7: 23.95}
ARIMA_HORIZON_MAE  = {1: 4.34, 2: 6.60,  3: 8.31,  4: 9.85,  5: 10.85, 6: 11.63, 7: 12.27}

# ค่าอ้างอิงโมเดลเปรียบเทียบ (Benchmark Models) สำหรับแสดงผลใน Dashboard
XGBOOST_HORIZON_RMSE = {1: 8.17,  2: 12.97, 3: 13.52, 4: 17.62, 5: 22.24, 6: 24.19, 7: 23.78}
LSTM_HORIZON_RMSE    = {1: 15.04, 2: 16.81, 3: 18.23, 4: 19.40, 5: 20.82, 6: 21.83, 7: 22.68}
LSTM_HORIZON_MAE     = {1: 7.79,  2: 8.63,  3: 9.23,  4: 9.58,  5: 10.14, 6: 10.62, 7: 11.04}


def get_aqi_status(pm25):
    if pm25 <= 15.0:
        return "Very Good", "ดีมาก"
    elif pm25 <= 25.0:
        return "Good", "ดี"
    elif pm25 <= 37.5:
        return "Moderate", "ปานกลาง"
    elif pm25 <= 75.0:
        return "Unhealthy for Sensitive Groups", "เริ่มมีผลกระทบต่อสุขภาพ"
    else:
        return "Unhealthy", "มีผลกระทบต่อสุขภาพ"


def fetch_realtime_pm25_history(past_days=90):
    """ดึงข้อมูล PM2.5 รายชั่วโมงย้อนหลัง 90 วันจาก Open-Meteo แล้วสรุปเป็นอนุกรมเวลารายวัน"""
    air_url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={LAT}&longitude={LON}&hourly=pm2_5&past_days={past_days}&forecast_days=1&timezone=Asia%2FBangkok"
    )
    res_air = requests.get(air_url, timeout=25)
    res_air.raise_for_status()
    data = res_air.json()

    df_air = pd.DataFrame({
        "datetime": pd.to_datetime(data["hourly"]["time"]),
        "pm25": pd.to_numeric(data["hourly"]["pm2_5"], errors="coerce")
    })

    # ใช้เวลาปัจจุบันตามโซนเวลาไทย
    now_th = pd.Timestamp.now(tz="Asia/Bangkok").tz_localize(None)
    df_air = df_air[df_air["datetime"] <= now_th].dropna(subset=["pm25"]).copy()

    df_air["date"] = df_air["datetime"].dt.normalize()
    df_daily = (
        df_air.groupby("date", as_index=False)["pm25"]
        .mean()
        .sort_values("date")
        .reset_index(drop=True)
    )
    return df_daily


def build_continuous_series(df_recent):
    """รวมข้อมูลย้อนหลังจาก CSV (หากวันที่ต่อเนื่องกัน) และจัดเรียงความถี่รายวันให้พร้อมเข้าโมเดล ARIMA"""
    df_combined = df_recent.copy()

    if os.path.exists(HISTORY_CSV):
        try:
            df_hist = pd.read_csv(HISTORY_CSV)
            date_col = next((c for c in df_hist.columns if c.lower() in ["date", "datetime", "timestamp"]), None)
            pm_col = next((c for c in df_hist.columns if c.lower() in ["pm25", "pm2.5", "pm2_5"]), None)
            if date_col and pm_col:
                df_h = pd.DataFrame({
                    "date": pd.to_datetime(df_hist[date_col]).dt.normalize(),
                    "pm25": pd.to_numeric(df_hist[pm_col], errors="coerce")
                }).dropna()
                df_h = df_h.groupby("date", as_index=False)["pm25"].mean()

                # ผสานเฉพาะกรณีที่ช่วงรอยต่อไม่ห่างเกิน 14 วัน เพื่อไม่ให้เกิดเส้นเชื่อมหลอกตาในอนุกรมเวลา
                gap_days = (df_recent["date"].min() - df_h["date"].max()).days
                if gap_days <= 14:
                    df_combined = (
                        pd.concat([df_h, df_recent], ignore_index=True)
                        .drop_duplicates(subset=["date"], keep="last")
                        .sort_values("date")
                        .reset_index(drop=True)
                    )
                    print(f"      ผสานฐานข้อมูลย้อนหลังสำเร็จ (รวมทั้งหมด {len(df_combined)} วัน)")
                else:
                    print(f"      ใช้ข้อมูลอนุกรมเวลาล่าสุดจาก Open-Meteo จำนวน {len(df_combined)} วันต่อเนื่อง")
        except Exception as exc:
            print(f"      [WARN] ข้ามการอ่านไฟล์ประวัติ ({exc}) ใช้ข้อมูลจาก Open-Meteo แทน")

    series = df_combined.set_index("date")["pm25"].asfreq("D")
    series = series.interpolate(method="linear").ffill().bfill()
    return series


def run_update():
    try:
        print("[1/3] กำลังดึงข้อมูลอนุกรมเวลา PM2.5 ล่าสุดจาก Open-Meteo (ย้อนหลัง 90 วัน)...")
        df_recent = fetch_realtime_pm25_history(past_days=90)
        ts_series = build_continuous_series(df_recent)

        latest_date = ts_series.index[-1]
        current_pm25 = round(float(ts_series.iloc[-1]), 1)
        print(f"      วันที่ล่าสุด: {latest_date.strftime('%Y-%m-%d')} | PM2.5 ปัจจุบัน: {current_pm25} µg/m³")

        print("[2/3] กำลังประมวลผลและปรับค่าสมการโมเดลหลัก ARIMA(1, 1, 1)...")
        model = ARIMA(ts_series, order=(1, 1, 1))
        fitted = model.fit()

        preds = np.asarray(fitted.forecast(steps=7), dtype=float)
        ar_l1 = round(float(fitted.params.get("ar.L1", 0.0)), 4)
        ma_l1 = round(float(fitted.params.get("ma.L1", 0.0)), 4)
        sigma2 = round(float(fitted.params.get("sigma2", 0.0)), 2)
        aic_val = round(float(fitted.aic), 2)

        print(f"      พารามิเตอร์ล่าสุด -> AR(1): {ar_l1}, MA(1): {ma_l1}, AIC: {aic_val}")

        print("[3/3] กำลังพยากรณ์ล่วงหน้า 7 วัน และอัปเดต forecast_output.json...")
        forecast_list = []
        for h in range(1, 8):
            pred = max(0.0, float(preds[h - 1]))
            rmse = ARIMA_HORIZON_RMSE[h]
            ci_low = max(0.0, pred - 1.645 * rmse)
            ci_high = pred + 1.645 * rmse
            status_en, status_th = get_aqi_status(pred)
            fc_date = (latest_date + timedelta(days=h)).strftime("%Y-%m-%d")

            forecast_list.append({
                "horizon": f"t+{h}",
                "forecast_date": fc_date,
                "pm25_pred": round(pred, 2),
                "ci_lower_90": round(ci_low, 2),
                "ci_upper_90": round(ci_high, 2),
                "status_en": status_en,
                "status_th": status_th
            })

        comparison_rows = []
        for h in range(1, 8):
            comparison_rows.append({
                "horizon": f"t+{h}",
                "arima_rmse": ARIMA_HORIZON_RMSE[h],
                "arima_mae": ARIMA_HORIZON_MAE[h],
                "xgboost_rmse": XGBOOST_HORIZON_RMSE[h],
                "lstm_rmse": LSTM_HORIZON_RMSE[h],
                "lstm_mae": LSTM_HORIZON_MAE[h]
            })

        output_data = {
            "metadata": {
                "location": "Phayao Stadium",
                "latitude": LAT,
                "longitude": LON,
                "last_updated": latest_date.strftime("%Y-%m-%d"),
                "current_pm25": current_pm25,
                "unit": "µg/m³",
                "primary_model": "ARIMA(1, 1, 1)",
                "benchmark_models": ["XGBoost v2", "LSTM"],
                "system_status": "Operational (Real-time Open-Meteo + ARIMA(1, 1, 1))"
            },
            "arima_diagnostics": {
                "order": [1, 1, 1],
                "history_days_used": int(len(ts_series)),
                "ar_l1": ar_l1,
                "ma_l1": ma_l1,
                "sigma2": sigma2,
                "aic": aic_val,
                "avg_rmse_7d": round(float(np.mean(list(ARIMA_HORIZON_RMSE.values()))), 2),
                "avg_mae_7d": round(float(np.mean(list(ARIMA_HORIZON_MAE.values()))), 2)
            },
            "forecast": forecast_list,
            "model_comparison_7d": comparison_rows
        }

        with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        print(f"[SUCCESS] อัปเดต {OUTPUT_JSON} ด้วยโมเดลหลัก ARIMA(1, 1, 1) สำเร็จเรียบร้อยแล้ว!")
    except Exception as e:
        print(f"[ERROR] เกิดข้อผิดพลาด: {e}")
        raise


if __name__ == "__main__":
    run_update()