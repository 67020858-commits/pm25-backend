import os
import json
import joblib
import requests
import numpy as np
import pandas as pd
from datetime import timedelta

print("=== STARTING DAILY UPDATE PIPELINE (XGBoost v2) ===")

# พิกัดสนามกีฬาจังหวัดพะเยา
LAT, LON = 19.1665, 99.9019
MODEL_PATH = "xgboost_7days_model_v2.pkl"
HISTORY_CSV = "dataset_final_features.csv"
OUTPUT_JSON = "forecast_output.json"

# ค่า RMSE รายวันจากการประเมินโมเดล v2 (ใช้คำนวณช่วงความเชื่อมั่น 90%)
HORIZON_RMSE = {1: 8.17, 2: 12.97, 3: 13.52, 4: 17.62, 5: 22.24, 6: 24.19, 7: 23.78}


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


def fetch_realtime_14days():
    """ดึงข้อมูล PM2.5, สภาพอากาศ และ BLH ย้อนหลัง 14 วันจนถึงปัจจุบันจาก Open-Meteo (ฟรี ไม่ต้องใช้ API Key)"""
    air_url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={LAT}&longitude={LON}&hourly=pm2_5&past_days=14&forecast_days=1&timezone=Asia%2FBangkok"
    )
    weather_url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={LAT}&longitude={LON}&hourly=boundary_layer_height,temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m"
        f"&past_days=14&forecast_days=1&timezone=Asia%2FBangkok"
    )

    res_air = requests.get(air_url, timeout=20).json()
    res_weather = requests.get(weather_url, timeout=20).json()

    df_air = pd.DataFrame({
        "datetime": pd.to_datetime(res_air["hourly"]["time"]),
        "pm25": res_air["hourly"]["pm2_5"]
    })
    df_weather = pd.DataFrame({
        "datetime": pd.to_datetime(res_weather["hourly"]["time"]),
        "blh": res_weather["hourly"]["boundary_layer_height"],
        "temp": res_weather["hourly"]["temperature_2m"],
        "humidity": res_weather["hourly"]["relative_humidity_2m"],
        "rain": res_weather["hourly"]["precipitation"],
        "wind_speed": res_weather["hourly"]["wind_speed_10m"],
        "wind_dir": res_weather["hourly"]["wind_direction_10m"]
    })

    # ใช้เวลาปัจจุบันตามโซนเวลาไทย (รองรับทั้งรันบนเครื่องและ GitHub Actions)
    now_th = pd.Timestamp.now(tz="Asia/Bangkok").tz_localize(None)
    df_hourly = pd.merge(df_air, df_weather, on="datetime", how="inner")
    df_hourly = df_hourly[df_hourly["datetime"] <= now_th].copy()

    # สรุปข้อมูลรายชั่วโมงเป็นรายวัน (Daily)
    df_hourly["date"] = df_hourly["datetime"].dt.normalize()
    df_daily = df_hourly.groupby("date").agg(
        pm25=("pm25", "mean"),
        BLH_Mean=("blh", "mean"),
        BLH_Min=("blh", "min"),
        temp=("temp", "mean"),
        humidity=("humidity", "mean"),
        rain=("rain", "sum"),
        wind_speed=("wind_speed", "mean"),
        wind_dir=("wind_dir", "mean")
    ).reset_index().sort_values("date").reset_index(drop=True)

    df_daily = df_daily.ffill().bfill()
    return df_daily


def build_latest_features(df_daily, expected_features):
    """สร้างฟีเจอร์ปฏิทินและ Lag/Rolling ให้ตรงกับโมเดล XGBoost v2"""
    df = df_daily.copy()
    df["Month"] = df["date"].dt.month
    df["DayOfWeek"] = df["date"].dt.dayofweek
    df["Is_Weekend"] = (df["DayOfWeek"] >= 5).astype(int)
    df["DayOfYear"] = df["date"].dt.dayofyear
    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
    df["Is_Smog_Season"] = df["Month"].isin([1, 2, 3, 4]).astype(int)

    rad = np.radians(df["wind_dir"])
    df["wind_sin"] = np.sin(rad)
    df["wind_cos"] = np.cos(rad)

    for lag in range(1, 8):
        df[f"PM25_lag{lag}"] = df["pm25"].shift(lag)

    df["PM25_roll3_mean"] = df["pm25"].shift(1).rolling(window=3).mean()
    df["PM25_roll7_mean"] = df["pm25"].shift(1).rolling(window=7).mean()
    df["PM25_roll7_std"] = df["pm25"].shift(1).rolling(window=7).std()
    df["BLH_Min_lag1"] = df["BLH_Min"].shift(1)
    df["BLH_Mean_lag1"] = df["BLH_Mean"].shift(1)

    latest_row = df.iloc[[-1]].copy()

    # เติมคอลัมน์เสริมอื่นๆ (เช็กก่อนว่ามีไฟล์ประวัติไหม ถ้าไม่มีให้ใส่ 0.0 ไม่ให้เกิด Error)
    if os.path.exists(HISTORY_CSV):
        df_hist = pd.read_csv(HISTORY_CSV)
        current_month = int(latest_row["Month"].iloc[0])
        month_hist = df_hist[df_hist["Month"] == current_month] if "Month" in df_hist.columns else df_hist
    else:
        month_hist = pd.DataFrame()

    for col in expected_features:
        if col not in latest_row.columns or pd.isna(latest_row[col].iloc[0]):
            if not month_hist.empty and col in month_hist.columns:
                latest_row[col] = float(month_hist[col].median())
            else:
                latest_row[col] = 0.0

    return latest_row[expected_features].astype(float)


def run_update():
    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"ไม่พบไฟล์โมเดล {MODEL_PATH}")

        print("[1/3] กำลังดึงข้อมูลสภาพอากาศ, BLH และ PM2.5 ล่าสุดจาก Open-Meteo...")
        df_daily = fetch_realtime_14days()
        latest_date = df_daily["date"].iloc[-1]
        current_pm25 = round(float(df_daily["pm25"].iloc[-1]), 1)
        print(f"      วันที่ล่าสุด: {latest_date.strftime('%Y-%m-%d')} | PM2.5 ปัจจุบัน: {current_pm25} µg/m³")

        print("[2/3] กำลังโหลดโมเดล xgboost_7days_model_v2.pkl และคำนวณฟีเจอร์...")
        models = joblib.load(MODEL_PATH)
        expected_features = list(models["day_1"].feature_names_in_)
        X_latest = build_latest_features(df_daily, expected_features)

        print("[3/3] กำลังพยากรณ์ล่วงหน้า 7 วัน และอัปเดต forecast_output.json...")
        forecast_list = []
        for h in range(1, 8):
            pred = max(0.0, float(models[f"day_{h}"].predict(X_latest)[0]))
            rmse = HORIZON_RMSE[h]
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

        output_data = {
            "metadata": {
                "location": "Phayao Stadium",
                "latitude": 19.1665,
                "longitude": 99.9019,
                "last_updated": latest_date.strftime("%Y-%m-%d"),
                "current_pm25": current_pm25,
                "unit": "µg/m³",
                "system_status": "Operational (Real-time Open-Meteo + XGBoost v2)"
            },
            "forecast": forecast_list
        }

        with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        print(f"[SUCCESS] อัปเดต {OUTPUT_JSON} สำเร็จเรียบร้อยแล้ว!")
    except Exception as e:
        print(f"[ERROR] เกิดข้อผิดพลาด: {e}")
        raise


if __name__ == "__main__":
    run_update()