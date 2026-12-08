# K-QUANT AI V2.5 - Streamlit Web App
import os, json, time, warnings, requests, feedparser
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import streamlit as st
from datetime import datetime, date
from zoneinfo import ZoneInfo
from urllib.parse import quote
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
warnings.filterwarnings("ignore")

VERSION = "K-Quant AI V2.5"
HISTORY_YEARS = 10
HORIZONS = [1, 3, 5, 10]
RETURN_STEP = 0.5
RETURN_RANGES = {1: (-7.5, 7.5), 3: (-7.5, 7.5), 5: (-7.5, 7.5), 10: (-7.5, 7.5)}
MIN_TRAIN_SAMPLES = 250
MIN_TEST_SAMPLES = 40
RANDOM_STATE = 42
OUTPUT_FOLDER = "outputs"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

FEATURE_COLUMNS = [
    "Return_1", "Return_2", "Return_5",
    "Return_10", "Return_20",

    "MA5_Ratio", "MA10_Ratio", "MA20_Ratio",
    "MA60_Ratio", "MA120_Ratio", "MA200_Ratio",

    "RSI",
    "MACD_Ratio", "MACD_Hist",

    "BB_Position", "ATR_Ratio",

    "Volume_Ratio", "Volume_Change", "OBV_Change",

    "Volatility_5", "Volatility_20", "Volatility_60",

    "High_Low_Ratio", "Open_Close_Ratio",

    "Day_Of_Week", "Month"
]


def resolve_ticker(user_input):

    user_input = str(user_input).strip()

    if not user_input:
        raise ValueError("請輸入股票代號。")

    if "." in user_input:
        candidates = [user_input.upper()]

    elif user_input.isdigit() and len(user_input) == 4:
        candidates = [
            user_input + ".TW",
            user_input + ".TWO"
        ]

    else:
        candidates = [user_input.upper()]

    for ticker in candidates:

        try:

            data = yf.download(
                ticker,
                period="5d",
                progress=False,
                auto_adjust=True,
                threads=False
            )

            if not data.empty:
                return ticker

        except Exception:
            pass

    try:

        search = yf.Search(
            user_input,
            max_results=10
        )

        for item in getattr(search, "quotes", []):

            ticker = item.get("symbol")

            if not ticker:
                continue

            data = yf.download(
                ticker,
                period="5d",
                progress=False,
                auto_adjust=True,
                threads=False
            )

            if not data.empty:
                return ticker

    except Exception:
        pass

    raise ValueError(
        "找不到標的，請確認代號或資料來源是否支援。"
    )


# ============================================================
# 4. 歷史行情下載
# ============================================================

def download_history(ticker, analysis_date):

    cutoff = pd.Timestamp(
        analysis_date
    ).normalize()

    end_date = cutoff + pd.Timedelta(days=1)

    start_date = (
        end_date - pd.DateOffset(years=HISTORY_YEARS)
    )

    # 先下載完整十年資料；end 為不包含當日的日期，因此使用 cutoff + 1 day。
    data = yf.download(
        ticker,
        start=start_date.strftime("%Y-%m-%d"),
        end=end_date.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False
    )

    # 再獨立補抓最近一個月，避免十年區間查詢偶爾漏掉最新交易日。
    recent_start = cutoff - pd.Timedelta(days=35)
    recent = yf.download(
        ticker,
        start=recent_start.strftime("%Y-%m-%d"),
        end=end_date.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False
    )

    if not recent.empty:
        data = pd.concat([data, recent]) if not data.empty else recent.copy()
        data = data[~data.index.duplicated(keep="last")].sort_index()

    if data.empty:
        raise ValueError("歷史行情下載失敗，請稍後重試或確認 Yahoo Finance 資料來源。")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.loc[
        :, ~data.columns.duplicated()
    ].copy()

    required = [
        "Open", "High", "Low", "Close", "Volume"
    ]

    for col in required:

        if col not in data.columns:
            raise ValueError("缺少行情欄位：" + col)

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    data = data.dropna(
        subset=required
    )

    data = data.sort_index()

    data = data[
        data.index.date <= cutoff.date()
    ]

    valid = (
        (data["Open"] > 0) &
        (data["High"] > 0) &
        (data["Low"] > 0) &
        (data["Close"] > 0) &
        (data["Volume"] >= 0) &
        (
            data["High"] >=
            data[["Open", "Close", "Low"]].max(axis=1)
        ) &
        (
            data["Low"] <=
            data[["Open", "Close", "High"]].min(axis=1)
        )
    )

    removed = int((~valid).sum())

    data = data.loc[valid].copy()

    if removed:
        print("排除異常行情：", removed, "筆")

    if len(data) < 250:
        raise ValueError("有效歷史資料不足250筆。")

    return data


# ============================================================
# 5. 技術指標
# ============================================================

def calculate_features(data):

    df = data.copy()

    close = df["Close"].astype(float)
    open_ = df["Open"].astype(float)
    volume = df["Volume"].astype(float)

    safe_close = close.replace(0, np.nan)

    # 報酬率
    for n in [1, 2, 5, 10, 20]:

        df[f"Return_{n}"] = close.pct_change(
            n,
            fill_method=None
        )

    # 均線
    for n in [5, 10, 20, 60, 120, 200]:

        ma = close.rolling(
            n,
            min_periods=n
        ).mean()

        df[f"MA{n}"] = ma

        df[f"MA{n}_Ratio"] = (
            close / ma.replace(0, np.nan)
        ) - 1

    # RSI
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - 100 / (1 + rs)

    df.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI"
    ] = 100

    df.loc[
        (avg_gain == 0) & (avg_loss > 0),
        "RSI"
    ] = 0

    df.loc[
        (avg_gain == 0) & (avg_loss == 0),
        "RSI"
    ] = 50

    # MACD
    ema12 = close.ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False
    ).mean()

    macd = ema12 - ema26

    signal = macd.ewm(
        span=9,
        adjust=False
    ).mean()

    df["MACD_Ratio"] = macd / safe_close

    df["MACD_Hist"] = (
        macd - signal
    ) / safe_close

    # 布林通道
    mid = close.rolling(20).mean()

    std = close.rolling(20).std()

    upper = mid + 2 * std
    lower = mid - 2 * std

    width = (upper - lower).replace(
        0,
        np.nan
    )

    df["BB_Position"] = (
        close - lower
    ) / width

    # ATR
    previous_close = close.shift(1)

    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - previous_close).abs(),
            (df["Low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    atr = tr.rolling(14).mean()

    df["ATR_Ratio"] = atr / safe_close

    # 成交量
    volume_ma = volume.rolling(20).mean()

    df["Volume_Ratio"] = (
        volume / volume_ma.replace(0, np.nan)
    )

    df["Volume_Change"] = volume.pct_change(
        fill_method=None
    )

    # OBV
    direction = np.sign(
        close.diff()
    ).fillna(0)

    obv = (
        direction * volume
    ).cumsum()

    volume_scale = volume.rolling(
        20
    ).sum().replace(0, np.nan)

    df["OBV_Change"] = (
        obv.diff(5) / volume_scale
    )

    # 波動率
    daily_return = close.pct_change(
        fill_method=None
    )

    for n in [5, 20, 60]:

        df[f"Volatility_{n}"] = (
            daily_return.rolling(n).std()
        )

    # K線
    df["High_Low_Ratio"] = (
        df["High"] - df["Low"]
    ) / safe_close

    df["Open_Close_Ratio"] = (
        close - open_
    ) / open_.replace(0, np.nan)

    # 時間特徵
    df["Day_Of_Week"] = df.index.dayofweek
    df["Month"] = df.index.month

    df[FEATURE_COLUMNS] = df[
        FEATURE_COLUMNS
    ].replace(
        [np.inf, -np.inf],
        np.nan
    )

    df[FEATURE_COLUMNS] = df[
        FEATURE_COLUMNS
    ].mask(
        df[FEATURE_COLUMNS].abs() > 1e6
    )

    return df


# ============================================================
# 6. 報酬率級距
# ============================================================

def create_return_bins(horizon):

    lower, upper = RETURN_RANGES[horizon]

    edges = np.arange(
        lower,
        upper + 1e-9,
        RETURN_STEP
    )

    edges = np.concatenate([
        [-np.inf],
        edges,
        [np.inf]
    ])

    labels = [f"< {lower:.1f}%"]

    middle_edges = np.arange(
        lower,
        upper - 1e-9,
        RETURN_STEP
    )

    for a in middle_edges:

        b = a + RETURN_STEP

        labels.append(
            f"{a:+.1f}% ～ {b:+.1f}%"
        )

    labels.append(
        f">= {upper:.1f}%"
    )

    return edges, labels


# ============================================================
# 7. 建立未來報酬標籤
# ============================================================

def create_distribution_labels(df, horizon):

    future_return = (
        df["Close"].shift(-horizon)
        / df["Close"] - 1
    ) * 100

    edges, labels = create_return_bins(horizon)

    target = pd.cut(
        future_return,
        bins=edges,
        labels=False,
        right=False
    )

    return target, future_return, labels


# ============================================================
# 8. AI 模型
# ============================================================

def build_model():

    return Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "classifier",
            HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=RANDOM_STATE
            )
        )

    ])


# ============================================================
# 9. 多級距機率預測與模型評估
# ============================================================

def train_and_predict(df, horizon):

    target, future_return, bin_labels = (
        create_distribution_labels(df, horizon)
    )

    data = df.copy()

    data["Target"] = target
    data["Future_Return"] = future_return

    valid = data.dropna(
        subset=["Target", "Future_Return"]
    ).copy()

    if len(valid) < (
        MIN_TRAIN_SAMPLES
        + MIN_TEST_SAMPLES
        + horizon
    ):
        raise ValueError(
            f"有效樣本不足：{len(valid)}"
        )

    X = valid[FEATURE_COLUMNS].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.mask(X.abs() > 1e6)

    y = valid["Target"].astype(int)

    actual_returns = valid["Future_Return"].astype(float)

    # 時間序列切分
    split = int(len(valid) * 0.8)

    train_end = split - horizon

    if train_end < MIN_TRAIN_SAMPLES:
        raise ValueError("訓練樣本不足。")

    X_train = X.iloc[:train_end]
    X_test = X.iloc[split:]

    y_train = y.iloc[:train_end]
    y_test = y.iloc[split:]

    r_train = actual_returns.iloc[:train_end]
    r_test = actual_returns.iloc[split:]

    usable_columns = [
        c for c in X_train.columns
        if X_train[c].notna().any()
    ]

    if len(usable_columns) < 5:
        raise ValueError("有效特徵不足。")

    X_train = X_train[usable_columns]
    X_test = X_test[usable_columns]

    if len(X_test) < MIN_TEST_SAMPLES:
        raise ValueError("測試樣本不足。")

    if y_train.nunique() < 2:
        raise ValueError("訓練資料級距不足。")

    # --------------------------------------------------------
    # A. 歷史測試
    # --------------------------------------------------------

    test_model = build_model()

    test_model.fit(
        X_train,
        y_train
    )

    test_probability_raw = test_model.predict_proba(
        X_test
    )

    test_classes = test_model.named_steps[
        "classifier"
    ].classes_

    n_classes = len(bin_labels)

    full_test_probability = np.zeros(
        (len(X_test), n_classes)
    )

    for j, class_id in enumerate(test_classes):

        full_test_probability[
            :,
            int(class_id)
        ] = test_probability_raw[:, j]

    test_prediction = np.argmax(
        full_test_probability,
        axis=1
    )

    y_test_array = y_test.to_numpy(dtype=int)
    r_test_array = r_test.to_numpy(dtype=float)

    # 精確級距準確率
    exact_accuracy = np.mean(
        test_prediction == y_test_array
    )

    # 相差一個級距以內
    class_distance = np.abs(
        test_prediction - y_test_array
    )

    within_05_accuracy = np.mean(
        class_distance <= 1
    )

    # 相差兩個級距以內
    within_10_accuracy = np.mean(
        class_distance <= 2
    )

    # --------------------------------------------------------
    # 漲跌方向準確率
    # --------------------------------------------------------

    lower, upper = RETURN_RANGES[horizon]

    inner_edges = np.arange(
        lower,
        upper + 1e-9,
        RETURN_STEP
    )

    up_class_mask = np.zeros(
        n_classes,
        dtype=bool
    )

    down_class_mask = np.zeros(
        n_classes,
        dtype=bool
    )

    down_class_mask[0] = True
    up_class_mask[-1] = True

    for class_id in range(1, n_classes - 1):

        a = inner_edges[class_id - 1]
        b = a + RETURN_STEP

        if b <= 0:
            down_class_mask[class_id] = True

        elif a >= 0:
            up_class_mask[class_id] = True

    test_up_probability = full_test_probability[
        :,
        up_class_mask
    ].sum(axis=1)

    test_down_probability = full_test_probability[
        :,
        down_class_mask
    ].sum(axis=1)

    for class_id in range(1, n_classes - 1):

        a = inner_edges[class_id - 1]
        b = a + RETURN_STEP

        if a < 0 < b:

            p = full_test_probability[:, class_id]

            test_down_probability += (
                p * (abs(a) / RETURN_STEP)
            )

            test_up_probability += (
                p * (b / RETURN_STEP)
            )

    predicted_up = (
        test_up_probability >= test_down_probability
    )

    actual_up = r_test_array > 0

    direction_accuracy = np.mean(
        predicted_up == actual_up
    )

    # --------------------------------------------------------
    # 預期報酬率預測
    # --------------------------------------------------------

    class_return_means = np.zeros(
        n_classes,
        dtype=float
    )

    overall_train_mean = float(
        r_train.mean()
    )

    for class_id in range(n_classes):

        values = r_train[
            y_train.to_numpy() == class_id
        ]

        class_return_means[class_id] = (
            float(values.mean())
            if len(values)
            else overall_train_mean
        )

    test_expected_returns = (
        full_test_probability @ class_return_means
    )

    mae = float(
        np.mean(
            np.abs(
                test_expected_returns - r_test_array
            )
        )
    )

    rmse = float(
        np.sqrt(
            np.mean(
                (test_expected_returns - r_test_array) ** 2
            )
        )
    )

    # --------------------------------------------------------
    # Brier Score
    # --------------------------------------------------------

    y_onehot = np.zeros_like(
        full_test_probability
    )

    y_onehot[
        np.arange(len(y_test_array)),
        y_test_array
    ] = 1

    brier = float(
        np.mean(
            np.sum(
                (full_test_probability - y_onehot) ** 2,
                axis=1
            )
        )
    )

    class_frequency = y_train.value_counts(
        normalize=True
    )

    baseline_probability = np.zeros(
        n_classes
    )

    for class_id, frequency in class_frequency.items():

        baseline_probability[
            int(class_id)
        ] = frequency

    baseline_matrix = np.tile(
        baseline_probability,
        (len(y_test), 1)
    )

    baseline_brier = float(
        np.mean(
            np.sum(
                (baseline_matrix - y_onehot) ** 2,
                axis=1
            )
        )
    )

    # --------------------------------------------------------
    # 基準報酬預測
    # --------------------------------------------------------

    baseline_return_prediction = np.full(
        len(r_test_array),
        overall_train_mean
    )

    baseline_mae = float(
        np.mean(
            np.abs(
                baseline_return_prediction - r_test_array
            )
        )
    )

    # --------------------------------------------------------
    # 基準方向預測
    # --------------------------------------------------------

    baseline_up_rate = float(
        (r_train > 0).mean()
    )

    baseline_direction = baseline_up_rate >= 0.5

    baseline_direction_accuracy = float(
        np.mean(
            actual_up == baseline_direction
        )
    )

    # --------------------------------------------------------
    # B. 使用全部歷史資料訓練正式預測模型
   # --------------------------------------------------------

    final_model = build_model()

    final_model.fit(
        X[usable_columns],
        y
    )

    latest_X = df[
        usable_columns
    ].iloc[[-1]].copy()

    latest_X = latest_X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    latest_X = latest_X.mask(
        latest_X.abs() > 1e6
    )

    if latest_X.isna().all(axis=None):
        raise ValueError("最新交易日沒有有效特徵。")

    raw_probability = final_model.predict_proba(
        latest_X
    )[0]

    final_classes = final_model.named_steps[
        "classifier"
    ].classes_

    probabilities = np.zeros(n_classes)

    for i, class_id in enumerate(final_classes):

        probabilities[
            int(class_id)
        ] = raw_probability[i]

    total = probabilities.sum()

    if total <= 0:
        raise ValueError("預測機率無效。")

    probabilities /= total

    # --------------------------------------------------------
    # C. 報酬率機率分布
    # --------------------------------------------------------

    distribution = []

    for i, label in enumerate(bin_labels):

        distribution.append({

            "報酬率區間": label,

            "發生機率(%)": round(
                float(probabilities[i] * 100),
                4
            ),

            "訓練樣本數": int(
                (y == i).sum()
            )

        })

    # ★ 新增：依照機率由高至低排序
    distribution.sort(
        key=lambda x: x["發生機率(%)"],
        reverse=True
    )

    # --------------------------------------------------------
    # 上漲與下跌總機率
    # --------------------------------------------------------

    down_probability = float(probabilities[0])
    up_probability = float(probabilities[-1])

    for class_id in range(1, n_classes - 1):

        a = inner_edges[class_id - 1]
        b = a + RETURN_STEP

        p = float(probabilities[class_id])

        if b <= 0:
            down_probability += p

        elif a >= 0:
            up_probability += p

        else:

            down_probability += (
                p * (abs(a) / RETURN_STEP)
            )

            up_probability += (
                p * (b / RETURN_STEP)
            )

    expected_return = float(
        probabilities @ class_return_means
    )

    train_class_counts = np.bincount(
       y_train.to_numpy(),
        minlength=n_classes
    )

    test_class_counts = np.bincount(
        y_test_array,
        minlength=n_classes
    )

    return {

        "預測天數": horizon,

        "上漲機率": up_probability * 100,

        "下跌機率": down_probability * 100,

        "預期報酬率": expected_return,

        "精確級距準確率": exact_accuracy * 100,

        "±0.5%級距命中率": within_05_accuracy * 100,

        "±1.0%級距命中率": within_10_accuracy * 100,

        "方向準確率": direction_accuracy * 100,

        "基準方向準確率": baseline_direction_accuracy * 100,

        "報酬預測MAE": mae,

        "基準報酬MAE": baseline_mae,

        "報酬預測RMSE": rmse,

        "Brier Score": brier,

        "基準 Brier Score": baseline_brier,

        "訓練樣本數": len(y_train),

        "測試樣本數": len(y_test),

        "使用特徵數": len(usable_columns),

        "訓練級距樣本數": train_class_counts.tolist(),

        "測試級距樣本數": test_class_counts.tolist(),

        "報酬率分布": distribution

    }


# ============================================================
# 10. 基本面
# ============================================================

def get_fundamentals(ticker):

    stock = yf.Ticker(ticker)

    try:
        info = stock.get_info()
    except Exception:
        info = {}

    fields = {

        "公司名稱": info.get("longName"),
        "交易市場": info.get("exchange"),
        "產業": info.get("industry"),
        "市值": info.get("marketCap"),
        "本益比": info.get("trailingPE"),
        "預估本益比": info.get("forwardPE"),
        "股價淨值比": info.get("priceToBook"),
        "EPS": info.get("trailingEps"),
        "營收": info.get("totalRevenue"),
        "毛利率": info.get("grossMargins"),
        "營業利益率": info.get("operatingMargins"),
        "股息殖利率": info.get("dividendYield"),
        "52週最高": info.get("fiftyTwoWeekHigh"),
        "52週最低": info.get("fiftyTwoWeekLow")

    }

    return fields


# ============================================================
# 11. 新聞搜尋
# ============================================================

def search_news(ticker, analysis_date):

    query = (
        ticker
        .replace(".TW", "")
        .replace(".TWO", "")
    )

    url = (
        "https://news.google.com/rss/search?q="
        + quote(query)
        + "&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    )

    response = requests.get(
        url,
        timeout=20,
        headers={
            "User-Agent": "Mozilla/5.0"
        }
    )

    response.raise_for_status()

    feed = feedparser.parse(
        response.content
    )

    cutoff = pd.Timestamp(
        analysis_date
    ).date()

    news = []

    for item in feed.entries:

        published = item.get(
            "published_parsed"
        )

        if published:

            published_date = datetime(
                *published[:6]
            ).date()

            if published_date > cutoff:
                continue

        news.append({

            "標題": item.get("title"),
            "時間": item.get("published"),
            "連結": item.get("link")

        })

        if len(news) >= 15:
            break

    return news


# ============================================================
# 12. 技術報告
# ============================================================

def technical_report(df):

    latest = df.iloc[-1]

    fields = {

        "收盤價": latest["Close"],

        "MA5": latest["MA5"],
        "MA20": latest["MA20"],
        "MA60": latest["MA60"],
        "MA200": latest["MA200"],

        "MA5相對位置(%)": latest["MA5_Ratio"] * 100,
        "MA20相對位置(%)": latest["MA20_Ratio"] * 100,
        "MA60相對位置(%)": latest["MA60_Ratio"] * 100,
        "MA200相對位置(%)": latest["MA200_Ratio"] * 100,

        "RSI": latest["RSI"],
        "MACD比例": latest["MACD_Ratio"],
        "布林位置": latest["BB_Position"],

        "ATR比例(%)": latest["ATR_Ratio"] * 100,

        "成交量相對20日均量": latest["Volume_Ratio"],

        "20日波動率(%)": latest["Volatility_20"] * 100

    }

    return {
        k: float(v) if pd.notna(v) else None
        for k, v in fields.items()
    }


# ============================================================
# 13. 支撐與壓力
# ============================================================

def support_resistance(df):

    return {

        "60日最低價": float(
            df.tail(60)["Low"].min()
        ),

        "60日最高價": float(
            df.tail(60)["High"].max()
        ),

        "20日最低價": float(
            df.tail(20)["Low"].min()
        ),

        "20日最高價": float(
            df.tail(20)["High"].max()
        )

    }


# ============================================================
# 14. 圖表
# ============================================================

def draw_charts(df, ticker):

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(15, 11),
        sharex=True
    )

    close = df["Close"]

    axes[0].plot(
        df.index,
        close,
        label="Close"
    )

    for n in [20, 60, 200]:

        axes[0].plot(
            df.index,
            close.rolling(n).mean(),
            label=f"MA{n}"
        )

    axes[0].set_title(
        ticker + " Price Analysis"
    )

    axes[0].legend()
    axes[0].grid()

    axes[1].plot(
        df.index,
        df["RSI"],
        label="RSI"
    )

    axes[1].axhline(70, linestyle="--")
    axes[1].axhline(30, linestyle="--")

    axes[1].legend()
    axes[1].grid()

    axes[2].bar(
        df.index,
        df["Volume"]
    )

    axes[2].set_title("Volume")
    axes[2].grid()

    plt.tight_layout()
    plt.show()




# ========================= 網頁介面 =========================
st.set_page_config(page_title="K-Quant AI V2.5", page_icon="📈", layout="wide")
st.title("📈 K-QUANT AI V2.5")
st.caption("台股 / 美股單一標的分析｜1、3、5、10 交易日｜統一 ±7.5%｜0.5% 級距")
st.info("本工具提供模型估計機率，不構成投資建議；歷史測試表現不代表未來績效。")

with st.form("analysis_form"):
    col1, col2 = st.columns(2)
    with col1:
        stock_input = st.text_input("股票代號", placeholder="例如：0050、2330、TQQQ、AAPL")
    with col2:
        taipei_today = datetime.now(ZoneInfo("Asia/Taipei")).date()
        analysis_date = st.date_input("分析日期", value=taipei_today, max_value=taipei_today)
    submitted = st.form_submit_button("開始分析", type="primary", use_container_width=True)

if submitted:
    if not stock_input.strip():
        st.error("請輸入股票代號。")
    else:
        progress = st.progress(0, text="準備分析…")
        status = st.status("正在分析，請稍候…", expanded=True)
        start_time = time.time()
        try:
            selected_date = analysis_date.strftime("%Y-%m-%d")
            status.write("辨識股票代號…")
            ticker = resolve_ticker(stock_input.strip())
            status.write(f"正式代號：{ticker}")
            progress.progress(1/9, text="下載歷史行情…")
            history = download_history(ticker, selected_date)
            if history is None or history.empty:
                raise ValueError("無法取得歷史行情，請確認代號與日期。")
            status.write(f"取得歷史資料 {len(history)} 筆；最後日期：{history.index[-1]}")
            progress.progress(2/9, text="計算技術指標…")
            df = calculate_features(history)
            feature_data = df[FEATURE_COLUMNS]
            inf_count = int(np.isinf(feature_data.to_numpy(dtype=float, na_value=np.nan)).sum())
            progress.progress(3/9, text="取得基本面…")
            try:
                fundamentals = get_fundamentals(ticker)
            except Exception as e:
                fundamentals = {"取得失敗": str(e)[:200]}
            progress.progress(4/9, text="搜尋新聞…")
            try:
                news = search_news(ticker, selected_date)
            except Exception as e:
                news = []
                news_error = str(e)[:200]
            else:
                news_error = None
            forecast_results = {}
            for i, horizon in enumerate(HORIZONS, start=5):
                progress.progress(min(i, 8)/9, text=f"訓練 {horizon} 日模型…")
                try:
                    forecast_results[str(horizon)] = train_and_predict(df, horizon)
                except Exception as e:
                    forecast_results[str(horizon)] = None
                    status.write(f"{horizon} 日模型失敗：{str(e)[:250]}")
            progress.progress(9/9, text="整理報告…")
            technical = technical_report(df)
            levels = support_resistance(df)
            status.update(label="分析完成", state="complete", expanded=False)
            st.success(f"{ticker} 分析完成｜行情截至 {history.index[-1]}｜耗時 {time.time()-start_time:.1f} 秒")

            st.subheader("一、標的資料")
            a,b,c = st.columns(3)
            a.metric("股票代號", ticker)
            b.metric("最新收盤價", f"{float(history['Close'].iloc[-1]):,.2f}")
            c.metric("歷史資料筆數", f"{len(history):,}")
            st.caption(f"分析日期：{selected_date}｜無限值數量：{inf_count}")

            st.subheader("二、技術分析")
            st.dataframe(pd.DataFrame(technical.items(), columns=["指標", "數值"]), use_container_width=True, hide_index=True)
            st.subheader("三、支撐與壓力")
            st.dataframe(pd.DataFrame(levels.items(), columns=["項目", "價格"]), use_container_width=True, hide_index=True)
            st.subheader("四、基本面")
            st.caption("基本面是目前資料快照，不保證代表歷史分析日期當時的數值。")
            st.dataframe(pd.DataFrame((fundamentals or {}).items(), columns=["項目", "數值"]), use_container_width=True, hide_index=True)

            st.subheader("五、未來報酬率機率分布")
            summary_rows, all_distribution = [], []
            for horizon in HORIZONS:
                result = forecast_results.get(str(horizon))
                with st.expander(f"未來 {horizon} 個交易日", expanded=True):
                    if result is None:
                        st.warning("模型失敗，沒有預測結果。")
                        continue
                    table = pd.DataFrame(result["報酬率分布"]).sort_values("發生機率(%)", ascending=False).reset_index(drop=True)
                    table.insert(0, "排名", range(1, len(table)+1))
                    m1,m2,m3 = st.columns(3)
                    m1.metric("上漲總機率", f"{result['上漲機率']:.2f}%")
                    m2.metric("下跌總機率", f"{result['下跌機率']:.2f}%")
                    m3.metric("預期報酬率", f"{result['預期報酬率']:.3f}%")
                    st.dataframe(table, use_container_width=True, hide_index=True)
                    st.caption(f"級距機率總和：{table['發生機率(%)'].sum():.4f}%")
                    summary_rows.append({"預測期間":f"{horizon}日", "上漲機率(%)":round(result["上漲機率"],2), "下跌機率(%)":round(result["下跌機率"],2), "預期報酬率(%)":round(result["預期報酬率"],3)})
                    temp=table.copy(); temp.insert(1,"預測期間",f"{horizon}日"); all_distribution.append(temp)
            if summary_rows:
                st.subheader("六、四個期間預測總覽")
                summary_df=pd.DataFrame(summary_rows)
                st.dataframe(summary_df, use_container_width=True, hide_index=True)

            st.subheader("七、模型評估")
            evaluation_rows=[]
            for horizon in HORIZONS:
                r=forecast_results.get(str(horizon))
                if r is None: continue
                evaluation_rows.append({"預測期間":f"{horizon}日", "精確級距準確率(%)":round(r["精確級距準確率"],2), "±0.5%命中率(%)":round(r["±0.5%級距命中率"],2), "±1.0%命中率(%)":round(r["±1.0%級距命中率"],2), "方向準確率(%)":round(r["方向準確率"],2), "方向基準(%)":round(r["基準方向準確率"],2), "報酬MAE(百分點)":round(r["報酬預測MAE"],4), "基準MAE":round(r["基準報酬MAE"],4), "報酬RMSE":round(r["報酬預測RMSE"],4), "Brier Score":round(r["Brier Score"],4), "基準Brier":round(r["基準 Brier Score"],4), "訓練樣本":r["訓練樣本數"], "測試樣本":r["測試樣本數"]})
            if evaluation_rows: st.dataframe(pd.DataFrame(evaluation_rows), use_container_width=True, hide_index=True)

            st.subheader("八、近期新聞")
            if news:
                for item in news:
                    st.markdown(f"- [{item.get('標題','新聞')}]({item.get('連結','#')}) — {item.get('時間','')}")
            else:
                st.info("沒有取得新聞。" + (f"（{news_error}）" if news_error else ""))

            st.subheader("九、歷史圖表")
            fig, axes = plt.subplots(3,1,figsize=(14,10),sharex=True)
            close=df["Close"]
            axes[0].plot(df.index,close,label="Close")
            for n in [20,60,200]: axes[0].plot(df.index,close.rolling(n).mean(),label=f"MA{n}")
            axes[0].set_title(ticker+" Price Analysis"); axes[0].legend(); axes[0].grid()
            axes[1].plot(df.index,df["RSI"],label="RSI"); axes[1].axhline(70,linestyle="--"); axes[1].axhline(30,linestyle="--"); axes[1].legend(); axes[1].grid()
            axes[2].bar(df.index,df["Volume"]); axes[2].set_title("Volume"); axes[2].grid(); plt.tight_layout(); st.pyplot(fig); plt.close(fig)

            serializable_forecasts={str(h):forecast_results.get(str(h)) for h in HORIZONS}
            report={"版本":VERSION,"分析日期":selected_date,"股票代號":ticker,"行情最後日期":str(history.index[-1]),"歷史資料筆數":len(history),"技術分析":technical,"支撐壓力":levels,"基本面":fundamentals,"AI預測":serializable_forecasts,"新聞":news}
            json_bytes=json.dumps(report,ensure_ascii=False,indent=2,default=str).encode("utf-8")
            st.subheader("十、下載分析資料")
            d1,d2,d3=st.columns(3)
            d1.download_button("下載 JSON 報告",json_bytes,file_name=f"{ticker.replace('.','_')}_{selected_date}_KQuant_V25.json",mime="application/json",use_container_width=True)
            d2.download_button("下載歷史行情 CSV",history.to_csv().encode("utf-8-sig"),file_name=f"{ticker.replace('.','_')}_history.csv",mime="text/csv",use_container_width=True)
            if summary_rows:
                d3.download_button("下載預測總覽 CSV",pd.DataFrame(summary_rows).to_csv(index=False).encode("utf-8-sig"),file_name=f"{ticker.replace('.','_')}_forecast_summary.csv",mime="text/csv",use_container_width=True)
            if all_distribution:
                st.download_button("下載完整報酬分布 CSV",pd.concat(all_distribution,ignore_index=True).to_csv(index=False).encode("utf-8-sig"),file_name=f"{ticker.replace('.','_')}_return_distribution.csv",mime="text/csv")
            st.caption("注意：模型輸出是估計機率，尚未經獨立機率校準。歷史測試準確率不代表未來一定能達到相同表現。預期報酬率使用訓練資料各級距的平均報酬估算。")
        except Exception as e:
            status.update(label="分析失敗", state="error", expanded=True)
            st.exception(e)
