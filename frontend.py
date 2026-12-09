import json

import pandas as pd
import streamlit as st

from config import METRICS, RESULTS

st.set_page_config(
    page_title="House Prices",
    layout="wide",
)

st.title("Canlı Ev Fiyat Sınıflandırması")

st.caption(
    "Kafka → Spark MLlib Logistic Regression → Parquet → Streamlit"
)

if not METRICS.exists():
    st.info("Önce train_model.py dosyasını çalıştır.")
    st.stop()

info = json.loads(
    METRICS.read_text(encoding="utf-8")
)

threshold = info["price_threshold"]

st.write(
    f"Eğitim medyanı: **{threshold:,.0f} USD**. "
    "Bu değerin altı düşük, eşit veya üstü yüksek fiyat sınıfıdır."
)

st.caption(
    "Model sayısal satış fiyatı değil, "
    "fiyat sınıfı ve sınıf olasılığı üretir."
)

st.subheader("Ayrılmış test kümesindeki sonuçlar")

a, b, c = st.columns(3)

a.metric(
    "Accuracy",
    f"{info['metrics']['accuracy']:.3f}",
)

b.metric(
    "F1 (weighted)",
    f"{info['metrics']['f1']:.3f}",
)

c.metric(
    "ROC AUC",
    f"{info['metrics']['auc']:.3f}",
)

st.caption(
    f"Veri bölümleri: {info['split_counts']}"
)


@st.cache_data(
    max_entries=512,
    show_spinner=False,
)
def read_file(path):
    return pd.read_parquet(path)


@st.fragment(run_every="5s")
def live_panel():
    st.subheader(
        "Canlı sonuçlar — 5 saniyede bir yenilenir"
    )

    # Sadece Spark tarafından tamamlanmış
    # batch klasörlerini oku.
    files = [
        str(file)
        for marker in RESULTS.glob("batch_*/_SUCCESS")
        for file in marker.parent.glob("*.parquet")
    ]

    if not files:
        st.info(
            "Veri bekleniyor. "
            "streaming.py ve producer.py açık olmalı."
        )
        return

    df = pd.concat(
        [read_file(path) for path in sorted(files)],
        ignore_index=True,
    )

    df["event_time"] = pd.to_datetime(
        df["event_time"],
        utc=True,
    )

    df = df.sort_values("event_time")

    recent = (
        df["event_time"]
        >= pd.Timestamp.now(tz="UTC")
        - pd.Timedelta(seconds=60)
    )

    a, b, c = st.columns(3)

    a.metric("İşlenen olay", len(df))

    b.metric(
        "Yüksek fiyat tahmini",
        int(df["prediction"].sum()),
    )

    c.metric(
        "Son 60 saniyedeki olay",
        int(recent.sum()),
    )

    counts = (
        df.set_index("event_time")
        .resample("10s")
        .size()
    )

    st.line_chart(
        counts.rename("10 saniyedeki olay sayısı")
    )

    display = df.tail(100).copy()

    display["Sınıf"] = display["prediction"].map({
        0: "Düşük",
        1: "Yüksek",
    })

    display["Yüksek fiyat olasılığı (%)"] = (
        display["high_price_probability"] * 100
    ).round(2)

    st.dataframe(
        display[[
            "event_time",
            "Id",
            "Neighborhood",
            "GrLivArea",
            "OverallQual",
            "Sınıf",
            "Yüksek fiyat olasılığı (%)",
            "batch_id",
        ]],
        use_container_width=True,
        hide_index=True,
    )


live_panel()