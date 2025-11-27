import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
import matplotlib.pyplot as plt

st.set_page_config(page_title="Temporal Hoax Analysis", layout="wide")

# Professional styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 600;
        color: #1f2937;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6b7280;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f9fafb;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3b82f6;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">Temporal Hoax Campaign Analysis Dashboard</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Real-time monitoring and forecasting of hoax content distribution patterns</p>', unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv("data.tsv", sep="\t")
    df["created_utc"] = pd.to_datetime(df["created_utc"], unit="s", errors="coerce")
    df = df.dropna(subset=["created_utc"])
    return df

df = load_data()

# ---- SIDEBAR ----
st.sidebar.header("Analysis Controls")

HOAX_LABEL_VALUE = 1
hoax_df = df[df["2_way_label"] == HOAX_LABEL_VALUE].copy()

min_date = hoax_df["created_utc"].min()
max_date = hoax_df["created_utc"].max()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=[min_date.date(), max_date.date()],
    min_value=min_date.date(),
    max_value=max_date.date()
)

freq_option = st.sidebar.selectbox(
    "Aggregation Frequency",
    ["Daily", "Hourly", "Weekly"]
)

if freq_option == "Daily":
    freq = "D"
elif freq_option == "Hourly":
    freq = "H"
else:
    freq = "W"

show_forecast = st.sidebar.checkbox("Enable Forecast Model (Prophet)", value=True)

start_date = pd.to_datetime(date_range[0])
end_date = pd.to_datetime(date_range[1]) + pd.Timedelta(days=1)
mask = (hoax_df["created_utc"] >= start_date) & (hoax_df["created_utc"] < end_date)
hoax_filtered = hoax_df[mask].copy()

# Key metrics
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
with col_m1:
    st.metric("Analysis Period", f"{(end_date - start_date).days} days")
with col_m2:
    st.metric("Total Hoax Posts", f"{len(hoax_filtered):,}")
with col_m3:
    unique_authors = hoax_filtered["author"].nunique()
    st.metric("Unique Authors", f"{unique_authors:,}")
with col_m4:
    unique_subs = hoax_filtered["subreddit"].nunique()
    st.metric("Affected Subreddits", f"{unique_subs:,}")

st.markdown("---")

# ========== ROW 1: TEMPORAL + FORECAST ==========
col1, col2 = st.columns(2)

with col1:
    st.subheader("Hoax Activity Over Time")
    if not hoax_filtered.empty:
        ts = (
            hoax_filtered.set_index("created_utc")
            .resample(freq)
            .size()
            .reset_index(name="hoax_count")
        )
        fig_trend = px.line(
            ts, x="created_utc", y="hoax_count",
            markers=True,
            labels={"created_utc": "Time", "hoax_count": "Hoax Count"}
        )
        fig_trend.update_traces(line_color='#3b82f6', marker=dict(size=6))
        fig_trend.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family="Arial, sans-serif", size=12, color="#1f2937"),
            xaxis=dict(showgrid=True, gridcolor='#e5e7eb'),
            yaxis=dict(showgrid=True, gridcolor='#e5e7eb')
        )
        st.plotly_chart(fig_trend, use_container_width=True)
    else:
        st.warning("No hoax posts in selected range.")

with col2:
    st.subheader("Forecasted Hoax Activity")
    if show_forecast and not hoax_filtered.empty:
        ts = (
            hoax_filtered.set_index("created_utc")
            .resample(freq)
            .size()
            .reset_index(name="hoax_count")
        )
        ts = ts.rename(columns={"created_utc": "ds", "hoax_count": "y"})
        if len(ts) > 2:
            model = Prophet()
            model.fit(ts)
            freq_infer = pd.infer_freq(ts["ds"]) or freq
            periods = 30
            future = model.make_future_dataframe(periods=periods, freq=freq_infer)
            forecast = model.predict(future)
            
            fig_forecast = go.Figure()
            fig_forecast.add_trace(go.Scatter(
                x=ts['ds'], y=ts['y'],
                mode='markers',
                name='Actual',
                marker=dict(color='#1f2937', size=6)
            ))
            fig_forecast.add_trace(go.Scatter(
                x=forecast['ds'], y=forecast['yhat'],
                mode='lines',
                name='Forecast',
                line=dict(color='#3b82f6', width=2)
            ))
            fig_forecast.add_trace(go.Scatter(
                x=forecast['ds'].tolist() + forecast['ds'].tolist()[::-1],
                y=forecast['yhat_upper'].tolist() + forecast['yhat_lower'].tolist()[::-1],
                fill='toself',
                fillcolor='rgba(59, 130, 246, 0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                name='Confidence Interval'
            ))
            fig_forecast.update_layout(
                plot_bgcolor='white',
                paper_bgcolor='white',
                font=dict(family="Arial, sans-serif", size=12, color="#1f2937"),
                xaxis=dict(showgrid=True, gridcolor='#e5e7eb', title="Time"),
                yaxis=dict(showgrid=True, gridcolor='#e5e7eb', title="Predicted Hoax Count"),
                showlegend=True
            )
            st.plotly_chart(fig_forecast, use_container_width=True)
        else:
            st.warning("Not enough time-series data to forecast.")
    else:
        st.info("Enable Forecast from sidebar to view predictions.")

# ========== TEMPORAL TREND BY SUBREDDIT ==========
st.markdown("---")
st.subheader("Temporal Trend by Top Subreddits")

if not hoax_filtered.empty:
    top_subs = hoax_filtered["subreddit"].value_counts().head(5).index.tolist()
    df_sub = hoax_filtered[hoax_filtered["subreddit"].isin(top_subs)].copy()

    ts_sub = (
        df_sub.set_index("created_utc")
        .groupby("subreddit")
        .resample(freq)["title"]
        .count()
        .reset_index()
        .rename(columns={"title": "hoax_count"})
    )

    fig_subreddit_trend = px.line(
        ts_sub, x="created_utc", y="hoax_count",
        color="subreddit", markers=True,
        labels={"created_utc": "Time", "hoax_count": "Hoax Count"}
    )

    fig_subreddit_trend.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(family="Arial, sans-serif", size=12, color="#1f2937"),
        xaxis=dict(showgrid=True, gridcolor='#e5e7eb', title="Time"),
        yaxis=dict(showgrid=True, gridcolor='#e5e7eb', title="Number of Hoax Posts"),
        legend_title="Subreddit",
        legend=dict(bgcolor='rgba(255,255,255,0.9)', bordercolor='#e5e7eb', borderwidth=1)
    )

    st.plotly_chart(fig_subreddit_trend, use_container_width=True)
    
    st.write("**Top Subreddits Contributing to Hoax Content:**")
    for idx, s in enumerate(top_subs, 1):
        count = hoax_filtered[hoax_filtered["subreddit"] == s].shape[0]
        st.markdown(f"{idx}. **{s}** — {count:,} posts")
else:
    st.warning("No hoax posts in selected date range.")

# ========== LEADERBOARD TABS ==========
st.markdown("---")
st.subheader("Hoax Source Breakdown")

tab1, tab2, tab3 = st.tabs(["Top Authors", "Top Subreddits", "Recent Hoax Posts"])

with tab1:
    if not hoax_filtered.empty:
        authors = (
            hoax_filtered.groupby("author").size()
            .reset_index(name="hoax_posts")
            .sort_values("hoax_posts", ascending=False).head(15)
        )
        fig_authors = px.bar(
            authors, x="author", y="hoax_posts",
            labels={"author": "Author", "hoax_posts": "Number of Hoax Posts"}
        )
        fig_authors.update_traces(marker_color='#3b82f6')
        fig_authors.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family="Arial, sans-serif", size=12, color="#1f2937"),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='#e5e7eb')
        )
        st.plotly_chart(fig_authors, use_container_width=True)
        st.dataframe(authors, use_container_width=True)
    else:
        st.warning("No hoax posts found.")

with tab2:
    if not hoax_filtered.empty:
        subs = (
            hoax_filtered.groupby("subreddit").size()
            .reset_index(name="hoax_posts")
            .sort_values("hoax_posts", ascending=False).head(15)
        )
        fig_subs = px.bar(
            subs, x="subreddit", y="hoax_posts",
            labels={"subreddit": "Subreddit", "hoax_posts": "Number of Hoax Posts"}
        )
        fig_subs.update_traces(marker_color='#3b82f6')
        fig_subs.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(family="Arial, sans-serif", size=12, color="#1f2937"),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='#e5e7eb')
        )
        st.plotly_chart(fig_subs, use_container_width=True)
        st.dataframe(subs, use_container_width=True)
    else:
        st.warning("No hoax posts found.")

with tab3:
    if not hoax_filtered.empty:
        recent = hoax_filtered.sort_values("created_utc", ascending=False).head(20)
        st.dataframe(
            recent[["created_utc", "author", "subreddit", "title"]]
            .rename(columns={"created_utc": "Timestamp", "author": "Author", 
                           "subreddit": "Subreddit", "title": "Title"}),
            use_container_width=True
        )
    else:
        st.warning("No recent hoax posts found.")