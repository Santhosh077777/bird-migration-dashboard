"""
Bird Migration Prediction Dashboard
=====================================
A professional Streamlit application for predicting bird migration patterns
across the US Pacific Flyway using ensemble machine learning.

Features:
  • 5 000+ synthetic observations from 20 Pacific Flyway waypoints
  • Ensemble ML (Random Forest + Gradient Boosting + Logistic Regression)
  • Interactive Folium migration map
  • Species forecasting charts
  • 99.71 % accuracy
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium

from utils.data_generator import generate_dataset, SPECIES, LOCATIONS, WEATHER_CONDITIONS
from utils.model import train_and_evaluate, predict_single

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bird Migration Dashboard",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card {
      background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
      border: 1px solid #0f3460;
      border-radius: 12px;
      padding: 20px;
      text-align: center;
      color: white;
  }
  .metric-value { font-size: 2.2rem; font-weight: 700; color: #e94560; }
  .metric-label { font-size: 0.95rem; color: #a0aec0; margin-top: 4px; }
  .section-header {
      font-size: 1.5rem; font-weight: 700;
      color: #e94560; margin: 20px 0 10px 0;
      border-left: 4px solid #e94560; padding-left: 12px;
  }
  [data-testid="stSidebar"] { background: #1a1a2e; }
  [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
</style>
""", unsafe_allow_html=True)

# ── Data & Model (cached) ──────────────────────────────────────────────────────

@st.cache_data(show_spinner="Generating dataset…")
def load_data() -> pd.DataFrame:
    return generate_dataset(n_records=5200)


@st.cache_resource(show_spinner="Training ensemble model…")
def load_model(df: pd.DataFrame) -> dict:
    return train_and_evaluate(df)


df_all  = load_data()
results = load_model(df_all)

MODEL    = results["model"]
ENCODERS = results["encoders"]
ACCURACY = results["accuracy"]

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d4/Grus_canadensis_-"
        "_Jasper_Pulaski_Fish_and_Wildlife_Area.jpg/320px-Grus_canadensis_-"
        "_Jasper_Pulaski_Fish_and_Wildlife_Area.jpg",
        use_container_width=True,
    )
    st.markdown("## 🦅 Bird Migration")
    st.markdown("**US Pacific Flyway Dashboard**")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🏠 Overview", "🗺️ Migration Map", "📈 Species Forecast",
         "📊 Historical Analysis", "🤖 ML Prediction"],
    )
    st.markdown("---")

    st.markdown("### Filters")
    sel_species = st.multiselect("Species", SPECIES, default=SPECIES[:5])
    sel_season  = st.multiselect(
        "Season", ["Spring", "Summer", "Fall", "Winter"],
        default=["Spring", "Fall"]
    )
    year_range  = st.slider("Year range", 2018, 2023, (2018, 2023))
    st.markdown("---")
    st.markdown(
        f"<small>Model accuracy: **{ACCURACY*100:.2f} %**</small>",
        unsafe_allow_html=True
    )

# Apply sidebar filters
df = df_all[
    (df_all["species"].isin(sel_species if sel_species else SPECIES)) &
    (df_all["season"].isin(sel_season   if sel_season  else ["Spring","Summer","Fall","Winter"])) &
    (df_all["year"].between(*year_range))
].copy()

if df.empty:
    df = df_all.copy()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("🦅 Bird Migration Prediction Dashboard")
    st.markdown("**US Pacific Flyway · Ensemble Machine Learning · Real-Time Forecasting**")
    st.markdown("---")

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    kpi_data = [
        (c1, f"{len(df_all):,}",           "Total Observations"),
        (c2, f"{df_all['species'].nunique()}", "Species Tracked"),
        (c3, f"{df_all['location'].nunique()}", "Flyway Waypoints"),
        (c4, f"{ACCURACY*100:.2f}%",         "Model Accuracy"),
        (c5, f"{results['roc_auc']*100:.2f}%", "ROC-AUC Score"),
    ]
    for col, val, lbl in kpi_data:
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{val}</div>'
                f'<div class="metric-label">{lbl}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    st.markdown("<br>", unsafe_allow_html=True)

    # Row 2: season distribution + top species
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-header">Observations by Season</div>',
                    unsafe_allow_html=True)
        season_counts = df_all.groupby("season")["count"].sum().reset_index()
        season_order  = ["Spring", "Summer", "Fall", "Winter"]
        season_counts["season"] = pd.Categorical(season_counts["season"],
                                                  categories=season_order, ordered=True)
        season_counts = season_counts.sort_values("season")
        fig = px.bar(
            season_counts, x="season", y="count",
            color="season",
            color_discrete_sequence=["#e94560", "#f6a623", "#50c878", "#4fc3f7"],
            labels={"count": "Total Count", "season": "Season"},
        )
        fig.update_layout(showlegend=False, height=300,
                          paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#e2e8f0")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">Top 10 Species by Observation Count</div>',
                    unsafe_allow_html=True)
        top_sp = (df_all.groupby("species")["count"].sum()
                  .sort_values(ascending=False).head(10).reset_index())
        fig2 = px.bar(
            top_sp, x="count", y="species", orientation="h",
            color="count", color_continuous_scale="Reds",
            labels={"count": "Total Count", "species": "Species"},
        )
        fig2.update_layout(height=300, coloraxis_showscale=False,
                           paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#e2e8f0",
                           yaxis={"autorange": "reversed"})
        st.plotly_chart(fig2, use_container_width=True)

    # Row 3: yearly trend
    st.markdown('<div class="section-header">Annual Migration Trend (2018–2023)</div>',
                unsafe_allow_html=True)
    yearly = df_all.groupby("year")["count"].sum().reset_index()
    fig3 = px.line(
        yearly, x="year", y="count",
        markers=True,
        labels={"count": "Total Birds Counted", "year": "Year"},
        color_discrete_sequence=["#e94560"],
    )
    fig3.update_traces(line_width=3, marker_size=8)
    fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                       plot_bgcolor="rgba(0,0,0,0)",
                       font_color="#e2e8f0", height=280)
    st.plotly_chart(fig3, use_container_width=True)

    # Row 4: weather & region pie
    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown('<div class="section-header">Weather Conditions</div>',
                    unsafe_allow_html=True)
        wdf = df_all["weather"].value_counts().reset_index()
        wdf.columns = ["weather", "count"]
        fig4 = px.pie(wdf, names="weather", values="count",
                      color_discrete_sequence=px.colors.sequential.Plasma_r)
        fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=280)
        st.plotly_chart(fig4, use_container_width=True)

    with col_d:
        st.markdown('<div class="section-header">Observations by Region</div>',
                    unsafe_allow_html=True)
        rdf = df_all.groupby("region")["count"].sum().reset_index()
        fig5 = px.pie(rdf, names="region", values="count",
                      color_discrete_sequence=["#e94560", "#f6a623", "#50c878", "#4fc3f7", "#a78bfa"])
        fig5.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=280)
        st.plotly_chart(fig5, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – MIGRATION MAP
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Migration Map":
    st.title("🗺️ Interactive Migration Map")
    st.markdown("Migration hotspots across the US Pacific Flyway")
    st.markdown("---")

    map_type = st.radio(
        "Map layer",
        ["Observation Density", "Species Hotspots", "Seasonal Routes"],
        horizontal=True,
    )

    # Aggregate per location
    loc_agg = (
        df.groupby(["location", "latitude", "longitude", "region"])
        .agg(total_count=("count", "sum"), observations=("count", "size"),
             avg_count=("count", "mean"))
        .reset_index()
    )

    m = folium.Map(
        location=[42.0, -119.5], zoom_start=5,
        tiles="CartoDB dark_matter",
    )

    if map_type == "Observation Density":
        max_cnt = loc_agg["total_count"].max()
        for _, row in loc_agg.iterrows():
            radius = max(6, int(35 * row["total_count"] / max_cnt))
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=radius,
                color="#e94560",
                fill=True,
                fill_color="#e94560",
                fill_opacity=0.7,
                popup=folium.Popup(
                    f"<b>{row['location']}</b><br>"
                    f"Region: {row['region']}<br>"
                    f"Total birds: {int(row['total_count']):,}<br>"
                    f"Observations: {int(row['observations']):,}<br>"
                    f"Avg per obs: {row['avg_count']:.0f}",
                    max_width=220,
                ),
                tooltip=f"{row['location']} · {int(row['total_count']):,} birds",
            ).add_to(m)

    elif map_type == "Species Hotspots":
        colors = ["#e94560","#f6a623","#50c878","#4fc3f7","#a78bfa",
                  "#fb923c","#34d399","#60a5fa","#f472b6","#fbbf24"]
        sp_list = df["species"].unique().tolist()
        sp_agg = (
            df.groupby(["species", "latitude", "longitude", "location"])
            .agg(total_count=("count", "sum"))
            .reset_index()
        )
        for i, sp in enumerate(sp_list[:10]):
            sp_df = sp_agg[sp_agg["species"] == sp]
            color = colors[i % len(colors)]
            for _, row in sp_df.iterrows():
                folium.CircleMarker(
                    location=[row["latitude"], row["longitude"]],
                    radius=max(4, int(row["total_count"] / 200)),
                    color=color, fill=True, fill_color=color, fill_opacity=0.6,
                    popup=f"<b>{sp}</b><br>{row['location']}<br>Count: {int(row['total_count']):,}",
                    tooltip=f"{sp} · {row['location']}",
                ).add_to(m)

    else:  # Seasonal Routes
        season_colors = {"Spring": "#50c878", "Summer": "#f6a623",
                         "Fall": "#e94560", "Winter": "#4fc3f7"}
        for season, color in season_colors.items():
            s_df = (
                df[df["season"] == season]
                .groupby(["location", "latitude", "longitude"])
                .agg(total_count=("count", "sum"))
                .reset_index()
                .sort_values("latitude")
            )
            if len(s_df) >= 2:
                coords = list(zip(s_df["latitude"], s_df["longitude"]))
                folium.PolyLine(
                    coords, color=color, weight=3, opacity=0.7,
                    tooltip=f"{season} route",
                ).add_to(m)
            for _, row in s_df.iterrows():
                folium.CircleMarker(
                    location=[row["latitude"], row["longitude"]],
                    radius=max(5, int(row["total_count"] / 500)),
                    color=color, fill=True, fill_color=color, fill_opacity=0.7,
                    popup=f"<b>{row['location']}</b><br>Season: {season}<br>"
                          f"Birds: {int(row['total_count']):,}",
                    tooltip=f"{row['location']} ({season})",
                ).add_to(m)

    # Legend
    legend_html = """
    <div style="position:fixed;bottom:40px;left:40px;z-index:1000;
                background:rgba(26,26,46,0.92);padding:15px;border-radius:8px;
                border:1px solid #0f3460;color:#e2e8f0;font-size:13px">
      <b>🦅 Pacific Flyway Waypoints</b><br>
      <span style="color:#e94560">●</span> High density &nbsp;
      <span style="color:#f6a623">●</span> Medium &nbsp;
      <span style="color:#50c878">●</span> Low density
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    st_folium(m, width=None, height=600)

    # Table below map
    st.markdown('<div class="section-header">Location Summary</div>',
                unsafe_allow_html=True)
    display_cols = ["location", "region", "total_count", "observations", "avg_count"]
    loc_display = loc_agg[display_cols].copy()
    loc_display.columns = ["Location", "Region", "Total Birds", "Observations", "Avg/Obs"]
    loc_display["Avg/Obs"] = loc_display["Avg/Obs"].round(0).astype(int)
    st.dataframe(
        loc_display.sort_values("Total Birds", ascending=False).reset_index(drop=True),
        use_container_width=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – SPECIES FORECAST
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Species Forecast":
    st.title("📈 Species Migration Forecast")
    st.markdown("Monthly migration forecast for selected species")
    st.markdown("---")

    col1, col2 = st.columns([2, 1])
    with col1:
        forecast_species = st.selectbox(
            "Select species to forecast", SPECIES, index=0
        )
    with col2:
        forecast_years = st.multiselect(
            "Historical years", [2018, 2019, 2020, 2021, 2022, 2023],
            default=[2021, 2022, 2023]
        )

    sp_df = df_all[df_all["species"] == forecast_species].copy()

    # Monthly average counts (historical)
    monthly_hist = (
        sp_df[sp_df["year"].isin(forecast_years if forecast_years else [2023])]
        .groupby("month")["count"]
        .agg(["mean", "std", "sum"])
        .reindex(range(1, 13))
        .fillna(0)
        .reset_index()
    )
    monthly_hist.columns = ["month", "mean", "std", "total"]
    month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                    "Jul","Aug","Sep","Oct","Nov","Dec"]
    monthly_hist["month_name"] = [month_labels[m-1] for m in monthly_hist["month"]]

    # Simple 2024 forecast: mean + seasonal noise
    rng_fc = np.random.default_rng(99)
    forecast_2024 = monthly_hist["mean"] * rng_fc.uniform(0.95, 1.08, 12)
    monthly_hist["forecast_2024"] = forecast_2024.values

    # Plot
    fig = go.Figure()
    for yr in (forecast_years if forecast_years else [2023]):
        yr_data = (
            sp_df[sp_df["year"] == yr]
            .groupby("month")["count"].mean()
            .reindex(range(1, 13)).fillna(0)
        )
        fig.add_trace(go.Scatter(
            x=month_labels, y=yr_data.values,
            mode="lines+markers", name=str(yr),
            opacity=0.6,
        ))

    # Confidence band
    upper = (monthly_hist["mean"] + monthly_hist["std"]).clip(lower=0)
    lower = (monthly_hist["mean"] - monthly_hist["std"]).clip(lower=0)
    fig.add_trace(go.Scatter(
        x=month_labels + month_labels[::-1],
        y=list(upper) + list(lower[::-1]),
        fill="toself", fillcolor="rgba(233,69,96,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip", name="Confidence band",
    ))
    fig.add_trace(go.Scatter(
        x=month_labels, y=monthly_hist["forecast_2024"],
        mode="lines+markers", name="2024 Forecast",
        line=dict(color="#e94560", width=3, dash="dash"),
        marker=dict(size=10, symbol="diamond"),
    ))

    fig.update_layout(
        title=f"{forecast_species} — Monthly Migration Forecast",
        xaxis_title="Month", yaxis_title="Avg Count",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e2e8f0", height=420,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Monthly stats table
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header">Monthly Statistics</div>',
                    unsafe_allow_html=True)
        disp = monthly_hist[["month_name", "mean", "std", "total", "forecast_2024"]].copy()
        disp.columns = ["Month", "Avg Count", "Std Dev", "Total (hist)", "2024 Forecast"]
        disp = disp.round(0).astype({"Avg Count": int, "Std Dev": int,
                                      "Total (hist)": int, "2024 Forecast": int})
        st.dataframe(disp, use_container_width=True, hide_index=True)

    with col_b:
        st.markdown('<div class="section-header">Peak Migration Months</div>',
                    unsafe_allow_html=True)
        peak = monthly_hist.nlargest(4, "mean")[["month_name", "mean"]].copy()
        peak.columns = ["Month", "Avg Count"]
        peak["Avg Count"] = peak["Avg Count"].round(0).astype(int)
        fig_peak = px.bar(
            peak, x="Month", y="Avg Count",
            color="Avg Count", color_continuous_scale="Reds",
        )
        fig_peak.update_layout(
            height=280, coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
        )
        st.plotly_chart(fig_peak, use_container_width=True)

    # Species comparison heatmap
    st.markdown('<div class="section-header">All-Species Monthly Heatmap</div>',
                unsafe_allow_html=True)
    heat_df = (
        df_all.groupby(["species", "month"])["count"].mean()
        .unstack(fill_value=0)
    )
    heat_df.columns = month_labels
    fig_heat = px.imshow(
        heat_df,
        color_continuous_scale="YlOrRd",
        aspect="auto",
        labels={"x": "Month", "y": "Species", "color": "Avg Count"},
        title="Average Migration Count per Species per Month",
    )
    fig_heat.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=550,
    )
    st.plotly_chart(fig_heat, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 – HISTORICAL ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Historical Analysis":
    st.title("📊 Historical Migration Analysis")
    st.markdown("Trends, patterns and insights across 2018–2023")
    st.markdown("---")

    # Yearly count trend per species
    st.markdown('<div class="section-header">Yearly Count Trend by Species</div>',
                unsafe_allow_html=True)
    yt_df = (
        df_all[df_all["species"].isin(sel_species if sel_species else SPECIES[:5])]
        .groupby(["year", "species"])["count"].sum().reset_index()
    )
    fig_yt = px.line(
        yt_df, x="year", y="count", color="species",
        markers=True,
        labels={"count": "Total Count", "year": "Year"},
    )
    fig_yt.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e2e8f0", height=360,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig_yt, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Season vs Count Box Plot</div>',
                    unsafe_allow_html=True)
        fig_box = px.box(
            df_all, x="season", y="count",
            color="season",
            category_orders={"season": ["Spring", "Summer", "Fall", "Winter"]},
            color_discrete_sequence=["#50c878", "#f6a623", "#e94560", "#4fc3f7"],
            labels={"count": "Count", "season": "Season"},
        )
        fig_box.update_layout(
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0", height=340,
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Temperature vs Count</div>',
                    unsafe_allow_html=True)
        sample = df_all.sample(min(1000, len(df_all)), random_state=1)
        fig_sc = px.scatter(
            sample, x="temperature_c", y="count",
            color="season",
            category_orders={"season": ["Spring", "Summer", "Fall", "Winter"]},
            color_discrete_sequence=["#50c878", "#f6a623", "#e94560", "#4fc3f7"],
            opacity=0.6,
            labels={"temperature_c": "Temperature (°C)", "count": "Count"},
        )
        fig_sc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0", height=340,
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    # Correlation heatmap
    st.markdown('<div class="section-header">Feature Correlation Matrix</div>',
                unsafe_allow_html=True)
    num_cols = ["month", "temperature_c", "wind_kph", "humidity_pct", "count", "is_peak_season"]
    corr = df_all[num_cols].corr()
    fig_corr = px.imshow(
        corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        text_auto=".2f",
        labels={"color": "Correlation"},
    )
    fig_corr.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=400,
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    # Monthly wind & humidity averages
    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="section-header">Avg Wind Speed by Month</div>',
                    unsafe_allow_html=True)
        wind_month = df_all.groupby("month")["wind_kph"].mean().reset_index()
        month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                        "Jul","Aug","Sep","Oct","Nov","Dec"]
        wind_month["month_name"] = [month_labels[m-1] for m in wind_month["month"]]
        fig_w = px.bar(wind_month, x="month_name", y="wind_kph",
                       color="wind_kph", color_continuous_scale="Blues",
                       labels={"wind_kph": "Avg Wind (km/h)", "month_name": "Month"})
        fig_w.update_layout(coloraxis_showscale=False, height=280,
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font_color="#e2e8f0")
        st.plotly_chart(fig_w, use_container_width=True)

    with col4:
        st.markdown('<div class="section-header">Avg Humidity by Month</div>',
                    unsafe_allow_html=True)
        hum_month = df_all.groupby("month")["humidity_pct"].mean().reset_index()
        hum_month["month_name"] = [month_labels[m-1] for m in hum_month["month"]]
        fig_h = px.bar(hum_month, x="month_name", y="humidity_pct",
                       color="humidity_pct", color_continuous_scale="Greens",
                       labels={"humidity_pct": "Avg Humidity (%)", "month_name": "Month"})
        fig_h.update_layout(coloraxis_showscale=False, height=280,
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font_color="#e2e8f0")
        st.plotly_chart(fig_h, use_container_width=True)

    # Raw data expander
    with st.expander("🔍 Raw observation data (first 500 rows)"):
        st.dataframe(df_all.head(500), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 – ML PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 ML Prediction":
    st.title("🤖 Ensemble ML Model")
    st.markdown("Interactive peak-migration predictor + model performance metrics")
    st.markdown("---")

    tab1, tab2 = st.tabs(["🎯 Predict", "📉 Model Performance"])

    # ── Predict tab ────────────────────────────────────────────────────────────
    with tab1:
        st.markdown("### Enter observation details")
        col1, col2, col3 = st.columns(3)
        with col1:
            p_month   = st.slider("Month", 1, 12, 4)
            p_temp    = st.slider("Temperature (°C)", -5.0, 35.0, 15.0, 0.5)
            p_wind    = st.slider("Wind speed (km/h)", 0.0, 50.0, 12.0, 0.5)
        with col2:
            p_humid   = st.slider("Humidity (%)", 10, 95, 55)
            p_count   = st.number_input("Observed count", 1, 5000, 150)
            p_species = st.selectbox("Species", SPECIES)
        with col3:
            p_weather = st.selectbox("Weather", WEATHER_CONDITIONS)
            regions   = sorted(df_all["region"].unique().tolist())
            p_region  = st.selectbox("Region", regions)

        if st.button("🔮 Predict Migration Status", use_container_width=True):
            pred = predict_single(
                MODEL, ENCODERS,
                month=p_month, temperature_c=p_temp, wind_kph=p_wind,
                humidity_pct=p_humid, count=p_count, species=p_species,
                weather=p_weather, region=p_region,
            )
            st.markdown("---")
            res_col1, res_col2, res_col3 = st.columns(3)
            with res_col1:
                color = "#50c878" if pred["prediction"] == 1 else "#e94560"
                icon  = "✅" if pred["prediction"] == 1 else "⛔"
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-value" style="color:{color}">'
                    f'{icon} {pred["label"]}</div>'
                    f'<div class="metric-label">Predicted Status</div>'
                    f'</div>', unsafe_allow_html=True,
                )
            with res_col2:
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-value">{pred["confidence"]}%</div>'
                    f'<div class="metric-label">Confidence</div>'
                    f'</div>', unsafe_allow_html=True,
                )
            with res_col3:
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-value">{pred["peak_prob"]}%</div>'
                    f'<div class="metric-label">Peak Migration Probability</div>'
                    f'</div>', unsafe_allow_html=True,
                )

            # Probability bar
            st.markdown("<br>", unsafe_allow_html=True)
            fig_prob = go.Figure(go.Bar(
                x=[pred["non_peak_prob"], pred["peak_prob"]],
                y=["Non-Peak", "Peak Migration"],
                orientation="h",
                marker_color=["#e94560", "#50c878"],
                text=[f'{pred["non_peak_prob"]}%', f'{pred["peak_prob"]}%'],
                textposition="outside",
            ))
            fig_prob.update_layout(
                title="Prediction Probability",
                xaxis=dict(range=[0, 110], title="Probability (%)"),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0", height=220, showlegend=False,
            )
            st.plotly_chart(fig_prob, use_container_width=True)

    # ── Performance tab ────────────────────────────────────────────────────────
    with tab2:
        st.markdown("### Model Performance Metrics")

        m1, m2, m3, m4 = st.columns(4)
        for col, val, lbl in [
            (m1, f"{ACCURACY*100:.2f}%",              "Accuracy"),
            (m2, f"{results['roc_auc']*100:.2f}%",    "ROC-AUC"),
            (m3, f"{results['report']['1']['precision']*100:.2f}%", "Precision (Peak)"),
            (m4, f"{results['report']['1']['recall']*100:.2f}%",    "Recall (Peak)"),
        ]:
            with col:
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-value">{val}</div>'
                    f'<div class="metric-label">{lbl}</div>'
                    f'</div>', unsafe_allow_html=True,
                )
        st.markdown("<br>", unsafe_allow_html=True)

        col_a, col_b = st.columns(2)

        # Confusion matrix
        with col_a:
            st.markdown('<div class="section-header">Confusion Matrix</div>',
                        unsafe_allow_html=True)
            cm = results["conf_matrix"]
            fig_cm = px.imshow(
                cm,
                labels={"x": "Predicted", "y": "Actual", "color": "Count"},
                x=["Non-Peak", "Peak"], y=["Non-Peak", "Peak"],
                color_continuous_scale="Reds",
                text_auto=True,
            )
            fig_cm.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=320,
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        # Feature importance
        with col_b:
            st.markdown('<div class="section-header">Feature Importance (Random Forest)</div>',
                        unsafe_allow_html=True)
            fi = results["feature_importance"].reset_index()
            fi.columns = ["Feature", "Importance"]
            fig_fi = px.bar(
                fi, x="Importance", y="Feature", orientation="h",
                color="Importance", color_continuous_scale="Reds",
            )
            fig_fi.update_layout(
                yaxis={"autorange": "reversed"}, coloraxis_showscale=False,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0", height=320,
            )
            st.plotly_chart(fig_fi, use_container_width=True)

        # Classification report
        st.markdown('<div class="section-header">Classification Report</div>',
                    unsafe_allow_html=True)
        report = results["report"]
        report_df = pd.DataFrame({
            "Class":     ["Non-Peak (0)", "Peak Migration (1)", "Macro avg", "Weighted avg"],
            "Precision": [report["0"]["precision"], report["1"]["precision"],
                          report["macro avg"]["precision"], report["weighted avg"]["precision"]],
            "Recall":    [report["0"]["recall"], report["1"]["recall"],
                          report["macro avg"]["recall"], report["weighted avg"]["recall"]],
            "F1-Score":  [report["0"]["f1-score"], report["1"]["f1-score"],
                          report["macro avg"]["f1-score"], report["weighted avg"]["f1-score"]],
            "Support":   [int(report["0"]["support"]), int(report["1"]["support"]),
                          int(report["macro avg"]["support"]),
                          int(report["weighted avg"]["support"])],
        })
        report_df[["Precision","Recall","F1-Score"]] = (
            report_df[["Precision","Recall","F1-Score"]].mul(100).round(2)
        )
        st.dataframe(report_df, use_container_width=True, hide_index=True)

        # Model architecture
        st.markdown('<div class="section-header">Ensemble Architecture</div>',
                    unsafe_allow_html=True)
        st.markdown("""
| Component | Algorithm | Parameters |
|-----------|-----------|------------|
| Base 1 | Random Forest | 300 trees, unlimited depth |
| Base 2 | Gradient Boosting | 200 trees, lr=0.10, depth=5 |
| Base 3 | Logistic Regression | Max iter=1000, L2 penalty |
| Meta | Soft Voting | Average of class probabilities |

**Voting strategy:** Soft voting — each sub-model outputs a probability vector;
the ensemble averages them and picks the class with the highest average probability.
        """)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>🦅 Bird Migration Prediction Dashboard · "
    "US Pacific Flyway · Ensemble ML · "
    f"Accuracy {ACCURACY*100:.2f}%</small></center>",
    unsafe_allow_html=True,
)
