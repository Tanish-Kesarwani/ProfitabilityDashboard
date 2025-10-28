# app/app.py
"""
Profitability Optimization Dashboard (Streamlit)
- Auto-detects normalized *_adj columns and prefers them.
- Loads cleaned data from data/ (normalized preferred).
- Shows KPI cards, interactive charts, filters, CSV download.
- Includes dynamic insight card, loss/profit donut, loss contribution by carrier,
  top-10 loss orders, and a richer what-if panel. The predictive UI has been removed.
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import json
import plotly.express as px

# ---------- Config ----------
DATA_DIR = Path("data")
st.set_page_config(
    page_title="Profitability Optimization Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Helpers & Caching ----------
@st.cache_data(ttl=3600)
def _get_csv_columns(fp: Path):
    return pd.read_csv(fp, nrows=0).columns.tolist()

@st.cache_data(ttl=3600)
def load_best_dataset():
    candidates = [
        DATA_DIR / "cleaned_profit_data_normalized.csv",
        DATA_DIR / "cleaned_profit_data.csv",
        DATA_DIR / "merged_final.csv",
        DATA_DIR / "merged_final.csv",  # fallback
    ]
    for fp in candidates:
        if fp and fp.exists():
            cols = _get_csv_columns(fp)
            parse_dates = [c for c in ["order_date"] if c in cols]
            df = pd.read_csv(fp, parse_dates=parse_dates)
            return df, fp
    raise FileNotFoundError("No suitable dataset found in data/. Expected cleaned_profit_data_normalized.csv or cleaned_profit_data.csv or merged_final.csv")

@st.cache_data(ttl=3600)
def load_json_if_exists(fname):
    p = DATA_DIR / fname
    if p.exists():
        with open(p, "r") as f:
            return json.load(f)
    return None

def prefer_adj(df, col_base):
    """Return column name: prefer <col_base>_adj if present else <col_base> if present else None."""
    if df is None:
        return None
    if f"{col_base}_adj" in df.columns:
        return f"{col_base}_adj"
    if col_base in df.columns:
        return col_base
    return None

def to_csv_bytes(df):
    return df.to_csv(index=False).encode('utf-8')

# ---------- Load Data ----------
st.title("🚚 NexGen Logistics — Profitability Optimization Dashboard")

with st.spinner("Loading dataset..."):
    try:
        df, loaded_fp = load_best_dataset()
    except Exception as e:
        st.error(f"Could not load dataset: {e}")
        st.stop()

st.sidebar.markdown(f"**Data file:** `{loaded_fp.name}`")

# ---------- Column detection ----------
profit_col = prefer_adj(df, "profit")
margin_col = prefer_adj(df, "profit_margin")
revenue_col = prefer_adj(df, "revenue")
cost_col = prefer_adj(df, "total_cost")
distance_col = "distance_km" if "distance_km" in df.columns else None
costpkm_col = "cost_per_km" if "cost_per_km" in df.columns else None

carrier_col = "carrier_name" if "carrier_name" in df.columns else ("carrier" if "carrier" in df.columns else None)
origin_col = "origin" if "origin" in df.columns else None
dest_col = "destination" if "destination" in df.columns else None
priority_col = "priority_level" if "priority_level" in df.columns else None

if "order_date" in df.columns:
    df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')

# ---------- Sidebar Filters ----------
st.sidebar.header("Filters")

# Date filter
if "order_date" in df.columns:
    min_date, max_date = df['order_date'].min(), df['order_date'].max()
    date_range = st.sidebar.date_input("Order date range", value=(min_date.date(), max_date.date()))
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        mask_date = df['order_date'].between(start_d, end_d)
    else:
        mask_date = pd.Series(True, index=df.index)
else:
    mask_date = pd.Series(True, index=df.index)

# Carrier filter
if carrier_col:
    carriers = st.sidebar.multiselect(
        "Carrier",
        options=sorted(df[carrier_col].fillna("Unknown").unique()),
        default=sorted(df[carrier_col].fillna("Unknown").unique())
    )
    mask_carrier = df[carrier_col].fillna("Unknown").isin(carriers)
else:
    mask_carrier = pd.Series(True, index=df.index)

# Origin / Destination filters
if origin_col:
    origins = st.sidebar.multiselect(
        "Origin",
        options=sorted(df[origin_col].fillna("Unknown").unique()),
        default=sorted(df[origin_col].fillna("Unknown").unique())
    )
    mask_origin = df[origin_col].fillna("Unknown").isin(origins)
else:
    mask_origin = pd.Series(True, index=df.index)

if dest_col:
    dests = st.sidebar.multiselect(
        "Destination",
        options=sorted(df[dest_col].fillna("Unknown").unique()),
        default=sorted(df[dest_col].fillna("Unknown").unique())
    )
    mask_dest = df[dest_col].fillna("Unknown").isin(dests)
else:
    mask_dest = pd.Series(True, index=df.index)

# Priority filter
if priority_col:
    priorities = st.sidebar.multiselect(
        "Priority",
        options=sorted(df[priority_col].fillna("Unknown").unique()),
        default=sorted(df[priority_col].fillna("Unknown").unique())
    )
    mask_priority = df[priority_col].fillna("Unknown").isin(priorities)
else:
    mask_priority = pd.Series(True, index=df.index)

# Show only loss-making orders
only_losses = st.sidebar.checkbox("Show only loss-making orders", value=False)
if profit_col:
    if only_losses:
        mask_losses = df[profit_col] <= 0
    else:
        mask_losses = pd.Series(True, index=df.index)
else:
    mask_losses = pd.Series(True, index=df.index)

# ---------- Apply combined mask ----------
mask = mask_date & mask_carrier & mask_origin & mask_dest & mask_priority & mask_losses
filtered = df[mask].copy()

# ---------- KPI + Richer What-if Section ----------
st.markdown("## Key Performance Indicators")

# identify cost component columns heuristically
cost_components = [c for c in filtered.columns if any(k in c.lower() for k in ["fuel","labor","maintenance","toll","packaging","insurance","technology_platform_fee","other_overhead"])]
fixed_like = [c for c in cost_components if any(k in c.lower() for k in ["maintenance","insurance","technology_platform_fee","other_overhead"])]
fuel_cols = [c for c in filtered.columns if "fuel" in c.lower()]
labor_cols = [c for c in filtered.columns if "labor" in c.lower()]

# Defensive computation of base_revenue, base_total_cost, base_profit, base_margin
# Use pandas Series everywhere so fillna() receives aligned Series (not ndarray)

# 1) base_total_cost (components preferred)
if cost_col in filtered.columns:
    base_total_cost = pd.to_numeric(filtered[cost_col], errors='coerce').fillna(0.0)
elif cost_components:
    base_total_cost = filtered[cost_components].apply(lambda s: pd.to_numeric(s, errors='coerce')).fillna(0.0).sum(axis=1)
else:
    base_total_cost = pd.Series(0.0, index=filtered.index)

# 2) base_revenue
if revenue_col in filtered.columns:
    base_revenue = pd.to_numeric(filtered[revenue_col], errors='coerce').fillna(0.0)
else:
    base_revenue = pd.Series(0.0, index=filtered.index)

# 3) base_profit
if profit_col and profit_col in filtered.columns:
    base_profit = pd.to_numeric(filtered[profit_col], errors='coerce')
    fallback_profit = (base_revenue - base_total_cost)
    base_profit = base_profit.fillna(fallback_profit)
else:
    base_profit = base_revenue - base_total_cost
base_profit = pd.Series(base_profit, index=filtered.index)

# 4) base_margin
if margin_col and margin_col in filtered.columns:
    existing_margin = pd.to_numeric(filtered[margin_col], errors='coerce')
else:
    existing_margin = pd.Series(np.nan, index=filtered.index)

with np.errstate(divide='ignore', invalid='ignore'):
    fallback_margin_values = np.where(base_revenue.values > 0, (base_profit.values / base_revenue.values), 0.0)
fallback_margin = pd.Series(fallback_margin_values, index=filtered.index)

base_margin = existing_margin.fillna(fallback_margin)
base_margin = pd.to_numeric(base_margin, errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(0.0)

# baseline KPIs
baseline = {
    "orders": int(filtered.shape[0]),
    "total_profit": float(base_profit.sum()),
    "avg_margin": float(np.nanmean(base_margin)) if len(base_margin)>0 else 0.0,
    "loss_pct": float((base_profit <= 0).mean()*100) if len(base_profit)>0 else 0.0,
    "avg_cost_per_km": float(filtered[costpkm_col].mean()) if costpkm_col and costpkm_col in filtered.columns else None
}

# Sidebar what-if controls
st.sidebar.markdown("### What-if adjustments (impact KPIs live)")
fuel_adj_pct = st.sidebar.slider("Fuel cost change (%)", -50, 200, 0, help="Apply % change to fuel-related cost components.")
labor_adj_pct = st.sidebar.slider("Labor cost change (%)", -50, 200, 0, help="Apply % change to labor-related cost components.")
price_adj_pct = st.sidebar.slider("Price / Shipping charge change (%)", -50, 200, 0, help="Apply % markup to revenue (simulate repricing).")
utilization_pct = st.sidebar.slider("Consolidation / Utilization improvement (%)", -50, 200, 0, help="Simulate better vehicle utilization (reduces per-order fixed costs).")

# compute adjusted copy
adjusted = filtered.copy()

# 1) adjust fuel
if fuel_cols:
    fuel_factor = 1 + fuel_adj_pct / 100.0
    for c in fuel_cols:
        if pd.api.types.is_numeric_dtype(adjusted[c]):
            adjusted[c] = adjusted[c] * fuel_factor

# 2) adjust labor
if labor_cols:
    labor_factor = 1 + labor_adj_pct / 100.0
    for c in labor_cols:
        if pd.api.types.is_numeric_dtype(adjusted[c]):
            adjusted[c] = adjusted[c] * labor_factor

# 3) consolidation/utilization reduces fixed-like per-order costs
if fixed_like:
    util_factor = max(0.0, 1 - utilization_pct / 100.0)
    for c in fixed_like:
        if pd.api.types.is_numeric_dtype(adjusted[c]):
            adjusted[c] = adjusted[c] * util_factor

# 4) recompute total cost
if cost_components:
    for c in cost_components:
        adjusted[c] = pd.to_numeric(adjusted[c], errors='coerce').fillna(0.0)
    adjusted['total_cost_sim'] = adjusted[cost_components].sum(axis=1)
elif cost_col in adjusted.columns:
    comp_factor = 1 + (fuel_adj_pct + labor_adj_pct) / 200.0
    adjusted['total_cost_sim'] = pd.to_numeric(adjusted[cost_col], errors='coerce').fillna(0.0) * comp_factor
else:
    adjusted['total_cost_sim'] = base_total_cost.copy()

# 5) revenue adjust
if revenue_col in adjusted.columns:
    price_factor = 1 + price_adj_pct / 100.0
    adjusted['revenue_sim'] = pd.to_numeric(adjusted[revenue_col], errors='coerce').fillna(0.0) * price_factor
else:
    adjusted['revenue_sim'] = base_revenue.copy()

# 6) recompute profit & margin
adjusted['profit_sim'] = adjusted['revenue_sim'] - adjusted['total_cost_sim']
adjusted['margin_sim'] = np.where(adjusted['revenue_sim'] > 0, adjusted['profit_sim'] / adjusted['revenue_sim'], 0.0)

# adjusted KPIs
if distance_col in adjusted.columns and adjusted[distance_col].sum() > 0:
    adj_avg_cost_per_km = float(adjusted['total_cost_sim'].sum() / (adjusted[distance_col].sum()))
else:
    adj_avg_cost_per_km = baseline['avg_cost_per_km']

adj_kpis = {
    "orders": int(adjusted.shape[0]),
    "total_profit": float(adjusted['profit_sim'].sum()),
    "avg_margin": float(np.nanmean(adjusted['margin_sim'])) if len(adjusted)>0 else 0.0,
    "loss_pct": float((adjusted['profit_sim'] <= 0).mean()*100) if len(adjusted)>0 else 0.0,
    "avg_cost_per_km": adj_avg_cost_per_km
}

# KPI metrics with deltas
k1, k2, k3, k4, k5 = st.columns([1,1,1,1,1])

k1_val = f"{baseline['orders']:,}"
k2_val = f"{baseline['total_profit']:,.2f}"
k3_val = f"{baseline['avg_margin']:.2%}"
k4_val = f"{baseline['loss_pct']:.1f}%"
k5_val = f"{baseline['avg_cost_per_km']:.2f}" if baseline['avg_cost_per_km'] is not None else "N/A"

d2 = f"{adj_kpis['total_profit'] - baseline['total_profit']:+,.2f}"
d3 = f"{adj_kpis['avg_margin'] - baseline['avg_margin']:+.2%}"
d4 = f"{adj_kpis['loss_pct'] - baseline['loss_pct']:+.1f}%"
d5 = f"{(adj_kpis['avg_cost_per_km'] - baseline['avg_cost_per_km']):+.2f}" if (baseline['avg_cost_per_km'] is not None and adj_kpis['avg_cost_per_km'] is not None) else None

k1.metric("📦 Total Orders", k1_val)
k2.metric("💰 Total Profit (₹)", k2_val, delta=d2)
k3.metric("📈 Avg Profit Margin", k3_val, delta=d3)
k4.metric("⚠️ Loss Orders %", k4_val, delta=d4)
k5.metric("🛣 Avg Cost / KM (₹)", k5_val, delta=d5)

status = "Loss-making" if adj_kpis['total_profit'] < 0 else "Profitable"
st.caption(f"Status (simulated): **{status}** — adjustments applied live. Fuel: {fuel_adj_pct}%, Labor: {labor_adj_pct}%, Price: {price_adj_pct}%, Utilization: {utilization_pct}%.")

# ---------------------------
# Dynamic Insight + Extra Visuals
# ---------------------------

use_profit = profit_col is not None and profit_col in filtered.columns
use_margin = margin_col is not None and margin_col in filtered.columns

# top loss carrier
try:
    if use_profit and carrier_col in filtered.columns:
        loss_by_carrier = filtered.loc[filtered[profit_col] < 0].groupby(carrier_col)[profit_col].sum().abs().sort_values(ascending=False)
        if not loss_by_carrier.empty:
            top_carrier = loss_by_carrier.index[0]
            top_carrier_loss_share = (loss_by_carrier.iloc[0] / loss_by_carrier.sum()) * 100
            top_carrier_text = f"Top loss driver: **{top_carrier}** — accounts for **{top_carrier_loss_share:.1f}%** of total losses in the filtered view."
        else:
            top_carrier_text = "No loss-making carriers in the filtered view."
    else:
        top_carrier_text = "Carrier or profit column missing — cannot compute loss driver."
except Exception as e:
    top_carrier_text = f"Insight computation error: {e}"

# top loss route
try:
    if use_profit and origin_col in filtered.columns and dest_col in filtered.columns:
        rd = filtered.loc[filtered[profit_col] < 0].groupby([origin_col,dest_col])[profit_col].sum().abs().sort_values(ascending=False)
        if not rd.empty:
            top_route = f"{rd.index[0][0]} → {rd.index[0][1]}"
            top_route_loss = rd.iloc[0]
            route_text = f"Top loss route: **{top_route}**, total loss ₹{top_route_loss:,.0f}."
        else:
            route_text = "No loss-making routes in the filtered view."
    else:
        route_text = "Origin/Destination or profit column missing — cannot compute top route."
except Exception as e:
    route_text = f"Route insight error: {e}"

st.info(f"🚨 Snapshot Insight — {top_carrier_text} {route_text}")

# Donut: Loss vs Profit distribution
st.subheader("Loss vs Profit Order Distribution")
if use_profit:
    filtered = filtered.copy()
    filtered['profit_flag'] = np.where(filtered[profit_col] > 0, 'Profit', np.where(filtered[profit_col] < 0, 'Loss', 'Break-even'))
    pie = px.pie(
        filtered,
        names='profit_flag',
        title="Profit vs Loss Distribution (orders)",
        hole=0.45,
        color_discrete_map={'Profit':'#2ca02c','Loss':'#d62728','Break-even':'#7f7f7f'}
    )
    pie.update_traces(textinfo='percent+label')
    st.plotly_chart(pie, use_container_width=True)
else:
    st.info("Profit column missing — cannot render Loss vs Profit chart.")

# Loss contribution by carrier
st.subheader("Loss Contribution by Carrier")
if use_profit and carrier_col in filtered.columns:
    loss_by_carrier = filtered.loc[filtered[profit_col] < 0].groupby(carrier_col)[profit_col].sum().abs().sort_values(ascending=False)
    if not loss_by_carrier.empty:
        loss_df = loss_by_carrier.reset_index().rename(columns={carrier_col: 'carrier', profit_col: 'loss_amount'})
        loss_df['loss_pct'] = loss_df['loss_amount'] / loss_df['loss_amount'].sum() * 100
        fig_loss = px.bar(
            loss_df,
            x='loss_pct',
            y='carrier',
            orientation='h',
            hover_data=['loss_amount','loss_pct'],
            labels={'loss_pct':'% of total loss', 'carrier':'Carrier'},
            title="Share of Total Loss by Carrier (filtered)"
        )
        fig_loss.update_layout(height=420)
        st.plotly_chart(fig_loss, use_container_width=True)
    else:
        st.info("No loss-making orders for current filters.")
else:
    st.info("Carrier or profit column missing — cannot render loss contribution chart.")

# Top 10 loss-making orders
st.subheader("Top 10 Loss-Making Orders (by loss amount)")
if use_profit and 'order_id' in filtered.columns:
    tmp = filtered.copy()
    tmp['loss_amt'] = tmp[profit_col].abs()
    top_losses = tmp.loc[tmp[profit_col] < 0].sort_values('loss_amt', ascending=False).head(10)
    if not top_losses.empty:
        display_cols = ['order_id']
        if carrier_col in tmp.columns: display_cols.append(carrier_col)
        if origin_col in tmp.columns and dest_col in tmp.columns:
            display_cols.extend([origin_col,dest_col])
        display_cols += [profit_col]
        st.dataframe(top_losses[display_cols].rename(columns={profit_col:'profit'}), width=900)
        fig_top = px.bar(top_losses, x='loss_amt', y='order_id', orientation='h', title="Top 10 Loss Orders (₹)", labels={'loss_amt':'Loss (₹)','order_id':'Order ID'})
        fig_top.update_layout(height=380)
        st.plotly_chart(fig_top, use_container_width=True)
    else:
        st.info("No loss orders to display for the current filters.")
else:
    st.info("Order ID or profit column missing — cannot show top-loss table.")

# ---------- Main Visualizations ----------
st.markdown("## Visualizations")

# Avg margin by carrier
st.subheader("Average Profit Margin by Carrier")
if carrier_col:
    # build aggregation carefully depending on available columns
    if margin_col and margin_col in filtered.columns:
        carrier_agg = filtered.groupby(carrier_col).agg(
            orders=('order_id','count') if 'order_id' in filtered.columns else (revenue_col,'count'),
            avg_margin=(margin_col,'mean'),
            avg_profit=(profit_col,'mean') if profit_col in filtered.columns else (revenue_col,'mean')
        ).reset_index().sort_values('avg_margin')
    elif profit_col in filtered.columns:
        carrier_agg = filtered.groupby(carrier_col).agg(
            orders=('order_id','count') if 'order_id' in filtered.columns else (revenue_col,'count'),
            avg_margin=(profit_col,'mean'),
            avg_profit=(profit_col,'mean')
        ).reset_index().sort_values('avg_margin')
    else:
        carrier_agg = None

    if carrier_agg is not None:
        fig = px.bar(carrier_agg, x='avg_margin', y=carrier_col, orientation='h',
                     hover_data=['orders','avg_profit'], labels={'avg_margin':'Avg Profit Margin'})
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough data for carrier aggregation.")
else:
    st.info("No carrier data available for carrier-level chart.")

# Weekly profit trend
st.subheader("Profit Trend Over Time (Weekly)")
if 'order_date' in filtered.columns and profit_col in filtered.columns:
    weekly = filtered.groupby(pd.Grouper(key='order_date', freq='W'))[profit_col].sum().reset_index()
    fig2 = px.line(weekly, x='order_date', y=profit_col, title="Weekly Profit Trend")
    fig2.update_layout(height=400)
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No order_date or profit column available for trend chart.")

# Scatter: profit vs cost per km
st.subheader("Profit vs Cost per KM")
if costpkm_col and costpkm_col in filtered.columns and profit_col in filtered.columns:
    fig3 = px.scatter(
        filtered,
        x=costpkm_col,
        y=profit_col,
        color=priority_col if priority_col in filtered.columns else None,
        hover_data=['order_id', carrier_col, origin_col if origin_col in filtered.columns else None],
        title="Profit vs Cost per KM"
    )
    fig3.update_layout(height=450)
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("Insufficient data for scatter (need cost_per_km and profit).")

# Box: profit distribution by priority
st.subheader("Profit Distribution by Priority Level")
if priority_col and priority_col in filtered.columns and profit_col in filtered.columns:
    fig4 = px.box(filtered, x=priority_col, y=profit_col, points="outliers", title="Profit by Priority")
    fig4.update_layout(height=400)
    st.plotly_chart(fig4, use_container_width=True)
else:
    st.info("No priority or profit data available for box plot.")

# Treemap: revenue by origin -> destination
st.subheader("Revenue Treemap by Origin / Destination")
if origin_col in filtered.columns and dest_col in filtered.columns and revenue_col in filtered.columns:
    fig5 = px.treemap(filtered, path=[origin_col,dest_col], values=revenue_col, title="Revenue by Route")
    fig5.update_layout(height=600)
    st.plotly_chart(fig5, use_container_width=True)
else:
    st.info("Origin/Destination or revenue column missing for treemap.")

# ---------- Export filtered CSV ----------
st.markdown("## Export Data")
csv_bytes = to_csv_bytes(filtered)
st.download_button("Download filtered CSV", data=csv_bytes, file_name="filtered_profitability_data.csv", mime="text/csv")

# ---------- Footer ----------
st.markdown("---")
st.caption("© 2025 NexGen Logistics | Built for OFI Logistics Innovation Challenge — Dashboard by Tanish Kesarwani. See README.md for run instructions and assumptions.")
