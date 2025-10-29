# 🚚 NexGen Logistics — Profitability Optimization Dashboard  
**Built for the OFI Logistics Innovation Challenge 2025**

---

## 🧭 Project Overview
This project presents an interactive **Profitability Optimization Dashboard** for NexGen Logistics — a fictional but representative mid-sized transport company facing declining delivery margins.

The objective is to enable operations managers and analysts to:
- **Visualize profit & loss across carriers, routes, and priorities.**
- **Simulate operational cost changes (Fuel, Labor, Utilization, Price).**
- **Identify high-loss routes and carriers.**
- **Support data-driven decisions** for pricing, route planning, and vendor management.

The dashboard is built entirely with **Python & Streamlit**, offering real-time interactivity and business storytelling through KPI cards, charts, and live “what-if” simulations.

---

## 💡 Business Problem
Logistics providers often experience margin volatility due to fluctuating fuel costs, inefficient route allocations, and carrier performance differences.  
Manual spreadsheets and static BI reports make it difficult to analyze profitability at the **order level** or test “what-if” scenarios (e.g., *What happens if fuel rises 10%?*).

This dashboard solves that by:
- Unifying revenue and cost data across multiple sources.
- Normalizing inconsistent scales (revenue vs cost).
- Automating KPI computation and visual storytelling.
- Providing *instant scenario testing* for key cost levers.

---

## 🎯 Objectives
| Goal | Description |
|------|--------------|
| **Analyze Profitability Drivers** | Identify top loss routes, carriers, and orders |
| **Simulate Business Scenarios** | Interactive sliders for cost & price changes |
| **Generate Insights** | Dynamic cards summarizing key loss contributors |
| **Support Data Export** | Download filtered results for further use |
| **Improve Decision-making** | Translate data into cost-saving actions |

---

## ⚙️ Tech Stack
| Layer | Tools Used |
|-------|-------------|
| **Frontend / UI** | Streamlit |
| **Data Processing** | Python, Pandas, NumPy |
| **Visualization** | Plotly Express (interactive charts) |
| **Storage / Files** | Local CSVs (normalized and merged datasets) |
| **Deployment (optional)** | Streamlit Cloud / Local run |

---

## 📊 Key Features
### 🔹 1. KPI Dashboard
- Total Orders, Total Profit, Avg Profit Margin, % Loss Orders, and Avg Cost/km.  
- All metrics update **live** as filters or what-if sliders change.

### 🔹 2. Dynamic “What-If” Analysis
Adjust core business levers via sidebar sliders:
- Fuel cost %
- Labor cost %
- Price/Shipping rate %
- Utilization efficiency %

Each slider updates KPIs and visualizations **in real-time** to reflect impact on margins and profit.

### 🔹 3. Smart Insights
- Highlights **top loss-contributing carrier** and **worst-performing route** automatically.  
- Displays contextual business insight cards for quick storytelling.

### 🔹 4. Interactive Visualizations
| Visualization | Purpose |
|----------------|----------|
| **Profit vs Loss Donut** | Distribution of profit vs loss orders |
| **Loss Contribution Bar** | Share of total loss by carrier |
| **Top-10 Loss Orders Table + Bar** | Identify specific orders driving negative margins |
| **Avg Margin by Carrier** | Compare average profitability by logistics partner |
| **Weekly Profit Trend (Line)** | Track performance over time |
| **Profit vs Cost/km (Scatter)** | Visualize efficiency across orders |
| **Profit by Priority (Box)** | Study service level impact on profit |
| **Revenue Treemap (Origin → Destination)** | Analyze route-level contribution to revenue |

### 🔹 5. Export & Reporting
- Download filtered CSV data for external analysis or reporting.  
- Ideal for financial or operational planning decks.

---

## 🧮 Data Preparation
### Datasets Used
Located in the `/data/` folder:
- `merged_final.csv`
- `cleaned_profit_data.csv`
- `cleaned_profit_data_normalized.csv` (preferred)

### Normalization Rationale
Revenues were initially recorded at a **normalized scale** (₹250–₹500), while costs were in full rupee units (~₹1,500), causing unrealistic negative margins.  
Revenues were **rescaled uniformly (≈4×)** so that median margins align near 0%, preserving **relative order** but restoring **business realism**.

> This correction ensures the dashboard’s metrics and what-if simulations reflect real business conditions.

---

## 🧭 Interactivity & UX
- Sidebar filters for date, carrier, origin, destination, and priority.  
- KPI cards with **dynamic deltas** between base and adjusted scenarios.  
- Smooth transition of charts with **Plotly hover insights**.  
- Fully responsive layout suitable for screenshots or live demo.

---

## 🧭 Demo Video
https://drive.google.com/file/d/1mY-gRqfV7xyBdG3lJ2MtOVFv44o360dg/view?usp=sharing
