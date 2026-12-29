
import streamlit as st
import pandas as pd
from pathlib import Path

from agent import BusinessAgent
from numerical_analysis import least_squares, predict_demand


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="BizPilot AI | Business Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM THEME
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #e5e7eb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: #111a2e;
    border-right: 1px solid #243149;
}

[data-testid="stSidebar"] h1 {
    color: #ffffff;
}

[data-testid="stMetric"] {
    background: #141f33;
    border: 1px solid #273650;
    padding: 16px 12px;
    border-radius: 14px;
    min-height: 115px;
    overflow: visible;
}

[data-testid="stMetricLabel"] {
    color: #9caec8 !important;
    font-size: 13px !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: clamp(17px, 1.5vw, 26px) !important;
    white-space: normal !important;
    overflow-wrap: anywhere;
}

[data-testid="stMetricDelta"] {
    font-size: 11px;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

p, label {
    color: #b7c5d9;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #273650;
    border-radius: 12px;
    overflow: hidden;
}

.stButton > button {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 0.55rem 1rem;
    font-weight: 600;
}

.stButton > button:hover {
    background: #1d4ed8;
    color: white;
    border: none;
}

div[data-testid="stChatMessage"] {
    background: #141f33;
    border: 1px solid #273650;
    border-radius: 12px;
}

hr {
    border-color: #273650;
}

.header-box {
    background: linear-gradient(110deg, #172b4d, #172554);
    border: 1px solid #29446d;
    padding: 26px;
    border-radius: 16px;
    margin-bottom: 25px;
}

.header-box h1 {
    font-size: 30px;
    margin-bottom: 5px;
}

.header-box p {
    color: #b9c9e3;
    margin-bottom: 0;
}

.section-label {
    color: #60a5fa;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.info-card {
    background: #141f33;
    border: 1px solid #273650;
    border-radius: 13px;
    padding: 20px;
    margin-bottom: 12px;
}

.info-card h3 {
    font-size: 17px;
    margin-bottom: 8px;
}

.info-card p {
    font-size: 13px;
    color: #a7b6cc;
    margin-bottom: 0;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD AND VALIDATE BUSINESS DATA
# ==================================================

DATA_FILE = Path(__file__).resolve().parent / "business_data.csv"

if not DATA_FILE.exists():
    st.error(f"Business dataset not found: {DATA_FILE}")
    st.stop()

try:
    # Load CSV through BusinessAgent
    agent = BusinessAgent(str(DATA_FILE))

    data = agent.data.copy()

    # Clean CSV column names
    data.columns = (
        data.columns
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )

    # Required columns
    required_columns = [
        "Date",
        "Product_ID",
        "Product",
        "Category",
        "Units_Sold",
        "Unit_Price",
        "Cost_Price",
        "Stock",
        "Reorder_Level"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        st.error(
            f"Dataset is missing required columns: {missing_columns}"
        )

        st.write(
            "Columns actually loaded:",
            data.columns.tolist()
        )

        st.stop()

    # Convert data types
    data["Date"] = pd.to_datetime(data["Date"])

    numeric_columns = [
        "Units_Sold",
        "Unit_Price",
        "Cost_Price",
        "Stock",
        "Reorder_Level"
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise"
        )

except Exception as error:
    st.error("Unable to load the business dataset.")
    st.exception(error)
    st.stop()


# ==================================================
# 4. BUSINESS CALCULATIONS
# ==================================================

# One row per product for inventory calculations
products = data.drop_duplicates("Product").copy()

# Historical sales calculations
total_units = int(data["Units_Sold"].sum())

total_revenue = float(
    (data["Units_Sold"] * data["Unit_Price"]).sum()
)

total_cost = float(
    (data["Units_Sold"] * data["Cost_Price"]).sum()
)

gross_profit = total_revenue - total_cost

profit_margin = (
    gross_profit / total_revenue * 100
    if total_revenue else 0
)

total_products = len(products)

# Inventory alerts
low_stock = products[
    products["Stock"] <= products["Reorder_Level"]
].copy()

healthy_stock = total_products - len(low_stock)

# Inventory valuation
inventory_value = float(
    (products["Stock"] * products["Cost_Price"]).sum()
)

# Product-level analysis
product_analysis = data.copy()

product_analysis["Revenue"] = (
    product_analysis["Units_Sold"] *
    product_analysis["Unit_Price"]
)

product_analysis["Cost"] = (
    product_analysis["Units_Sold"] *
    product_analysis["Cost_Price"]
)

product_analysis["Gross Profit"] = (
    product_analysis["Revenue"] -
    product_analysis["Cost"]
)

product_summary = (
    product_analysis.groupby("Product")
    .agg(
        Units_Sold=("Units_Sold", "sum"),
        Revenue=("Revenue", "sum"),
        Gross_Profit=("Gross Profit", "sum")
    )
    .sort_values("Revenue", ascending=False)
)

# Category-level analysis
category_summary = (
    product_analysis.groupby("Category")
    .agg(
        Units_Sold=("Units_Sold", "sum"),
        Revenue=("Revenue", "sum"),
        Gross_Profit=("Gross Profit", "sum")
    )
    .sort_values("Revenue", ascending=False)
)


# ==================================================
# 5. REUSABLE FUNCTIONS
# ==================================================

def page_header(title, description):

    st.markdown(f"""
    <div class="header-box">
        <h1>{title}</h1>
        <p>{description}</p>
    </div>
    """, unsafe_allow_html=True)


def section_title(title, description=None):

    st.markdown(f"### {title}")

    if description:
        st.caption(description)


def compact_pkr(value):
    """Format large PKR amounts."""

    value = float(value)

    if abs(value) >= 1_000_000:
        return f"PKR {value / 1_000_000:.2f}M"

    if abs(value) >= 1_000:
        return f"PKR {value / 1_000:.2f}K"

    return f"PKR {value:,.0f}"


def render_assistant_response(response):
    """Display structured assistant responses as tables."""

    if response.startswith("PRODUCT PERFORMANCE"):

        st.markdown("### Product Performance")

        display_data = product_summary.reset_index().copy()

        display_data["Revenue"] = display_data["Revenue"].apply(
            lambda x: f"PKR {x:,.0f}"
        )

        display_data["Gross_Profit"] = display_data["Gross_Profit"].apply(
            lambda x: f"PKR {x:,.0f}"
        )

        st.dataframe(
            display_data,
            width="stretch",
            hide_index=True
        )

    elif response.startswith("CATEGORY PERFORMANCE"):

        st.markdown("### Category Performance")

        display_data = category_summary.reset_index().copy()

        display_data["Revenue"] = display_data["Revenue"].apply(
            lambda x: f"PKR {x:,.0f}"
        )

        display_data["Gross_Profit"] = display_data["Gross_Profit"].apply(
            lambda x: f"PKR {x:,.0f}"
        )

        st.dataframe(
            display_data,
            width="stretch",
            hide_index=True
        )

    elif (
        response.startswith("INVENTORY ALERT")
        or response.startswith("LOW STOCK PRODUCTS:")
    ):

        st.markdown("### Inventory Alert")

        if low_stock.empty:

            st.success(
                "No products currently require restocking."
            )

        else:

            st.dataframe(
                low_stock[
                    ["Product", "Stock", "Reorder_Level"]
                ],
                width="stretch",
                hide_index=True
            )

    elif response.startswith("Product_ID"):

        st.markdown("### Product Catalogue")

        catalogue = products[
            [
                "Product_ID",
                "Product",
                "Category",
                "Stock",
                "Reorder_Level",
                "Unit_Price"
            ]
        ].copy()

        catalogue["Unit_Price"] = catalogue["Unit_Price"].apply(
            lambda x: f"PKR {x:,.0f}"
        )

        st.dataframe(
            catalogue,
            width="stretch",
            hide_index=True
        )

    else:

        st.markdown(response)


# ==================================================
# 6. SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.markdown("## ◈ BizPilot AI")
    st.caption("BUSINESS INTELLIGENCE PLATFORM")

    st.divider()

    st.markdown(
        '<p class="section-label">WORKSPACE</p>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Inventory",
            "Sales Analytics",
            "Demand Forecasting",
            "AI Assistant"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("PLATFORM STATUS")

    st.success("System operational")

    st.caption("Numerical engine: Least Squares")


# ==================================================
# 7. OVERVIEW
# ==================================================

if page == "Overview":

    page_header(
        "Business Overview",
        "Monitor business performance, sales activity and inventory health."
    )

    st.markdown(
        '<p class="section-label">BUSINESS PERFORMANCE</p>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Products", total_products)

    c2.metric("Units Sold", f"{total_units:,}")

    c3.metric(
        "Total Revenue",
        compact_pkr(total_revenue),
        help=f"Exact amount: PKR {total_revenue:,.0f}"
    )

    c4.metric(
        "Gross Profit",
        compact_pkr(gross_profit),
        help=f"Exact amount: PKR {gross_profit:,.0f}"
    )

    c5, c6, c7 = st.columns(3)

    c5.metric(
        "Gross Profit Margin",
        f"{profit_margin:.2f}%"
    )

    c6.metric(
        "Low Stock Items",
        len(low_stock),
        delta="Restocking required" if len(low_stock) else "Stock healthy",
        delta_color="inverse" if len(low_stock) else "normal"
    )

    c7.metric(
        "Inventory Cost Value",
        compact_pkr(inventory_value),
        help=f"Exact amount: PKR {inventory_value:,.0f}"
    )

    st.divider()

    left, right = st.columns([1.6, 1])

    with left:

        section_title(
            "Product Sales Performance",
            "Total units sold by product."
        )

        product_sales = (
            data.groupby("Product")["Units_Sold"]
            .sum()
            .sort_values(ascending=False)
        )

        st.bar_chart(
            product_sales,
            color="#3b82f6",
            width="stretch"
        )

    with right:

        section_title("Inventory Overview")

        if low_stock.empty:

            st.success("All products have sufficient stock.")

        else:

            for _, item in low_stock.iterrows():

                with st.container(border=True):

                    st.subheader(str(item["Product"]))

                    st.write(
                        f"Available stock: **{int(item['Stock'])} units**"
                    )

                    st.write(
                        f"Reorder level: **{int(item['Reorder_Level'])} units**"
                    )

                    st.warning("Restocking required")

    st.divider()

    left, right = st.columns(2)

    with left:

        section_title("Revenue by Category")

        st.bar_chart(
            category_summary["Revenue"],
            color="#3b82f6",
            width="stretch"
        )

    with right:

        section_title("Gross Profit by Category")

        st.bar_chart(
            category_summary["Gross_Profit"],
            color="#22c55e",
            width="stretch"
        )

    st.divider()

    section_title("Recent Business Records")

    st.dataframe(
        data.sort_values(
            "Date",
            ascending=False
        ).head(100),
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Dataset contains simulated demonstration transactions, "
        "not verified real business transactions."
    )


# ==================================================
# 8. INVENTORY MANAGEMENT
# ==================================================

elif page == "Inventory":

    page_header(
        "Inventory Intelligence",
        "Monitor product availability and identify items requiring restocking."
    )

    inventory = products[
        [
            "Product_ID",
            "Product",
            "Category",
            "Stock",
            "Reorder_Level",
            "Cost_Price",
            "Unit_Price"
        ]
    ].copy()

    inventory["Inventory Cost Value"] = (
        inventory["Stock"] *
        inventory["Cost_Price"]
    )

    inventory["Status"] = inventory.apply(
        lambda row: "Low Stock"
        if row["Stock"] <= row["Reorder_Level"]
        else "Healthy",
        axis=1
    )

    a, b, c, d = st.columns(4)

    a.metric("Total Products", total_products)

    b.metric("Healthy Stock", healthy_stock)

    c.metric("Low Stock", len(low_stock))

    d.metric(
        "Inventory Cost Value",
        compact_pkr(inventory_value),
        help=f"Exact amount: PKR {inventory_value:,.0f}"
    )

    st.divider()

    section_title("Product Inventory")

    st.dataframe(
        inventory,
        width="stretch",
        hide_index=True
    )

    st.divider()

    section_title(
        "Stock Level Analysis",
        "Compare current stock with the reorder threshold."
    )

    stock_chart = inventory.set_index("Product")[
        ["Stock", "Reorder_Level"]
    ]

    st.bar_chart(
        stock_chart,
        width="stretch"
    )

    if not low_stock.empty:

        st.warning(
            f"{len(low_stock)} product(s) require attention."
        )

        st.dataframe(
            low_stock[
                ["Product", "Stock", "Reorder_Level"]
            ],
            width="stretch",
            hide_index=True
        )

    else:

        st.success(
            "All products are above their reorder levels."
        )


# ==================================================
# 9. SALES AND PROFIT ANALYTICS
# ==================================================

elif page == "Sales Analytics":

    page_header(
        "Sales & Profit Analytics",
        "Understand revenue, costs, profitability and category performance."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Revenue",
        compact_pkr(total_revenue),
        help=f"Exact amount: PKR {total_revenue:,.0f}"
    )

    c2.metric(
        "Cost of Goods Sold",
        compact_pkr(total_cost),
        help=f"Exact amount: PKR {total_cost:,.0f}"
    )

    c3.metric(
        "Gross Profit",
        compact_pkr(gross_profit),
        help=f"Exact amount: PKR {gross_profit:,.0f}"
    )

    c4.metric(
        "Profit Margin",
        f"{profit_margin:.2f}%"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        section_title("Sales by Product")

        st.bar_chart(
            product_summary["Units_Sold"],
            width="stretch"
        )

    with right:

        section_title("Revenue by Product")

        st.bar_chart(
            product_summary["Revenue"],
            color="#3b82f6",
            width="stretch"
        )

    st.divider()

    left, right = st.columns(2)

    with left:

        section_title("Gross Profit by Product")

        st.bar_chart(
            product_summary["Gross_Profit"],
            color="#22c55e",
            width="stretch"
        )

    with right:

        section_title("Revenue by Category")

        st.bar_chart(
            category_summary["Revenue"],
            color="#8b5cf6",
            width="stretch"
        )

    st.divider()

    section_title("Daily Revenue Trend")

    daily_revenue = (
        product_analysis.groupby("Date")["Revenue"]
        .sum()
        .sort_index()
    )

    st.line_chart(
        daily_revenue,
        color="#3b82f6",
        width="stretch"
    )

    st.divider()

    section_title("Product Performance Report")

    st.dataframe(
        product_summary.reset_index(),
        width="stretch",
        hide_index=True
    )

    st.divider()

    section_title("Category Performance Report")

    st.dataframe(
        category_summary.reset_index(),
        width="stretch",
        hide_index=True
    )

    st.divider()

    section_title("Detailed Sales Records")

    st.dataframe(
        data[
            [
                "Date",
                "Product_ID",
                "Product",
                "Category",
                "Units_Sold",
                "Unit_Price",
                "Cost_Price"
            ]
        ].sort_values(
            "Date",
            ascending=False
        ),
        width="stretch",
        hide_index=True
    )


# ==================================================
# 10. DEMAND FORECASTING
# ==================================================

elif page == "Demand Forecasting":

    page_header(
        "Demand Forecasting",
        "Predict future product demand using the Least Squares Regression Method."
    )

    st.markdown(
        '<p class="section-label">NUMERICAL ANALYSIS ENGINE</p>',
        unsafe_allow_html=True
    )

    selected_product = st.selectbox(
        "Select a product",
        products["Product"].tolist()
    )

    product_data = data[
        data["Product"] == selected_product
    ].sort_values("Date")

    x_values = list(
        range(1, len(product_data) + 1)
    )

    y_values = product_data["Units_Sold"].tolist()

    if len(y_values) < 2:

        st.error(
            "At least two historical observations are required."
        )

    else:

        future_day = len(product_data) + 1

        intercept, slope = least_squares(
            x_values,
            y_values
        )

        prediction = predict_demand(
            x_values,
            y_values,
            future_day
        )

        st.divider()

        a, b, c = st.columns(3)

        a.metric(
            "Historical Observations",
            len(y_values)
        )

        b.metric(
            "Predicted Demand",
            f"{prediction:.2f} units"
        )

        c.metric(
            "Estimated Whole Units",
            round(prediction)
        )

        st.divider()

        section_title("Regression Analysis")

        st.markdown(f"""
        <div class="info-card">

            <h3>Least Squares Regression Equation</h3>

            <p>General equation: Y = a + bx</p>

            <h3 style="color:#60a5fa;">
                Y = {intercept:.2f} + ({slope:.2f} × X)
            </h3>

            <p>
                Intercept (a): {intercept:.4f}<br>
                Slope (b): {slope:.4f}<br>
                Forecast period: Day {future_day}
            </p>

        </div>
        """, unsafe_allow_html=True)

        st.divider()

        section_title(
            "Historical Sales",
            "Recorded units sold for the selected product."
        )

        history = pd.DataFrame({
            "Day": x_values,
            "Actual Sales": y_values
        })

        st.line_chart(
            history.set_index("Day"),
            width="stretch"
        )

        st.divider()

        section_title("Forecast Summary")

        st.write(
            f"Based on the historical observations, "
            f"the estimated demand for **{selected_product}** "
            f"on the next day is **{prediction:.2f} units**."
        )

        st.caption(
            "This is a linear regression estimate based on "
            "simulated historical data. It is not a guarantee "
            "of actual future sales and does not independently "
            "model seasonal demand."
        )


# ==================================================
# 11. AI BUSINESS ASSISTANT
# ==================================================

elif page == "AI Assistant":

    page_header(
        "AI Business Assistant",
        "Your business operations assistant for sales, inventory and demand analysis."
    )

    st.markdown(
        '<p class="section-label">BUSINESS SUPPORT</p>',
        unsafe_allow_html=True
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    top1, top2 = st.columns([4, 1])

    with top1:

        st.caption(
            "Ask questions about your business dataset."
        )

    with top2:

        if st.button(
            "Clear Chat",
            width="stretch"
        ):

            st.session_state.messages = []
            st.rerun()

    # Display conversation history
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            if message["role"] == "assistant":

                render_assistant_response(
                    message["content"]
                )

            else:

                st.markdown(
                    message["content"]
                )

    st.markdown("#### Suggested questions")

    examples = [
        "Show me all products",
        "Which products are low in stock?",
        "Show total sales",
        "Calculate gross profit",
        "Show product performance",
        "Show category performance",
        "Forecast Electric Heater demand"
    ]

    cols = st.columns(2)

    for i, example in enumerate(examples):

        with cols[i % 2]:

            if st.button(
                example,
                key=f"example_{i}",
                width="stretch"
            ):

                st.session_state.pending_prompt = example

    prompt = st.chat_input(
        "Ask your business question..."
    )

    if "pending_prompt" in st.session_state:

        prompt = st.session_state.pending_prompt

        del st.session_state.pending_prompt

    if prompt:

        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):

            st.markdown(prompt)

        response = agent.process_request(prompt)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

        with st.chat_message("assistant"):

            render_assistant_response(response)

    st.divider()

    st.caption(
        "BizPilot AI uses predefined business request handling "
        "and numerical forecasting logic. It is not a generative "
        "large language model."
    )


# ==================================================
# 12. FOOTER
# ==================================================

st.divider()

st.markdown("""
<div style="text-align:center; padding:10px;">

    <p style="font-size:12px; color:#8294b0;">
        BIZPILOT AI · INTELLIGENT BUSINESS OPERATIONS PLATFORM
    </p>

    <p style="font-size:11px; color:#64748b;">
        Powered by Python, Streamlit, Pandas and Numerical Analysis
    </p>

    <p style="font-size:10px; color:#64748b;">
        Demonstration environment · Simulated business dataset
    </p>

</div>
""", unsafe_allow_html=True)
