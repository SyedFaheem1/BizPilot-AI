
import streamlit as st
import pandas as pd
from agent import BusinessAgent

# Page configuration
st.set_page_config(
    page_title="AI Business Operations Agent",
    page_icon="📊",
    layout="wide"
)

# Load business data
agent = BusinessAgent()
data = agent.data

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 2rem;
}
div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Business Agent")
st.sidebar.caption("Retail Management System")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Inventory", "Sales Analytics", "AI Assistant"]
)

# Common calculations
products = data.drop_duplicates("Product")
total_units = int(data["Units_Sold"].sum())

total_revenue = (
    data["Units_Sold"] * data["Unit_Price"]
).sum()

low_stock = products[
    products["Stock"] <= products["Reorder_Level"]
]

# DASHBOARD
if page == "Dashboard":

    st.title("Business Overview")
    st.caption("Retail Business Operations Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Products", len(products))
    col2.metric("Units Sold", total_units)
    col3.metric("Total Revenue", f"PKR {total_revenue:,.0f}")

    st.subheader("Sales by Product")

    sales_chart = data.groupby(
        "Product"
    )["Units_Sold"].sum()

    st.bar_chart(sales_chart)

    st.subheader("Inventory Alerts")

    if low_stock.empty:
        st.success("All products have sufficient stock.")
    else:
        st.warning("Some products require restocking.")
        st.dataframe(
            low_stock[
                ["Product", "Stock", "Reorder_Level"]
            ],
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Business Dataset")

    st.dataframe(data, use_container_width=True)

# INVENTORY
elif page == "Inventory":

    st.title("Inventory Management")

    inventory = products[
        ["Product", "Category", "Stock",
         "Reorder_Level", "Unit_Price"]
    ].copy()

    inventory["Status"] = inventory.apply(
        lambda row: "Low Stock"
        if row["Stock"] <= row["Reorder_Level"]
        else "Available",
        axis=1
    )

    st.dataframe(
        inventory,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Stock Status")

    st.bar_chart(
        inventory.set_index("Product")[
            ["Stock", "Reorder_Level"]
        ]
    )

# SALES ANALYTICS
elif page == "Sales Analytics":

    st.title("Sales Analytics")

    st.metric(
        "Total Revenue",
        f"PKR {total_revenue:,.0f}"
    )

    st.metric("Total Units Sold", total_units)

    product_sales = data.groupby(
        "Product"
    )["Units_Sold"].sum()

    st.subheader("Product Sales Comparison")
    st.bar_chart(product_sales)

    st.subheader("Daily Sales Records")

    daily_sales = data.groupby(
        "Date"
    )["Units_Sold"].sum()

    st.line_chart(daily_sales)

    st.subheader("Sales Details")
    st.dataframe(
        data[["Date", "Product", "Units_Sold", "Unit_Price"]],
        use_container_width=True,
        hide_index=True
    )

# AI ASSISTANT
elif page == "AI Assistant":

    st.title("AI Business Assistant")

    st.caption(
        "Ask questions about your shop's products, "
        "inventory, sales and demand forecasts."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display conversation history
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    # User input
    prompt = st.chat_input(
        "Ask your business question..."
    )

    if prompt:

        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):
            st.write(prompt)

        response = agent.process_request(prompt)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

        with st.chat_message("assistant"):
            st.write(response)

    st.divider()

    st.subheader("Try these questions")

    examples = [
        "Show me all products",
        "Which products are low in stock?",
        "Show total sales",
        "Predict Electric Heater sales"
    ]

    for example in examples:
        st.write("• " + example)
