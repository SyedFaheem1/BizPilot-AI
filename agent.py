
import pandas as pd
from numerical_analysis import predict_demand


class BusinessAgent:

    def __init__(self, file_path="business_data.csv"):
        self.data = pd.read_csv(file_path)
        self.data["Date"] = pd.to_datetime(self.data["Date"])

    # 1. Product catalogue
    def show_products(self):

        products = self.data[
            ["Product_ID", "Product", "Category",
             "Stock", "Reorder_Level", "Unit_Price"]
        ].drop_duplicates("Product")

        return products.to_string(index=False)

    # 2. Total sales and revenue
    def total_sales(self):

        total_units = self.data["Units_Sold"].sum()

        revenue = (
            self.data["Units_Sold"] *
            self.data["Unit_Price"]
        ).sum()

        return (
            f"TOTAL BUSINESS SALES\n"
            f"Total units sold: {total_units:,}\n"
            f"Total revenue: PKR {revenue:,.0f}"
        )

    # 3. Gross profit
    def gross_profit(self):

        self.data["Revenue"] = (
            self.data["Units_Sold"] *
            self.data["Unit_Price"]
        )

        self.data["Profit"] = (
            self.data["Units_Sold"] *
            (self.data["Unit_Price"] - self.data["Cost_Price"])
        )

        revenue = self.data["Revenue"].sum()
        profit = self.data["Profit"].sum()
        cost = revenue - profit

        margin = (profit / revenue * 100) if revenue else 0

        return (
            f"GROSS PROFIT ANALYSIS\n"
            f"Total revenue: PKR {revenue:,.0f}\n"
            f"Total cost of goods sold: PKR {cost:,.0f}\n"
            f"Gross profit: PKR {profit:,.0f}\n"
            f"Gross profit margin: {margin:.2f}%"
        )

    # 4. Inventory and low stock
    def low_stock(self):

        products = self.data[
            ["Product", "Stock", "Reorder_Level"]
        ].drop_duplicates("Product")

        low = products[
            products["Stock"] <= products["Reorder_Level"]
        ]

        if low.empty:
            return "No products are currently below their reorder level."

        return (
            "INVENTORY ALERT\n"
            + low.to_string(index=False)
        )

    # 5. Product-wise performance
    def product_performance(self):

        data = self.data.copy()

        data["Revenue"] = (
            data["Units_Sold"] * data["Unit_Price"]
        )

        data["Profit"] = (
            data["Units_Sold"] *
            (data["Unit_Price"] - data["Cost_Price"])
        )

        result = data.groupby("Product").agg(
            Units_Sold=("Units_Sold", "sum"),
            Revenue=("Revenue", "sum"),
            Gross_Profit=("Profit", "sum")
        ).sort_values("Revenue", ascending=False)

        return (
            "PRODUCT PERFORMANCE\n"
            + result.to_string()
        )

    # 6. Category-wise performance
    def category_performance(self):

        data = self.data.copy()

        data["Revenue"] = (
            data["Units_Sold"] * data["Unit_Price"]
        )

        data["Profit"] = (
            data["Units_Sold"] *
            (data["Unit_Price"] - data["Cost_Price"])
        )

        result = data.groupby("Category").agg(
            Units_Sold=("Units_Sold", "sum"),
            Revenue=("Revenue", "sum"),
            Gross_Profit=("Profit", "sum")
        ).sort_values("Revenue", ascending=False)

        return (
            "CATEGORY PERFORMANCE\n"
            + result.to_string()
        )

    # 7. Demand prediction using Least Squares
    def predict_product_sales(self, product):

        product_data = self.data[
            self.data["Product"].str.lower() == product.lower()
        ].copy()

        if product_data.empty:
            return f"Product '{product}' was not found."

        product_data = product_data.sort_values("Date")

        x_values = list(range(1, len(product_data) + 1))
        y_values = product_data["Units_Sold"].tolist()

        next_day = len(product_data) + 1

        prediction = predict_demand(
            x_values,
            y_values,
            next_day
        )

        return (
            f"DEMAND FORECAST\n"
            f"Product: {product}\n"
            f"Historical observations: {len(product_data)} days\n"
            f"Predicted next-day demand: {prediction:.2f} units\n"
            f"Estimated whole units: {round(prediction)}\n"
            f"Method: Least Squares Linear Regression"
        )

    # 8. Process business requests
    def process_request(self, request):

        request = request.lower().strip()

        if not request:
            return "Please enter a business request."

        # Check forecasting first
        if "predict" in request or "forecast" in request:

            for product in self.data["Product"].unique():

                if product.lower() in request:
                    return self.predict_product_sales(product)

            return (
                "Please specify a product name for forecasting."
            )

        # Gross profit
        elif "profit" in request or "margin" in request:
            return self.gross_profit()

        # Category performance
        elif "category" in request:
            return self.category_performance()

        # Product performance
        elif "performance" in request or "top product" in request:
            return self.product_performance()

        # Inventory
        elif any(word in request for word in
                 ["low stock", "reorder", "stock alert", "inventory"]):
            return self.low_stock()

        # Product catalogue
        elif any(word in request for word in
                 ["products", "product list", "catalog", "available products"]):
            return self.show_products()

        # Sales
        elif any(word in request for word in
                 ["total sales", "revenue", "sales"]):
            return self.total_sales()

        else:
            return (
                "I could not identify this request.\n\n"
                "Try asking:\n"
                "- Show products\n"
                "- Show total sales\n"
                "- Calculate gross profit\n"
                "- Check low stock\n"
                "- Show product performance\n"
                "- Show category performance\n"
                "- Forecast Electric Heater demand"
            )


if __name__ == "__main__":

    agent = BusinessAgent()

    print("=" * 50)
    print("BIZPILOT AI - BUSINESS OPERATIONS AGENT")
    print("=" * 50)

    while True:

        user_input = input("\nYou: ")

        if user_input.lower().strip() == "exit":
            print("Agent: Thank you for using BizPilot AI!")
            break

        response = agent.process_request(user_input)

        print("\nBizPilot AI:")
        print(response)
