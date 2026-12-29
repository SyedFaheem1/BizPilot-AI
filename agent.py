
import pandas as pd
from numerical_analysis import predict_demand


class BusinessAgent:

    def __init__(self, file_path="business_data.csv"):
        self.data = pd.read_csv(file_path)

    def show_products(self):

        products = self.data[
            ["Product", "Category", "Stock", "Reorder_Level", "Unit_Price"]
        ].drop_duplicates("Product")

        return products.to_string(index=False)

    def total_sales(self):

        total = self.data["Units_Sold"].sum()

        revenue = (
            self.data["Units_Sold"] *
            self.data["Unit_Price"]
        ).sum()

        return (
            f"Total units sold: {total}\n"
            f"Total sales revenue: PKR {revenue:,.0f}"
        )

    def low_stock(self):

        products = self.data[
            ["Product", "Stock", "Reorder_Level"]
        ].drop_duplicates("Product")

        low = products[
            products["Stock"] <= products["Reorder_Level"]
        ]

        if low.empty:
            return "No products are currently below their reorder level."

        return "LOW STOCK PRODUCTS:\n" + low.to_string(index=False)

    def predict_product_sales(self, product):

        product_data = self.data[
            self.data["Product"].str.lower() == product.lower()
        ].copy()

        if product_data.empty:
            return f"Product '{product}' was not found in the dataset."

        product_data["Date"] = pd.to_datetime(product_data["Date"])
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
            f"Product: {product}\n"
            f"Predicted next-day demand: {prediction:.2f} units\n"
            f"Estimated whole units: {round(prediction)}"
        )

    def process_request(self, request):

        request = request.lower().strip()

        if not request:
            return "Please enter a business request."

        if any(word in request for word in
               ["stock", "inventory", "available"]):

            return self.low_stock()

        elif "predict" in request or "forecast" in request:

            for product in self.data["Product"].unique():

                if product.lower() in request:

                    return self.predict_product_sales(product)

            return (
                "Please specify a product name, "
                "such as Electric Heater."
            )

        elif any(word in request for word in
                 ["total sales", "revenue", "sales"]):

            return self.total_sales()

        elif any(word in request for word in
                 ["products", "product list", "catalog"]):

            return self.show_products()

        else:

            return (
                "Sorry, I could not identify this business request. "
                "Please try asking about products, stock, sales "
                "or demand prediction."
            )


if __name__ == "__main__":

    agent = BusinessAgent()

    print("=" * 50)
    print("AI BUSINESS OPERATIONS AGENT")
    print("=" * 50)

    print("\nAvailable requests:")
    print("1. Show products")
    print("2. Check low stock")
    print("3. Show total sales")
    print("4. Predict Electric Heater sales")
    print("5. Type exit to close")

    while True:

        user_input = input("\nYou: ")

        if user_input.lower().strip() == "exit":
            print("Agent: Thank you for using our system!")
            break

        response = agent.process_request(user_input)

        print("\nAgent:")
        print(response)
