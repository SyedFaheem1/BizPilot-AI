
def least_squares(x_values, y_values):
    """
    Calculate the best-fit straight line using
    the Least Squares Method.

    y = a + bx
    """

    n = len(x_values)

    if n != len(y_values):
        raise ValueError("X and Y must have equal lengths.")

    if n < 2:
        raise ValueError("At least two observations are required.")

    sum_x = sum(x_values)
    sum_y = sum(y_values)

    sum_xy = sum(
        x * y for x, y in zip(x_values, y_values)
    )

    sum_x_squared = sum(
        x * x for x in x_values
    )

    denominator = n * sum_x_squared - sum_x ** 2

    if denominator == 0:
        raise ValueError("Cannot calculate regression: X values are identical.")

    # Calculate slope (b)
    b = (n * sum_xy - sum_x * sum_y) / denominator

    # Calculate intercept (a)
    a = (sum_y - b * sum_x) / n

    return a, b


def predict_demand(x_values, y_values, future_day):
    """
    Predict future product demand using
    the Least Squares regression equation.
    """

    a, b = least_squares(x_values, y_values)

    predicted_sales = a + b * future_day

    return max(0, predicted_sales)


if __name__ == "__main__":

    # Sample historical daily sales
    days = [1, 2, 3, 4, 5, 6]
    sales = [10, 12, 13, 15, 16, 18]

    intercept, slope = least_squares(days, sales)

    print("LEAST SQUARES METHOD")
    print("--------------------")

    print(f"Intercept (a): {intercept:.2f}")
    print(f"Slope (b): {slope:.2f}")

    future_day = 7

    prediction = predict_demand(
        days, sales, future_day
    )

    print(f"\nPredicted sales for day {future_day}: {prediction:.2f}")
