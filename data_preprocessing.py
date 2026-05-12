from pathlib import Path
import pandas as pd

def load_data():
    sales = pd.read_csv("data/raw/sales_train_validation.csv", nrows=500)
    calendar = pd.read_csv("data/raw/calendar.csv")
    prices = pd.read_csv("data/raw/sell_prices.csv")

    return sales, calendar, prices

def preprocess_sales(sales):
    id_columns = sales.columns[:6]
    day_columns = sales.columns[6:]

    melted = sales.melt(
        id_vars=id_columns,
        value_vars=day_columns,
        var_name="d",
        value_name="sales"
    )

    return melted

if __name__ == "__main__":
    sales, calendar, prices = load_data()

    processed = preprocess_sales(sales)

    Path("data/processed").mkdir(parents=True, exist_ok=True)

    processed.to_csv(
        "data/processed/processed_sales.csv",
        index=False
    )

    print("Processed data saved successfully")