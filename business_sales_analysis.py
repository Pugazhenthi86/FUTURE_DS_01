"""
FUTURE INTERNS - Data Science & Analytics
Task 1: Business Sales Performance Analytics

Goal:
  Analyze business sales data to identify revenue trends, top-selling
  products, high-value categories, and regional performance, and produce
  a client-ready set of insights + charts.

Usage:
  1. Put your sales CSV in the same folder (or update DATA_PATH below).
  2. Expected columns (rename in your CSV or edit COLUMN_MAP to match):
       OrderDate, Product, Category, Region, Quantity, Revenue
  3. Run:  python business_sales_analysis.py
  4. Outputs:
       - Cleaned data:        cleaned_sales_data.csv
       - Summary tables:      sales_summary.xlsx (multiple sheets)
       - Charts (PNG):        revenue_trend.png, top_products.png,
                               category_performance.png, regional_performance.png
       - Printed insights + recommendations in the console

If you don't have a dataset yet, this script will auto-generate a
realistic sample dataset (SAMPLE_MODE = True) so you can test the
pipeline end-to-end, then swap in your real data.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
DATA_PATH = "sales_data.csv"   # <-- point this at your real dataset
SAMPLE_MODE = True             # set to False once you have real data

# Map your actual column names to the names this script expects
COLUMN_MAP = {
    "OrderDate": "OrderDate",
    "Product": "Product",
    "Category": "Category",
    "Region": "Region",
    "Quantity": "Quantity",
    "Revenue": "Revenue",
}

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------
# STEP 0: Generate sample data (only used if SAMPLE_MODE = True)
# ----------------------------------------------------------------------
def generate_sample_data(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    products = {
        "Wireless Mouse": "Electronics", "Bluetooth Speaker": "Electronics",
        "Office Chair": "Furniture", "Standing Desk": "Furniture",
        "Notebook Set": "Stationery", "Gel Pens": "Stationery",
        "Running Shoes": "Apparel", "Winter Jacket": "Apparel",
        "Yoga Mat": "Fitness", "Dumbbell Set": "Fitness",
    }
    regions = ["North", "South", "East", "West", "Central"]

    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    rows = []
    for _ in range(n):
        product = rng.choice(list(products.keys()))
        category = products[product]
        region = rng.choice(regions)
        date = rng.choice(dates)
        qty = int(rng.integers(1, 15))
        # give some products a higher base price to create "high-value" categories
        base_price = {"Electronics": 60, "Furniture": 150, "Stationery": 8,
                       "Apparel": 45, "Fitness": 35}[category]
        price = base_price * rng.uniform(0.85, 1.25)
        revenue = round(price * qty, 2)
        rows.append([date, product, category, region, qty, revenue])

    df = pd.DataFrame(rows, columns=["OrderDate", "Product", "Category",
                                      "Region", "Quantity", "Revenue"])
    df.to_csv(DATA_PATH, index=False)
    return df


# ----------------------------------------------------------------------
# STEP 1: Load data
# ----------------------------------------------------------------------
def load_data():
    if SAMPLE_MODE or not os.path.exists(DATA_PATH):
        print("Generating sample dataset (SAMPLE_MODE)...")
        df = generate_sample_data()
    else:
        df = pd.read_csv(DATA_PATH)

    # standardize column names using COLUMN_MAP
    inverse_map = {v: k for k, v in COLUMN_MAP.items()}
    df = df.rename(columns=inverse_map)
    return df


# ----------------------------------------------------------------------
# STEP 2: Clean data
# ----------------------------------------------------------------------
def clean_data(df):
    df = df.copy()

    # parse dates
    df["OrderDate"] = pd.to_datetime(df["OrderDate"], errors="coerce")

    # drop rows with missing critical fields
    before = len(df)
    df = df.dropna(subset=["OrderDate", "Product", "Revenue"])
    after = len(df)
    print(f"Dropped {before - after} rows with missing critical values.")

    # remove duplicates
    dup_count = df.duplicated().sum()
    df = df.drop_duplicates()
    print(f"Removed {dup_count} duplicate rows.")

    # fix negative / zero revenue or quantity (likely data errors/returns)
    df = df[(df["Revenue"] > 0) & (df["Quantity"] > 0)]

    # standardize text fields
    for col in ["Product", "Category", "Region"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()

    df["Month"] = df["OrderDate"].dt.to_period("M").astype(str)
    df["Weekday"] = df["OrderDate"].dt.day_name()

    df.to_csv(os.path.join(OUTPUT_DIR, "cleaned_sales_data.csv"), index=False)
    return df


# ----------------------------------------------------------------------
# STEP 3: Analysis
# ----------------------------------------------------------------------
def analyze(df):
    results = {}

    # Revenue trend by month
    monthly_revenue = df.groupby("Month")["Revenue"].sum().reset_index()
    results["monthly_revenue"] = monthly_revenue

    # Top-selling products (by revenue and by quantity)
    top_products_revenue = (df.groupby("Product")["Revenue"].sum()
                             .sort_values(ascending=False).head(10).reset_index())
    top_products_qty = (df.groupby("Product")["Quantity"].sum()
                         .sort_values(ascending=False).head(10).reset_index())
    results["top_products_revenue"] = top_products_revenue
    results["top_products_qty"] = top_products_qty

    # High-value categories
    category_perf = (df.groupby("Category")
                      .agg(Total_Revenue=("Revenue", "sum"),
                           Avg_Order_Value=("Revenue", "mean"),
                           Total_Orders=("Revenue", "count"))
                      .sort_values("Total_Revenue", ascending=False)
                      .reset_index())
    results["category_perf"] = category_perf

    # Regional performance
    regional_perf = (df.groupby("Region")
                      .agg(Total_Revenue=("Revenue", "sum"),
                           Total_Orders=("Revenue", "count"),
                           Avg_Order_Value=("Revenue", "mean"))
                      .sort_values("Total_Revenue", ascending=False)
                      .reset_index())
    results["regional_perf"] = regional_perf

    return results


# ----------------------------------------------------------------------
# STEP 4: Visualizations
# ----------------------------------------------------------------------
def make_charts(results):
    plt.style.use("seaborn-v0_8-whitegrid")

    # Revenue trend
    plt.figure(figsize=(10, 5))
    mr = results["monthly_revenue"]
    plt.plot(mr["Month"], mr["Revenue"], marker="o", color="#2E86AB")
    plt.title("Monthly Revenue Trend")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "revenue_trend.png"), dpi=150)
    plt.close()

    # Top products
    plt.figure(figsize=(10, 5))
    tp = results["top_products_revenue"]
    plt.barh(tp["Product"], tp["Revenue"], color="#F18F01")
    plt.gca().invert_yaxis()
    plt.title("Top 10 Products by Revenue")
    plt.xlabel("Revenue")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "top_products.png"), dpi=150)
    plt.close()

    # Category performance
    plt.figure(figsize=(8, 5))
    cp = results["category_perf"]
    plt.bar(cp["Category"], cp["Total_Revenue"], color="#A23B72")
    plt.title("Revenue by Category")
    plt.xlabel("Category")
    plt.ylabel("Total Revenue")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "category_performance.png"), dpi=150)
    plt.close()

    # Regional performance
    plt.figure(figsize=(8, 5))
    rp = results["regional_perf"]
    plt.bar(rp["Region"], rp["Total_Revenue"], color="#3B1F2B")
    plt.title("Revenue by Region")
    plt.xlabel("Region")
    plt.ylabel("Total Revenue")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "regional_performance.png"), dpi=150)
    plt.close()

    print(f"Charts saved to '{OUTPUT_DIR}/' folder.")


# ----------------------------------------------------------------------
# STEP 5: Export summary tables to Excel (for dashboard / client report)
# ----------------------------------------------------------------------
def export_summary(results):
    path = os.path.join(OUTPUT_DIR, "sales_summary.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        results["monthly_revenue"].to_excel(writer, sheet_name="Monthly Revenue", index=False)
        results["top_products_revenue"].to_excel(writer, sheet_name="Top Products (Revenue)", index=False)
        results["top_products_qty"].to_excel(writer, sheet_name="Top Products (Qty)", index=False)
        results["category_perf"].to_excel(writer, sheet_name="Category Performance", index=False)
        results["regional_perf"].to_excel(writer, sheet_name="Regional Performance", index=False)
    print(f"Summary workbook saved to '{path}'.")


# ----------------------------------------------------------------------
# STEP 6: Print key insights + recommendations
# ----------------------------------------------------------------------
def print_insights(results):
    print("\n" + "=" * 60)
    print("KEY INSIGHTS")
    print("=" * 60)

    mr = results["monthly_revenue"]
    best_month = mr.loc[mr["Revenue"].idxmax()]
    worst_month = mr.loc[mr["Revenue"].idxmin()]
    print(f"- Best month: {best_month['Month']} (${best_month['Revenue']:,.0f})")
    print(f"- Weakest month: {worst_month['Month']} (${worst_month['Revenue']:,.0f})")

    top_prod = results["top_products_revenue"].iloc[0]
    print(f"- Top-selling product: {top_prod['Product']} (${top_prod['Revenue']:,.0f} revenue)")

    top_cat = results["category_perf"].iloc[0]
    print(f"- Highest-value category: {top_cat['Category']} "
          f"(${top_cat['Total_Revenue']:,.0f}, avg order ${top_cat['Avg_Order_Value']:,.2f})")

    top_region = results["regional_perf"].iloc[0]
    bottom_region = results["regional_perf"].iloc[-1]
    print(f"- Strongest region: {top_region['Region']} (${top_region['Total_Revenue']:,.0f})")
    print(f"- Weakest region: {bottom_region['Region']} (${bottom_region['Total_Revenue']:,.0f})")

    print("\nRECOMMENDATIONS")
    print("-" * 60)
    print(f"1. Investigate demand drivers behind {best_month['Month']} to replicate in low months.")
    print(f"2. Double down on marketing for '{top_prod['Product']}' and similar products in "
          f"the '{top_cat['Category']}' category.")
    print(f"3. Run a targeted regional campaign in '{bottom_region['Region']}' to close the gap "
          f"with '{top_region['Region']}'.")
    print("=" * 60 + "\n")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
if __name__ == "__main__":
    raw_df = load_data()
    clean_df = clean_data(raw_df)
    results = analyze(clean_df)
    make_charts(results)
    export_summary(results)
    print_insights(results)
    print(f"All outputs available in the '{OUTPUT_DIR}/' folder.")