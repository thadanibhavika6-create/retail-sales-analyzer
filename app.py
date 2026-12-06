import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st


st.set_page_config(
    page_title="Retail Sales Analyzer",
    page_icon="📊",
    layout="wide",
)


class RetailAnalyzer:
    """Streamlit version of the user's original Retail Sales Analyzer."""

    def __init__(self, data):
        self.data = data.copy()

    @staticmethod
    def load_data(file):
        data = pd.read_csv(file, sep=None, engine="python")

        required_columns = [
            "Date",
            "Product",
            "Category",
            "Price",
            "Quantity Sold",
            "Total Sales",
        ]

        missing_columns = [
            column for column in required_columns if column not in data.columns
        ]
        if missing_columns:
            raise ValueError(f"Missing columns: {', '.join(missing_columns)}")

        data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
        numeric_columns = ["Price", "Quantity Sold", "Total Sales"]
        for column in numeric_columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

        # Same cleaning logic as the original script.
        data.dropna(
            subset=["Date", "Price", "Quantity Sold", "Total Sales"],
            inplace=True,
        )
        return data


st.title("📊 Retail Sales Data Analyzer")
st.write("Analyze retail sales, products, categories, and sales trends.")

# Load the CSV uploaded by the user to the same GitHub repository.
DEFAULT_CSV = "retail_sales_analyzer.csv"
uploaded_file = st.sidebar.file_uploader("Upload a CSV file (optional)", type=["csv"])

try:
    if uploaded_file is not None:
        df = RetailAnalyzer.load_data(uploaded_file)
        data_source = uploaded_file.name
    elif os.path.exists(DEFAULT_CSV):
        df = RetailAnalyzer.load_data(DEFAULT_CSV)
        data_source = DEFAULT_CSV
    else:
        st.error(
            f"CSV file not found. Add '{DEFAULT_CSV}' to the same GitHub repository "
            "as app.py, or upload the CSV using the sidebar."
        )
        st.stop()
except Exception as error:
    st.error(f"Could not load the CSV: {error}")
    st.stop()

if df.empty:
    st.warning("The CSV has no usable records after data cleaning.")
    st.stop()

analyzer = RetailAnalyzer(df)
st.caption(f"Data source: {data_source} | Clean records: {len(df)}")

# Add Sales Per Unit, as in the original Python project.
df["Sales Per Unit"] = np.where(
    df["Quantity Sold"] > 0,
    df["Total Sales"] / df["Quantity Sold"],
    np.nan,
)

# Sidebar filters: original category and date filters, now interactive.
st.sidebar.header("Filter data")
category_options = ["All"] + sorted(df["Category"].dropna().astype(str).unique().tolist())
selected_category = st.sidebar.selectbox("Select category", category_options)

min_date = df["Date"].min().date()
max_date = df["Date"].max().date()
selected_dates = st.sidebar.date_input(
    "Select date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

filtered_df = df.copy()
if selected_category != "All":
    filtered_df = filtered_df[
        filtered_df["Category"].astype(str).str.lower() == selected_category.lower()
    ]

if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
    start_date, end_date = selected_dates
    filtered_df = filtered_df[
        (filtered_df["Date"].dt.date >= start_date)
        & (filtered_df["Date"].dt.date <= end_date)
    ]

if filtered_df.empty:
    st.warning("No records found for the selected filters. Change the category or date range.")
    st.stop()

# Sales metrics from the filtered data.
total_sales = filtered_df["Total Sales"].sum()
average_sales = filtered_df["Total Sales"].mean()
product_quantity = filtered_df.groupby("Product")["Quantity Sold"].sum()
popular_product = product_quantity.idxmax() if not product_quantity.empty else "N/A"
best_category_sales = filtered_df.groupby("Category")["Total Sales"].sum()
best_category = best_category_sales.idxmax() if not best_category_sales.empty else "N/A"

st.subheader("Sales Overview")
metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Total Sales", f"₹{total_sales:,.2f}")
metric2.metric("Average Sales", f"₹{average_sales:,.2f}")
metric3.metric("Records", f"{len(filtered_df):,}")
metric4.metric("Most Popular Product", str(popular_product))

# First five records and dataset summary.
with st.expander("View first 5 records and data summary", expanded=False):
    st.markdown("**First 5 records**")
    st.dataframe(df.head(), use_container_width=True)
    summary_col1, summary_col2 = st.columns(2)
    summary_col1.metric("Total records in dataset", len(df))
    summary_col2.metric("Total columns", len(df.columns))
    st.markdown("**Missing values by column**")
    st.dataframe(df.isnull().sum().rename("Missing Values"), use_container_width=True)

# Quantity validation from the original project.
st.subheader("Quantity Validation")
invalid_quantity = filtered_df[filtered_df["Quantity Sold"] <= 0]
if invalid_quantity.empty:
    st.success("All quantities are valid (greater than zero).")
else:
    st.warning(f"Found {len(invalid_quantity)} record(s) with quantity less than or equal to zero.")
    st.dataframe(invalid_quantity[["Product", "Quantity Sold"]], use_container_width=True)

# Category and product sales summaries.
st.subheader("Sales Analysis")
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("**Total Sales by Category**")
    category_sales = filtered_df.groupby("Category")["Total Sales"].sum().sort_values(ascending=False)
    st.bar_chart(category_sales)

with chart_col2:
    st.markdown("**Total Sales by Product**")
    product_sales = filtered_df.groupby("Product")["Total Sales"].sum().sort_values(ascending=False)
    st.bar_chart(product_sales)

st.markdown("**Sales Trend Over Time**")
date_sales = filtered_df.groupby("Date")["Total Sales"].sum().sort_index()
st.line_chart(date_sales)

# NumPy results from the original project.
st.subheader("Sales Statistics (NumPy)")
sales = filtered_df["Total Sales"].to_numpy()
numpy_col1, numpy_col2, numpy_col3 = st.columns(3)
numpy_col1.metric("Highest Sales", f"₹{np.max(sales):,.2f}")
numpy_col2.metric("Lowest Sales", f"₹{np.min(sales):,.2f}")
numpy_col3.metric("Average Sales", f"₹{np.mean(sales):,.2f}")

# Sales per unit from the original project.
st.subheader("Sales Per Unit")
st.dataframe(
    filtered_df[["Product", "Quantity Sold", "Total Sales", "Sales Per Unit"]],
    use_container_width=True,
)

# Correlation heatmap from the original project.
st.subheader("Sales Correlation")
correlation_columns = ["Price", "Quantity Sold", "Total Sales"]
correlation = filtered_df[correlation_columns].corr()
fig, ax = plt.subplots(figsize=(7, 4))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
ax.set_title("Sales Correlation")
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# Sales growth calculation follows the original script's first-row/last-row logic.
st.subheader("Sales Growth")
first_sale = filtered_df["Total Sales"].iloc[0]
last_sale = filtered_df["Total Sales"].iloc[-1]
if first_sale != 0:
    growth = ((last_sale - first_sale) / first_sale) * 100
    st.metric("Sales Growth (first record to last record)", f"{growth:.2f}%")
else:
    st.info("Cannot calculate sales growth because the first sale is zero.")

# Final summary.
st.subheader("Final Summary")
final_col1, final_col2 = st.columns(2)
final_col1.write(f"**Total Sales:** ₹{filtered_df['Total Sales'].sum():,.2f}")
final_col1.write(f"**Average Sales:** ₹{filtered_df['Total Sales'].mean():,.2f}")
final_col2.write(f"**Most Popular Product:** {popular_product}")
final_col2.write(f"**Best Category:** {best_category}")

# Download the currently filtered data.
csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download filtered data as CSV",
    data=csv_bytes,
    file_name="retail_sales_filtered.csv",
    mime="text/csv",
)

st.success("Retail Sales Analyzer is ready!")
