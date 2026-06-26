# ======================================================
# RETAIL SALES ANALYSIS & SALES PREDICTION PROJECT
# ======================================================

# Import Libraries
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ======================================================
# LOAD DATASET
# ======================================================
os.makedirs("images", exist_ok=True)
df = pd.read_csv("retail_sales_dataset.csv")

print("\nFirst 5 Records")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nColumn Names")
print(df.columns)

# ======================================================
# DATA CLEANING
# ======================================================

print("\nMissing Values")
print(df.isnull().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

# Convert Date
df["transaction_date"] = pd.to_datetime(df["transaction_date"])

print("\nData Types")
print(df.dtypes)

print("\nSummary Statistics")
print(df.describe())

# ======================================================
# FEATURE ENGINEERING
# ======================================================

df["Year"] = df["transaction_date"].dt.year
df["Month"] = df["transaction_date"].dt.month
df["Month_Name"] = df["transaction_date"].dt.month_name()
df["Day"] = df["transaction_date"].dt.day

# ======================================================
# VISUALIZATION 1
# Sales by Category
# ======================================================

category_sales = df.groupby("category")["sales_amount"].sum()

plt.figure(figsize=(8,5))
plt.bar(category_sales.index, category_sales.values)
plt.title("Total Sales by Category")
plt.xlabel("Category")
plt.ylabel("Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
plt.savefig("sales_by_category.png", dpi=300, bbox_inches="tight")
plt.close()
# ======================================================
# VISUALIZATION 2
# Sales by Region
# ======================================================

region_sales = df.groupby("region")["sales_amount"].sum()

plt.figure(figsize=(7,5))
plt.bar(region_sales.index, region_sales.values)
plt.title("Sales by Region")
plt.xlabel("Region")
plt.ylabel("Sales")
plt.tight_layout()
plt.show()
plt.savefig("sales_by_region.png", dpi=300, bbox_inches="tight")
plt.close()
# ======================================================
# VISUALIZATION 3
# Monthly Sales Trend
# ======================================================

monthly_sales = df.groupby("Month_Name")["sales_amount"].sum()

month_order = ["January","February","March","April","May","June",
               "July","August","September","October","November","December"]

monthly_sales = monthly_sales.reindex(month_order)

plt.figure(figsize=(10,5))
plt.plot(monthly_sales.index, monthly_sales.values, marker='o')
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.show()
plt.savefig("monthly_sales.png", dpi=300, bbox_inches="tight")
plt.close()
# ======================================================
# VISUALIZATION 4
# Sales Channel
# ======================================================

channel_sales = df.groupby("sales_channel")["sales_amount"].sum()

plt.figure(figsize=(6,6))
plt.pie(channel_sales.values,
        labels=channel_sales.index,
        autopct="%1.1f%%",
        startangle=90)
plt.title("Sales Channel Distribution")
plt.show()
plt.savefig("sales_channel.png", dpi=300, bbox_inches="tight")
plt.close()
# ======================================================
# VISUALIZATION 5
# Payment Method
# ======================================================

payment_sales = df.groupby("payment_method")["sales_amount"].sum()

plt.figure(figsize=(8,5))
plt.bar(payment_sales.index, payment_sales.values)
plt.title("Sales by Payment Method")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
plt.savefig("payment_method.png", dpi=300, bbox_inches="tight")
plt.close()
# ======================================================
# VISUALIZATION 6
# Top 10 Products
# ======================================================

top_products = df.groupby("product_name")["sales_amount"].sum().sort_values(ascending=False).head(10)

plt.figure(figsize=(10,6))
plt.barh(top_products.index, top_products.values)
plt.title("Top 10 Products by Sales")
plt.tight_layout()
plt.show()
plt.savefig("top_products.png", dpi=300, bbox_inches="tight")
plt.close()
# ======================================================
# VISUALIZATION 7
# Customer Segment
# ======================================================

segment_sales = df.groupby("customer_segment")["sales_amount"].sum()

plt.figure(figsize=(7,5))
plt.bar(segment_sales.index, segment_sales.values)
plt.title("Sales by Customer Segment")
plt.tight_layout()
plt.show()
plt.savefig("customer_segment.png", dpi=300, bbox_inches="tight")
plt.close()
# ======================================================
# VISUALIZATION 8
# Brand Performance
# ======================================================

brand_sales = df.groupby("brand")["sales_amount"].sum().sort_values(ascending=False)

plt.figure(figsize=(10,5))
plt.bar(brand_sales.index, brand_sales.values)
plt.title("Sales by Brand")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
plt.savefig("brand_sales.png", dpi=300, bbox_inches="tight")
plt.close()
# ======================================================
# VISUALIZATION 9
# Quantity Distribution
# ======================================================

plt.figure(figsize=(7,5))
plt.hist(df["quantity"], bins=15)
plt.title("Quantity Distribution")
plt.xlabel("Quantity")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()
plt.savefig("quantity_distribution.png", dpi=300, bbox_inches="tight")
plt.close()
# ======================================================
# VISUALIZATION 10
# Discount vs Sales
# ======================================================

plt.figure(figsize=(7,5))
plt.scatter(df["discount_pct"], df["sales_amount"])
plt.title("Discount vs Sales")
plt.xlabel("Discount (%)")
plt.ylabel("Sales Amount")
plt.tight_layout()
plt.show()
plt.savefig("discount_vs_sales.png", dpi=300, bbox_inches="tight")
plt.close()
# ======================================================
# MACHINE LEARNING
# SALES PREDICTION
# ======================================================

encoder = LabelEncoder()

categorical_columns = [
    "customer_gender",
    "customer_age_group",
    "customer_segment",
    "category",
    "brand",
    "payment_method",
    "sales_channel",
    "region"
]

for col in categorical_columns:
    df[col] = encoder.fit_transform(df[col])

X = df[
    [
        "customer_gender",
        "customer_age_group",
        "customer_segment",
        "category",
        "brand",
        "quantity",
        "unit_price",
        "discount_pct",
        "payment_method",
        "sales_channel",
        "region",
        "Month",
        "Day"
    ]
]

y = df["sales_amount"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# ======================================================
# MODEL EVALUATION
# ======================================================

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("\nModel Performance")
print("----------------------------")
print("MAE :", round(mae,2))
print("MSE :", round(mse,2))
print("RMSE:", round(rmse,2))
print("R2 Score:", round(r2,4))

# ======================================================
# FEATURE IMPORTANCE
# ======================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance")
print(importance)

plt.figure(figsize=(10,6))
plt.barh(
    importance["Feature"],
    importance["Importance"]
)
plt.title("Feature Importance")
plt.tight_layout()
plt.show()
plt.savefig("feature_importance.png", dpi=300, bbox_inches="tight")
plt.close()
# ======================================================
# ACTUAL VS PREDICTED
# ======================================================

plt.figure(figsize=(7,6))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.tight_layout()
plt.show()
plt.savefig("actual_vs_predicted.png", dpi=300, bbox_inches="tight")
plt.close()
# ======================================================
# BUSINESS INSIGHTS
# ======================================================

print("\n================ BUSINESS INSIGHTS ================")
print("1. Highest Sales Category:")
print(category_sales.idxmax())

print("\n2. Highest Sales Region:")
print(region_sales.idxmax())

print("\n3. Best Sales Channel:")
print(channel_sales.idxmax())

print("\n4. Best Customer Segment:")
print(segment_sales.idxmax())

print("\n5. Top Selling Product:")
print(top_products.index[0])

print("\n6. Highest Performing Brand:")
print(brand_sales.index[0])

print("\n7. Machine Learning Model Completed Successfully.")
print("===================================================")


# ======================================================
# GENERATE HTML REPORT
# ======================================================

html = f"""
<!DOCTYPE html>
<html>
<head>

<title>Retail Sales Analysis Report</title>

<style>

body{{
font-family:Arial;
margin:40px;
background:#f4f4f4;
}}

h1,h2{{
color:#0A3D62;
}}

table{{
border-collapse:collapse;
width:100%;
margin-bottom:30px;
}}

table,th,td{{
border:1px solid #ccc;
}}

th,td{{
padding:10px;
text-align:center;
}}

.card{{
background:white;
padding:20px;
margin-bottom:30px;
border-radius:10px;
box-shadow:0px 0px 10px lightgray;
}}

img{{
width:80%;
display:block;
margin:auto;
}}

.metric{{
font-size:20px;
font-weight:bold;
color:#006266;
}}

</style>

</head>

<body>

<h1 align="center">
Retail Sales Analysis & Prediction Report
</h1>

<div class="card">

<h2>Dataset Overview</h2>

<table>

<tr>
<th>Rows</th>
<th>Columns</th>
<th>Missing Values</th>
<th>Duplicates Removed</th>
</tr>

<tr>
<td>{df.shape[0]}</td>
<td>{df.shape[1]}</td>
<td>{df.isnull().sum().sum()}</td>
<td>Yes</td>
</tr>

</table>

</div>

<div class="card">

<h2>Dataset Preview</h2>

{df.head().to_html(index=False)}

</div>

<div class="card">

<h2>Summary Statistics</h2>

{df.describe().to_html()}

</div>

<div class="card">
<h2>Model Performance</h2>

<p class="metric">MAE : {mae:.2f}</p>

<p class="metric">RMSE : {rmse:.2f}</p>

<p class="metric">R² Score : {r2:.4f}</p>

</div>

<div class="card">

<h2>Feature Importance</h2>

{importance.to_html(index=False)}

</div>

"""

graphs = [
    ("Sales by Category", "images/sales_by_category.png"),
    ("Sales by Region", "images/sales_by_region.png"),
    ("Monthly Sales Trend", "images/monthly_sales.png"),
    ("Sales Channel", "images/sales_channel.png"),
    ("Payment Method", "images/payment_method.png"),
    ("Top Products", "images/top_products.png"),
    ("Customer Segment", "images/customer_segment.png"),
    ("Brand Performance", "images/brand_sales.png"),
    ("Quantity Distribution", "images/quantity_distribution.png"),
    ("Discount vs Sales", "images/discount_vs_sales.png"),
    ("Feature Importance", "images/feature_importance.png"),
    ("Actual vs Predicted", "images/actual_vs_predicted.png")
]

for title,path in graphs:

    html += f"""

    <div class="card">

    <h2>{title}</h2>

    <img src="{path}">

    </div>

    """

html += f"""

<div class="card">

<h2>Business Insights</h2>

<ul>

<li>Highest Sales Category : <b>{category_sales.idxmax()}</b></li>

<li>Highest Sales Region : <b>{region_sales.idxmax()}</b></li>

<li>Best Sales Channel : <b>{channel_sales.idxmax()}</b></li>

<li>Best Customer Segment : <b>{segment_sales.idxmax()}</b></li>

<li>Top Selling Product : <b>{top_products.index[0]}</b></li>

<li>Highest Performing Brand : <b>{brand_sales.index[0]}</b></li>

<li>Machine Learning model achieved an R² score of <b>{r2:.4f}</b>.</li>

</ul>

</div>

<div class="card">

<h2>Conclusion</h2>

<p>

The Retail Sales Analysis project successfully analyzed customer purchasing patterns and built a Random Forest Regression model for predicting sales. The project demonstrates data preprocessing, exploratory data analysis, feature engineering, predictive modeling, and business insight generation. The results provide actionable recommendations for improving retail sales performance.

</p>

</div>

</body>

</html>

"""

with open("report.html","w",encoding="utf-8") as file:
    file.write(html)

print("\nHTML Report Generated Successfully!")
print("File saved as report.html")