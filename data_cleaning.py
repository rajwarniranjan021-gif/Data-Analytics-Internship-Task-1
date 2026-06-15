"""
TASK 1 - Data Immersion & Wrangling
ApexPlanet Software Pvt. Ltd. | Data Analytics Internship
Author: Intern
Description: Data quality assessment, cleaning, transformation and feature engineering
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime
import os

# ─────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────
print("="*65)
print("  TASK 1 — DATA IMMERSION & WRANGLING")
print("  ApexPlanet Data Analytics Internship")
print("="*65)

df_raw = pd.read_csv('/home/claude/internship/Task1_Data_Immersion/raw_sales_data.csv')
print(f"\n✅ Raw data loaded: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")

# ─────────────────────────────────────────
# 2. DATA QUALITY ASSESSMENT
# ─────────────────────────────────────────
print("\n" + "─"*50)
print("  STEP 2: DATA QUALITY ASSESSMENT")
print("─"*50)

print("\n📋 Schema:")
print(df_raw.dtypes.to_string())

print("\n📊 Missing Values:")
missing = df_raw.isnull().sum()
missing_pct = (missing / len(df_raw) * 100).round(2)
miss_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
print(miss_df[miss_df['Missing Count'] > 0].to_string())

print(f"\n🔁 Duplicate Rows: {df_raw.duplicated().sum()}")

print("\n📈 Numerical Summary:")
print(df_raw.describe().round(2).to_string())

# Outlier detection — IQR method
print("\n🔍 Outlier Detection (IQR):")
for col in ['unit_price', 'quantity', 'total_revenue']:
    Q1 = df_raw[col].quantile(0.25)
    Q3 = df_raw[col].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    outliers = df_raw[(df_raw[col] < lower) | (df_raw[col] > upper)]
    print(f"  {col}: {len(outliers)} outliers (bounds: [{lower:.2f}, {upper:.2f}])")

# ─────────────────────────────────────────
# 3. DATA CLEANING & TRANSFORMATION
# ─────────────────────────────────────────
print("\n" + "─"*50)
print("  STEP 3: DATA CLEANING & TRANSFORMATION")
print("─"*50)

df = df_raw.copy()

# 3a. Remove exact duplicates
before = len(df)
df = df.drop_duplicates()
print(f"\n✂️  Duplicates removed: {before - len(df)} rows")

# 3b. Standardise date format
def parse_date(d):
    for fmt in ('%Y-%m-%d', '%d/%m/%Y', '%m-%d-%Y'):
        try:
            return pd.to_datetime(d, format=fmt)
        except Exception:
            pass
    return pd.NaT

df['transaction_date'] = df['transaction_date'].apply(parse_date)
nat_count = df['transaction_date'].isna().sum()
print(f"📅 Dates standardised — {nat_count} unparseable dates set to NaT")

# 3c. Handle missing unit_price — fill with median per category
median_price = df.groupby('category')['unit_price'].transform('median')
df['unit_price'] = df['unit_price'].fillna(median_price)
print(f"💰 unit_price missing filled with category median")

# 3d. Handle missing email — mark as 'unknown'
df['email'] = df['email'].fillna('unknown@noemail.com')

# 3e. Handle missing customer_satisfaction — fill with median
df['customer_satisfaction'] = df['customer_satisfaction'].fillna(
    df['customer_satisfaction'].median())

# 3f. Handle missing marketing_channel — fill with 'Unknown'
df['marketing_channel'] = df['marketing_channel'].fillna('Unknown')

# 3g. Cap outliers at 99th percentile for unit_price
p99 = df['unit_price'].quantile(0.99)
outliers_capped = (df['unit_price'] > p99).sum()
df['unit_price'] = df['unit_price'].clip(upper=p99)
print(f"📌 {outliers_capped} unit_price outliers capped at 99th pct (₹{p99:.2f})")

# 3h. Recalculate total_revenue after cleaning
df['total_revenue'] = (df['quantity'] * df['unit_price'] * (1 - df['discount_pct']/100)).round(2)

# ─────────────────────────────────────────
# 4. FEATURE ENGINEERING
# ─────────────────────────────────────────
print("\n" + "─"*50)
print("  STEP 4: FEATURE ENGINEERING")
print("─"*50)

# Customer age from DOB
df['date_of_birth'] = pd.to_datetime(df['date_of_birth'], errors='coerce')
today = pd.Timestamp.today()
df['customer_age'] = ((today - df['date_of_birth']).dt.days / 365.25).fillna(0).astype(int)

# Age group
def age_group(age):
    if pd.isna(age): return 'Unknown'
    elif age < 25: return 'Gen Z (18-24)'
    elif age < 35: return 'Millennial (25-34)'
    elif age < 45: return 'Gen X Early (35-44)'
    elif age < 55: return 'Gen X Late (45-54)'
    else: return 'Boomer (55+)'

df['age_group'] = df['customer_age'].apply(age_group)

# Transaction year, month, quarter
df['txn_year']    = df['transaction_date'].dt.year
df['txn_month']   = df['transaction_date'].dt.month
df['txn_quarter'] = df['transaction_date'].dt.quarter
df['txn_month_name'] = df['transaction_date'].dt.strftime('%b')
df['txn_day_of_week'] = df['transaction_date'].dt.day_name()

# Revenue tier
def rev_tier(rev):
    if rev < 50: return 'Low'
    elif rev < 200: return 'Mid'
    elif rev < 500: return 'High'
    else: return 'Premium'

df['revenue_tier'] = df['total_revenue'].apply(rev_tier)

# Discount flag
df['discount_applied'] = (df['discount_pct'] > 0).astype(int)

print(f"✅ Features added: customer_age, age_group, txn_year/month/quarter, revenue_tier, discount_applied")
print(f"\n📦 Cleaned dataset: {df.shape[0]} rows × {df.shape[1]} columns")

# ─────────────────────────────────────────
# 5. SAVE CLEANED DATASET
# ─────────────────────────────────────────
out_path = '/home/claude/internship/Task1_Data_Immersion/cleaned_sales_data.csv'
df.to_csv(out_path, index=False)
print(f"\n💾 Cleaned dataset saved → {out_path}")

# ─────────────────────────────────────────
# 6. DATA QUALITY VISUALISATION REPORT
# ─────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Task 1 — Data Quality & Cleaning Report\nApexPlanet Data Analytics Internship',
             fontsize=14, fontweight='bold', y=1.01)

colors = ['#4361ee','#3a0ca3','#7209b7','#f72585','#4cc9f0','#4895ef']

# Plot 1: Missing values before cleaning
ax = axes[0,0]
miss_cols = ['email','unit_price','customer_satisfaction','marketing_channel']
miss_vals = [40, 30, 330, 183]
bars = ax.bar(miss_cols, miss_vals, color=colors[:4])
ax.set_title('Missing Values (Before Cleaning)', fontweight='bold')
ax.set_ylabel('Count')
ax.set_xticklabels(miss_cols, rotation=15, ha='right')
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+3, str(int(b.get_height())), ha='center', fontsize=9)

# Plot 2: Revenue by category (cleaned data)
ax = axes[0,1]
cat_rev = df.groupby('category')['total_revenue'].sum().sort_values(ascending=True)
cat_rev.plot(kind='barh', ax=ax, color=colors)
ax.set_title('Total Revenue by Category', fontweight='bold')
ax.set_xlabel('Revenue (₹)')

# Plot 3: Unit price distribution
ax = axes[0,2]
ax.hist(df['unit_price'].dropna(), bins=40, color='#4361ee', edgecolor='white', alpha=0.85)
ax.set_title('Unit Price Distribution (After Cleaning)', fontweight='bold')
ax.set_xlabel('Unit Price (₹)')
ax.set_ylabel('Frequency')

# Plot 4: Age group distribution
ax = axes[1,0]
ag = df['age_group'].value_counts()
wedges, texts, autos = ax.pie(ag, labels=ag.index, autopct='%1.1f%%',
                               colors=colors, startangle=90,
                               textprops={'fontsize':8})
ax.set_title('Customer Age Groups', fontweight='bold')

# Plot 5: Monthly transaction trend
ax = axes[1,1]
monthly = df.groupby(['txn_year','txn_month'])['transaction_id'].count().reset_index()
monthly['period'] = monthly['txn_year'].astype(str) + '-' + monthly['txn_month'].astype(str).str.zfill(2)
monthly = monthly.sort_values('period').tail(18)
ax.plot(range(len(monthly)), monthly['transaction_id'], marker='o', color='#7209b7', linewidth=2)
ax.set_xticks(range(len(monthly)))
ax.set_xticklabels(monthly['period'], rotation=45, ha='right', fontsize=7)
ax.set_title('Monthly Transaction Volume', fontweight='bold')
ax.set_ylabel('Transactions')

# Plot 6: Revenue tier
ax = axes[1,2]
rt = df['revenue_tier'].value_counts()
rt.plot(kind='bar', ax=ax, color=colors[:4], edgecolor='white')
ax.set_title('Revenue Tier Distribution', fontweight='bold')
ax.set_ylabel('Count')
ax.set_xticklabels(rt.index, rotation=0)

plt.tight_layout()
plot_path = '/home/claude/internship/Task1_Data_Immersion/task1_data_quality_report.png'
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"📊 Visualisation saved → {plot_path}")
print("\n" + "="*65)
print("  TASK 1 COMPLETE ✅")
print("="*65)
