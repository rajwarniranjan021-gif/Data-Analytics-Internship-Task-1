import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

np.random.seed(42)
random.seed(42)

n = 1000

first_names = ['Aarav','Priya','Rahul','Sneha','Vikram','Ananya','Rohan','Meera','Arjun','Kavya',
               'Amit','Pooja','Suresh','Nisha','Kiran','Deepa','Ravi','Sunita','Anil','Preeti',
               'James','Emma','Oliver','Sophia','Liam','Isabella','Noah','Mia','Ethan','Charlotte']
last_names = ['Sharma','Patel','Singh','Kumar','Gupta','Mehta','Shah','Verma','Joshi','Rao',
              'Smith','Johnson','Williams','Brown','Jones','Garcia','Miller','Davis','Wilson','Moore']

def random_name():
    return random.choice(first_names) + ' ' + random.choice(last_names)

def random_dob():
    start = datetime(1954, 1, 1)
    end = datetime(2006, 12, 31)
    return (start + timedelta(days=random.randint(0, (end-start).days))).strftime('%Y-%m-%d')

def random_email(name):
    domains = ['gmail.com','yahoo.com','hotmail.com','outlook.com','company.com']
    clean = name.lower().replace(' ','.')
    return f"{clean}{random.randint(1,99)}@{random.choice(domains)}"

def random_date(start_year=2023, end_year=2025):
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 5, 28)
    return (start + timedelta(days=random.randint(0, (end-start).days))).strftime('%Y-%m-%d')

categories = ['Electronics','Clothing','Books','Home & Garden','Sports','Toys','Food & Beverage']
regions = ['North','South','East','West','Central']
payment_methods = ['Credit Card','Debit Card','PayPal','Cash','Bank Transfer']
marketing_channels = ['Organic','Paid Search','Social Media','Email','Referral']
products = {
    'Electronics': ['Laptop Pro','Smartphone Max','Tablet Lite','Headphones Plus','Smartwatch Ultra'],
    'Clothing':    ['T-Shirt Classic','Jeans Slim','Jacket Warm','Dress Elegant','Shoes Sport'],
    'Books':       ['Python Basics','Data Science','ML Handbook','Finance Guide','Novel Fiction'],
    'Home & Garden':['Chair Comfort','Table Wooden','Lamp LED','Pillow Soft','Plant Pot'],
    'Sports':      ['Yoga Mat','Dumbbell Set','Running Shoes','Cycling Helmet','Tennis Racket'],
    'Toys':        ['Lego Set','RC Car','Board Game','Puzzle 1000','Action Figure'],
    'Food & Beverage':['Coffee Blend','Green Tea','Protein Bar','Juice Pack','Honey Jar'],
}
price_ranges = {
    'Electronics':(50,1200),'Clothing':(10,200),'Books':(5,60),
    'Home & Garden':(15,500),'Sports':(10,300),'Toys':(8,150),'Food & Beverage':(3,50)
}

rows = []
for i in range(1, n+1):
    cat = random.choice(categories)
    name = random_name()
    dob = random_dob()
    prod = random.choice(products[cat])
    lo, hi = price_ranges[cat]
    unit_price = round(random.uniform(lo, hi), 2)
    qty = random.randint(1, 10)
    disc = random.choice([0,0,0,5,10,15,20,25])
    rows.append({
        'transaction_id': f'TXN{str(i).zfill(5)}',
        'customer_id': f'CUST{str(random.randint(1,300)).zfill(4)}',
        'customer_name': name,
        'date_of_birth': dob,
        'email': random_email(name),
        'region': random.choice(regions),
        'product_id': f'PRD{str(random.randint(1,50)).zfill(3)}',
        'product_name': prod,
        'category': cat,
        'quantity': qty,
        'unit_price': unit_price,
        'discount_pct': disc,
        'payment_method': random.choice(payment_methods),
        'transaction_date': random_date(),
        'customer_satisfaction': random.choice([1,2,3,4,5,None,None]),
        'marketing_channel': random.choice(marketing_channels + [None]),
        'total_revenue': round(qty * unit_price * (1 - disc/100), 2),
    })

df = pd.DataFrame(rows)

# --- Inject data quality issues ---
# Missing emails
idx_miss_email = np.random.choice(df.index, size=40, replace=False)
df.loc[idx_miss_email, 'email'] = np.nan

# Missing unit_price
idx_miss_price = np.random.choice(df.index, size=30, replace=False)
df.loc[idx_miss_price, 'unit_price'] = np.nan

# Missing satisfaction
idx_miss_sat = np.random.choice(df.index, size=80, replace=False)
df.loc[idx_miss_sat, 'customer_satisfaction'] = np.nan

# Mixed date formats
idx_date_fmt = np.random.choice(df.index, size=50, replace=False)
for ix in idx_date_fmt:
    dt = datetime.strptime(df.loc[ix,'transaction_date'], '%Y-%m-%d')
    df.loc[ix,'transaction_date'] = dt.strftime('%d/%m/%Y')

# Duplicate rows
idx_dup = np.random.choice(df.index[:500], size=25, replace=False)
df = pd.concat([df, df.loc[idx_dup]], ignore_index=True)

# Outliers in unit_price
idx_outlier = np.random.choice(df.index, size=8, replace=False)
df.loc[idx_outlier, 'unit_price'] = np.random.uniform(3000, 8000, 8).round(2)

df.to_csv('/home/claude/internship/Task1_Data_Immersion/raw_sales_data.csv', index=False)
print(f"Raw dataset saved: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum()>0]}")
print(f"\nDuplicate rows: {df.duplicated().sum()}")
