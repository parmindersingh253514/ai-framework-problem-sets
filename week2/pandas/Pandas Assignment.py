import pandas as pd

# 1. Load the Chipotle dataset
url = 'https://raw.githubusercontent.com/justmarkham/DAT8/master/data/chipotle.tsv'
chipotle = pd.read_csv(url, sep='\t')

# 2. Clean the 'item_price' column: convert "$10.50" (string) to float
chipotle['item_price'] = chipotle['item_price'].str.replace('$', '').astype(float)

# 3. Filter for single-item prices (quantity == 1) to evaluate individual product cost
chipo_one_qty = chipotle[chipotle['quantity'] == 1]

# 4. Remove duplicate entries based on item_name and choice_description
chipo_unique = chipo_one_qty.drop_duplicates(subset=['item_name', 'choice_description'])

# 5. Filter for products costing more than $10.00
products_over_10 = chipo_unique[chipo_unique['item_price'] > 10.00]

# 6. Count distinct products
num_products_over_10 = products_over_10['item_name'].nunique()

print(f"Number of products costing more than $10.00: {num_products_over_10}")