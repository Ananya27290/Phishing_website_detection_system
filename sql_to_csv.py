import re
import pandas as pd

sql_file = "dataset/dataset2/index.sql"

with open(sql_file, "r", encoding="utf-8", errors="ignore") as f:
    content = f.read()

# Extract URL and result label
pattern = r"\(\d+,\s*'(.*?)',\s*'.*?',\s*(\d+),"

matches = re.findall(pattern, content)

data = []

for url, label in matches:
    data.append([url, int(label)])

df = pd.DataFrame(data, columns=["url", "label"])

output_file = "dataset/dataset2/dataset2.csv"

df.to_csv(output_file, index=False)

print(f"Saved {len(df)} records to {output_file}")