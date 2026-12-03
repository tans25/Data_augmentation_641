import pandas as pd
a = pd.read_csv("data/aug/nlpaug_500_0.csv")
b = pd.read_csv("data/aug/nlpaug_clean_500_0.csv")
print((a.text != b.text).mean())   # share of rows whose text differs
print(b.text.head(3).tolist())