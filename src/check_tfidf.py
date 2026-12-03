import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

a = pd.read_csv("data/aug/nlpaug_500_0.csv")
b = pd.read_csv("data/aug/nlpaug_clean_500_0.csv")
analyze = TfidfVectorizer(lowercase=True, ngram_range=(1, 2)).build_analyzer()
same = [analyze(x) == analyze(y) for x, y in zip(a.text, b.text)]
print(sum(same) / len(same))   # near 1.0 means the model sees identical features