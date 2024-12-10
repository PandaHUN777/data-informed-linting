import os
import sys
import csv
import random
import math
import regex as re
import subprocess
import dask.dataframe as dd
import pandas as pd

import datetime
data_path = "./data/my_kaggle_nbs.csv"
data_path2 = "./data/function_calls_per_nb.csv"

used_path = data_path

start = datetime.datetime.now()

end = datetime.datetime.now()
dt = end - start
print(f'{dt=}')


# # 33 seconds.
# start = datetime.datetime.now()
# num_lines = sum(1 for l in open(used_path))
# end = datetime.datetime.now()
# dt = end - start
# print(f'{dt=}')

# # 7 seconds (with compute() it takes forever)
# start = datetime.datetime.now()
# df = dd.read_csv(used_path, sample=2_000_000)
# # rows = df.shape[0].compute()
# end = datetime.datetime.now()
# dt = end - start
# print(f'{dt=}')

# # 24 seconds + forever when calling compute()
# start = datetime.datetime.now()
# res = subprocess.run(['wc', '-l', used_path], capture_output=True)
# lines = int(
#     next(re.finditer('([0-9]+)', res.stdout.decode(encoding='utf-8'))).group(0))
# df = dd.read_csv(used_path, sample=2_000_000)
# ratio = math.ceil(385 / lines)
# ratio = min(1, ratio)
# df = df.sample(frac=ratio)
# end = datetime.datetime.now()
# dt = end - start
# print(f'{dt=}')


# # 18 seconds; statistically insignificant sample
# start = datetime.datetime.now()
# df = dd.read_csv(used_path, sample=2_000_000)
# df = df.head(385)
# end = datetime.datetime.now()
# dt = end - start
# print(f'{dt=}')

# # 19 seconds; uses prior knowledge
# start = datetime.datetime.now()
# p = 385 / 14000
# df = pd.read_csv(used_path, skiprows=lambda _: random.random() < p)
# end = datetime.datetime.now()
# dt = end - start
# print(f'{dt=}')

# 21 seconds; no prior knowledge; approximated.
start = datetime.datetime.now()
# this bit is fast.
with open(used_path, 'r') as csv_file:
    tot_row_size = 0
    n = 10
    for i in range(n):
        row = next(csv_file)
        line_size = sys.getsizeof(row)
        tot_row_size += line_size
    tot_row_size //= n
header_size = 0
file_size = os.path.getsize(used_path)
rows = (file_size - header_size) // line_size + 1
frac = 385 / rows
# this bit is slow
df = pd.read_csv(used_path, skiprows=lambda _: random.random() < frac)
end = datetime.datetime.now()
dt = end - start
print(f'{dt=}')
