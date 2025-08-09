import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve, auc
from sklearn.model_selection import StratifiedShuffleSplit
from scipy.stats import ttest_ind, mannwhitneyu
import matplotlib.pyplot as plt
import csv
import sys

sex = ['女','男','男','男','男','女','男','女','男','男','男','女','男','女','男','女','男','女','男','女','男','男','女','男','男','男','男','女','男','男','女','男','女','女','男','女','男','女','女','男','女','男','女','女','女','男','女','男','女','男','女','女','男','女','女','女','男','男','男','女','女','男','男','女','女','男','女','女','男','女','男','女','男','女','女','男','男','男','男','男','男','女','女','男','男','男','女','男','男','男','女','女','男','男','男','女','女','女','男','男','女','男','女','女','女','男','男','女','男','女','男']

# 原始数据不归一化_特征峰归一化都为后111个健康, CRC少一个健康
# normalized_oriavg_xxx都为前111个健康
rows = [0, 2, 3, 4, 5, 8] # w
name = ['Choline', 'Dihydrothymine', 'Methylmalonic acid', 'Citrulline', 'Tyrosine', 'CPA(18:1(9Z)/0:0)']
# rows = [0, 1, 2, 3] # q
# name = ['Choline', 'Malic acid', 'Methylmalonic acid', 'Lysine']
# rows = [0, 2, 5, 6, 7, 8] # crc
# name = ['Choline', 'Malic acid', 'Taurine', 'Thymine', 'L-Carnitine', 'Citrulline']
# rows = [0, 1, 2, 7] # f
# name = ['Taurine', 'L-Carnitine', 'Citrulline', '(22E,24R)-Stigmasta-4,22-\ndiene-3,6-dione']
# rows = [0, 2, 3, 5] # r
# name = ['Choline', 'Methylmalonic acid', 'Lysine', 'Cholesta-4,6-dien-3-one']
data = []
with open('./normalized_oriavg_w.csv', 'r') as file:
  reader = csv.reader(file)
  for row in reader:
    row_float = [float(value) for value in row]
    data.append(row_float)

a = [0, 0, 0, 0, 0, 0] # 病
b = [0, 0, 0, 0, 0, 0] # 健康
for k in range(len(rows)):
  for i in range(0, 111):
    # if sex[i] != '女': # todo 51女
    b[k] += data[i + 1][rows[k]]
  b[k] /= 111
  for i in range(111, 171):
    a[k] += data[i + 1][rows[k]]
  a[k] /= 60

# 示例数据
data = {
    'Gene': name,
    'ConditionA': a,
    'ConditionB': b,
}

df = pd.DataFrame(data)

# 计算Fold Change
df['FoldChange'] = df['ConditionA'] / df['ConditionB']

# 计算log2(Fold Change)
df['log2FoldChange'] = np.log2(df['FoldChange'])

# 假设P值（这里我们用随机数代替实际计算的P值）
df['pValue'] = np.random.rand(len(df))

# 计算-log10(P值)
df['-log10pValue'] = -np.log10(df['pValue'])
print(df['log2FoldChange'])

# 绘制火山图
plt.figure(figsize=(10, 6))
plt.scatter(df['log2FoldChange'], df['-log10pValue'], color='blue')

plt.xlabel('log2(Fold Change)', fontsize=14)
plt.ylabel('-log10(P-value)', fontsize=14)
plt.title('Volcano Plot', fontsize=16)

# 标记基因名称
for i in range(len(df)):
    plt.text(df['log2FoldChange'][i], df['-log10pValue'][i], df['Gene'][i])

plt.show()
