import re
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
import numpy as np
import csv
import sys

X = []
y_true = []
y_pred = []

with open('result_oriavg.csv', 'r') as file:
  reader = csv.reader(file)
  row = next(reader)
  # row_float = [float(value) for value in row]
  for col in row:
    X.append([float(i) for i in [x for x in re.split(r'\s+', col[1:-1]) if x]])

  row = next(reader)
  for col in row:
    y_true.append(int(col))

labelss = ['CRC', 'F', 'H', 'Q', 'R', 'W']
res = [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]
for i in range(len(X)):
  predict = X[i]
  true = y_true[i]
  max_value = max(predict)
  max_index = predict.index(max_value)
  y_pred.append(max_index)
  res[true][max_index] += 1

print(res)

# 获取类别标签
labels = np.unique(y_true)

# 计算混淆矩阵
cm = confusion_matrix(y_true, y_pred, labels=labels)

# 初始化TP, TN, FP, FN
tp = {}
tn = {}
fp = {}
fn = {}

# 计算每个类别的TP, TN, FP, FN
for i, label in enumerate(labels):
  tp[label] = cm[i, i]
  fp[label] = cm[:, i].sum() - cm[i, i]
  fn[label] = cm[i, :].sum() - cm[i, i]
  tn[label] = cm.sum() - (tp[label] + fp[label] + fn[label])

# 输出结果
for label in labels:
  print(f"Class {labelss[label]}:")
  # print(f"  TP: {tp[label]}")
  # print(f"  TN: {tn[label]}")
  # print(f"  FP: {fp[label]}")
  # print(f"  FN: {fn[label]}")
  acc = (tp[label] + tn[label]) / (tp[label] + tn[label] + fp[label] + fn[label])
  sen = (tp[label]) / (tp[label] + fn[label])
  spe = (tn[label]) / (tn[label] + fp[label])
  print(f"Class {labelss[label]}:")
  print(f"  acc: {acc}")
  print(f"  sen: {sen}")
  print(f"  spe: {spe}")