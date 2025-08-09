from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve, auc
import numpy as np 
from sklearn.model_selection import StratifiedShuffleSplit
from scipy.stats import ttest_ind, mannwhitneyu
import matplotlib.pyplot as plt
import csv
import sys

sex = ['女','男','男','男','男','女','男','女','男','男','男','女','男','女','男','女','男','女','男','女','男','男','女','男','男','男','男','女','男','男','女','男','女','女','男','女','男','女','女','男','女','男','女','女','女','男','女','男','女','男','女','女','男','女','女','女','男','男','男','女','女','男','男','女','女','男','女','女','男','女','男','女','男','女','女','男','男','男','男','男','男','女','女','男','男','男','女','男','男','男','女','女','男','男','男','女','女','女','男','男','女','男','女','女','女','男','男','女','男','女','男']

# normalized_oriavg_xxx都为前111个健康
rows = [0, 2, 3, 4, 5] # w
name = ['Choline', 'Dihydrothymine', 'Methylmalonic acid', 'Citrulline', 'Tyrosine']
# rows = [0, 2, 3, 4, 5, 8] # w
# name = ['Choline', 'Dihydrothymine', 'Methylmalonic acid', 'Citrulline', 'Tyrosine', 'CPA(18:1(9Z)/0:0)']
# rows = [0, 1, 2, 3] # q
# name = ['Choline', 'Malic acid', 'Methylmalonic acid', 'Lysine']
# rows = [0, 2, 5, 6, 7, 8] # crc
# name = ['Choline', 'Malic acid', 'Taurine', 'Thymine', 'L-Carnitine', 'Citrulline']
# rows = [0, 1, 2, 7] # f
# name = ['Taurine', 'L-Carnitine', 'Citrulline', '(22E,24R)-Stigmasta-4,22-\ndiene-3,6-dione']
# rows = [0, 2, 3, 5] # r
# name = ['Choline', 'Methylmalonic acid', 'Lysine', 'Cholesta-4,6-dien-3-one']
data = []
plt.figure()
with open('../normalized_oriavg_w.csv', 'r') as file:
  reader = csv.reader(file)
  for row in reader:
    row_float = [float(value) for value in row]                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              
    data.append(row_float)

for k in range(len(rows)):
  while True:
    X = []
    y = []
    for i in range(0, 111):
      # if sex[i] != '女': # todo
      X.append([data[i + 1][rows[k]]])
    for i in range(111, 171):
      X.append([data[i + 1][rows[k]]])

    for i in range(111): # todo 51女
      y.append(1)
    for i in range(60):
      y.append(0)

    X = np.array(X)
    y = np.array(y)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.3)
    for train_index, test_index in splitter.split(X, y):
      X_train, X_test = X[train_index], X[test_index]
      y_train, y_test = y[train_index], y[test_index]

    model = SVC(kernel='linear', C=1000, probability=True)
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]

    print(f'{k}auc: ', roc_auc_score(y_test, y_prob))

    # 计算ROC曲线
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    # if roc_auc <= 0.6:
    #   continue
    break

  # 将横坐标和纵坐标转换为百分比
  fpr_percent = fpr * 100
  tpr_percent = tpr * 100
  specificity_percent = (1 - fpr) * 100

  # 绘制ROC曲线，横坐标为100% - Specificity%，纵坐标为Sensitivity%
  plt.plot(fpr_percent, tpr_percent, lw=2, label=f'{name[k]} (AUC = {roc_auc:.2f})')

# 全部
while True:
  X = []
  y = []
  for i in range(0, 111):
    # if sex[i] != '女': # todo
    X.append([data[i + 1][rows[k]] for k in range(len(rows))])
  for i in range(111, 171):
    X.append([data[i + 1][rows[k]] for k in range(len(rows))])

  for i in range(111): # todo 51女
    y.append(1)
  for i in range(60):
    y.append(0)

  X = np.array(X)
  y = np.array(y)

  splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.3)
  for train_index, test_index in splitter.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

  model = SVC(kernel='linear', C=1000, probability=True)
  model.fit(X_train, y_train)

  y_prob = model.predict_proba(X_test)[:, 1]

  print(f'{k}auc: ', roc_auc_score(y_test, y_prob))

  # 计算ROC曲线
  fpr, tpr, _ = roc_curve(y_test, y_prob)
  roc_auc = auc(fpr, tpr)
  # if roc_auc <= 0.6:
  #   continue
  break

# 将横坐标和纵坐标转换为百分比
fpr_percent = fpr * 100
tpr_percent = tpr * 100
specificity_percent = (1 - fpr) * 100

# 绘制ROC曲线，横坐标为100% - Specificity%，纵坐标为Sensitivity%
plt.plot(fpr_percent, tpr_percent, lw=2, label=f'Panel (AUC = {roc_auc:.2f})')




plt.plot([0, 100], [0, 100], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 100.0])
plt.ylim([0.0, 105.0])
plt.xlabel('100% - Specificity%', fontsize=14)
plt.ylabel('Sensitivity%', fontsize=14)
plt.legend(loc="lower right")

# 设置刻度标签的字号
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.show()