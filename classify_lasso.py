from sklearn.linear_model import MultiTaskLasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import label_binarize
import numpy as np
import csv
import sys
import time

data = []
with open('normalized_oriavg.csv', 'r') as file:
  reader = csv.reader(file)
  for row in reader:
    row_float = [float(value) for value in row]
    data.append(row_float)

X = []
y = []
# for i in range(0, 183):
#   ele = []
#   for j in range(418):
#     # ele.append(data[0][j])
#     ele.append(data[i + 1][j])
#   X.append(ele)
# for i in range(183, 363):
#   ele = []
#   for j in range(418):
#     # ele.append(data[0][j])
#     ele.append(data[i + 1][j])
#   X.append(ele)
# # for i in range(363, 696):
# #   ele = []
# #   for j in range(418):
# #     # ele.append(data[0][j])
# #     ele.append(data[i + 1][j])
# #   X.append(ele)
# for i in range(696, 876):
#   ele = []
#   for j in range(418):
#     # ele.append(data[0][j])
#     ele.append(data[i + 1][j])
#   X.append(ele)
# for i in range(876, 1056):
#   ele = []
#   for j in range(418):
#     # ele.append(data[0][j])
#     ele.append(data[i + 1][j])
#   X.append(ele)
# for i in range(1056, 1236):
#   ele = []
#   for j in range(418):
#     # ele.append(data[0][j])
#     ele.append(data[i + 1][j])
#   X.append(ele)

for i in range(len(data) - 1):
  ele = []
  for j in range(418):
    # ele.append(data[0][j])
    ele.append(data[i + 1][j])
  X.append(ele)

for i in range(61):
  y.append(0)
for i in range(60):
  y.append(2)
for i in range(111):
  y.append(1)
for i in range(60):
  y.append(3)
for i in range(60):
  y.append(4)
for i in range(60):
  y.append(5)

X = np.array(X)
y = np.array(y)
# X = np.array(X).reshape(301, 3, 418)
# y = np.array(y).reshape(301, 3)
# 将y转换为多任务的二进制矩阵形式
y_one_hot = np.eye(np.max(y) + 1)[y]

l = 1
while True:
  time.sleep(0.2)
  print('第' + str(l) + '次' )
  l += 1
  # X_train, X_test, y_train, y_test = train_test_split(X, y_one_hot, test_size=0.2)
  splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.3,random_state=177)
  for train_index, test_index in splitter.split(X, y_one_hot):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]
  
  y_train_old = y_train
  y_test_old = y_test
  y_train = np.where(y_train == 1, 1, 0)
  y_train = np.eye(np.max(y_train) + 1)[y_train]
  y_test = np.where(y_test == 1, 1, 0)
  y_test = np.eye(np.max(y_test) + 1)[y_test]
  # 打印每个类别在训练集和测试集中的数量
  print("Training set class distribution:")
  print(np.bincount(np.argmax(y_train, axis=1)))
  print("Test set class distribution:")
  print(np.bincount(np.argmax(y_test, axis=1)))
  
  # X_train = X_train.reshape(720, 418)
  # X_test = X_test.reshape(183, 418)
  # y_train = y_train.reshape(720)
  # y_test = y_test.reshape(183)

  model = MultiTaskLasso(alpha=0.006)
  model.fit(X_train, y_train)

  y_pred = model.predict(X_test)
  y_pred_class = np.argmax(y_pred, axis=1)  # 获取预测的类别标签
  y_test_class = np.argmax(y_test, axis=1)

  # for j in range(6):
  #   a = []
  #   b = []

  #   for i in range(len(y_pred_class)):
  #     if y_test_class[i] == j:
  #       a.append(y_test_class[i])
  #       b.append(y_pred_class[i])
  
  #   print(a)
  #   print(b)

  accuracy = accuracy_score(y_test_class, y_pred_class)
  print("test accuracy:", accuracy)
  # if (accuracy < 0.92): continue

  # 计算混淆矩阵
  cm = confusion_matrix(y_test_class, y_pred_class)
  # print("Confusion Matrix:\n", cm)

  # 初始化敏感性和特异性
  sensitivity = []
  specificity = []
  class_accuracy = []

  # 遍历每个类别
  for i in range(len(cm)):
    tp = cm[i, i]
    fn = cm[i, :].sum() - tp
    fp = cm[:, i].sum() - tp
    tn = cm.sum() - (tp + fn + fp)
    
    sens = tp / (tp + fn) if (tp + fn) != 0 else 0
    spec = tn / (tn + fp) if (tn + fp) != 0 else 0
    acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) != 0 else 0
    
    sensitivity.append(sens)
    specificity.append(spec)
    class_accuracy.append(acc)

  # 计算加权平均
  weights = np.bincount(y_test_class) / len(y_test_class)
  weighted_sensitivity = np.sum(sensitivity * weights)
  weighted_specificity = np.sum(specificity * weights)
  weighted_class_accuracy = np.sum(class_accuracy * weights)

  print("Sensitivity for each class:", sensitivity)
  print("Specificity for each class:", specificity)
  print("Accuracy for each class:", class_accuracy)
  print("Weighted average sensitivity:", weighted_sensitivity)
  print("Weighted average specificity:", weighted_specificity)
  print("Weighted average accuracy:", weighted_class_accuracy)

  # 计算AUC
  # # 对多分类标签进行二值化
  # y_test_binarized = label_binarize(y_test_class, classes=np.arange(2))
  # y_test_binarized = np.hstack([1 - y_test_binarized, y_test_binarized]) # >2就不用
  y_pred_proba = model.predict(X_test)

  # 计算每类的AUC
  auc_scores = roc_auc_score(y_test, y_pred_proba, average=None)
  # 计算加权平均AUC
  weighted_auc = roc_auc_score(y_test, y_pred_proba, average='weighted')

  print("AUC for each class:", auc_scores)
  print("Weighted average AUC:", weighted_auc)

  y_pred = model.predict(X_train)
  y_pred_class = np.argmax(y_pred, axis=1)  # 获取预测的类别标签
  y_train_class = np.argmax(y_train, axis=1)

  accuracy = accuracy_score(y_train_class, y_pred_class)
  print("train accuracy:", accuracy)

  prob = model.predict(X_test)
  p_test = []
  for i in range(len(prob)):
    p_test.append(prob[i])
  prob = model.predict(X_train)
  p_train = []
  for i in range(len(prob)):
    p_train.append(prob[i])

  # 将数据写入CSV文件
  # with open('result_oriavg_lasso.csv', 'w', newline='') as file:
  #     writer = csv.writer(file)
  #     writer.writerow(p_test)
  #     writer.writerow(y_test_class.tolist())
  #     writer.writerow(p_train)
  #     writer.writerow(y_train_class.tolist())
  break
