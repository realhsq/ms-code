from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import label_binarize
import numpy as np 
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.model_selection import cross_val_predict
import csv
import sys

data = []

with open('normalized_oriavg.csv', 'r') as file:
  reader = csv.reader(file)
  for row in reader:
    row_float = [float(value) for value in row]
    data.append(row_float)

X = []
y = []
# for i in range(0, 61):
#   ele = []
#   for j in range(418):
#     # ele.append(data[0][j])
#     ele.append(data[i + 1][j])
#   X.append(ele)
# for i in range(61, 121):
#   ele = []
#   for j in range(418):
#     # ele.append(data[0][j])
#     ele.append(data[i + 1][j])
#   X.append(ele)
# for i in range(121, 232):
#   ele = []
#   for j in range(418):
#     # ele.append(data[0][j])
#     ele.append(data[i + 1][j])
#   X.append(ele)
# for i in range(232, 292):
#   ele = []
#   for j in range(418):
#     # ele.append(data[0][j])
#     ele.append(data[i + 1][j])
#   X.append(ele)
# for i in range(292, 352):
#   ele = []
#   for j in range(418):
#     # ele.append(data[0][j])
#     ele.append(data[i + 1][j])
#   X.append(ele)
# for i in range(352, 412):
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
  y.append(0)
for i in range(111):
  y.append(1)
for i in range(60):
  y.append(0)
for i in range(60):
  y.append(0)
for i in range(60):
  y.append(0)

X = np.array(X)
y = np.array(y)
# X = np.array(X).reshape(301, 3, 418)
# y = np.array(y).reshape(301, 3)

# 年龄
f = [65, -53, 65, -45, 76, 64, -43, 72, -53, 73, -47, -55, -77, -71, -80, 52, 85, -56, -61, 60, -37, -56, -78, -54, 69, 68, 69, -75, 70, -68, -54, -48, 63, 69, 66, -81, -85, 74, -80, 71, -73, -57, 75, -75, 52, -72, 55, -69, 69, -74, 45, -72, 60, 57, -68, 48, 73, -46, 61, 66]
w = [44, 58, 73, -67, 71, 75, 69, 75, 68, -43, 55, 60, 69, 75, 65, -47, -37, 53, 74, 82, 75, 66, 52, 71, -73, -56, 76, 61, 55, -67, 64, 75, 68, 65, 69, -42, -69, -64, 67, 76, 67, 82, -43, -43, 67, -38, 52, 75, 75, 62, 87, -73, -67, 61, -67, 71, 73, 66, 58, -22]
q = [79, 62, 62, 71, 62, 68, 72, 72, 79, 72, 64, 71, 80, 87, 72, 58, 67, 72, 80, 76, 79, 74, 63, 78, 89, 82, 80, 84, 85, 69, 87, 89, 62, 68, 89, 62, 62, 72, 62, 72, 90, 68, 75, 62, 79, 78, 74, 63, 72, 75, 72, 76, 72, 80, 56, 86, 71, 67, 79, 82]
r = [-74, -74, -59, -58, -54, -56, -57, -63, -51, -70, -61, -40, -46, -36, -67, -64, -67, -43, -80, -33, -57, -74, -53, -51, -72, -35, -45, -56, -45, -59, -62, -42, -42, -33, -33, -62, -35, -33, -43, -36, -45, -50, -70, -30, -74, -51, -63, -74, -40, -45, -74, -56, -67, -59, -64, -80, -45, -35, -62, -59]
crc = [-70, 70, 81, -63, 68, 71, 61, 48, 59, 75, 73, 48, -66, -70, 83, 59, -81, 53, 53, -37, 66, 77, 80, 66, -73, 53, -57, -70, -48, 65, 66, 70, 73, 60, 29, 72, 53, 72, 68, 54, -65, 57, 55, 74, 69, 72, -57, 67, 39, -73, 24, -52, 56, -71, 74, 61, 86, -54, -52, -62, 63]
h = [-71, 69, 52, 41, 83, -71, 43, -43, 61, 45, 61, -29, 42, -37, 53, -34, 60, -25, 52, -26, 51, 61, -57, 30, 55, 54, 56, -39, 71, 37, -24, 26, -26, -27, 27, -27, 27, -27, -28, 28, -28, 28, -29, -29, -29, 29, -29, 30, -30, 30, -30, -30, 30, -30, -31, -31, 31, 31, 31, -31, -31, 32, 32, -32, -32, 32, -32, -32, 32, -32, 32, -33, 33, -33, -33, 33, 33, 33, 34, 34, 34, -34, -34, 34, 34, 34, -34, 34, 34, 34, -34, -34, 35, 35, 35, -35, -35, -35, 35, 35, -35, 35, -35, -35, -35, 35, 35, -36, 36, -36, 36]

z = np.array(crc + f + h + q + r + w)

l = 1
while True:
  print('第' + str(l) + '次' )
  l += 1
  splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.3)
  for train_index, test_index in splitter.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]
    z_train, z_test = z[train_index], z[test_index]
  # 删除 y 为 1 对应的元素
  def filter_data(X_data, y_data, z_data):
    mask = y_data != 1  # 保留 y 不为 1 的样本
    return X_data[mask], y_data[mask], z_data[mask]

  # 过滤训练集和测试集
  # X_train, y_train, z_train = filter_data(X_train, y_train, z_train)
  # X_test, y_test, z_test = filter_data(X_test, y_test, z_test)
  
  # 计算每个类别的统计信息
  def calculate_stats(z_data, y_data, label):
    # 筛选出当前类别的数据
    mask = y_data == label
    z_filtered = z_data[mask]
    
    if len(z_filtered) == 0:
      return None  # 如果没有数据，返回 None
    
    ages = np.abs(z_filtered)  # 提取年龄
    genders = np.sign(z_filtered)  # 提取性别（-1为女性，1为男性）
    
    avg_age = np.mean(ages)  # 平均年龄
    std_age = np.std(ages)  # 年龄标准差
    min_age = np.min(ages)  # 最小年龄
    max_age = np.max(ages)  # 最大年龄
    num_females = np.sum(genders == -1)  # 女性数量
    num_males = np.sum(genders == 1)  # 男性数量
    
    return avg_age, std_age, min_age, max_age, num_females, num_males

  # 类别名称映射
  label_names = {0: "CRC", 1: "HC", 2: "F", 3: "Q", 4: "R", 5: "W"}

  # 输出训练集和测试集的统计信息
  def print_stats(stats, label_name, dataset_name):
    if stats is None:
      print(f"{dataset_name} - {label_name}: 无数据")
      return
    
    avg_age, std_age, min_age, max_age, num_females, num_males = stats
    print(f"{dataset_name} - {label_name}:")
    print(f"  平均年龄: {avg_age:.2f}, 标准差: {std_age:.2f}, 最小年龄: {min_age}, 最大年龄: {max_age}")
    print(f"  女性数量: {num_females}, 男性数量: {num_males}")

  # 对每个类别分别计算并输出统计信息
  for label, label_name in label_names.items():
    # 训练集统计
    train_stats = calculate_stats(z_train, y_train, label)
    print_stats(train_stats, label_name, "训练集")
    
    # 测试集统计
    test_stats = calculate_stats(z_test, y_test, label)
    print_stats(test_stats, label_name, "测试集")
    print("-" * 40)
  y_train_old = y_train
  y_test_old = y_test
  y_train = np.where(y_train == 1, 1, 0)
  y_test = np.where(y_test == 1, 1, 0)
  # 打印每个类别在训练集和测试集中的数量
  print("Training set class distribution:")
  print(np.bincount(y_train))
  print("Test set class distribution:")
  print(np.bincount(y_test))

  # X_train = X_train.reshape(720, 418)
  # X_test = X_test.reshape(183, 418)
  # y_train = y_train.reshape(720)
  # y_test = y_test.reshape(183)

  model = SVC(kernel='linear', C=1000, probability=True)
  model.fit(X_train, y_train)

  y_pred = model.predict(X_test)

  # for j in range(6):
  #   a = []
  #   b = []

  #   for i in range(len(y_pred)):
  #     if y_test[i] == j:
  #       a.append(y_test[i])
  #       b.append(y_pred[i])
  
  #   print(a)
  #   print(b)

  accuracy = accuracy_score(y_test, y_pred)
  print("test accuracy:", accuracy)
  # if (accuracy < 0.93): continue

  # 计算混淆矩阵
  cm = confusion_matrix(y_test, y_pred)

  # 初始化敏感性、特异性和准确率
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
  weights = np.bincount(y_test) / len(y_test)
  weighted_sensitivity = np.sum(sensitivity * weights)
  weighted_specificity = np.sum(specificity * weights)
  weighted_class_accuracy = np.sum(class_accuracy * weights)

  print("Sensitivity for each class:", sensitivity)
  print("Specificity for each class:", specificity)
  print("Accuracy for each class:", class_accuracy)
  print("Weighted average sensitivity:", weighted_sensitivity)
  print("Weighted average specificity:", weighted_specificity)
  print("Weighted average accuracy:", weighted_class_accuracy)

  # for i in range(len(cm)):
  #   acc = (cm[i, i] + (cm.sum() - (cm[i, i] + cm[i, :].sum() - cm[i, i] + cm[:, i].sum() - cm[i, i]))) / cm.sum()
  #   print(f"Accuracy for class {i}: {acc:.2f}, sample weight: {weights[i]:.2f}")

  # 计算AUC
  # 对多分类标签进行二值化
  y_test_binarized = label_binarize(y_test, classes=np.arange(2))
  y_test_binarized = np.hstack([1 - y_test_binarized, y_test_binarized]) # >2就不用
  y_pred_proba = model.predict_proba(X_test)

  # 计算每类的AUC
  auc_scores = roc_auc_score(y_test_binarized, y_pred_proba, average=None)
  # 计算加权平均AUC
  weighted_auc = roc_auc_score(y_test_binarized, y_pred_proba, average='weighted')

  print("AUC for each class:", auc_scores)
  print("Weighted average AUC:", weighted_auc)
  sys.exit()

  y_pred = model.predict(X_train)

  accuracy = accuracy_score(y_train, y_pred)
  print("train accuracy:", accuracy)

  # if (accuracy < 0.78): continue

  prob = model.predict_proba(X_test)
  p_test = []
  for i in range(len(prob)):
    p_test.append(prob[i])
  prob = model.predict_proba(X_train)
  p_train = []
  for i in range(len(prob)):
    p_train.append(prob[i])

  # # 将数据写入CSV文件
  with open('result_oriavg_svm_0223_5classes.csv', 'w', newline='') as file:
      writer = csv.writer(file)
      writer.writerow(p_test)
      writer.writerow(y_test.tolist())
      writer.writerow(p_train)
      writer.writerow(y_train.tolist())
  break
