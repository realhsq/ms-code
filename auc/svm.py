from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
import numpy as np 
from sklearn.model_selection import StratifiedShuffleSplit
from scipy.stats import ttest_ind, mannwhitneyu
import csv
import sys

sex = ['女','男','男','男','男','女','男','女','男','男','男','女','男','女','男','女','男','女','男','女','男','男','女','男','男','男','男','女','男','男','女','男','女','女','男','女','男','女','女','男','女','男','女','女','女','男','女','男','女','男','女','女','男','女','女','女','男','男','男','女','女','男','男','女','女','男','女','女','男','女','男','女','男','女','女','男','男','男','男','男','男','女','女','男','男','男','女','男','男','男','女','女','男','男','男','女','女','女','男','男','女','男','女','女','女','男','男','女','男','女','男']
print(len(sex))
sys.exit()
index = [0, 61, 121, 232, 292, 352, 412]
cancer = 3 # 0: CRC 1: F 3: Q 4: R 5: W
data = []
with open('../normalized_oriavg.csv', 'r') as file:
  reader = csv.reader(file)
  for row in reader:
    row_float = [float(value) for value in row]
    data.append(row_float)

def calAuc():
  auc = []
  for idx in range(418):
    X = []
    y = []
    for i in range(index[cancer], index[cancer + 1]):
      X.append([data[i + 1][idx]])
    # for i in range(index[0], index[2]):
    #   X.append([data[i + 1][idx]])
    # for i in range(index[3], index[6]):
    #   X.append([data[i + 1][idx]])
    for i in range(index[2], index[3]):
      if sex[i - index[2]] == '男':
        X.append([data[i + 1][idx]])

    for i in range(60):
      y.append(0)
    for i in range(60):
      y.append(1)

    X = np.array(X)
    y = np.array(y)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.3)
    for train_index, test_index in splitter.split(X, y):
      X_train, X_test = X[train_index], X[test_index]
      y_train, y_test = y[train_index], y[test_index]

    model = SVC(kernel='linear', C=1000, probability=True)
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]

    auc.append(roc_auc_score(y_test, y_prob))

  print(auc)
  print(len(auc))

  selectIdx = []
  for i in range(len(auc)):
    if (auc[i]) > 0.7:
      selectIdx.append(i)

  print(selectIdx)
  print(len(selectIdx))
  with open('auc_q_健康只有男.csv', mode='a', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(auc)


def calP():
  healthy = []
  sick = []
  for i in range(index[cancer], index[cancer + 1]):
    sick.append(data[i + 1])
  # for i in range(index[0], index[2]):
  #   sick.append(data[i + 1])
  # for i in range(index[3], index[6]):
  #   sick.append(data[i + 1])
  for i in range(index[2], index[3]):
    if sex[i - index[2]] == '男':
      healthy.append(data[i + 1])
  
  healthy = np.array(healthy)
  sick = np.array(sick)

  # 检验每个峰的 p 值
  p_values_ttest = []
  p_values_mannwhitney = []

  for i in range(healthy.shape[1]):
    peak_healthy = healthy[:, i]
    peak_sick = sick[:, i]

    # 进行 t 检验
    t_stat, p_val_ttest = ttest_ind(peak_healthy, peak_sick)
    p_values_ttest.append(p_val_ttest)

    # 进行 Mann-Whitney U 检验
    u_stat, p_val_mannwhitney = mannwhitneyu(peak_healthy, peak_sick)
    p_values_mannwhitney.append(p_val_mannwhitney)

  # 转换为 numpy 数组
  p_values_ttest = np.array(p_values_ttest)
  p_values_mannwhitney = np.array(p_values_mannwhitney)

  # 打印结果
  print("T-test p-values:", p_values_ttest.tolist())
  print(len(p_values_ttest))
  with open('p_q_健康只有男.csv', mode='a', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(p_values_ttest.tolist())

def calIntensity():
  sick = []
  for i in range(index[cancer], index[cancer + 1]):
    sick.append(data[i + 1])
  for i in range(index[2], index[3]):
    if sex[i - index[2]] == '男':
      sick.append(data[i + 1])
  
  # 计算每列的平均值
  mean_values = np.mean(sick, axis=0)

  # 输出结果
  print(mean_values.tolist())
  print(len(mean_values))
  with open('intensity_q_健康只有男.csv', mode='a', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(mean_values.tolist())

def calFrequency():
  sick = []
  for i in range(index[cancer], index[cancer + 1]):
    sick.append(data[i + 1])
  for i in range(index[2], index[3]):
    if sex[i - index[2]] == '男':
      sick.append(data[i + 1])
  sick = np.array(sick)
  # 二值化，假设阈值为0.1
  binary_data = (sick >= 0.05).astype(int)
  # 计算每个质谱峰的出现次数
  peak_counts = np.sum(binary_data, axis=0)

  # 计算每个质谱峰的出现比例（频率）
  num_samples = sick.shape[0]
  peak_frequencies = peak_counts / num_samples

  print("Peak frequencies:", peak_frequencies)
  selectIdx = []
  for i in range(len(peak_frequencies)):
    if (peak_frequencies[i]) > 0.90:
      selectIdx.append(i)

  print(selectIdx)
  print(len(selectIdx))
  with open('frequency_q_健康只有男.csv', mode='a', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(peak_frequencies.tolist())

calIntensity()