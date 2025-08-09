# import cross validation module
import cross_validation
# import plotting functions
import plotting
import csv
import numpy as np

data = []
with open('../normalized.csv', 'r') as file:
  reader = csv.reader(file)
  for row in reader:
    row_float = [float(value) for value in row]
    data.append(row_float)

X = []
y = []
for i in range(len(data) - 1):
  ele = []
  for j in range(394):
    ele.append(data[0][j])
    ele.append(data[i + 1][j])
  X.append(ele)

for i in range(183):
  y.append(0)
for i in range(135):
  y.append(1)
for i in range(315):
  y.append(2)
for i in range(180):
  y.append(3)

X = np.array(X)
y = np.array(y)

cv = cross_validation.CrossValidation(kfold=813, estimator="opls")
cv.fit(X, y)