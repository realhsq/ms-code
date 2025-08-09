import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.multiclass import OneVsRestClassifier

class OPLSDA(BaseEstimator, ClassifierMixin):
  def __init__(self, n_components=1):
    self.n_components = n_components

  def fit(self, X, y):
    X, y = check_X_y(X, y)
    self.classes_ = np.unique(y)
    y_dummies = np.zeros((y.size, len(self.classes_)))
    for i, class_label in enumerate(self.classes_):
      y_dummies[:, i] = (y == class_label).astype(int)

    self.models_ = []
    self.W_ortho_ = []
    for i in range(len(self.classes_)):
      pls = PLSRegression(n_components=self.n_components)
      pls.fit(X, y_dummies[:, i])
      T = pls.x_scores_
      P = pls.x_loadings_
      C = pls.y_loadings_

      W_ortho = P - np.dot(np.dot(np.transpose(P), C), np.transpose(C))
      W_ortho /= np.linalg.norm(W_ortho, axis=0)

      T_ortho = np.dot(X, W_ortho)
      X_ortho = X - np.dot(T_ortho, np.transpose(W_ortho))

      self.models_.append(pls)
      self.W_ortho_.append(W_ortho)

    return self

  def predict(self, X):
    check_is_fitted(self)
    X = check_array(X)
    y_preds = np.zeros((X.shape[0], len(self.classes_)))

    for i, pls in enumerate(self.models_):
      T_pred = pls.transform(X)
      y_pred = pls.predict(X)
      y_preds[:, i] = y_pred.flatten()

    y_pred_class = self.classes_[np.argmax(y_preds, axis=1)]
    return y_pred_class

# 示例使用
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 生成一些示例数据
X = np.random.randn(100, 10)  # 特征矩阵
y = np.random.choice([0, 1, 2, 3], size=100)  # 四分类标签

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# OPLS-DA 多分类
oplsda = OPLSDA(n_components=1)
oplsda.fit(X_train, y_train)
y_pred = oplsda.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"OPLS-DA Accuracy: {accuracy}")
