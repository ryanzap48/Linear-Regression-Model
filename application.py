import numpy as np
from linear_regression import *
from sklearn.datasets import make_regression

n_samples = 200
X,y = make_regression(n_samples= n_samples, n_features=4, random_state=1)
y = np.array(y).T
X = np.array(X)
Xtrain, Ytrain, Xtest, Ytest = X[::2], y[::2], X[1::2], y[1::2]

alpha = 0.01
n_epoch = 1000

w = train(Xtrain, Ytrain, alpha, n_epoch)

yhat_train = compute_yhat(Xtrain, w)
yhat_test = compute_yhat(Xtest, w)

train_loss = compute_L(yhat_train, Ytrain)
test_loss = compute_L(yhat_test, Ytest)

with open("report.txt", "w") as f:
    f.write(f"alpha: {alpha}\n")
    f.write(f"n_epoch: {n_epoch}\n")
    f.write(f"train_loss: {train_loss}\n")
    f.write(f"test_loss: {test_loss}\n")


"""
alpha: 0.01
n_epoch: 1000
train_loss: 0.002183938008619194
test_loss: 0.0028721752802049
"""
