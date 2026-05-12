import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

california = fetch_california_housing()
df = pd.DataFrame(california.data, columns=california.feature_names)
y = pd.Series(california.target, name="price")

scaler = StandardScaler()
m = pd.DataFrame(scaler.fit_transform(df), columns=california.feature_names)
y1 = scaler.fit_transform(y.values.reshape(-1, 1)).flatten()

u, n = m.shape

w = np.zeros(n)
b = 0
alpha = 0.01
lam=0.01 

def cost(u,w,b,m,y1):
    cost = 0
    for i in range(u):
       row = m.values[i]
       y_pred = np.dot(row, w) + b
       cost = cost + ((1/(2*u)) * (y_pred - y1[i])**2) 
    return cost + lam*np.sum(np.abs(w))

def Gradient_descent(w,b,u,m,y1,alpha,lam):
    dw = 0
    db = 0
    for i in range(u):
        row = m.values[i]
        y_pred = np.dot(row, w) + b
        dw = dw + (y_pred - y1[i]) * row
        db = db + (y_pred - y1[i])
    w = w - alpha * ((dw / u)+ (lam*np.sign(w)))
    b = b - (alpha * db / u)
    return w,b
costs=np.zeros(100)
for i in range(0,100):
    w,b=Gradient_descent(w,b,u,m,y1,alpha,lam)
    costs[i]=cost(u,w,b,m,y1)

plt.plot(costs)
plt.show()



















