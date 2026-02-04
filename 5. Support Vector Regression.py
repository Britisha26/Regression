import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

df=pd.read_csv(r"Datasets/Position & Salaries Dataset.csv")
x=df.iloc[:,1:-1].values
y=df.iloc[:,-1].values
y=y.reshape(len(y),1)

sx=StandardScaler()
x=sx.fit_transform(x)
sy=StandardScaler()
y=sy.fit_transform(y)

s=SVR(kernel='rbf')
s.fit(x,y)
y_pred=s.predict(x)
y_pred=y_pred.reshape(len(y_pred),1)
print(sy.inverse_transform(s.predict(sx.transform([[6.5]])).reshape(-1,1)))

plt.subplot(1,2,1)
plt.scatter(x,y,color="red")
plt.plot(x,y_pred,color="blue")
plt.title("Standardised SVR")
plt.xlabel("Position")
plt.ylabel("Salary")


plt.subplot(1,2,2)
plt.scatter(sx.inverse_transform(x),sy.inverse_transform(y),color="red")
plt.plot(sx.inverse_transform(x),sy.inverse_transform(y_pred),color="blue")
plt.title("High Resolution SVR")
plt.xlabel("Position")
plt.ylabel("Salary")
plt.show()