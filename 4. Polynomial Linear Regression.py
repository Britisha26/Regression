import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

df=pd.read_csv(r"Datasets/Position & Salaries Dataset.csv")
x=df.iloc[:,1:-1].values
y=df.iloc[:,-1].values

l=LinearRegression()
l.fit(x,y)
y_pred=l.predict(x)
poly_feat=PolynomialFeatures(degree=16)
x_poly=poly_feat.fit_transform(x)

p=LinearRegression()
p.fit(x_poly,y)
y_poly=p.predict(x_poly)

plt.subplot(1,3,1)
plt.scatter(x,y,color="blue")
plt.plot(x,y_pred,color="red")
plt.title("Linear Regression")
plt.xlabel("Position")
plt.ylabel("Salary")

plt.subplot(1,3,2)
plt.scatter(x,y,color="blue")
plt.plot(x,y_poly,color="red")
plt.title("Polynomial Regression")
plt.xlabel("Position")
plt.ylabel("Salary")

plt.subplot(1,3,3)
plt.scatter(x,y,color="blue")
x_high=np.arange(min(x),max(x),0.1)
x_high=x_high.reshape(len(x_high),1)
x_high_poly=poly_feat.fit_transform(x_high)
plt.plot(x_high,p.predict(x_high_poly),color="red")
plt.title('High Resolution (Polynomial Regression)')
plt.xlabel('Position')
plt.ylabel('Salary')
plt.show()

print(p.coef_)
print(p.intercept_)