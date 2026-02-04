import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df=pd.read_csv(r"Datasets/2. Simple Linear Regression Salary Dataset.csv")
x=df.iloc[:,:-1].values
y=df.iloc[:,-1].values
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=0)

lin=LinearRegression()
lin.fit(x_train,y_train)
y_pred=lin.predict(x_test)

print(lin.predict([[12]]))
print(lin.coef_)
print(lin.intercept_)

plt.subplot(2, 1, 1)
plt.scatter(x_train,y_train,color='red')
plt.plot(x_train,lin.predict(x_train),color='blue')
plt.title('Linear Regression (Training Set)')
plt.xlabel("Years of Experience")
plt.ylabel("Salary")


plt.subplot(2, 1, 2)
plt.scatter(x_test,y_test,color='red')
plt.plot(x_test,y_pred,color='blue')
plt.title("Linear Regression (Test Set)")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.show()