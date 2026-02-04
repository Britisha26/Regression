import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df=pd.read_csv(r"Datasets/3. Multiple Regression 50 Startups Dataset.csv")
x=df.iloc[:,:-1].values
y=df.iloc[:,-1].values

ct=ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [-1])], remainder="passthrough")
x=np.array(ct.fit_transform(x))
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=1)

l=LinearRegression()
l.fit(x_train,y_train)

y_pred=l.predict(x_test)
np.set_printoptions(precision=2)
print(np.concatenate((y_pred.reshape(len(y_pred),1),y_test.reshape(len(y_test),1)),1))

print(l.predict([[1,0,0,160000,130000,300000 ]])) #R&D-160,000 | Administration 130,000 | Marketing 300,000 
print(l.intercept_)
print(l.coef_)



# print(x_train)
# print(y_train)
# print(x_test)
# print(y_test)
