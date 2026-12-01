import matplotlib.pyplot as plt
import numpy as np
from math import sqrt
def mean(values):
    return sum(values)/len(values)
def variance(values,avg):
    return sum((x-avg)**2 for x in values)/len(values)
def covariance(x,mean_x,y,mean_y):
    total=0
    for i in range(len(x)):
        total+=(x[i]-mean_x)*(y[i]-mean_y)
    return total/len(x)
def coeff(data):
    x=[row[0] for row in data]
    y=[row[1] for row in data]
    mean_x=mean(x)
    mean_y=mean(y)
    b1=covariance(x,mean_x,y,mean_y)/variance(x,mean_x)
    b0=mean_y-(b1*mean_x)
    return b0,b1
def lin_reg(train,test):
    b0,b1=coeff(train)
    predictions=[]
    for row in test:
        y=b0+b1*row[0]
        predictions.append(y)
    return predictions
def rmse(actual,predicted):
    error=0
    for i in range(len(actual)):
        error+=(actual[i]-predicted[i])**2
    return sqrt( error/len(actual))
data = [[1, 1], [2, 3], [4, 3], [3, 2], [5, 5]]
x=[row[0] for row in data]
y=[row[1] for row in data]
mean_x = mean(x)
mean_y = mean(y)

var_x = variance(x, mean_x)
var_y = variance(y, mean_y)

cov = covariance(x, mean_x, y, mean_y)

print("X Mean:", mean_x, "Variance:", var_x)
print("Y Mean:", mean_y, "Variance:", var_y)
print("Covariance:", cov)
predicted=lin_reg(data,data)
print("Predicted values:", predicted)
print("rmse:%.3f"%rmse(y,predicted))

b0,b1=coeff(data)
print("b0=%.3f b1=%.3f"%(b0,b1))
plt.scatter(x,y,color='blue',label='actaual data')
plt.plot(x,predicted,color='red',label='reg line')
plt.scatter(0,b1,color='green',label='intercept')
plt.plot([2,3],[b0+b1*2,b0+b1*2],'g--')
plt.plot([3,3],[b0+b1*2,b0+b1*3],'g--',label='slope')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Simple Linear Regression')
plt.legend()
plt.grid(True)
plt.show()