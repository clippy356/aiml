import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
data=pd.read_csv("P5Data_iris.csv")
X=data.iloc[:,:-1]

Y=data.iloc[:,-1]
print(X.head())
Xtrain,Xtest,Ytrain,Ytest=train_test_split(X,Y,test_size=0.10)
model=KNeighborsClassifier(n_neighbors=5)
model.fit(Xtrain,Ytrain)
predicted=model.predict(Xtest)
print("\nOriginal Label       Predicted Label       Result")
for actual,pred in zip(Ytest,predicted):
    if actual==pred:
        print(actual, "              ", pred, "             Correct")
    else:
        print(actual, "              ", pred, "             Wrong")
print("\nConfusion Matrix:\n")
print(metrics.confusion_matrix(Ytest,predicted))
print("\nClassification report:\n")
print(metrics.classification_report(Ytest,predicted))
accuracy=metrics.accuracy_score(Ytest,predicted)
print("accuracy is %.2f"% accuracy)