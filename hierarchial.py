import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram,linkage
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
df=pd.read_csv("Mall_Customers.csv")
print(df.head())
X=df[['Annual Income (k$)','Spending Score (1-100)']]
scaler=StandardScaler()
x_scaled=scaler.fit_transform(X)
linked=linkage(x_scaled,method='ward')


plt.figure(figsize=(12,6))
dendrogram(
    linked,
    orientation='top',
    distance_sort='descending',
    show_leaf_counts=False
)
plt.title("Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Euclidean Distance")
plt.show()
k=5
model=AgglomerativeClustering(n_clusters=5,linkage='ward')
df['cluster']=model.fit_predict(x_scaled)
print(df.head(10))
plt.figure(figsize=(8,6))
plt.scatter(
    X['Annual Income (k$)'],
    X['Spending Score (1-100)'],
    c=df['cluster'],
    s=50
)
plt.title("Hierarchical Clustering - Mall Customers")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.grid(True)

plt.show()
print("\nCustomers in Each Cluster:")
print(df['cluster'].value_counts().sort_index())