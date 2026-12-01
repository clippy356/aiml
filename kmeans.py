from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt
x1 = np.array([3,1,1,2,1,6,6,6,5,6,7,8,9,8,9,9,8])
x2 = np.array([5,4,6,6,5,8,6,7,6,7,1,2,1,2,3,2,3])
X=np.array(list(zip(x1,x2)))
kmeans=KMeans(n_clusters=3,random_state=42,n_init=10)
kmeans.fit(X)
labels=kmeans.labels_
centroids=kmeans.cluster_centers_
colors = ['blue', 'green', 'red']
for i in range(len(X)):
    plt.scatter(x1[i],x2[i],color=colors[labels[i]])
    plt.text(x1[i],x2[i],str(labels[i]+1))
plt.scatter(centroids[:,0],centroids[:,1],color='black',marker="*",label='centroid')
plt.title("K-Means Clustering")
plt.xlabel("X1")
plt.ylabel("X2")
plt.legend()
plt.show()
for i in range(len(X)):
    print(X[i],"cluster:",labels[i]+1)

print("Centroids:\n", centroids)