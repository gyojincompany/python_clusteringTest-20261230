import pandas as pd
import numpy as np

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

from sklearn.metrics import silhouette_score

# 데이터 프레임 출력 시 생략되는 열 없이 모든 열을 출력
pd.set_option("display.max_columns", None)

iris = load_iris()
print(iris)

X = pd.DataFrame(
    data=iris.data,
    columns=iris.feature_names,
)

print(X)

# 엘보 기법으로 최적 k값 찾기 분석

inertia_list = []

for k in range(1, 11):
    kmeans = KMeans(
        n_clusters=k, n_init=10,
        random_state=42
    )

    kmeans.fit(X)

    inertia_list.append(kmeans.inertia_)
    # 중심점 k로부터 다른 데이터들 간의 거리의 제곱의 합->inertia

print(inertia_list)

plt.plot(range(1, 11), inertia_list, marker="o")
plt.xlabel("Number of clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

# 실루엣 분석
silhouette_list = []

for k in range(2, 11): # 실루엣 계수는 군집수가 2일때부터 구할수 있음
    kmeans = KMeans(
        n_clusters=k, n_init=10, random_state=42
    )
    labels = kmeans.fit_predict(X)

    s_score = silhouette_score(X, labels)
    silhouette_list.append(s_score)

    print(k, s_score)


plt.plot(range(2, 11), silhouette_list, marker="o")
plt.xlabel("Number of clusters")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Analysis")
plt.show()

kmeans = KMeans(
    n_clusters=3, n_init=10, random_state=42
)

kmeans.fit(X)

cluster = kmeans.labels_
print(cluster)

result = X.copy() # 원본 데이터 복사

# 원본 데이터에 군집번호 열(cluster) 추가
result["cluster"] = cluster

print(result)

# 군집별 개체 갯수
print(result["cluster"].value_counts())

cluster_mean = result.groupby("cluster").mean()
print(cluster_mean)

plt.scatter(
    X["petal length (cm)"],
    X["petal width (cm)"],
    c=cluster,
    cmap="viridis",
)

plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.title("Petal Length vs Petal Width")
plt.show()