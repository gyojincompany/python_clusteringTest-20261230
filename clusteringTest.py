import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs # 군집 형태의 가상 데이터 생성 모듈

# 가상 데이터 생성
X, Y = make_blobs(
    n_samples=300, # 가상 데이터 300개 생성
    centers=3, # 실제 데이터 그룹 3개 생성
    cluster_std=0.8, # 그룹 내부의 데이터 퍼짐 정도
    random_state=42
)

# Y -> 데이터를 생성할 때 사용한 실제 그룹 정보
# X -> 데이터들 저장
print(Y)
print(X)

plt.scatter(X[:, 0], X[:, 1], c=Y)
plt.show()

# K-Means 군집 분석 모델 생성
kmeans = KMeans(
    n_clusters=3, # 3개의 군집을 가진 모델
    n_init=10,
    # 초기 중심점을 다르게 설정하여 10번 실행->가장 좋은 결과 선택
    random_state=42 # 초기 중심점 랜덤 선택 시 시드 설정
)

kmeans.fit(X) # K-Means 군집 분석 모델 학습

print(kmeans.labels_)
# 0->첫번째 군집, 1->두번째 군집, 2->세번째 군집
# 숫자는 단순한 그룹번호일뿐 의미는 없다

# 산점도
plt.scatter(X[:, 0], X[:, 1], c=Y)

# 군집 중심점 표시
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    c="red",
    marker="x",
)

plt.show()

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









