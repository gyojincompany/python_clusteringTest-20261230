import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs # 군집 형태의 가상 데이터 생성 모듈

# 실루엣 분석 모듈
from sklearn.metrics import silhouette_score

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

# 실루엣 분석 - 군집내의 데이터가 얼마나 조밀하게 뭉쳐져 있는지 평가
# -> 같은 군집 내의 속한 데이터끼리 얼마나 가까운가?
# -> 다른 군집에 속한 데이터와 얼마나 멀리 떨어져있는가?
# 실루엣 계수->0.5정도면 넘는 값이 나오면 어느 정도 군집이 분석되었다고 봄
# 1에 가까울 수록 매우 잘 구분된 군집 분석
# 0에 가까울 수록 다른 군집과 경계에 위치
# -1에 가까울 수록 다른 군집과 섞였다는 이야기임->잘못된 군집 분석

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

# 엘보 기법, 실루엣 분석->최적의 k=3

# 군집 분석 모델 학습 및 군집 예측

kmeans = KMeans(
    n_clusters=3, n_init=10, random_state=42
)

labels = kmeans.fit_predict(X)

# 각 군집의 중심점 확인
print("군집 중심점:")
print(kmeans.cluster_centers_)

# 군집별 데이터 개수 확인
print("군집별 데이터 개수:")
print(pd.Series(labels).value_counts())

# 실루엣 계수 확인
print("실루엣 계수:")
print(silhouette_score(X, labels))


# 표준화 필요할 때
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

y_scaled = scaler.fit_transform(Y)






