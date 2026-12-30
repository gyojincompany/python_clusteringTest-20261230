import pandas as pd
import math
import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from openpyxl.chart import marker

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples

# 데이터 프레임 출력 시 생략되는 열 없이 모든 열을 출력
pd.set_option("display.max_columns", None)

retail_df = pd.read_excel("data/Online_Retail.xlsx")
print(retail_df)
print(retail_df.info())

# 데이터 전처리

# 결측치 처리

# CutomerID 결측치 제거
retail_df = retail_df[retail_df["CustomerID"].notnull()]

# Quantity(주문 수량) 값이 0보다 작은 값은 제거
retail_df = retail_df[retail_df["Quantity"]>0]

# UnitPrice(단위별 가격) 값이 0보다 작은 값은 제거
retail_df = retail_df[retail_df["UnitPrice"]>0]

# CustomerID 값의 자료타입을 정수형으로 변환
retail_df["CustomerID"] = retail_df["CustomerID"].astype(int)

# 전처리 결과 출력
print(retail_df.info())
print(retail_df.isnull().sum())
print(retail_df.shape)

# 중복레코드 제거
retail_df.drop_duplicates()
print(retail_df.shape)

# 분석용 데이터로 생성
retail_df_a = pd.DataFrame(
    [
        {
            "Product":len(retail_df["StockCode"].value_counts()),
            "Transaction":len(retail_df["InvoiceNo"].value_counts()),
            "Customer":len(retail_df["CustomerID"].value_counts()),
        }
    ]
    ,columns=["Product","Transaction","Customer"],
    index = ["counts"]
)

print(retail_df_a) # 총 제품의 갯수, 총 거래 건수, 총 고객 수 출력

print(retail_df["Country"].value_counts()) # 거래하는 국가별 주문건수 출력

# 고객의 주문 횟수, 주문 총액, 마지막 주문 후 며칠이 지났는지에 대한 정보 출력

# 주문 총 금액 열 추가
retail_df["SaleAmount"] = retail_df["Quantity"]*retail_df["UnitPrice"]

# 고객별 주문 횟수, 주문 총액, 가장 최근에 주문한 날짜를 출력
customer_df = retail_df.groupby("CustomerID").agg(
    {"InvoiceNo":"count", "SaleAmount":"sum", "InvoiceDate":"max"}
)

customer_df = customer_df.reset_index() # 새로운 index 생성

print(customer_df)


# 마지막 주문 후 며칠이 지났는지에 대한 정보 추출
# 컬럼의 이름 변경
customer_df = customer_df.rename(columns={"InvoiceNo":"Freq","InvoiceDate":"ElapsedDays"})

# 기준 날짜 - 마지막 구매일 = 최종 구매일로 부터 지난 날짜 수
customer_df["ElapsedDays"] = datetime.datetime(2011,12,10) - customer_df["ElapsedDays"]
print(customer_df)

customer_df["ElapsedDays"] = customer_df["ElapsedDays"].apply(lambda x: x.days+1)
print(customer_df)

# 데이터 분포 조정하기

fig, ax = plt.subplots()
ax.boxplot([customer_df["Freq"], customer_df["SaleAmount"], customer_df["ElapsedDays"]],
    sym="bo")
plt.xticks([1,2,3],["Freq","SaleAmount","ElapsedDays"])
plt.show()

customer_df["Freq_log"] = np.log1p(customer_df["Freq"])
customer_df["SaleAmount_log"] = np.log1p(customer_df["SaleAmount"])
customer_df["ElapsedDays_log"] = np.log1p(customer_df["ElapsedDays"])
print(customer_df)

fig, ax = plt.subplots()
ax.boxplot([customer_df["Freq_log"], customer_df["SaleAmount_log"], customer_df["ElapsedDays_log"]],
    sym="bo")
plt.xticks([1,2,3],["Freq_log","SaleAmount_log","ElapsedDays_log"])
plt.show()

# K-Means 군집 모델을 이용하여 분석 모델 구축

# X_features 정규 분포로 스케일링

# K-Means 모델 생성에 사용할 3개의 열을 X_features에 저장
X_features = customer_df[["Freq_log","SaleAmount_log","ElapsedDays_log"]].values
# 정규 분포로 스케일링 후 저장 -> 평균 0, 표준편차 1로 표준화
X_features_scaled = StandardScaler().fit_transform(X_features)

# k 값 선택하기 - 엘보 기법으로 k 값 구하기

distortions = [] # 엘보우 그래프에서 y값->inertia

for k in range(1, 11): # k값의 후보가 1~10
    kmeans = KMeans( # K-Means 모델 생성
        n_clusters=k,
        random_state=0
    )
    kmeans.fit(X_features_scaled) # 모델 훈련
    distortions.append(kmeans.inertia_)

# 엘보 그래프 그리기
plt.plot(range(1,11), distortions, marker="o")
plt.xlabel("Number of clusters")
plt.ylabel("Inertia")
plt.show()

# 엘보 그래프에서 k=3으로 결정->K-Means 모델 생성
kmeans = KMeans(
    n_clusters=3,
    random_state=0
)
# 정규화된 데이터로 학습 및 예측 실행
Y_labels = kmeans.fit_predict(X_features_scaled)

# 레이블값을 새로운 열을 생성하여 customer_df에 저장
customer_df["ClusterLabel"] = Y_labels
print(customer_df)

# 실루엣 계수 구하기
silhouette_list = []

for k in range(2, 11): # 실루엣 계수는 군집수가 2일때부터 구할수 있음
    kmeans = KMeans(
        n_clusters=k, random_state=0
    )
    labels = kmeans.fit_predict(X_features_scaled)

    s_score = silhouette_score(X_features_scaled, labels)
    silhouette_list.append(s_score)

    print(k, s_score)

plt.plot(range(2, 11), silhouette_list, marker="o")
plt.xlabel("Number of clusters")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Analysis")
plt.show()

# 군집 분석 모델 학습 및 군집 예측

kmeans = KMeans(
    n_clusters=3, random_state=0
)

labels = kmeans.fit_predict(X_features_scaled)

# 각 군집의 중심점 확인
print("--------------- k=3 일때 ---------------")
print("군집 중심점:")
print(kmeans.cluster_centers_)

# 군집별 데이터 개수 확인
print("군집별 데이터 개수:")
print(pd.Series(labels).value_counts())

# 실루엣 계수 확인
print("실루엣 계수:")
print(silhouette_score(X_features_scaled, labels))

# 군집 분석 모델 학습 및 군집 예측

kmeans = KMeans(
    n_clusters=4, random_state=0
)

labels = kmeans.fit_predict(X_features_scaled)

print("--------------- k=4 일때 ---------------")
# 각 군집의 중심점 확인
print("군집 중심점:")
print(kmeans.cluster_centers_)

# 군집별 데이터 개수 확인
print("군집별 데이터 개수:")
print(pd.Series(labels).value_counts())

# 실루엣 계수 확인
print("실루엣 계수:")
print(silhouette_score(X_features_scaled, labels))

Y_labels = kmeans.fit_predict(X_features_scaled)
customer_df["ClusterLabel"] = Y_labels
customer_df.to_csv("data/Online_Retail_Cutomer_Cluster.csv")

# 분석결과->각 군집별 특성을 출력
print("================ 군집분석 결과 ==================")
print("각 군집별 데이터 개수:")
print(pd.Series(labels).value_counts().sort_index())

# pd.DataFrame(
#     X_features_scaled,
#     columns=["Freq", "SaleAmount", "ElapsedDays", "ClusterLabel"]
# )

customer_df['SaleAmountAvg'] = customer_df['SaleAmount']/customer_df['Freq']
print(customer_df)

# 각 군집별 평균 계산 출력
cluster_mean = customer_df.groupby("ClusterLabel").mean()
print("각 군집별 평균 계산:")
print(cluster_mean)



