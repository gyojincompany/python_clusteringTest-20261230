import pandas as pd
import math
import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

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
