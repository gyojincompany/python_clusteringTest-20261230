import pandas as pd
import math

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
