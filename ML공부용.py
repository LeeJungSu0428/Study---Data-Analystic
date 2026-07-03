import pandas as pd

df = pd.DataFrame({
    '이름': ['철수', '영희', '민수'],
    '수학': [90, 80, 85]
})

math_series = df['수학']
print(math_series)

df = pd.DataFrame({
    '이름': ['철수', '영희', '민수'],
    '수학': [90, 80, 85]
})

math_series = df['수학'].to_numpy()
print(math_series)

""" 0    90
1    80
2    85
Name: 수학, dtype: int64
[90 80 85]   -> 이렇게 변함
결괏값 : to_numpy() 메서드를 사용하면 Pandas Series를 NumPy 배열로 변환할 수 있습니다. 위의 예제에서는 '수학' 열을 선택한 후 to_numpy() 메서드를 호출하여 NumPy 배열로 변환하고 출력합니다.
""" 