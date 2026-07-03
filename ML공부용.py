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


results = {}  #이건 딕셔너리 , 그냥 단어 : 뜻 형태로 저장돼서 추가 자체를 results[name] = value 이런식으로 추가 가능

lr_model = LogisticRegression(
    max_iter=1000,
    C=1.0,           # 규제 강도의 역수
    solver="lbfgs",
    random_state=SEED,
)
lr_model.fit(X_train_lin, y_train)

y_pred_lr  = lr_model.predict(X_test_lin)
y_score_lr = lr_model.predict_proba(X_test_lin)[:, 1]
evaluate("LogisticRegression", y_test, y_pred_lr, y_score_lr)

"""위의 식은 LogisticRegression 모델을 학습시키고, 테스트 데이터에 대한 예측을 수행한 후, 평가 지표를 계산하는 과정 
y_scord_lr에서의 predict_proba()는 [0일 확률,1일 확률] 2차우너 배열을 반환하기에 : -> 모든 행에서 1번째 열(1일 확률)만 가져오기 위해 [:, 1]을 사용"""

from sklearn.tree import DecisionTreeClassifier

dt_model = DecisionTreeClassifier(
    max_depth=8,           # 너무 깊으면 과적합
    min_samples_leaf=20,
    random_state=SEED,
)
dt_model.fit(X_train_tree, y_train)

y_pred_dt  = dt_model.predict(X_test_tree)
y_score_dt = dt_model.predict_proba(X_test_tree)[:, 1]
evaluate("DecisionTree", y_test, y_pred_dt, y_score_dt)

"""위의 식은 DecisionTreeClassifier 모델을 학습시키고, 테스트 데이터에 대한 예측을 수행한 후, 평가 지표를 계산하는 과정"""

from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# early stopping을 위해 train의 일부를 validation으로 분리
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_tree, y_train, test_size=0.2, random_state=SEED, stratify=y_train
)

xgb_model = XGBClassifier(
    n_estimators=2000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    eval_metric="auc",
    early_stopping_rounds=50,
    tree_method="hist",
    random_state=SEED,
    n_jobs=-1,
)
xgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
print("최적 반복수 :", xgb_model.best_iteration)

y_pred_xgb  = xgb_model.predict(X_test_tree)
y_score_xgb = xgb_model.predict_proba(X_test_tree)[:, 1]
evaluate("XGBoost", y_test, y_pred_xgb, y_score_xgb)

"""위의 식은 XGBClassifier 모델을 학습시키고, 테스트 데이터에 대한 예측을 수행한 후, 평가 지표를 계산하는 과정
파이썬과 자바의 가장 큰 차이점은 자바는 Type 일일이 지정, 파이썬은 Type 지정 안해도 됨 -> 자바말고 파이썬 배워둘걸 ;; """