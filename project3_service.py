# -*- coding: utf-8 -*-
"""
Created on Tue Dec 22 10:43:10 2026

@author: daehe
"""

import os
import warnings

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import (
    ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge)
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score)
from sklearn.model_selection import (
    GroupKFold, StratifiedGroupKFold, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings('ignore')

# Spyder에서 어느 폴더로 실행해도 파일을 찾도록 이 파일 위치를 기준으로 잡음
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, 'model')
TUNING_PATH = os.path.join(BASE, 'data', 'tuning_result.csv')

TARGETS = ['Depo_THK', 'Particle']
VERSION = 2    # 코드를 바꿨을 때 예전 pkl을 다시 쓰지 않도록 구분하는 번호

# feature별 규격 (LSL, USL). 개요 문서에 값이 없어서 임의로 정한 규격임
# None은 그쪽 규격이 없다는 뜻 (예: 파티클은 적을수록 좋으므로 USL만 있음)
SPEC = {
    'SiO2 Under SiN depo THK': (140, 160),
    'SiO2 Under SiN CMP THK': (130, 150),
    'etch RF reflect power': (None, 30),
    'ashing time': (290, 310),
    'pre clean chemical flow rate': (950, 1050),
    'RF reflect Power Max': (None, 5),
    'PRE PC': (None, 500),
    'PRE THK AVG': (8300, 9100),
    'Depo_THK': (3600, 4400),
    'EDGE CENTER': (None, 300),
    'POST PC': (None, 500),
}

# 하이퍼파라미터 탐색(tune_model)에서 처음 보는 LOT 점수가 가장 좋았던 값
BEST_PARAMS = {
    ('binary', 'Depo_THK', 'XGBoost'): dict(max_depth=2, learning_rate=0.05, n_estimators=300),
    ('binary', 'Depo_THK', 'LightGBM'): dict(max_depth=2, learning_rate=0.05, n_estimators=300),
    ('binary', 'Particle', 'XGBoost'): dict(max_depth=4, learning_rate=0.1, n_estimators=300),
    ('binary', 'Particle', 'LightGBM'): dict(max_depth=4, learning_rate=0.1, n_estimators=300),
    ('linear', 'Depo_THK', 'XGBoost'): dict(max_depth=2, learning_rate=0.1, n_estimators=300),
    ('linear', 'Depo_THK', 'LightGBM'): dict(max_depth=2, learning_rate=0.1, n_estimators=300),
    ('linear', 'Particle', 'XGBoost'): dict(max_depth=3, learning_rate=0.05, n_estimators=300),
    ('linear', 'Particle', 'LightGBM'): dict(max_depth=2, learning_rate=0.05, n_estimators=300),
}

# 과적합(정답 누수) 해결 1: 모델 입력(X)에서 빼는 컬럼
DROP_COLS = [
    'Depo_THK', 'Particle', 'Depo_THK_y', 'Particle_y',  # 정답 자체
    'POST THK AVG', 'POST PC', 'EDGE CENTER',            # 증착이 끝난 뒤에 재는 값
    'Main process time'                                  # 아래 Time_ratio로 대체
]


# %%
def load_csv(CSV_PATH=os.path.join(BASE, 'data', 'semi_process_data2.csv')):

    df = pd.read_csv(CSV_PATH, encoding="utf-8")
    #1. 결측치 / 단일값 컬럼 삭제
    df = df.dropna(axis=1)
    df = df.drop(columns=[c for c in df.columns if df[c].nunique() <= 1])
    # 해당되는 자료에 값이 다 같으면 의미가 없기에 다 날리는거

    #2. Depo_THK, Particle 추가
    df['Depo_THK'] = df['POST THK AVG'] - df['PRE THK AVG']
    df['Particle'] = df['POST PC'] - df['PRE PC']
    df['Particle'] = df['Particle'].clip(lower=0)
    # lower=0 옵션을 주면 0을 최하한선으로 고정하겠다는 의미

    df = add_features(df)

    # 내부 함수로 target을 정한다
    def labeling_pro(target):
        lower_limit, upper_limit = get_limits(df, target)

        y = np.where((df[target] < lower_limit) | (df[target] > upper_limit), 1, 0)
        # 우량 = 0(Negative), 불량 = 1(Positive) -> 이상치면 1로 둬라

        return y

    df['Depo_THK_y'] = labeling_pro('Depo_THK')
    df['Particle_y'] = labeling_pro('Particle')

    return df


def get_limits(df, target):
    #3. 3시그마 경계값 설정 (하한선, 상한선)
    mean_val = df[target].mean()
    std_val = df[target].std()
    return mean_val - 3 * std_val, mean_val + 3 * std_val


def cpk_table(df, spec=SPEC):
    # Cpk = 평균에서 가까운 규격까지의 거리 / 3σ  (σ는 전체 표준편차)
    rows = []
    for name, (lsl, usl) in spec.items():
        x = df[name]
        mean, std = x.mean(), x.std()
        sides, out = [], 0
        if lsl is not None:
            sides.append((mean - lsl) / (3 * std))
            out += (x < lsl).sum()
        if usl is not None:
            sides.append((usl - mean) / (3 * std))
            out += (x > usl).sum()
        rows.append({'Feature': name, 'LSL': lsl, 'USL': usl, '평균': mean,
                     '표준편차': std, 'Cpk': min(sides), '규격 밖(장)': int(out)})
    return pd.DataFrame(rows)


def add_features(df):
    # 과적합 해결 2: SiH4는 120초, TEOS는 60초가 기준이라 초 단위로는 비교가 안 됨
    # 그래서 기준 시간 대비 비율로 바꿈 (기준과 같으면 1.0)
    df = df.copy()
    df['TEOS'] = (df['Precursor'] == 'TEOS').astype(int)
    df['Time_ratio'] = df['Main process time'] / np.where(df['TEOS'] == 1, 60, 120)
    return df


def get_feature_cols(df):
    # 앞의 3개(LOT, WF, TKIN time)는 웨이퍼 이름표라서 제외
    cols = df.columns[3:]
    feature_cols = df[cols].select_dtypes(include='number').columns.tolist()
    return [c for c in feature_cols if c not in DROP_COLS]


'''

df_ai = load_csv()
print(get_feature_cols(df_ai))

'''


# %% 데이터 분할과 채점 (분류, 회귀 공통)

def split_data(df, target, kind):
    y = df[target + '_y'] if kind == 'binary' else df[target]
    # 분류는 양/불 비율을 맞추려고 stratify=y, 회귀는 y가 연속된 숫자라 쓰지 않음
    train, test = train_test_split(
        df.index, test_size=0.2, random_state=42,
        stratify=y if kind == 'binary' else None)
    return y, train, test


def undersample(y):
    # 양품을 불량과 같은 수만 뽑아서 1:1로 맞춤 (학습 데이터에만 사용)
    bad = y.index[y == 1]
    good = y[y == 0].sample(n=len(bad), random_state=42).index
    return bad.append(good)


def fit_model(model, df, y, index, feature_cols, one_to_one=False):
    if one_to_one:
        index = undersample(y.loc[index])
    scaler = StandardScaler()                 # 스케일러는 학습 데이터로만 fit
    X = scaler.fit_transform(df.loc[index, feature_cols])
    return clone(model).fit(X, y.loc[index]), scaler


def lot_cv_score(model, df, y, train, feature_cols, kind, one_to_one=False):
    # 같은 LOT의 웨이퍼는 레시피가 같아서, 무작위로 나누면 test에도 아는 레시피가 나옴
    # LOT를 통째로 빼고 학습한 뒤, 빼 둔 LOT(처음 보는 LOT)를 맞히는 점수
    # 나누는 방법에 따라 점수가 흔들려서, 두 가지로 나눠 평균을 냄
    split = StratifiedGroupKFold if kind == 'binary' else GroupKFold
    metric = f1_score if kind == 'binary' else r2_score
    scores = []
    for seed in (42, 1):
        cv = split(n_splits=5, shuffle=True, random_state=seed)
        y_pred = pd.Series(0.0, index=train)
        for tr, va in cv.split(train, y.loc[train], df.loc[train, 'LOT']):
            m, scaler = fit_model(model, df, y, train[tr], feature_cols, one_to_one)
            y_pred.iloc[va] = m.predict(scaler.transform(df.loc[train[va], feature_cols]))
        scores.append(metric(y.loc[train], y_pred))
    return np.mean(scores)


def evaluate(model, df, target, kind, feature_cols, one_to_one=False):
    y, train, test = split_data(df, target, kind)
    fitted, scaler = fit_model(model, df, y, train, feature_cols, one_to_one)

    X_test = scaler.transform(df.loc[test, feature_cols])
    y_train, y_test = y.loc[train], y.loc[test]
    pred_train = fitted.predict(scaler.transform(df.loc[train, feature_cols]))
    pred_test = fitted.predict(X_test)
    lot = lot_cv_score(model, df, y, train, feature_cols, kind, one_to_one)

    if kind == 'binary':
        score = {
            'Accuracy': accuracy_score(y_test, pred_test),
            'Precision': precision_score(y_test, pred_test, zero_division=0),
            'Recall': recall_score(y_test, pred_test),
            # 불량이 적을 때 쓰는 지표 : 판정 기준을 바꿔 가며 본 정밀도-재현율
            'PR-AUC': average_precision_score(y_test, fitted.predict_proba(X_test)[:, 1]),
            'Train F1': f1_score(y_train, pred_train),
            'F1-Score': f1_score(y_test, pred_test),
            'LOT F1': lot}                    # 처음 보는 LOT에서의 F1
    else:
        score = {
            'MAE': mean_absolute_error(y_test, pred_test),            # 평균 절대 오차
            'RMSE': np.sqrt(mean_squared_error(y_test, pred_test)),   # 평균 제곱근 오차
            'Train R2': r2_score(y_train, pred_train),
            'R2 Score': r2_score(y_test, pred_test),                  # 결정 계수
            'LOT R2': lot}                    # 처음 보는 LOT에서의 R2
    return score, fitted, scaler, test


def feature_compare(model, df, target, kind):
    # feature 선정 : 같은 모델에 입력만 바꿔서 과적합이 어떻게 줄어드는지 비교
    final = get_feature_cols(df)
    no_leak = [c for c in final if c not in ('TEOS', 'Time_ratio')] + ['Main process time']
    leak = no_leak + [c for c in DROP_COLS if c != 'Main process time']
    rows = []
    for step, cols in [('1. 정답 포함(누수)', leak), ('2. 누수 제거', no_leak),
                       ('3. 파생변수 추가(최종)', final)]:
        score = evaluate(model, df, target, kind, cols)[0]
        rows.append({'단계': step, **score})
    return pd.DataFrame(rows)


# %% ---------- 분류 모델 목록

def get_binary_models(target, one_to_one=False):
    # 불량(1)이 약 3%뿐이라 불량에 가중치 32를 줌. 1:1로 뽑을 때는 가중치가 필요 없음
    weight = 1 if one_to_one else 32
    class_weight = {0: 1, 1: weight}
    lgbm = BEST_PARAMS[('binary', target, 'LightGBM')]
    return {
        # 1. 선형 및 확률 기반 모델 (C가 작을수록 규제가 강해진다)
        "LogisticRegression": LogisticRegression(
            max_iter=1000, C=0.5, class_weight=class_weight, random_state=42),
        # 2. 거리 기반 모델
        "KNN": KNeighborsClassifier(),
        # 3. 앙상블 (배깅)
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=100, class_weight=class_weight, random_state=42),
        # 4. 앙상블 (부스팅)
        "XGBoost": XGBClassifier(
            **BEST_PARAMS[('binary', target, 'XGBoost')],
            min_child_weight=5,          # 샘플 몇 개만 보고 외우는 것 방지
            subsample=0.8,               # 트리마다 데이터의 80%만 사용
            reg_lambda=5,                # L2 규제
            scale_pos_weight=weight, eval_metric='logloss', random_state=42),
        "LightGBM": LGBMClassifier(
            **lgbm, num_leaves=2 ** lgbm['max_depth'] - 1,
            min_child_samples=30, reg_lambda=5, class_weight=class_weight,
            importance_type='gain', verbosity=-1, random_state=42)
    }


# %%
def binary_model(df, target):
    # 우량=0(Negative)(97%), 불량=1(Positive)(3%)
    y = df[target + "_y"]
    feature_cols = get_feature_cols(df)
    print("\n--- 라벨링 결과 요약 ---", target)
    print(np.sum(y == 1), np.mean(y == 1) * 100, '%')

    results, balance = [], []
    for name, model in get_binary_models(target).items():
        score, fitted, scaler, test = evaluate(model, df, target, 'binary', feature_cols)
        results.append({'Model명': name, **score, 'model': fitted})
        balance.append({'Model명': name, '방식': '가중치 32', **score})

    # 같은 모델을 양/불 1:1로 학습했을 때와 비교
    for name, model in get_binary_models(target, one_to_one=True).items():
        score = evaluate(model, df, target, 'binary', feature_cols, one_to_one=True)[0]
        balance.append({'Model명': name, '방식': '양/불 1:1', **score})

    # Test 점수로 고르면 Test에 맞춘 셈이 되므로, 교차검증 점수(LOT F1)로 1등을 고름
    return save_best(df, results, 'LOT F1', 'binary', target, scaler, test,
                     balance=pd.DataFrame(balance))


def save_best(df, results, sort_col, kind, target, scaler, test_index, balance=None):
    df_results = pd.DataFrame(results).sort_values(by=sort_col, ascending=False)
    df_results = df_results.reset_index(drop=True)
    table = df_results.drop(columns='model')
    print(table.round(3).to_string())

    model = df_results.loc[0, 'model']
    best = {
        'version': VERSION,
        'Model명': df_results.loc[0, 'Model명'],
        'model': model,
        'scaler': scaler,
        'feature_cols': get_feature_cols(df),
        'test_index': test_index,   # 채점할 때 학습에 쓴 웨이퍼를 빼기 위해 저장
        'table': table,
        'balance': balance,
        'features': feature_compare(model, df, target, kind)
    }
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best, os.path.join(MODEL_DIR, f'{kind}_{target}.pkl'))
    return best


'''
binary_model(df_ai, 'Depo_THK')
binary_model(df_ai, 'Particle')
'''


# %% 저장된 모델 불러오기

def load_model(df, kind, target):
    # kind : 'binary' 또는 'linear'
    # 파일이 없거나, 예전 코드로 만든 pkl(정답 컬럼 포함)이면 새로 학습함
    path = os.path.join(MODEL_DIR, f'{kind}_{target}.pkl')
    try:
        saved = joblib.load(path)
        if saved.get('version') == VERSION:
            return saved
    except Exception:
        pass
    train = binary_model if kind == 'binary' else linear_model
    return train(df, target)


def get_importance(model, feature_cols):
    # 트리 모델은 feature_importances_, 선형 모델은 coef_ 를 사용
    if hasattr(model, 'feature_importances_'):
        imp = np.array(model.feature_importances_, dtype=float)
    elif hasattr(model, 'coef_'):
        imp = np.abs(np.ravel(model.coef_))   # 부호 말고 크기로 비교
    else:
        return pd.DataFrame(columns=['Feature', 'Importance'])   # KNN은 없음

    imp = imp / imp.sum()    # 합이 1이 되도록
    return (pd.DataFrame({'Feature': feature_cols, 'Importance': imp})
            .sort_values(by='Importance', ascending=False)
            .reset_index(drop=True))


# %% ------ binary_predict

def binary_predict(df, target):
    saved = load_model(df, 'binary', target)
    model = saved['model']
    feature_cols = saved['feature_cols']

    y_pred = model.predict(saved['scaler'].transform(df[feature_cols]))

    # 혼동 행렬은 학습에 쓰지 않은 Test 웨이퍼로만 계산
    is_test = df.index.isin(saved['test_index'])
    cm = confusion_matrix(df.loc[is_test, target + '_y'], y_pred[is_test], labels=[0, 1])

    df_result = df[['LOT', 'WF', target, target + '_y'] + feature_cols].copy()
    df_result.insert(4, 'Predicted_y', y_pred)
    df_anormal = df_result[is_test & (y_pred == 1)]  # 불량으로 예측한 Test 웨이퍼

    return saved['Model명'], cm, df_anormal, get_importance(model, feature_cols)


'''
name, cm, df_anormal, importance_df = binary_predict(df_ai, 'Depo_THK')
print(name)
print(cm)
print(importance_df)
'''


# %% ---------- linear_model

def get_linear_models(target):
    lgbm = BEST_PARAMS[('linear', target, 'LightGBM')]
    return {
        # 1. 단일 선형 회귀 : 정답과 상관이 가장 큰 변수 1개만 사용
        "단일 선형": make_pipeline(SelectKBest(f_regression, k=1), LinearRegression()),
        # 2. 다중 선형 회귀 : 모든 변수 사용
        "다중 선형": LinearRegression(),
        # 3. 규제를 넣은 다중 선형 회귀
        "Ridge(L2)": Ridge(alpha=10.0),
        "Lasso(L1)": Lasso(alpha=1.0),
        "ElasticNet": ElasticNet(alpha=1.0, l1_ratio=0.5),
        # 4. 트리 모델 (배깅)
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=100, max_depth=6, min_samples_leaf=5, random_state=42),
        # 5. 트리 모델 (부스팅)
        "XGBoost": XGBRegressor(
            **BEST_PARAMS[('linear', target, 'XGBoost')], random_state=42),
        "LightGBM": LGBMRegressor(
            **lgbm, num_leaves=2 ** lgbm['max_depth'] - 1,
            min_child_samples=10, verbosity=-1, random_state=42)
    }


def linear_model(df, target):
    results = []
    for name, model in get_linear_models(target).items():
        score, fitted, scaler, test = evaluate(
            model, df, target, 'linear', get_feature_cols(df))
        results.append({'Model명': name, **score, 'model': fitted})
    return save_best(df, results, 'LOT R2', 'linear', target, scaler, test)


def single_linear(df, target, feature):
    # 변수 1개로만 그은 직선 : 기울기, 절편, Test R2
    y, train, test = split_data(df, target, 'linear')
    model = LinearRegression().fit(df.loc[train, [feature]], y.loc[train])
    r2 = r2_score(y.loc[test], model.predict(df.loc[test, [feature]]))
    return model.coef_[0], model.intercept_, r2


# %% ---------- 하이퍼파라미터 탐색 (2분쯤 걸려서 앱에서는 저장된 결과만 보여줌)

def tune_model(df):
    rows = []
    for kind in ['binary', 'linear']:
        for target in TARGETS:
            y, train, _ = split_data(df, target, kind)    # Test는 쓰지 않음
            models = get_binary_models(target) if kind == 'binary' else get_linear_models(target)
            for name in ['XGBoost', 'LightGBM']:
                for depth in [2, 3, 4, 6]:
                    for rate in [0.05, 0.1]:
                        for n in [100, 300]:
                            params = dict(max_depth=depth, learning_rate=rate, n_estimators=n)
                            model = clone(models[name]).set_params(**params)
                            if name == 'LightGBM':
                                model.set_params(num_leaves=2 ** depth - 1)
                            score = lot_cv_score(model, df, y, train, get_feature_cols(df), kind)
                            rows.append({'종류': kind, '타깃': target, '모델': name,
                                         **params, 'LOT 점수': round(score, 4)})
    result = pd.DataFrame(rows)
    result.to_csv(TUNING_PATH, index=False, encoding='utf-8-sig')
    return result    # 여기서 1등인 값을 위쪽 BEST_PARAMS에 옮겨 적음


def load_tuning():
    return pd.read_csv(TUNING_PATH, encoding='utf-8-sig')


'''
linear_model(df_ai, 'Depo_THK')
linear_model(df_ai, 'Particle')
'''


# %% ---------- linear_predict

def linear_predict(df, target, sigma):
    saved = load_model(df, 'linear', target)
    feature_cols = saved['feature_cols']

    y_true = df[target]
    y_pred = saved['model'].predict(saved['scaler'].transform(df[feature_cols]))

    # 잔차(오차) = 실제값 - 예측값
    residuals = y_true - y_pred

    # 학습에 쓴 웨이퍼는 오차가 작게 나오므로, 임계치는 Test 웨이퍼의 오차로 계산
    is_test = df.index.isin(saved['test_index'])
    residual_mean = residuals[is_test].mean()
    residual_std = residuals[is_test].std()
    threshold_upper = residual_mean + sigma * residual_std
    threshold_lower = residual_mean - sigma * residual_std

    # 임계치를 벗어나면 이상치 = 1
    is_outlier = (residuals > threshold_upper) | (residuals < threshold_lower)

    df_result = df[['LOT', 'WF']].copy()
    df_result['Actual'] = y_true
    df_result['Predicted'] = y_pred
    df_result['Residuals'] = residuals
    df_result['Is_Outlier'] = is_outlier.astype(int)
    df_result['Is_Test'] = is_test.astype(int)
    df_result = pd.concat([df_result, df[feature_cols]], axis=1)

    df_anormal = df_result[df_result['Is_Outlier'] == 1]

    return saved['Model명'], df_result, df_anormal, threshold_lower, threshold_upper


'''
name, df_result, df_anormal, low, up = linear_predict(df_ai, 'Depo_THK', 1.5)
print(name, low, up)
print(df_anormal.head())
'''


# %% ---------- 새 웨이퍼 1장 예측 (app에서 사용)

def predict_one(df, values):
    # values : {'Precursor': 'SiH4', 'RF Power': 300, ...}
    row = add_features(pd.DataFrame([values]))
    out = {}
    for target in TARGETS:
        reg = load_model(df, 'linear', target)
        clf = load_model(df, 'binary', target)
        X_reg = reg['scaler'].transform(row[reg['feature_cols']])
        X_clf = clf['scaler'].transform(row[clf['feature_cols']])
        out[target] = float(reg['model'].predict(X_reg)[0])
        out[target + '_y'] = int(clf['model'].predict(X_clf)[0])
    out['Particle'] = max(0.0, out['Particle'])
    return out


# %% 전체 모델 다시 학습
if __name__ == '__main__':
    df_ai = load_csv()
    for t in TARGETS:
        binary_model(df_ai, t)
        linear_model(df_ai, t)
        print(binary_predict(df_ai, t)[:2])
        print(linear_predict(df_ai, t, 1.5)[3:])
