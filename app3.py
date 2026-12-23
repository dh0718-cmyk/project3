# -*- coding: utf-8 -*-
# 실행 : 터미널에서  streamlit run app3.py
#        (Spyder에서 F5로 실행해도 브라우저가 열림)

import os
import sys

import altair as alt
import pandas as pd
import streamlit as st
from streamlit import runtime
from streamlit.web import cli as stcli

import project3_service as pj    # 계산과 모델은 전부 여기에 있음

NAMES = {'Depo_THK': '추가 증착량(Å)', 'Particle': '증가 파티클 수(개)'}
BLUE, ORANGE, GREEN = '#257de0', '#f47230', '#00b894'
RED, GRAY = '#dc3c3d', '#8a8a8a'

RECIPE = ['Main process time', 'RF Power', 'Precursor flow rate',
          'Chamber pressure', 'Chuck center temp']


# %% 데이터와 모델은 한 번만 읽고 재사용

@st.cache_data
def get_data():
    return pj.load_csv()


@st.cache_resource(show_spinner='모델을 준비하는 중입니다. 처음 한 번은 1분쯤 걸립니다.')
def get_models():
    # 저장된 pkl이 없으면 여기서 학습함
    df = get_data()
    return {(kind, target): pj.load_model(df, kind, target)
            for kind in ['binary', 'linear'] for target in pj.TARGETS}


def select_target(key):
    return st.radio('예측 항목', pj.TARGETS, horizontal=True, key=key,
                    format_func=lambda t: NAMES[t])


def rule(values, axis='y', color=RED):
    # 기준선(점선)
    return alt.Chart(pd.DataFrame({'v': values})).mark_rule(
        color=color, strokeDash=[5, 4]).encode(
        **{axis: (alt.X if axis == 'x' else alt.Y)('v:Q', title=None)})


def show_importance(importance_df):
    st.subheader('어떤 변수를 중요하게 봤나')
    if importance_df.empty:
        st.info('이 모델은 변수 중요도를 제공하지 않습니다.')
        return
    chart = alt.Chart(importance_df.head(10)).mark_bar(
        color=BLUE, cornerRadiusEnd=4, height=16
    ).encode(
        x=alt.X('Importance:Q', title='중요도(합계 1)'),
        y=alt.Y('Feature:N', sort='-x', title=None, axis=alt.Axis(labelLimit=220)),
        tooltip=['Feature', alt.Tooltip('Importance:Q', format='.3f')])
    st.altair_chart(chart)


def show_difference(df, target):
    # 불량 평균이 양품 평균과 얼마나 떨어져 있는지 (변수마다 단위가 달라 표준편차로 나눔)
    st.subheader('불량 웨이퍼는 무엇이 달랐나')
    cols = pj.get_feature_cols(df)
    bad = df[target + '_y'] == 1
    diff = (df.loc[bad, cols].mean() - df.loc[~bad, cols].mean()) / df[cols].std()
    diff = diff.rename_axis('Feature').reset_index(name='차이')
    diff['크기'] = diff['차이'].abs()
    chart = alt.Chart(diff.nlargest(10, '크기')).mark_bar(color=BLUE, height=16).encode(
        x=alt.X('차이:Q', title='불량 평균 − 양품 평균 (표준편차 단위)'),
        y=alt.Y('Feature:N', sort=alt.EncodingSortField('크기', order='descending'),
                title=None, axis=alt.Axis(labelLimit=220)),
        tooltip=['Feature', alt.Tooltip('차이:Q', format='.2f')])
    st.altair_chart(chart)
    st.caption('선택된 KNN은 변수 중요도가 없어서, 불량과 양품의 평균 차이로 대신 비교했습니다. '
               '0에서 멀수록 차이가 큽니다.')


def show_model_chart(table, score_cols, title):
    # 모델마다 Train / Test / 처음 보는 LOT 점수를 나란히 비교
    labels = ['Train', 'Test', '처음 보는 LOT']
    long = table[['Model명'] + score_cols].copy()
    long.columns = ['Model명'] + labels
    long = long.melt('Model명', var_name='구분', value_name='점수')
    chart = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X('Model명:N', sort=table['Model명'].tolist(), title=None,
                axis=alt.Axis(labelAngle=-25, labelOverlap=False, labelLimit=170)),
        xOffset=alt.XOffset('구분:N', sort=labels),
        y=alt.Y('점수:Q', title=title),
        color=alt.Color('구분:N', sort=labels, title=None, scale=alt.Scale(
            domain=labels, range=[BLUE, ORANGE, GREEN])),
        tooltip=['Model명', '구분', alt.Tooltip('점수:Q', format='.3f')])
    st.altair_chart(chart)


def explain(text):
    with st.expander('이 화면 설명', expanded=True):
        st.markdown(text)


def show_steps(features, score_cols, title):
    # 같은 모델에 입력만 바꿔서 비교 : 과적합을 해결한 과정
    st.subheader('과적합 해결 과정 (feature 선정)')
    show_model_chart(features.rename(columns={'단계': 'Model명'}), score_cols, title)
    st.caption('선택된 모델에 입력 변수만 바꿔 넣은 결과입니다. 1번은 정답이 입력에 들어가서 '
               '점수가 거의 1이지만, 실제 공정에서는 쓸 수 없는 모델입니다.')


def show_tuning(kind, target, title):
    st.subheader('하이퍼파라미터 최적화')
    tuning = pj.load_tuning()
    tuning = tuning[(tuning['종류'] == kind) & (tuning['타깃'] == target)]
    # 같은 깊이에서 가장 좋은 점수만 표시
    best = tuning.groupby(['모델', 'max_depth'])['LOT 점수'].max().reset_index()
    base = alt.Chart(best).encode(
        x=alt.X('max_depth:O', title='트리 깊이(max_depth)', axis=alt.Axis(labelAngle=0)),
        y=alt.Y('LOT 점수:Q', title=f'처음 보는 LOT {title}', scale=alt.Scale(zero=False)),
        color=alt.Color('모델:N', scale=alt.Scale(
            domain=['XGBoost', 'LightGBM'], range=[BLUE, ORANGE])),
        tooltip=['모델', 'max_depth', 'LOT 점수'])
    st.altair_chart(base.mark_line() + base.mark_circle(size=70, opacity=1))
    st.caption('트리 깊이 4가지 × 학습률 2가지 × 트리 개수 2가지를 모두 시험했습니다. '
               '점은 그 깊이에서 가장 좋은 점수이고, Test 웨이퍼는 탐색에 쓰지 않았습니다.')
    with st.expander('탐색 결과 표 보기'):
        st.dataframe(tuning.sort_values('LOT 점수', ascending=False), hide_index=True)


# %% 1. 전처리와 공정 능력

def prepare_page(df):
    a, b, c = st.columns(3)
    a.metric('웨이퍼', f'{len(df):,}장')
    b.metric('LOT', f"{df['LOT'].nunique()}개")
    c.metric('모델에 쓰는 변수', f'{len(pj.get_feature_cols(df))}개')

    st.subheader('전처리와 파생변수')
    st.dataframe(pd.DataFrame([
        ['결측치 확인', '결측치가 있는 열 없음'],
        ['단일값 열 삭제', 'Chuck Edge temp (모두 100이라 정보가 없음)'],
        ['파생변수 Depo_THK', 'POST THK AVG − PRE THK AVG (추가 증착량)'],
        ['파생변수 Particle', 'POST PC − PRE PC (0보다 작으면 0)'],
        ['파생변수 TEOS', 'Precursor가 TEOS면 1, SiH4면 0'],
        ['파생변수 Time_ratio', '증착 시간 ÷ 기준 시간 (SiH4 120초, TEOS 60초)']],
        columns=['항목', '내용']), hide_index=True)

    st.subheader('feature별 USL과 Cpk')
    st.warning('개요 문서에 규격 값이 없어서 LSL과 USL은 임의로 정했습니다. 표에서 직접 고칠 수 있습니다.')
    spec = pd.DataFrame(
        [[k, v[0], v[1]] for k, v in pj.SPEC.items()], columns=['Feature', 'LSL', 'USL'])
    spec[['LSL', 'USL']] = spec[['LSL', 'USL']].astype(float)

    with st.expander('규격 수정하기'):
        spec = st.data_editor(spec, hide_index=True, disabled=['Feature'])
    limits = {}
    for row in spec.itertuples():
        lsl = None if pd.isna(row.LSL) else row.LSL
        usl = None if pd.isna(row.USL) else row.USL
        if lsl is not None or usl is not None:
            limits[row.Feature] = (lsl, usl)
    cpk = pj.cpk_table(df, limits)

    cpk['판단'] = ['1.33 이상' if v >= 1.33 else '1.33 미만' for v in cpk['Cpk']]
    bars = alt.Chart(cpk).mark_bar(height=16, cornerRadiusEnd=4).encode(
        x=alt.X('Cpk:Q'),
        y=alt.Y('Feature:N', sort='x', title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.Color('판단:N', title=None, scale=alt.Scale(
            domain=['1.33 이상', '1.33 미만'], range=[BLUE, RED])),
        tooltip=['Feature', alt.Tooltip('Cpk:Q', format='.2f'), '규격 밖(장)'])
    st.altair_chart(bars + rule([1.33], 'x', GRAY))
    st.dataframe(cpk.drop(columns='판단').round(2), hide_index=True)

    name = st.selectbox('분포를 볼 feature', list(limits))
    hist = alt.Chart(df[[name]]).mark_bar(color=BLUE).encode(
        x=alt.X(f'{name}:Q', bin=alt.Bin(maxbins=60), title=name),
        y=alt.Y('count():Q', title='웨이퍼 수(장, 로그 눈금)', scale=alt.Scale(type='symlog')),
        tooltip=[alt.Tooltip('count():Q', title='웨이퍼 수')])
    st.altair_chart(hist + rule([v for v in limits[name] if v is not None], 'x'))
    st.caption('빨간 점선이 규격(LSL, USL)입니다.')

    explain(
        '- **Cpk**는 평균에서 가까운 규격까지의 거리를 3σ로 나눈 값입니다. '
        '흔히 1.33 이상이면 공정 능력이 충분하다고 봅니다.\n'
        '- **PRE PC와 POST PC**의 Cpk가 낮은 것은 전체가 나빠서가 아니라, '
        '파티클이 수천 개인 소수의 웨이퍼가 σ를 크게 키웠기 때문입니다.\n'
        '- **Depo_THK와 EDGE CENTER**에는 레시피를 일부러 바꾼 LOT도 들어 있어서 '
        '양산 조건만 볼 때보다 Cpk가 낮게 나옵니다.\n'
        '- σ는 전체 표준편차로 계산했습니다.')

    with st.expander('데이터 표 보기'):
        st.dataframe(df, hide_index=True)


# %% 2. EDA

def eda_page(df):
    names = {**NAMES, 'EDGE CENTER': '중심·가장자리 두께 차이(Å)'}
    target = st.radio('볼 항목', list(names), horizontal=True, format_func=names.get)
    colors = alt.Color('Precursor:N', scale=alt.Scale(
        domain=['SiH4', 'TEOS'], range=[BLUE, ORANGE]))

    st.subheader('시간에 따른 경향')
    trend = df.sort_values(['TKIN time', 'LOT', 'WF'])
    trend = trend[['LOT', 'WF', 'Precursor', target]].reset_index(drop=True)
    trend['순서'] = trend.index + 1
    st.altair_chart(alt.Chart(trend).mark_circle(size=25, opacity=0.6).encode(
        x=alt.X('순서:Q', title='웨이퍼 순서(투입 시각 순)'),
        y=alt.Y(f'{target}:Q', title=names[target], scale=alt.Scale(zero=False)),
        color=colors, tooltip=['LOT', 'WF', 'Precursor', target]))

    st.subheader('Precursor별 특성')
    st.altair_chart(alt.Chart(df[['Precursor', 'Chamber', target]]).mark_boxplot(
        size=36, outliers={'size': 12, 'opacity': 0.4}).encode(
        x=alt.X('Chamber:N', title='Chamber', axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f'{target}:Q', title=names[target], scale=alt.Scale(zero=False)),
        color=colors))
    summary = df.groupby('Precursor').agg(
        웨이퍼=('LOT', 'size'), 기준_시간=('Main process time', 'median'),
        중앙값=(target, 'median'), 표준편차=(target, 'std')).reset_index()
    st.dataframe(summary.round(1), hide_index=True)

    st.subheader('레시피를 바꾸면 결과가 어떻게 변하나')
    recipe = st.selectbox('레시피 변수', RECIPE)
    # 고른 변수 말고 나머지 레시피가 모두 기준값인 웨이퍼만 비교
    keep = pd.Series(True, index=df.index)
    for c in RECIPE:
        if c != recipe:
            keep &= df[c] == df.groupby('Precursor')[c].transform('median')
    effect = df[keep].groupby(['Precursor', recipe])[target].median().reset_index()
    base = alt.Chart(effect).encode(
        x=alt.X(f'{recipe}:Q', scale=alt.Scale(zero=False)),
        y=alt.Y(f'{target}:Q', title=names[target] + ' 중앙값', scale=alt.Scale(zero=False)),
        color=colors, tooltip=['Precursor', recipe, target])
    st.altair_chart(base.mark_line() + base.mark_circle(size=70, opacity=1))
    st.caption('나머지 레시피가 기준값인 웨이퍼만 골라 비교했습니다.')

    st.subheader('상관계수')
    cols = pj.get_feature_cols(df) + ['Depo_THK', 'EDGE CENTER', 'Particle']
    corr = df[cols].corr().rename_axis('A').reset_index().melt('A', var_name='B', value_name='r')
    base = alt.Chart(corr).encode(
        x=alt.X('A:N', sort=cols, title=None, axis=alt.Axis(labelAngle=-45, labelLimit=200, labelOverlap=False)),
        y=alt.Y('B:N', sort=cols, title=None, axis=alt.Axis(labelLimit=200)))
    heat = base.mark_rect().encode(
        color=alt.Color('r:Q', title='상관계수', scale=alt.Scale(
            domain=[-1, 0, 1], range=[RED, '#efefef', BLUE])),
        tooltip=['A', 'B', alt.Tooltip('r:Q', format='.2f')])
    text = base.mark_text(fontSize=10).encode(
        text=alt.Text('r:Q', format='.1f'),
        color=alt.condition('abs(datum.r) > 0.6', alt.value('white'), alt.value('#191919')))
    st.altair_chart((heat + text).properties(height=560))

    explain(
        '- **Precursor**: Chamber A·B는 SiH4, C·D는 TEOS만 씁니다. 두 가스의 증착량 중앙값은 '
        '비슷하지만 TEOS는 절반의 시간에 같은 두께를 쌓습니다.\n'
        '- **경향**: 앞쪽은 레시피를 한 가지씩 바꾼 실험 LOT라 증착량이 크게 움직이고, '
        '뒤쪽은 기준 레시피라 일정합니다.\n'
        '- **레시피 영향**: 증착량은 시간, 파워, 유량, 압력이 커질수록 늘고, 척 중심 온도는 '
        '증착량보다 중심·가장자리 두께 차이에 크게 작용합니다.\n'
        '- **상관계수**는 직선 관계만 보여줍니다. 값이 작아도 특정 구간에서만 나타나는 영향이 있을 수 있습니다.')


# %% 3. 라벨링

def label_page(df):
    either = (df['Depo_THK_y'] == 1) | (df['Particle_y'] == 1)
    both = (df['Depo_THK_y'] == 1) & (df['Particle_y'] == 1)
    a, b, c, d = st.columns(4)
    a.metric('증착량 불량', f"{df['Depo_THK_y'].sum()}장")
    b.metric('파티클 불량', f"{df['Particle_y'].sum()}장")
    c.metric('둘 다 불량', f'{both.sum()}장')
    d.metric(f'하나라도 불량 ({either.mean() * 100:.1f}%)', f'{either.sum()}장')

    target = select_target('label')
    low, up = pj.get_limits(df, target)
    limits = [up] if target == 'Particle' else [low, up]   # 파티클은 0 아래가 없음

    chart_df = df[['LOT', 'WF', target]].copy()
    chart_df['순서'] = range(1, len(df) + 1)
    chart_df['판정'] = df[target + '_y'].map({0: '양품', 1: '불량'})
    points = alt.Chart(chart_df).mark_circle(size=30, opacity=0.6).encode(
        x=alt.X('순서:Q', title='웨이퍼 순서'),
        y=alt.Y(f'{target}:Q', title=NAMES[target], scale=alt.Scale(zero=False)),
        color=alt.Color('판정:N', scale=alt.Scale(domain=['양품', '불량'], range=[BLUE, RED])),
        tooltip=['LOT', 'WF', target, '판정'])
    st.altair_chart(points + rule(limits, color=GRAY))
    st.caption('점선은 평균 ± 3σ 기준선입니다: ' + ' / '.join(f'{v:,.1f}' for v in limits))

    st.subheader('값의 분포')
    hist = alt.Chart(chart_df).mark_bar(color=BLUE).encode(
        x=alt.X(f'{target}:Q', bin=alt.Bin(maxbins=60), title=NAMES[target]),
        y=alt.Y('count():Q', title='웨이퍼 수(장, 로그 눈금)', scale=alt.Scale(type='symlog')),
        tooltip=[alt.Tooltip('count():Q', title='웨이퍼 수')])
    st.altair_chart(hist + rule(limits, 'x'))

    explain(
        '- **불량 기준**: 평균에서 3σ를 벗어난 웨이퍼를 불량(1)으로 정했습니다. '
        '증착량과 파티클을 각각 단일 조건으로 보고 따로 분류합니다.\n'
        '- **기준에 쓴 값을 모델 입력으로 써도 되는가**: 안 됩니다. 증착량과 파티클로 불량을 정했으므로 '
        '이 값을 입력에 넣으면 모델이 답을 보고 푸는 셈입니다.\n'
        '- **증착 후 측정값**(POST THK, POST PC, EDGE CENTER)도 뺐습니다. '
        '증착 직후 계측 전에 판정하는 모델이라 그 시점에는 아직 없는 값입니다.\n'
        '- **앞 페이지의 규격과 다른 점**: Cpk는 임의로 정한 규격, 불량 라벨은 3σ 기준이라 '
        '불량 장수가 서로 다릅니다.')


# %% 4. 분류 : 양/불 판정 (FDC)

def binary_page(df, models):
    target = select_target('binary')
    name, cm, df_anormal, importance_df = pj.binary_predict(df, target)
    table = models[('binary', target)]['table']
    best = table.iloc[0]

    st.write(f'선택된 모델: **{name}**')
    a, b, c = st.columns(3)
    a.metric('Train F1', f"{best['Train F1']:.3f}")
    b.metric('Test F1', f"{best['F1-Score']:.3f}")
    c.metric('처음 보는 LOT F1', f"{best['LOT F1']:.3f}")
    st.caption('Train과 나머지 점수의 차이가 클수록 과적합입니다.')

    st.subheader('모델 비교')
    show_model_chart(table, ['Train F1', 'F1-Score', 'LOT F1'], 'F1')
    with st.expander('점수 표 보기'):
        st.dataframe(table.round(3), hide_index=True)

    saved = models[('binary', target)]
    show_steps(saved['features'], ['Train F1', 'F1-Score', 'LOT F1'], 'F1')
    show_tuning('binary', target, 'F1')

    st.subheader('양/불 불균형 처리: 가중치와 1:1 비교')
    label = {'F1-Score': 'Test F1', 'LOT F1': '처음 보는 LOT F1',
             'Recall': 'Recall (불량을 잡은 비율)', 'Precision': 'Precision (불량 판정이 맞은 비율)'}
    score = st.radio('비교할 점수', list(label), horizontal=True, format_func=label.get)
    balance = saved['balance']
    st.altair_chart(alt.Chart(balance).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X('Model명:N', sort=table['Model명'].tolist(), title=None,
                axis=alt.Axis(labelAngle=-25, labelOverlap=False, labelLimit=170)),
        xOffset='방식:N',
        y=alt.Y(f'{score}:Q', title=label[score]),
        color=alt.Color('방식:N', title=None, scale=alt.Scale(
            domain=['가중치 32', '양/불 1:1'], range=[BLUE, ORANGE])),
        tooltip=['Model명', '방식', alt.Tooltip(f'{score}:Q', format='.3f')]))
    st.caption('1:1은 학습 데이터에서만 양품을 불량 수만큼 뽑았고, Test는 원래 비율 그대로입니다.')

    st.subheader('혼동 행렬 (Test 웨이퍼)')
    cells = pd.DataFrame({
        '실제': ['양품', '양품', '불량', '불량'],
        '예측': ['양품', '불량', '양품', '불량'],
        '장수': cm.ravel(),
        '결과': ['맞힘', '틀림', '틀림', '맞힘']})
    base = alt.Chart(cells).encode(
        x=alt.X('예측:N', sort=['양품', '불량'], axis=alt.Axis(labelAngle=0)),
        y=alt.Y('실제:N', sort=['양품', '불량']))
    boxes = base.mark_rect(stroke='white', strokeWidth=3).encode(
        color=alt.Color('결과:N', title=None, scale=alt.Scale(
            domain=['맞힘', '틀림'], range=['#cce3fd', '#f8d0d0'])),
        tooltip=['실제', '예측', '장수'])
    numbers = base.mark_text(fontSize=24, color='#191919').encode(text='장수:Q')
    left, right = st.columns([2, 1])
    left.altair_chart((boxes + numbers).properties(height=260))
    st.caption(f'놓친 불량 {cm[1, 0]}장 · 양품인데 불량으로 판정 {cm[0, 1]}장')

    if importance_df.empty:
        show_difference(df, target)    # KNN은 중요도가 없어서 대신 표시
    else:
        show_importance(importance_df)

    explain(
        '- **과적합 원인**: 정답(라벨, 증착량, 파티클)과 증착 후 측정값이 입력에 들어 있었습니다. '
        '답을 보고 푸는 것과 같아서 뺐습니다.\n'
        '- **처음 보는 LOT**: 같은 LOT는 레시피가 같습니다. LOT를 통째로 빼고 학습한 뒤 맞힌 점수라 '
        '새 레시피에 얼마나 통하는지 보여주며, 이 점수로 모델과 하이퍼파라미터를 골랐습니다.\n'
        '- **평가 지표**: 불량이 3%라 전부 양품이라고 답해도 정확도가 97%입니다. '
        '그래서 F1, Recall, PR-AUC로 비교합니다.\n'
        '- **1:1 방식**은 불량을 대체로 비슷하게 잡지만 양품을 불량으로 판정하는 경우가 늘어 '
        'F1이 낮아집니다. 그래서 최종 모델은 가중치 방식을 씁니다.\n'
        '- **놓친 불량**(실제 불량, 예측 양품)은 불량이 다음 공정으로 넘어가는 경우라 가장 줄여야 합니다.')

    with st.expander(f'불량으로 예측한 Test 웨이퍼 {len(df_anormal)}장'):
        st.dataframe(df_anormal, hide_index=True)


# %% 5. 회귀 : 가상 계측 (VM)

def linear_page(df, models):
    target = select_target('linear')
    sigma = st.slider('이상치 기준 (σ)', 1.0, 4.0, 3.0, 0.5)

    name, df_result, df_anormal, low, up = pj.linear_predict(df, target, sigma)
    table = models[('linear', target)]['table']
    best = table.iloc[0]

    st.write(f'선택된 모델: **{name}**')
    a, b, c, d = st.columns(4)
    a.metric('Train R²', f"{best['Train R2']:.3f}")
    b.metric('Test R²', f"{best['R2 Score']:.3f}")
    c.metric('처음 보는 LOT R²', f"{best['LOT R2']:.3f}")
    d.metric('Test 평균 오차', f"{best['MAE']:.1f}")

    st.subheader('모델 비교')
    show_model_chart(table, ['Train R2', 'R2 Score', 'LOT R2'], 'R²')
    with st.expander('점수 표 보기'):
        st.dataframe(table.round(3), hide_index=True)

    saved = models[('linear', target)]
    show_steps(saved['features'], ['Train R2', 'R2 Score', 'LOT R2'], 'R²')

    st.subheader('단일 선형 회귀')
    cols = pj.get_feature_cols(df)
    first = df[cols].corrwith(df[target]).abs().idxmax()
    feature = st.selectbox('변수 하나만으로 예측', cols, index=cols.index(first))
    slope, intercept, r2 = pj.single_linear(df, target, feature)
    points = alt.Chart(df[['LOT', 'WF', feature, target]]).mark_circle(
        size=25, opacity=0.4, color=BLUE).encode(
        x=alt.X(f'{feature}:Q', scale=alt.Scale(zero=False)),
        y=alt.Y(f'{target}:Q', title=NAMES[target], scale=alt.Scale(zero=False)),
        tooltip=['LOT', 'WF', feature, target])
    x = [float(df[feature].min()), float(df[feature].max())]
    fit = alt.Chart(pd.DataFrame({'x': x, 'y': [slope * v + intercept for v in x]})).mark_line(
        color=ORANGE, strokeWidth=3).encode(
        x=alt.X('x:Q', title=None), y=alt.Y('y:Q', title=None))
    st.altair_chart(points + fit)
    st.caption(f'{target} = {slope:,.4g} × {feature} {intercept:+,.4g} · Test R² {r2:.3f}')

    show_tuning('linear', target, 'R²')

    st.subheader('실제값과 예측값 (Test 웨이퍼)')
    test = df_result[df_result['Is_Test'] == 1].copy()
    test['구분'] = test['Is_Outlier'].map({0: '정상 범위', 1: '이상치'})
    points = alt.Chart(test).mark_circle(size=40, opacity=0.6).encode(
        x=alt.X('Actual:Q', title='실제 ' + NAMES[target], scale=alt.Scale(zero=False)),
        y=alt.Y('Predicted:Q', title='예측 ' + NAMES[target], scale=alt.Scale(zero=False)),
        color=alt.Color('구분:N', scale=alt.Scale(
            domain=['정상 범위', '이상치'], range=[BLUE, RED])),
        tooltip=['LOT', 'WF', 'Actual', alt.Tooltip('Predicted:Q', format='.1f'),
                 alt.Tooltip('Residuals:Q', format='.1f')])
    ends = [test['Actual'].min(), test['Actual'].max()]
    line = alt.Chart(pd.DataFrame({'x': ends, 'y': ends})).mark_line(
        color=GRAY, strokeDash=[5, 4]).encode(x='x:Q', y='y:Q')
    st.altair_chart(line + points)
    st.caption(f'점선에 가까울수록 잘 맞힌 것입니다. '
               f'오차가 {low:.1f} ~ {up:.1f}를 벗어나면 이상치로 표시합니다.')

    st.subheader('오차의 분포 (Test 웨이퍼)')
    hist = alt.Chart(test).mark_bar(color=BLUE).encode(
        x=alt.X('Residuals:Q', bin=alt.Bin(maxbins=50), title='오차 = 실제 − 예측'),
        y=alt.Y('count():Q', title='웨이퍼 수(장)'),
        tooltip=[alt.Tooltip('count():Q', title='웨이퍼 수')])
    limits = alt.Chart(pd.DataFrame({'x': [low, up]})).mark_rule(
        color=RED, strokeDash=[5, 4]).encode(x='x:Q')
    st.altair_chart(hist + limits)
    st.caption('빨간 점선이 이상치 기준입니다. 위의 σ를 바꾸면 함께 움직입니다.')

    model = models[('linear', target)]
    show_importance(pj.get_importance(model['model'], model['feature_cols']))

    explain(
        '- **가상 계측(VM)**: 직접 재지 않고 공정 값만으로 결과를 예측합니다. '
        '그래서 증착 후에 재는 값은 입력에 쓰지 않습니다.\n'
        '- **R²**: 1에 가까울수록 잘 맞힌 것입니다. Train만 높고 나머지가 낮으면 과적합입니다.\n'
        '- **선형과 트리**: 선형 회귀는 직선 관계만 맞힙니다. 특정 구간에서만 나타나는 영향과 '
        '변수끼리 얽힌 영향이 있어서 트리 모델이 더 잘 맞습니다.\n'
        '- **평균 오차**: 예측이 실제와 평균적으로 얼마나 차이 나는지를 원래 단위로 나타냅니다.\n'
        '- **이상치**: 예측과 실제의 차이가 큰 웨이퍼입니다. 입력값만으로 설명되지 않으므로 '
        '설비 점검 후보로 볼 수 있습니다.')

    with st.expander(f'이상치 목록 {len(df_anormal)}장 (전체 {len(df):,}장 중)'):
        st.dataframe(df_anormal, hide_index=True)


# %% 6. 새 웨이퍼 예측

def predict_page(df):
    precursor = st.radio('Precursor', ['SiH4', 'TEOS'], horizontal=True)
    same = df[df['Precursor'] == precursor]   # 같은 가스의 데이터로 범위와 기본값을 정함
    values = {'Precursor': precursor}

    def number(column, name):
        values[name] = column.number_input(
            name, float(same[name].min()), float(same[name].max()),
            float(same[name].median()), key=precursor + name)

    others = ['etch RF reflect power', 'ashing time', 'pre clean chemical flow rate',
              'RF reflect Power Max', 'PRE PC', 'PRE THK AVG',
              'SiO2 Under SiN depo THK', 'SiO2 Under SiN CMP THK']

    st.subheader('증착 레시피')
    columns = st.columns(3)
    for i, name in enumerate(RECIPE):
        number(columns[i % 3], name)

    with st.expander('증착 전 공정과 센서 값'):
        columns = st.columns(3)
        for i, name in enumerate(others):
            number(columns[i % 3], name)

    out = pj.predict_one(df, values)

    st.subheader('예측 결과')
    for column, target in zip(st.columns(2), pj.TARGETS):
        column.metric('예측 ' + NAMES[target], f'{out[target]:,.1f}')
        if out[target + '_y'] == 1:
            column.error('분류 모델 판정: 불량 의심')
        else:
            column.success('분류 모델 판정: 양품')
    st.subheader('레시피를 바꿨을 때 예측 증착량')
    name = st.selectbox('바꿔 볼 변수', RECIPE)
    # 실제로 실험한 설정값에서만 예측 (그 사이는 데이터가 없음)
    rows = [{name: float(v),
             '예측 증착량': pj.predict_one(df, {**values, name: float(v)})['Depo_THK']}
            for v in sorted(same[name].unique())]
    low, up = pj.get_limits(df, 'Depo_THK')
    base = alt.Chart(pd.DataFrame(rows)).encode(
        x=alt.X(f'{name}:Q', scale=alt.Scale(zero=False)),
        y=alt.Y('예측 증착량:Q', title='예측 증착량(Å)', scale=alt.Scale(zero=False)),
        tooltip=[name, alt.Tooltip('예측 증착량:Q', format=',.1f')])
    limits = alt.Chart(pd.DataFrame({'y': [low, up]})).mark_rule(
        color=RED, strokeDash=[5, 4]).encode(y='y:Q')
    st.altair_chart(base.mark_line(color=BLUE)
                    + base.mark_circle(color=BLUE, size=70, opacity=1) + limits)
    st.caption(f'빨간 점선은 양품 기준({low:,.0f} ~ {up:,.0f} Å)입니다.')

    explain(
        '- **증착량**은 회귀 모델, **양품/불량**은 분류 모델이 따로 판정합니다. '
        '기준선 근처에서는 두 결과가 다를 수 있습니다.\n'
        '- 그래프는 위에서 입력한 값에서 고른 변수 하나만 바꿔 예측한 결과입니다.\n'
        '- 레시피 변수만 바꿔 보면 증착 전에 미리 확인하는 용도로 쓸 수 있습니다.')
    st.caption('입력 범위는 학습 데이터의 최소~최대입니다. 데이터에는 레시피를 한 번에 '
               '한 가지만 바꾼 경우만 있어서, 여러 값을 함께 바꾸면 예측이 부정확할 수 있습니다.')


# %% 7. 공정 운영 기여

def report_page(df, models):
    st.subheader('1. 이상 감지(FDC): 불량 웨이퍼 차단')
    rows, notes = [], []
    for target in pj.TARGETS:
        _, cm, _, _ = pj.binary_predict(df, target)
        short = NAMES[target].split('(')[0]
        rows += [[short, '차단한 불량', int(cm[1, 1])], [short, '놓친 불량', int(cm[1, 0])],
                 [short, '잘못 멈춘 양품', int(cm[0, 1])]]
        notes.append(f'- **{short}**: Test {cm.sum():,}장 중 불량 {cm[1].sum()}장에서 {cm[1, 1]}장을 차단하고, '
                     f'양품 {cm[0, 1]}장을 잘못 멈춥니다.')
    result = pd.DataFrame(rows, columns=['항목', '구분', '장수'])
    order = ['차단한 불량', '놓친 불량', '잘못 멈춘 양품']
    base = alt.Chart(result).encode(
        x=alt.X('항목:N', title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset('구분:N', sort=order),
        y=alt.Y('장수:Q', title='웨이퍼 수(장)'))
    bars = base.mark_bar(cornerRadiusEnd=3).encode(
        color=alt.Color('구분:N', sort=order, title=None, scale=alt.Scale(
            domain=order, range=[BLUE, RED, ORANGE])),
        tooltip=['항목', '구분', '장수'])
    st.altair_chart(bars + base.mark_text(dy=-8, color=GRAY).encode(text='장수:Q'))
    st.markdown('\n'.join(notes))
    st.markdown('불량으로 판정되면 인터락 신호를 내서 후속 공정으로 넘어가기 전에 멈추고, '
                '계측으로 확인하는 데 쓸 수 있습니다.')

    st.subheader('2. 가상 계측(VM): 후속 공정에 두께 전달')
    _, df_result, _, _, _ = pj.linear_predict(df, 'Depo_THK', 3)
    is_test = df_result['Is_Test'] == 1
    send = df_result.loc[is_test, ['LOT', 'WF']].copy()
    send['예측 총 두께(Å)'] = df.loc[is_test, 'PRE THK AVG'] + df_result.loc[is_test, 'Predicted']
    send['실제 총 두께(Å)'] = df.loc[is_test, 'POST THK AVG']
    send['차이(Å)'] = send['실제 총 두께(Å)'] - send['예측 총 두께(Å)']
    error = send['차이(Å)'].abs()

    a, b = st.columns(2)
    a.metric('평균 오차', f'{error.mean():.1f} Å')
    b.metric('오차 100 Å 이내', f'{(error <= 100).mean() * 100:.1f}%')
    cdf = pd.DataFrame({'오차': range(0, 201, 5)})
    cdf['비율'] = [(error <= v).mean() * 100 for v in cdf['오차']]
    st.altair_chart(alt.Chart(cdf).mark_line(color=BLUE).encode(
        x=alt.X('오차:Q', title='허용 오차(±Å)'),
        y=alt.Y('비율:Q', title='그 안에 들어온 웨이퍼(%)'),
        tooltip=['오차', alt.Tooltip('비율:Q', format='.1f')]))
    st.caption('Test 웨이퍼에서 예측한 총 두께(PRE THK AVG + 예측 증착량)가 실제와 얼마나 가까운지 나타냅니다.')
    st.markdown('모든 웨이퍼를 직접 재지 않아도 두께를 추정할 수 있어서, 식각 같은 후속 공정에 웨이퍼별 '
                '예상 두께를 넘겨 조건을 맞추는 기초 자료로 쓸 수 있습니다.')
    with st.expander('후속 공정에 넘길 표 보기'):
        st.dataframe(send.round(1), hide_index=True)

    st.subheader('3. 적용할 때의 한계')
    clf = models[('binary', 'Depo_THK')]['table'].iloc[0]
    reg = models[('linear', 'Depo_THK')]['table'].iloc[0]
    st.markdown(
        f"- **새 레시피에는 약합니다.** 증착량 불량 분류 F1은 Test {clf['F1-Score']:.2f}, 처음 보는 LOT "
        f"{clf['LOT F1']:.2f}이고, 증착량 예측 R²는 {reg['R2 Score']:.2f}에서 {reg['LOT R2']:.2f}로 낮아집니다. "
        '새 레시피는 실제 계측을 함께 해야 합니다.\n'
        '- **판정 시점은 증착이 끝난 직후입니다.** RF reflect Power Max처럼 증착이 끝나야 정해지는 값을 '
        '쓰므로, 증착 도중에 멈추는 용도로는 쓸 수 없습니다.\n'
        '- **불량 기준은 임의로 정한 3σ입니다.** 실제 제품 규격을 받으면 라벨을 다시 만들고 학습해야 합니다.')


# %% 메인 화면과 Spyder 실행

def main():
    st.set_page_config(page_title='PECVD 가상 계측과 이상 감지', layout='wide')

    menus = ['1. 전처리와 공정 능력(Cpk)', '2. EDA 분석', '3. 양/불 라벨링',
             '4. 분류 모델 (FDC)', '5. 회귀 모델 (VM)', '6. 새 웨이퍼 예측',
             '7. 공정 운영 기여']
    menu = st.sidebar.radio('PECVD 머신러닝', menus)
    st.header(menu)

    df = get_data()
    if menu == menus[0]:
        prepare_page(df)
    elif menu == menus[1]:
        eda_page(df)
    elif menu == menus[2]:
        label_page(df)
    else:
        models = get_models()
        if menu == menus[3]:
            binary_page(df, models)
        elif menu == menus[4]:
            linear_page(df, models)
        elif menu == menus[5]:
            predict_page(df)
        else:
            report_page(df, models)


if __name__ == '__main__':
    if runtime.exists():
        main()
    else:
        sys.argv = ['streamlit', 'run', os.path.abspath(__file__)]
        sys.exit(stcli.main())
