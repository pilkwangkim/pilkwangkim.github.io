---
title: "S6E5 Driver's High: 경기 상황을 반영한 뒤에도 Driver가 예측에 도움이 될까요?"
date: 2026-05-03 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, playground-series, cross-validation, feature-engineering, formula1, roc-auc]
math: true
pin: false
topic: playground-series
lang: ko
interactive_labs: [predictive]
translation_key: playground-s6e5-driver-features
image:
  path: /assets/img/technical-covers/playground-s6e5-driver-features/cover.webp
  alt: "경기 상황과 Driver별 표본 수를 feature로 썼을 때 tree 모델의 성능을 같은 OOF 조건에서 비교하는 절차"
  hide_caption: true
---

# S6E5 Driver's High: Driver feature의 효과를 분리하는 OOF 실험
{: id="s6e5-drivers-high-driver-피처의-잔여-신호--oof-ladder-검증" }

Kaggle notebook<br>
[S6E5 Driver's High: Driver Feature Engineering](https://www.kaggle.com/code/pilkwang/s6e5-driver-s-high-driver-feature-eng)

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-05-03-s6e5-drivers-high/cover.png" alt="S6E5 Driver's High cover" width="80%">
</p>

**Race state, tyre state, compound, stint를 모두 알고 있을 때 `Driver`까지 알면 다음 lap의 pit stop을 더 잘 예측할 수 있을까요?**

같은 상황에서도 운전자마다 다른 전략을 택한다면 `Driver`가 유용할 수 있습니다. 다만 `Driver`는 범주 수가 많은 high-cardinality categorical feature입니다. 모델이 다른 경기에도 통하는 패턴을 배우지 못한 채 운전자별 기록만 외울 위험이 있습니다. 이를 category memorization이라고 합니다.

그래서 `Driver`를 여러 방식으로 표현하고, 각 표현을 추가했을 때 예측이 얼마나 나아지는지 같은 조건에서 차례로 비교했습니다.

$$
\Delta_{\text{AUC}}(B)
=
\operatorname{AUC}\!\left(\hat p_{\text{base}+B}^{\text{oof}}, y\right)
-
\operatorname{AUC}\!\left(\hat p_{\text{counterfactual}}^{\text{oof}}, y\right)
$$

여기서 $B$는 추가할 feature 묶음입니다. 같은 OOF protocol에서 다른 조건은 그대로 두고, 이 묶음을 넣은 모델과 뺀 모델의 AUC를 비교합니다.

## **1. 모델링 질문**

다음 lap에서 해당 운전자가 pit stop을 할지 예측합니다.

$$
y_i =
\begin{cases}
1, & \text{pit next lap} \\
0, & \text{otherwise}
\end{cases}
$$

모델은 다음 확률을 예측합니다.

$$
\hat p_i = P(y_i = 1 \mid x_i)
$$

평가 지표는 ROC-AUC입니다. Positive와 negative를 무작위로 하나씩 뽑았을 때 positive의 점수가 더 높으면 1점, 동점이면 0.5점, 더 낮으면 0점을 줍니다. 이 점수의 평균이 ROC-AUC입니다.

$$
\operatorname{AUC}
=
P(\hat p^+ > \hat p^-)
+ \frac{1}{2}P(\hat p^+ = \hat p^-)
$$

따라서 Driver 정보를 추가하면 pit stop을 한 사례와 하지 않은 사례의 **상대적 순위**가 더 정확해지는지 확인해야 합니다.

| 층 | 역할 | 통계적 위험 |
|---|---|---|
| **Race-state foundation** | lap, progress, stint, tyre age, degradation | 경기 상황을 충분히 반영하지 못해 underfitting이 생길 수 있습니다. |
| **Compound and tyre-life ratio** | compound별 기대 수명 대비 tyre age | Compound를 ID로만 구분하면 같은 tyre age가 뜻하는 마모 정도의 차이를 놓칠 수 있습니다. |
| **Driver representation** | string structure, frequency, target prior, interaction | high-cardinality leakage 또는 memorization |
| **OOF protocol** | 같은 split에서 한 번에 한 묶음만 변경 | 검증할 행의 target이 encoding에 섞이면 성능이 부풀려짐 |
| **Stack / residual layer** | 더 강한 모델의 예측에 Driver 정보를 추가해 비교 | 모델 계열이나 원본 데이터의 효과를 Driver의 효과로 오인할 위험 |

`Driver`를 통째로 넣지 않고 data leakage 위험이 낮은 표현부터 한 단계씩 추가해 비교합니다.

## **2. Driver Inventory**

먼저 Driver 열에 실제 운전자를 나타내는 몇 가지 코드만 있는지, 아니면 인위적으로 만든 ID가 많이 들어 있는지 확인합니다.

| Dataset | Rows | Unique Drivers | `D...` Code Rate | 3-Letter Rate |
|---|---:|---:|---:|---:|
| Train | 439,140 | 887 | 59.58% | 40.42% |
| Test | 188,165 | 801 | 59.34% | 40.66% |
| Original | 101,371 | 31 | 0.00% | 100.00% |

Train과 test에는 `D###` 형식의 합성 ID가 많지만 원본 데이터는 운전자 이름을 나타내는 3글자 코드를 씁니다. 같은 `Driver` 열이라도 데이터 출처에 따라 의미가 달라지는 셈입니다.

Driver signal은 다음처럼 나눠 볼 수 있습니다.

| Driver Signal | 의미 | Leakage Risk |
|---|---|---|
| **String structure** | `D###`인지 3-letter code인지, numeric ID bin | 낮음 |
| **Original vocabulary flag** | original data에 등장한 Driver인지 | 낮음에서 중간 |
| **Frequency/support** | 같은 Driver나 Race 조건을 관측한 횟수 | 낮음 |
| **Target encoding** | category별 smoothed pit-stop prior | fold-safe가 아니면 높음 |
| **Interaction target encoding** | Driver-Compound, Race-Stint, Compound-Stint prior | variance가 더 큼 |

Support distribution도 함께 봐야 합니다.

| Threshold | Drivers | Covered Rows | Covered Row Rate |
|---|---:|---:|---:|
| `>= 10 rows` | 666 | 438,432 | 99.84% |
| `>= 50 rows` | 535 | 435,485 | 99.17% |
| `>= 100 rows` | 485 | 431,979 | 98.37% |
| `>= 250 rows` | 411 | 419,501 | 95.53% |
| `>= 500 rows` | 337 | 392,580 | 89.40% |

대부분의 행에는 여러 번 관측한 Driver가 등장하므로 등장 빈도를 feature로 쓸 만합니다. 반면 몇 번만 등장하는 Driver도 많아 개별 ID를 그대로 one-hot encoding하면 overfitting이 생기기 쉽습니다.

<details markdown="1">
<summary>코드: 데이터 로딩과 Driver inventory</summary>

```python
train = pd.read_csv(train_path)
test = pd.read_csv(test_path)
submission_template = pd.read_csv(submission_path)
original = pd.read_csv(original_path) if original_path is not None else None

TARGET = resolve_target_column(train, TARGET_CANDIDATES, "train")
SUBMISSION_TARGET = resolve_target_column(submission_template, TARGET_CANDIDATES, "sample_submission")

ID_COL = "id"
base_features = [col for col in test.columns if col != ID_COL]
raw_numeric_cols = [col for col in base_features if pd.api.types.is_numeric_dtype(train[col])]
raw_categorical_cols = [col for col in base_features if col not in raw_numeric_cols]
original_driver_set = set(original["Driver"].astype(str)) if original is not None and "Driver" in original else set()

driver_inventory = pd.DataFrame({
    "Dataset": ["Train", "Test", "Original" if original is not None else "Original missing"],
    "Rows": [len(train), len(test), len(original) if original is not None else 0],
    "Unique_Drivers": [
        train["Driver"].nunique(),
        test["Driver"].nunique(),
        original["Driver"].nunique() if original is not None else 0,
    ],
    "D_Code_Rate": [
        train["Driver"].astype(str).str.match(r"^D\d+$").mean(),
        test["Driver"].astype(str).str.match(r"^D\d+$").mean(),
        original["Driver"].astype(str).str.match(r"^D\d+$").mean() if original is not None else np.nan,
    ],
    "Three_Letter_Rate": [
        train["Driver"].astype(str).str.match(r"^[A-Z]{3}$").mean(),
        test["Driver"].astype(str).str.match(r"^[A-Z]{3}$").mean(),
        original["Driver"].astype(str).str.match(r"^[A-Z]{3}$").mean() if original is not None else np.nan,
    ],
})
```

</details>

## **3. Race-State Foundation**

Driver의 효과를 따로 측정하려면 먼저 Driver를 제외한 baseline에서 경기 상황을 충분히 반영해야 합니다. 그렇지 않으면 경기 상황에 따른 변화를 운전자 간 차이로 해석할 수 있습니다.

먼저 race length를 추정합니다.

$$
\widehat L_i =
\frac{\text{LapNumber}_i}{\text{RaceProgress}_i}
$$

남은 race state와 tyre life scale은 다음처럼 만듭니다.

$$
R_i = 1 - \text{RaceProgress}_i,
\qquad
\text{NormalizedTyreLife}_i =
\frac{\text{TyreLife}_i}{\widehat L_i}
$$

사용한 lap 수를 compound별로 정해 둔 수명 $L_c$로 나누면 단위가 없는 비율이 됩니다. SOFT, MEDIUM, HARD, INTERMEDIATE, WET 순으로 25, 35, 45, 30, 40 lap을 가정했습니다.

$$
u_i =
\frac{\text{TyreLife}_i}{L_{\text{Compound}_i}}
$$

6절 Driver ladder의 baseline에는 race/tyre algebra, compound structure, nonlinear interactions만 들어갑니다. 아래 pit window와 degradation per lap, stop urgency는 별도 실험 S00~S02에서 사용했습니다. `StopUrgency`는 사용한 수명 비율에 경기 진행률과 stint 계수를 곱한 feature입니다. 경기 막판에 값이 커져도 pit stop이 실제로 유리해진다는 뜻은 아닙니다.

Pit window indicator는 다음과 같습니다.

$$
\mathbb{1}\!\left(u_i \ge w_{\text{Compound}_i}\right)
$$

이렇게 하면 모든 `TyreLife` 값을 같은 scale로 보지 않고, compound별 기대 수명에 맞춰 비교할 수 있습니다.

| Feature Block | 주요 변수 | 해석 |
|---|---|---|
| **Race/tyre algebra** | estimated race laps, laps remaining, normalized tyre life | race phase와 tyre age scale |
| **Compound structure** | hardness, dry/wet-like flags, tyre-life × hardness | compound별 wear pressure |
| **Public domain features** | pit window, degradation per lap, stop urgency | F1 strategy pressure |
| **Nonlinear interactions** | tyre life × progress, tyre life × stint, degradation × age | threshold-like pit behavior |

<details markdown="1">
<summary>코드: race-state와 compound feature block</summary>

```python
COMPOUND_EXPECTED_LIFE = {
    "SOFT": 25.0,
    "MEDIUM": 35.0,
    "HARD": 45.0,
    "INTERMEDIATE": 30.0,
    "WET": 40.0,
}

COMPOUND_WINDOW_START = {
    "SOFT": 0.64,
    "MEDIUM": 0.68,
    "HARD": 0.72,
    "INTERMEDIATE": 0.62,
    "WET": 0.60,
}

def add_race_tyre_algebra(df):
    out = df.copy()
    estimated_laps = _safe_divide(
        out["LapNumber"].astype(float),
        out["RaceProgress"].astype(float),
    ).replace([np.inf, -np.inf], np.nan)

    out["EstimatedRaceLaps"] = estimated_laps.clip(lower=1, upper=120)
    out["LapsRemainingEstimate"] = (out["EstimatedRaceLaps"] - out["LapNumber"]).clip(lower=-10, upper=120)
    out["RemainingRaceProgress"] = (1.0 - out["RaceProgress"].astype(float)).clip(-0.1, 1.1)
    out["TyreLifeToLapNumber"] = _safe_divide(out["TyreLife"].astype(float), out["LapNumber"].astype(float))
    out["TyreLifeToRaceProgress"] = _safe_divide(out["TyreLife"].astype(float), out["RaceProgress"].astype(float))
    out["NormalizedTyreLifeEstimate"] = _safe_divide(out["TyreLife"].astype(float), out["EstimatedRaceLaps"].astype(float))
    return out

def add_public_domain_features(df):
    out = df.copy()
    expected_life = out["Compound"].astype(str).map(COMPOUND_EXPECTED_LIFE).fillna(35.0)
    window_start = out["Compound"].astype(str).map(COMPOUND_WINDOW_START).fillna(0.68)

    tyre_life = out["TyreLife"].astype(float)
    race_progress = out["RaceProgress"].astype(float).clip(0, 1.05)
    lap_delta = out["LapTime_Delta"].astype(float)
    cum_deg = out["Cumulative_Degradation"].astype(float)

    out["TyreLifePct"] = _safe_divide(tyre_life, expected_life).clip(0, 3)
    out["PitWindowStartPct"] = window_start
    out["InCompoundPitWindow"] = (out["TyreLifePct"] >= window_start).astype(int)
    out["WindowOvershootPct"] = (out["TyreLifePct"] - window_start).clip(lower=0, upper=2)
    out["DegPerLap"] = _safe_divide(cum_deg, tyre_life + 1.0)
    out["PositiveLapTimeDelta"] = lap_delta.clip(lower=0)
    out["AgeXDelta"] = tyre_life * out["PositiveLapTimeDelta"]
    out["StopUrgency"] = out["TyreLifePct"] * race_progress * (1.0 + 0.20 * out["Stint"].astype(float).clip(1, 4))
    return out
```

</details>

## **4. Driver Representation**

Driver ladder에서는 문자열만으로 만들 수 있는 feature부터 시작해 target 정보가 필요하고 data leakage에 더 주의해야 하는 encoding까지 차례로 비교합니다.

### **4.1 String Structure**

먼저 ID 문자열의 형식만 구분합니다.

$$
\text{Driver} \mapsto
\left[
\mathbb{1}_{D\text{-code}},
\mathbb{1}_{3\text{-letter}},
\text{DriverNum},
\text{DriverNumBin},
\mathbb{1}_{\text{missing num}}
\right]
$$

이렇게 하면 driver마다 dummy variable을 따로 만들지 않아도 합성 ID와 원본 운전자 코드의 형식 차이를 반영할 수 있습니다.

### **4.2 Frequency Encoding**

Category key $c$에 대해 frequency encoding은 다음 값을 추가합니다.

$$
n(c) = \sum_i \mathbb{1}(x_i = c),
\qquad
f(c) = \log(1+n(c))
$$

Rare driver flag도 둡니다.

$$
\mathbb{1}\{n(\text{Driver}) < 50\}
$$

이 값은 누가 더 뛰어난 운전자인지 알려 주지 않습니다. 해당 Driver에 대한 추정이 얼마나 많은 관측에 근거하는지 나타냅니다.

### **4.3 Context Normalization**

Race-relative z-score는 같은 조건에서 관측한 값들과 비교해 해당 행이 평균에서 얼마나 떨어져 있는지 나타냅니다.

$$
z_{i,g,v}
=
\frac{x_{i,v} - \mu_{g(i),v}}{\sigma_{g(i),v} + \epsilon}
$$

여기서 $g(i)$는 `Race`, `Race_Compound`, `Race_Lap`, `Compound` 등으로 정할 수 있습니다. 같은 tyre age라도 어떤 경기나 lap에서는 흔한 값이고, 다른 경기에서는 곧 pit stop을 해야 할 만큼 큰 값일 수 있습니다.

### **4.4 Target Encoding**

Category $c$에 대한 smoothed target prior는 다음과 같습니다.

$$
\operatorname{TE}(c)
=
\frac{\sum_{i:g_i=c} w_i y_i + \alpha \bar y}
{\sum_{i:g_i=c} w_i + \alpha}
$$

Smoothing parameter $\alpha$가 클수록 전체 평균을 더 많이 반영합니다. `Driver_Compound`처럼 관측이 드문 조합에서는 큰 $\alpha$를 쓰면 소수의 표본에 따라 추정치가 크게 흔들리는 현상을 줄일 수 있습니다.

예를 들어 모든 행의 가중치가 1이고 smoothing에 80을 쓴다고 합시다. 표본이 20개인 조합에서는 해당 조합의 평균이 20 / (20 + 80) = 20%만 반영됩니다. 320개라면 그 비중은 320 / (320 + 80) = 80%로 올라갑니다.

<details markdown="1">
<summary>코드: Driver structure, count map, target encoding</summary>

```python
def add_driver_structure(df):
    out = df.copy()
    driver = out["Driver"].astype(str)
    extracted = driver.str.extract(r"^D(\d+)$", expand=False)
    out["Driver_is_D_code"] = driver.str.match(r"^D\d+$").astype(int)
    out["Driver_is_3letter"] = driver.str.match(r"^[A-Z]{3}$").astype(int)
    out["Driver_num"] = pd.to_numeric(extracted, errors="coerce").fillna(-1)
    out["Driver_num_missing"] = (out["Driver_num"] < 0).astype(int)
    bins = [-2, -0.5, 99, 199, 399, 699, 9999]
    out["Driver_num_bin"] = pd.cut(out["Driver_num"], bins=bins, labels=False, include_lowest=True).astype(float)
    return out

def fit_count_maps(fit_df, columns, weight=None):
    w = np.ones(len(fit_df), dtype=float) if weight is None else np.asarray(weight, dtype=float)
    maps = {}
    for col in columns:
        tmp = pd.DataFrame({col: fit_df[col].astype(str), "__w": w})
        maps[col] = tmp.groupby(col, observed=True)["__w"].sum()
    return maps

def apply_count_maps(df, count_maps):
    out = df.copy()
    for col, counts in count_maps.items():
        mapped = out[col].astype(str).map(counts).fillna(0).astype(float)
        out[f"{col}_count"] = mapped
        out[f"{col}_freq_log1p"] = np.log1p(mapped)
        if col == "Driver":
            out["Driver_is_rare_50"] = (mapped < 50).astype(int)
    return out

def fit_target_maps(fit_df, columns, target, weight=None, alpha=80):
    y = fit_df[target].astype(float).to_numpy()
    w = np.ones(len(fit_df), dtype=float) if weight is None else np.asarray(weight, dtype=float)
    prior = np.average(y, weights=w)
    maps = {}
    tmp = fit_df.copy()
    tmp["__y"] = y
    tmp["__w"] = w
    tmp["__yw"] = y * w
    for col in columns:
        grouped = tmp.groupby(col, observed=True).agg(
            weight_sum=("__w", "sum"),
            target_sum=("__yw", "sum"),
        )
        maps[col] = ((grouped["target_sum"] + alpha * prior) / (grouped["weight_sum"] + alpha)).to_dict()
    return maps, prior
```

</details>

{% include interactive/article-lab.html id="predictive-target-encoding" %}

## **5. Fold-Safe Validation**

학습 데이터에서 값을 추정하는 모든 변환은 fold마다 따로 학습해야 합니다.

Fold $k$에서 학습에 쓸 행과 검증할 행을 구분합니다.

$$
\mathcal{D}_{-k} = \text{training rows outside fold } k,
\qquad
\mathcal{D}_{k} = \text{validation rows inside fold } k
$$

Fitted encoder $T_k$는 반드시 다음 조건을 만족해야 합니다.

$$
T_k = \operatorname{fit}(\mathcal{D}_{-k}),
\qquad
X_k^{\text{valid}} = T_k(\mathcal{D}_k)
$$

Validation fold를 통째로 뺐으니 검증할 행의 정답은 집계에 들어가지 않습니다. 하지만 모델을 학습시킬 행은 어떨까요? 학습 데이터에 딱 한 번 등장하는 Driver가 있다면 그 운전자의 pit stop 비율은 그 행의 정답과 같습니다. 앞에서 쓴 smoothing으로 가중치를 줄여도 그 행의 정답이 여전히 비율에 영향을 줍니다.

새 경주를 예측할 때는 그 경주의 결과를 모릅니다. 학습할 때도 같은 조건을 만들기 위해 학습 데이터를 다시 여러 fold로 나누고, 각 행이 속한 fold를 뺀 나머지로 그 운전자의 비율을 계산합니다. 이렇게 얻는 값이 inner OOF encoding입니다.

$$
\hat z_i =
\operatorname{TE}_{-h(i)}(x_i)
$$

여기서 $h(i)$는 행 $i$가 속한 inner fold입니다.

<details markdown="1">
<summary>코드: fold-safe feature fitting과 OOF runner</summary>

```python
def fit_fold_features(fit_df, valid_df, test_df, blocks, target, fit_weight=None):
    fit_x = prepare_static_features(fit_df, blocks)
    valid_x = prepare_static_features(valid_df, blocks)
    test_x = prepare_static_features(test_df, blocks)

    if "frequency_encoding" in blocks:
        count_maps = fit_count_maps(fit_x, FREQUENCY_COLUMNS, weight=fit_weight)
        fit_x = apply_count_maps(fit_x, count_maps)
        valid_x = apply_count_maps(valid_x, count_maps)
        test_x = apply_count_maps(test_x, count_maps)

    if "context_normalization" in blocks:
        value_cols = sorted({value for values in CONTEXT_GROUP_SPECS.values() for value in values})
        global_stats = fit_global_stats(fit_x, value_cols, weight=fit_weight)
        group_stats = fit_group_stats(fit_x, CONTEXT_GROUP_SPECS, weight=fit_weight)
        fit_x = apply_group_stats(fit_x, group_stats, global_stats)
        valid_x = apply_group_stats(valid_x, group_stats, global_stats)
        test_x = apply_group_stats(test_x, group_stats, global_stats)

    if "oof_target_encoding" in blocks:
        fit_x = add_inner_oof_target_encoding(
            fit_x,
            target=target,
            columns=TARGET_ENCODING_COLUMNS,
            sample_weight=fit_weight,
            alpha=80,
            n_splits=INNER_TE_SPLITS,
            suffix="te",
        )
        maps, prior = fit_target_maps(fit_x, TARGET_ENCODING_COLUMNS, target, fit_weight, alpha=80)
        valid_x = apply_target_maps(valid_x, maps, prior, suffix="te")
        test_x = apply_target_maps(test_x, maps, prior, suffix="te")

    return fit_x, valid_x, test_x
```

</details>

## **6. Driver Ladder Results**

Driver ladder는 세 갈래로 나뉩니다.

| Branch | 질문 | Counterfactual |
|---|---|---|
| **Raw identity ladder** | Driver one-hot이 직접 도움이 되나요? | Driver 없는 race-state foundation |
| **Compressed ladder** | raw OHE 없이도 Driver 정보를 활용할 수 있나요? | 같은 foundation에 Driver 표현을 하나씩 추가 |
| **Interaction branch** | Driver/compound/stint prior가 안정적인가요? | B04 target-encoding parent |

### **6.1 Raw Driver OHE**

| Experiment | Added Block | OOF AUC | Delta vs No Driver |
|---|---|---:|---:|
| `A00_no_driver` | Race-state foundation without raw Driver ID | 0.946243 | 0.000000 |
| `A01_driver_ohe` | Add raw Driver one-hot identity | 0.945964 | -0.000279 |

이번 CV에서는 Driver ID를 그대로 넣어도 AUC가 오르지 않았습니다. 범주가 많은 ID를 그대로 쓰면 모델이 개별 기록을 외우거나 예측의 분산이 커질 수 있습니다.

### **6.2 Compressed Driver Signal**

| Experiment | Added Block | OOF AUC | Delta vs No Driver | CV Read |
|---|---|---:|---:|---|
| `B00_no_driver` | Race-state foundation | 0.946243 | 0.000000 | baseline |
| `B01_driver_string` | Driver string structure | 0.946691 | +0.000448 | improves |
| `B02_original_vocab` | original-driver vocabulary flag | 0.946586 | +0.000343 | below previous |
| `B03_driver_frequency` | Driver/Race frequency features | **0.946818** | **+0.000575** | best compressed step |
| `B04_driver_te` | inner-OOF Driver/Race target encoding | 0.946670 | +0.000427 | below previous |

B01~B04에서는 앞 단계의 feature를 유지합니다. B00부터 B03까지 AUC 변화량은 문자열 구조 +0.000448, 원본 어휘 flag −0.000105, Driver/Race 빈도 +0.000232였습니다.

저장한 실험 결과에서 AUC가 가장 높았던 Driver 표현은 다음과 같습니다.

$$
\texttt{B03\_driver\_frequency}
$$

개선 폭은 작습니다.

$$
\Delta_{\text{AUC}}
=
0.946818 - 0.946243
=
0.000575
$$

Paired bootstrap으로 두 모델을 비교할 때는 같은 행을 뽑아 양쪽의 AUC를 다시 계산했습니다.

| Comparison | Mean Delta | P05 | Median | P95 | Probability Positive |
|---|---:|---:|---:|---:|---:|
| `B03_driver_frequency - B00` | 0.000573 | 0.000384 | 0.000572 | 0.000764 | 1.000 |

표의 마지막 열은 재표집한 데이터에서 AUC 차이가 양수였던 비율입니다. 두 OOF 예측을 고정하고 행만 다시 뽑았으므로 fold나 seed를 바꿔 재학습할 때의 변동은 담지 못합니다. 새 경기를 수집했을 때도 항상 이긴다는 뜻은 아닙니다.

### **6.3 Interaction Target Encoding**

Interaction TE를 추가해도 비교 기준인 `B04_driver_te`보다 AUC가 높아지지 않았습니다.

| Experiment | Parent | Delta vs Parent | Decision |
|---|---|---:|---|
| `B05_driver_compound_te` | `B04_driver_te` | -0.000261 | reject |
| `B06_race_compound_te` | `B04_driver_te` | -0.000076 | reject |
| `B07_race_stint_te` | `B04_driver_te` | -0.000143 | reject |
| `B08_compound_stint_te` | `B04_driver_te` | -0.000125 | reject |

여러 범주를 조합하면 그 조합에 해당하는 행 수가 빠르게 줄어듭니다. 조건을 세분한 이득보다 추정치의 분산이 커지는 영향이 더 컸습니다.

## **7. Score-Oriented Candidate Stack**

다음으로 공개 stack에서 사용한 전처리를 적용하면 누적 구성 B03보다 성능이 더 좋아지는지 확인했습니다.

| Candidate | Feature Count | OOF AUC | Delta vs Current Best |
|---|---:|---:|---:|
| `S05_stack_core_preprocessing` | 35 | 0.944899 | -0.0019 |
| `S06_stack_domain_preprocessing` | 111 | 0.946050 | -0.0008 |

이번 local LGBM 실험에서 domain matrix는 core matrix보다 나았지만 `B03_driver_frequency`를 넘지는 못했습니다. Sequence와 group feature의 효과는 XGB, CatBoost, LGBM을 결합한 더 큰 stack에서 달라질 수 있습니다.

Score gap을 보면 Driver의 위치가 더 명확해집니다.

| Model or Stack | Reference OOF AUC | Gap vs `B03_driver_frequency` | 해석 |
|---|---:|---:|---|
| `B03_driver_frequency` | 0.946818 | 0.000000 | current local best |
| Domain LGBM public reference | 0.948120 | +0.001302 | small improvement |
| RealMLP public reference | 0.949510 | +0.002692 | small improvement |
| XGB baseline + original | 0.958160 | +0.011342 | leaderboard-scale gap |
| XGB Optuna + original | 0.959940 | +0.013122 | leaderboard-scale gap |
| XGB + CatBoost ensemble | 0.960760 | +0.013942 | leaderboard-scale gap |

Driver 정보만 추가했을 때보다 모델 계열, 원본 데이터 활용 방식, ensemble 구성을 바꿨을 때 점수 차이가 더 컸습니다.

## **8. Driver As A Residual Correction**

모델의 예측이 나온 뒤에도 Driver 정보를 활용할 수 있을까요?

> 기본 모델에서 Driver의 영향이 작더라도 운전자별로 반복되는 예측 오차를 보정하는 데는 유용할 수 있습니다.

기본 모델의 예측 확률 $\hat p_i$를 다음과 같이 logit으로 바꾼 뒤 오차를 보정합니다.

$$
\operatorname{logit}(\hat p_i)
=
\log \frac{\hat p_i}{1-\hat p_i}
$$

Driver group $g$마다 smoothed observed rate와 smoothed predicted rate를 비교합니다.

$$
\tilde y_g =
\frac{\sum_{i:g_i=g} y_i + \alpha \bar y}{n_g+\alpha},
\qquad
\tilde p_g =
\frac{\sum_{i:g_i=g} \hat p_i + \alpha \bar p}{n_g+\alpha}
$$

Group residual은 다음과 같습니다.

$$
\delta_g =
\operatorname{logit}(\tilde y_g)
-
\operatorname{logit}(\tilde p_g)
$$

보정한 logit을 다시 확률로 변환합니다.

$$
\hat p'_i
=
\sigma\!\left(
\operatorname{logit}(\hat p_i)
+
\lambda
\sum_{g \in G_i} w_g\delta_g
\right)
$$

$\lambda$는 OOF AUC로 선택합니다.

저장해 둔 local 실험에서 residual 보정의 효과는 다음과 같았습니다.

| Experiment | Groups | Lambda | OOF AUC | Delta vs Base | Decision |
|---|---|---:|---:|---:|---|
| `R00_base_selected_stack` | none | 0.00 | 0.946818 | 0.000000 | base |
| `R01_driver_logit_bias` | Driver | -0.25 | 0.946820 | +0.000002 | watchlist |
| `R02_driver_phase_logit_bias` | Driver + Driver_Phase | -0.25 | 0.946820 | +0.000002 | watchlist |
| `R05_driver_strategy_logit_bias` | Driver + phase + compound + stint | -0.10 | 0.946819 | +0.000001 | watchlist |

Promotion threshold는 다음과 같습니다.

$$
\Delta_{\text{AUC}} \ge 0.0003
$$

세 조합에서 선택한 $\lambda$는 모두 음수였습니다. 실제 비율보다 낮게 예측한 그룹의 값을 더 낮추므로, 그룹별 편향을 줄인다는 가설과 방향이 반대입니다. 후보에 0도 넣고 같은 OOF에서 가장 높은 AUC를 골랐으므로 작은 양의 차이는 그 자체로 개선의 근거가 되기 어렵습니다.

Local 실험의 개선 폭은 이 기준에 크게 못 미쳤습니다. 후속 실험 후보로만 남기고 최종 예측에는 반영하지 않았습니다.

## **9. Heavy-Stack Overlay**

마지막 단계에서는 더 강한 OOF/test artifact 위에 Driver residual을 얹어 봅니다. 여기서 질문은 바뀝니다.

```text
Driver signal이 lightweight ladder에서는 살아남았지만,
heavy stack 위에서도 독립적인 correction으로 남는가?
```

Stack search는 probability blend와 rank blend를 모두 봅니다.

$$
\hat p^{\text{prob}}_i
=
\sum_{m=1}^{M} w_m \hat p_{im},
\qquad
w_m \ge 0,\quad \sum_m w_m = 1
$$

Rank blend는 다음입니다.

$$
\hat r_i
=
\sum_{m=1}^{M} w_m
\operatorname{rank}_{01}(\hat p_{im})
$$

발견된 base model들의 OOF score는 다음과 같습니다.

| Model | OOF AUC |
|---|---:|
| `realmlp_full_fullrows_5fold` | 0.952177 |
| `lgb_domain_w07_full_fullrows_10fold` | 0.950665 |
| `xgb_core_w1_full_fullrows_10fold` | 0.950331 |
| `cat_core_w1_full_fullrows_10fold` | 0.949682 |
| `xgb_public_te_w1_full_fullrows_10fold` | 0.949381 |

선택된 heavy-stack artifact는 다음 수준에 도달했습니다.

$$
\operatorname{AUC}_{\text{heavy stack}}
\approx
0.953404
$$

Driver residual overlay를 적용한 뒤의 AUC는 다음과 같습니다.

$$
0.953409
$$

채택 기준을 넘지 못해 residual 보정은 적용하지 않았습니다. 별도로 B03과 heavy-stack artifact의 가중치를 OOF에서 탐색하고 동일 비중의 rank, 확률 평균과 비교한 결과, 최종 blend에는 artifact만 남았습니다.

| Model | Blend Weight |
|---|---:|
| `B03_driver_frequency` | 0.000 |
| `H00_heavy_stack_artifact` | 1.000 |

압축한 Driver 표현은 local 모델에는 도움이 됐습니다. 하지만 모든 행의 예측을 갖춘 더 강한 stack에 Driver별 residual 보정을 더했을 때는 독립적인 이득이 충분하지 않았습니다.

## **10. Final Submission Logic**

최종 제출 파일에는 확률을 저장합니다. 행 수와 ID 순서가 제출 양식과 일치하는지, 확률이 범위 안에 있는지, 결측값이 없는지 확인합니다.

$$
0 \le \hat p_i \le 1
$$

저장된 제출 요약은 다음과 같습니다.

| Rows | Mean Prediction | Min Prediction | Max Prediction | Filename |
|---:|---:|---:|---:|---|
| 188,165 | 0.1982 | 0.0001 | 0.9954 | `submission.csv` |

<details markdown="1">
<summary>코드: final submission check</summary>

```python
submission = submission_template.copy()
submission[SUBMISSION_TARGET] = np.clip(blend_test, 0, 1)

assert submission.shape[0] == test.shape[0]
assert submission[ID_COL].equals(test[ID_COL])
assert submission[SUBMISSION_TARGET].between(0, 1).all()
assert submission[SUBMISSION_TARGET].isna().sum() == 0

submission.to_csv(SUBMISSION_FILENAME, index=False)

submission_summary = pd.DataFrame({
    "Rows": [len(submission)],
    "Mean_Prediction": [submission[SUBMISSION_TARGET].mean()],
    "Min_Prediction": [submission[SUBMISSION_TARGET].min()],
    "Max_Prediction": [submission[SUBMISSION_TARGET].max()],
    "Filename": [SUBMISSION_FILENAME],
})
```

</details>

## **11. 결론**

Driver 정보를 어떻게 표현하고 어느 모델에 추가했는지에 따라 결과가 달랐습니다.

| Claim | Evidence | Decision |
|---|---|---|
| Driver ID를 one-hot으로 넣으면 성능이 낮아졌습니다. | `A01 - A00 = -0.000279` AUC | 이번 CV에서 제외 |
| 압축한 Driver 표현을 추가하면 성능이 올랐습니다. | `B03 - B00 = +0.000575` AUC | 로컬 모델에 유지 |
| Target encoding을 추가해도 개선되지 않았습니다. | `B04`가 `B03`보다 낮음 | 추가하지 않음 |
| Interaction TE의 추정치는 분산이 커질 수 있습니다. | 모든 interaction의 AUC가 기존 모델보다 낮음 | 추가하지 않음 |
| 공개 stack의 feature를 로컬 LGBM에 추가해도 이득이 없었습니다. | LGBM 후보의 AUC가 `B03`보다 낮음 | 더 큰 stack에서 유지 |
| Driver residual의 개선 폭이 채택 기준에 미치지 못했습니다. | AUC 개선 폭이 $10^{-6}$의 몇 배 수준 | 후속 실험에서 재검토 |
| 최종 blend에는 heavy-stack artifact만 남았습니다. | artifact stack 가중치 1.0 | 제출 예측에 사용 |

### **11.1 통계적 의미**

이 결과로 운전자의 실력과 pit 전략 사이의 인과관계를 판단할 수는 없습니다.

관측한 차이는 모델의 예측 성능에 관한 것입니다.

> 경기 상황, tyre 상태, compound, stint, 성능 저하를 이미 반영한 뒤에도 문자열 구조, 원본 어휘 flag, Driver/Race 빈도를 차례로 추가하자 OOF에서 예측 순위가 조금 더 정확해졌습니다.

관련 marginal effect는 다음과 같습니다.

$$
\Delta_{\text{compressed Driver}}
=
\operatorname{AUC}(\text{race-state} + \text{string} + \text{vocab} + \text{frequency})
-
\operatorname{AUC}(\text{race-state only})
$$

저장해 둔 두 실험의 AUC 차이를 계산하면 다음과 같습니다.

$$
\Delta_{\text{compressed Driver}}
=
0.946818 - 0.946243
=
0.000575
$$

이 차이는 다음과 같이 해석할 수 있습니다.

> **Driver 표현 세 묶음을 누적하자 OOF AUC가 0.000575 올랐습니다. 첫 단계에서 문자열 구조를 추가한 효과가 0.000448로 가장 컸습니다.**

Driver ID 자체를 one-hot encoding했을 때는 오히려 AUC가 낮아졌습니다.

$$
\Delta_{\text{raw Driver OHE}}
=
0.945964 - 0.946243
=
-0.000279
$$

범주가 많은 ID는 모델이 불안정한 차이를 외우거나 예측의 분산을 키울 수 있습니다. 이번 CV에서는 코드 형태와 D 번호 등을 포함한 문자열 구조의 기여가 가장 컸습니다. 빈도 자체의 효과를 분리하려면 foundation에 `frequency_encoding`만 더해 비교해야 합니다.

같은 Driver가 여러 번 등장하면 그 범주의 평균을 추정할 자료가 많아집니다. 하지만 등장 횟수에는 데이터를 생성할 때의 조건도 반영되므로, 이 값만으로 운전 실력을 판단할 수는 없습니다.

더 강한 stack의 예측을 기준으로 삼으면 Driver별 residual 보정의 개선 폭은 채택 기준에 미치지 못합니다.

$$
\operatorname{AUC}_{\text{corrected}}
-
\operatorname{AUC}_{\text{base}}
<
0.0003
$$

Driver의 신호가 이미 stack에 반영됐거나, stack이 놓친 부분만 따로 보정하기에는 그 신호가 너무 약했을 수 있습니다.

따라서 Driver는 **예측을 조금 보완하는 feature**로 쓰는 편이 타당합니다.

각 단계에서 무엇을 확인했는지 정리하면 다음과 같습니다.

| 단계 | 확인할 내용 |
|---|---|
| Driver ID와 압축한 feature | 개별 ID와 관측 빈도 중 어느 쪽이 유용한가 |
| Fold 안에서 추정한 Driver prior | 검증 행의 target을 쓰지 않아도 효과가 남는가 |
| Residual 보정과 전체 stack 비교 | 다른 모델이 놓친 차이를 추가로 설명하는가 |
{: .article-example-table }

Driver의 효과를 판단하려면 매번 비교 대상을 명확히 정해야 합니다.

$$
\operatorname{AUC}_{\text{candidate}}
-
\operatorname{AUC}_{\text{matching counterfactual}}
> 0
$$

Residual overlay는 더 강한 기준을 통과해야 합니다.

$$
\operatorname{AUC}_{\text{corrected}}
-
\operatorname{AUC}_{\text{base}}
\ge
0.0003
$$

**최종 판단**

> **압축한 Driver 표현에는 작지만 측정할 수 있는 신호가 남았습니다. 더 강한 stack에 Driver별 residual 보정을 추가한 결과는 채택 기준을 넘지 못했습니다.**
