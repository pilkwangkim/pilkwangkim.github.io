---
title: "Orbit Wars: 도착 시점을 기준으로 설계한 물리 모델과 전략"
date: 2026-04-26 19:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, orbit-wars, game-ai, reinforcement-learning, simulation]
math: true
pin: false
topic: orbit-wars
lang: ko
translation_key: orbit-wars-structured-baseline
image:
  path: /assets/img/technical-covers/orbit-wars-structured-baseline/cover.webp
  alt: "태양을 피하면서 움직이는 행성의 예상 위치를 향해 함대를 보내는 경로와 발사 확정 후 도착 기록을 갱신하는 과정"
  hide_caption: true
interactive_labs: [games]
---

# Orbit Wars: 도착 시점을 기준으로 설계한 물리 모델과 전략
{: id="orbit-wars-도착-시점을-기준으로--물리월드전략-분리-설계" }

대회<br>
[Orbit Wars](https://www.kaggle.com/competitions/orbit-wars)

Kaggle notebook<br>
[Orbit Wars: Structured Baseline](https://www.kaggle.com/code/pilkwang/orbit-wars-structured-baseline)

관련 benchmark notebook<br>
[Benchmark: How Strong Is Your Orbit Wars Agent?](https://www.kaggle.com/code/pilkwang/benchmark-how-strong-is-your-orbit-wars-agent)

Kaggle의 **Orbit Wars**는 2026년 4월 16일(UTC)에 시작한 Featured competition입니다. 연속 공간에서 함대를 움직이는 전략 게임으로, 매 순간 관측한 정보로 다음 행동을 정해야 합니다.

이번 턴에 함대를 보낸다고 해도 목적지에 도착할 때까지는 시간이 걸립니다. 그동안 행성에서는 함선이 더 생산되고 행성 자체가 회전하기도 합니다. 다른 함대가 먼저 도착하거나 여러 플레이어의 함대가 같은 턴에 맞부딪칠 수도 있지요. 이렇게 행동의 결과가 뒤늦게 나타나는 상황을 **online multi-agent control** 문제로 볼 수 있습니다.

Reinforcement learning의 표기법으로 정책과 상태 변화, 누적 보상을 나타내면 다음과 같습니다.

$$
\pi(a_t \mid s_t), \quad
s_{t+1} \sim P(s_{t+1}\mid s_t,a_t), \quad
G_t = \sum_{k \ge 0}\gamma^k r_{t+k}
$$

정책을 학습시키기 전에 simulator의 규칙에 따라 어떤 행동이 가능한지부터 판단해야 합니다.

> 합법적인 직선 경로를 찾고, 실제 도착 시점의 목표 상태를 예측한 뒤, 앞서 확정한 발사 계획까지 반영했을 때 여전히 의미가 있는 경우에만 함선을 보냅니다.

**물리 모델**은 태양을 피하는 직선 경로와 예상 도착 턴을 구합니다. 도중에 다른 행성과 충돌할 가능성은 별도로 확인해야 합니다. **World model**은 그때의 행성 상태를 예측합니다. **전략 모듈**은 그 예측을 바탕으로 임무를 정합니다.

| 핵심 원칙 | 의미 |
|---|---|
| 경로부터 확인합니다. | 실제로 이동할 수 있는 경로만 평가합니다. |
| 목표 상태는 도착 시점을 기준으로 계산합니다. | ETA에 맞춰 소유자와 주둔 병력을 예측합니다. |
| 임무마다 성공 조건이 다릅니다. | 행성을 점령하는 데 필요한 함선 수와 점령 후에 지키는 데 필요한 함선 수를 구분합니다. |
| 발사를 확정하면 도착 일정을 갱신합니다. | 다음 임무를 검토할 때는 이미 보낸 함대도 계산에 넣습니다. |

## **1. 한 턴의 agent 루프**
{: id="1-한-턴의-에이전트-루프" }

한 턴에서 관측값은 대략 다음과 같이 볼 수 있습니다.

$$
O_t =
\left(
player,\ planets_t,\ fleets_t,\ \omega,\ initial\_planets,\ comets_t
\right)
$$

출력은 발사 명령의 목록입니다.

$$
A_t =
\left[
(source_j,\ \theta_j,\ n_j)
\right]_{j=1}^{k_t}
$$

각 원소의 의미는 다음과 같습니다.

| 기호 | 의미 |
|---|---|
| `source_j` | 출발 행성 id |
| `theta_j` | 발사 각도 |
| `n_j` | 보낼 함선 수 |

같은 상태에서 항상 같은 행동을 고르는 deterministic policy를 식으로 나타내면 다음과 같습니다.

$$
\pi : O_t \mapsto A_t
$$

어느 행성을 목표로 고르든 **발사를 확정하기 전에 어떤 검사를 거치는지**가 중요합니다.

| 객체 / 신호 | 모델에서의 역할 | 무시했을 때 생기는 문제 |
|---|---|---|
| 행성 상태 | 출발지 병력, 목표 가치, 생산량 예측 | 무리한 확장 또는 방어 붕괴 |
| 함대 상태 | 미래 도착 기록 | 낡은 소유권 추정 |
| 태양 | 직선 경로의 합법성 판정 | 태양에 걸려 함대 손실 |
| 각속도 | 회전 행성의 미래 위치 예측 | 현재 위치를 향해 잘못 조준 |
| 혜성 경로 | 짧은 시간 동안만 유효한 이동 목표 | 이미 지나간 기회 추적 |

목표는 다음처럼 볼 수 있습니다.

$$
\max_{\pi}\ \mathbb{E}\left[ R_{\text{final}} \mid \pi,\ O_0 \right]
$$

계산을 어렵게 만드는 요인은 발사와 도착 사이의 시간차입니다.

> 턴 `t`에 보낸 함대는 `t + T`에 도착합니다. 그동안 행성은 움직이고 함선은 계속 생산됩니다. 다른 함대가 먼저 도착할 수도 있고 여러 함대가 같은 턴에 맞붙을 수도 있습니다.

## **2. 현재 상황만 보고 결정하면 무엇을 놓칠까?**
{: id="2-스냅샷만-보면-틀립니다" }

지금 보이는 행성의 상태만 보고 다음 행동을 정하는 방식을 snapshot heuristic이라고 합니다. 이 방식으로는 함대가 이동하는 동안 벌어질 일을 반영하기 어렵습니다.

| 제약 | 의사결정에 미치는 영향 |
|---|---|
| `100 x 100` 연속 공간 | 거리와 각도가 grid step이 아니라 실수값입니다. |
| `500`턴 경기 | 생산과 늦은 도착이 누적됩니다. |
| `2` 또는 `4` 플레이어 | 1대1에서는 안전하게 병력을 빼도 되지만 4인전에서는 다른 상대가 그 틈을 노릴 수 있습니다. |
| 짧은 행동 결정 시간 | 한 턴에 탐색할 경로 수를 제한해야 합니다. |
| `[from_planet_id, angle, num_ships]` 행동 | agent가 각도와 함선 수를 직접 정합니다. |
| 회전 행성 | 목표 위치가 도착 전까지 변합니다. |
| 함선 수에 따른 속도 변화 | 보낸 함선 수가 ETA를 바꿉니다. |
| 태양 충돌 | 일부 직선 경로는 불법입니다. |
| 같은 턴에 도착하는 함대 | 다른 플레이어의 함대까지 고려해야 전투 결과를 계산할 수 있습니다. |

현재 상태만 보면 다음과 같이 질문하기 쉽습니다.

> 지금 어느 행성이 가치 있어 보이나요?

여기에 출발지와 함선 수, 이동 시간을 넣어 질문을 바꿔 보겠습니다.

> 여기서 이만큼의 함선을 지금 보내면 도착할 때 목표 행성은 누구 소유이고 병력은 얼마나 남아 있을까요?

이 질문에 답하려면 **앞으로의 상태를 예측하는 world model**이 필요합니다.

## **3. agent를 세 모델로 나누는 이유**
{: id="3-에이전트를-세-모델로-나누는-이유" }

구조는 세 층으로 나뉩니다.

$$
\text{physics} \rightarrow \text{world model} \rightarrow \text{strategy}
$$

각 층이 대답하는 질문은 다릅니다.

| 층 | 대답해야 하는 질문 | 담당하지 않는 것 |
|---|---|---|
| 물리 모델 | 직선으로 이동할 수 있나요? 도착은 몇 턴 뒤인가요? | 목표의 전략적 가치 |
| world model | 도착 턴에 목표 행성은 누가 소유하나요? | 전략 선호도 |
| 전략층 | 이 임무에 함선을 보낼 가치가 있나요? | 경로의 기하학적 계산 |

물리 모델은 목표의 전략적 가치와 무관하게 경로를 계산합니다. World model은 어떤 임무를 선택하든 같은 규칙으로 전투 결과를 계산합니다. 전략층은 이 예측을 바탕으로 각 행성을 공격할지 방어할지 정합니다.

의사결정 흐름은 다음처럼 요약됩니다.

$$
\text{legal route}
\Rightarrow
\text{arrival-time state}
\Rightarrow
\text{mission score}
\Rightarrow
\text{committed launch}
$$

발사를 확정하려면 다음 조건을 모두 만족해야 합니다.

$$
\operatorname{Legal}(s,i,n)
\land
\operatorname{ArrivesUseful}(i,T)
\land
\operatorname{OwnsOrHolds}(i,T,n)
\land
\operatorname{BudgetSafe}(s,n)
$$

## **4. 물리 모델: 존재하지 않는 경로를 만들지 않습니다**

먼저 보드는 정사각 평면으로 봅니다.

$$
p = (x, y), \quad x, y \in [0, 100]
$$

태양은 중앙에 있습니다.

$$
c = (50, 50), \quad R_{\odot} = 10
$$

구현에서는 태양 주변에 safety margin을 둡니다.

$$
R_{\text{blocked}} = R_{\odot} + \epsilon
$$

구현에서는 `epsilon = 1.5`로 설정했습니다. 태양 가장자리를 아슬아슬하게 지나는 경로는 이 단계에서 걸러 냅니다.

출발 행성 `s`의 경계에서 함대가 출발해 목표 행성 `t`의 표면에 처음 닿을 때까지 이동한 거리를 구합니다.

$$
D(s,t) \approx \max\left(0,\lVert p_t - p_s \rVert - r_s - r_t - \delta\right)
$$

$\delta$는 출발 행성의 경계에서 발사 지점까지 띄운 거리(`LAUNCH_CLEARANCE`)입니다. 함대는 목표를 향해 다음 각도로 직진합니다.

$$
\theta = \operatorname{atan2}(y_t-y_s, x_t-x_s)
$$

실제로 검사할 구간은 함대가 출발하는 지점부터 목표 행성에 처음 닿는 지점까지입니다. 이 선분이 태양 주위에 설정한 안전 구역을 지나면 해당 경로를 제외합니다.

$$
\operatorname{dist}\left(c,\overline{ab}\right) \ge R_{\text{blocked}}
$$

태양을 피해도 다른 행성과 먼저 충돌하면 그곳에서 전투가 벌어집니다. 한 턴 동안 함대가 $q_{k-1}$에서 $q_k$로, 행성 $j$가 $p_j(k-1)$에서 $p_j(k)$로 움직이면, 두 상대 위치 $q_{k-1}-p_j(k-1)$과 $q_k-p_j(k)$를 잇는 선분과 원점 사이의 거리를 구합니다. 목표에 닿기 전까지 이 거리가 다른 각 행성의 반지름 $r_j$보다 커야 합니다. 아래 baseline은 태양만 검사하므로 중간에 가로막는 행성을 놓칠 수 있습니다.

함선 수가 속도를 바꾸기 때문에, 모든 발사 규모에 같은 ETA를 재사용할 수 없습니다.

$$
v(n) =
\begin{cases}
1, & n \le 1 \\
1 + 5 \cdot \left(\operatorname{clip}\left(\frac{\log n}{\log 1000},0,1\right)\right)^{1.5}, & n > 1
\end{cases}
$$

도착 턴은 다음과 같습니다.

$$
T(s,t,n) = \max\left(1, \left\lceil \frac{D(s,t)}{v(n)} \right\rceil\right)
$$

함선 수 `n`을 조정하면 함대의 속도가 달라집니다. 그 결과 도착 턴이 달라지면 회전하는 행성의 예상 위치도 바뀝니다. 처음엔 태양을 피하던 경로가 이제는 태양을 가로지를 수도 있으므로 최종 함선 수를 정한 뒤 다시 조준합니다.

회전 행성의 도착 시점 위치를 구할 때 $c$는 태양 중심, $\rho$는 공전 반지름, $\theta_0$는 현재 각도, $\omega$는 턴당 각속도, $T$는 지금부터 도착하기까지 걸리는 턴 수입니다. 초기 배치의 각도를 쓴다면 $T$에 이미 지난 턴 수를 더해야 합니다.

$$
p_t(T) =
c + \rho
\begin{bmatrix}
\cos(\theta_0 + \omega T) \\
\sin(\theta_0 + \omega T)
\end{bmatrix}
$$

행성 반지름이 $r$일 때 다음 조건을 만족하는 바깥쪽 행성은 정지해 있습니다.

$$
\rho + r \ge 50
$$

혜성은 앞으로의 위치가 path array에 기록된 이동 행성처럼 다룹니다. 다만 경로가 한시적으로만 유효하므로 도착하기 전에 경로가 끝나는 혜성은 후보에서 뺍니다.

<details markdown="1">
<summary>코드: 속도, 태양 충돌, 직선 경로 검증</summary>

```python
def fleet_speed(ships):
    if ships <= 1:
        return 1.0
    ratio = math.log(ships) / math.log(1000.0)
    ratio = max(0.0, min(1.0, ratio))
    return 1.0 + (MAX_SPEED - 1.0) * (ratio**1.5)


def point_to_segment_distance(px, py, x1, y1, x2, y2):
    dx = x2 - x1
    dy = y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-9:
        return dist(px, py, x1, y1)
    t = ((px - x1) * dx + (py - y1) * dy) / seg_len_sq
    t = max(0.0, min(1.0, t))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return dist(px, py, proj_x, proj_y)


def segment_hits_sun(x1, y1, x2, y2, safety=SUN_SAFETY):
    return point_to_segment_distance(CENTER_X, CENTER_Y, x1, y1, x2, y2) < SUN_R + safety


def launch_point(sx, sy, sr, angle):
    clearance = sr + LAUNCH_CLEARANCE
    return sx + math.cos(angle) * clearance, sy + math.sin(angle) * clearance


def actual_path_geometry(sx, sy, sr, tx, ty, tr):
    angle = math.atan2(ty - sy, tx - sx)
    start_x, start_y = launch_point(sx, sy, sr, angle)
    hit_distance = max(0.0, dist(sx, sy, tx, ty) - (sr + LAUNCH_CLEARANCE) - tr)
    end_x = start_x + math.cos(angle) * hit_distance
    end_y = start_y + math.sin(angle) * hit_distance
    return angle, start_x, start_y, end_x, end_y, hit_distance


def safe_angle_and_distance(sx, sy, sr, tx, ty, tr):
    angle, start_x, start_y, end_x, end_y, hit_distance = actual_path_geometry(
        sx, sy, sr, tx, ty, tr
    )
    if segment_hits_sun(start_x, start_y, end_x, end_y):
        return None
    return angle, hit_distance


def estimate_arrival(sx, sy, sr, tx, ty, tr, ships):
    safe = safe_angle_and_distance(sx, sy, sr, tx, ty, tr)
    if safe is None:
        return None
    angle, total_d = safe
    turns = max(1, int(math.ceil(total_d / fleet_speed(max(1, ships)))))
    return angle, turns
```

</details>

이 층의 원칙은 단순합니다.

> 전략층에서 함선을 배정하기 전에 물리 모델에서 실제로 이동할 수 있는 경로인지 확인합니다.

목표의 가치가 아무리 높아도 갈 수 없는 경로에 함선을 배정할 이유는 없습니다.

## **5. 움직이는 행성을 향해 발사할 때는 어디를 조준할까?**
{: id="5-이동-목표는-도착-시점으로-다시-조준합니다" }

움직이는 행성이나 혜성은 현재 위치로 쏘면 안 됩니다. 함대가 도착하는 턴에는 목표가 다른 위치에 있을 수 있습니다. 그래서 미래 턴 후보를 훑으면서, 그 턴의 목표 위치와 ETA가 서로 일관되는 지점을 찾습니다.

<details markdown="1">
<summary>코드: 이동 목표의 일관된 intercept 탐색</summary>

```python
def predict_target_position(target, turns, initial_by_id, ang_vel, comets, comet_ids):
    if target.id in comet_ids:
        return predict_comet_position(target.id, comets, turns)
    return predict_planet_position(target, initial_by_id, ang_vel, turns)


def search_safe_intercept(src, target, ships, initial_by_id, ang_vel, comets, comet_ids):
    best = None
    best_score = None
    max_turns = min(HORIZON, ROUTE_SEARCH_HORIZON)
    if target.id in comet_ids:
        max_turns = min(max_turns, max(0, comet_remaining_life(target.id, comets) - 1))

    for candidate_turns in range(1, max_turns + 1):
        pos = predict_target_position(
            target, candidate_turns, initial_by_id, ang_vel, comets, comet_ids
        )
        if pos is None:
            continue

        est = estimate_arrival(src.x, src.y, src.radius, pos[0], pos[1], target.radius, ships)
        if est is None:
            continue

        _, turns = est
        if abs(turns - candidate_turns) > INTERCEPT_TOLERANCE:
            continue

        actual_turns = max(turns, candidate_turns)
        actual_pos = predict_target_position(
            target, actual_turns, initial_by_id, ang_vel, comets, comet_ids
        )
        if actual_pos is None:
            continue

        confirm = estimate_arrival(
            src.x, src.y, src.radius, actual_pos[0], actual_pos[1], target.radius, ships
        )
        if confirm is None:
            continue

        delta = abs(confirm[1] - actual_turns)
        if delta > INTERCEPT_TOLERANCE:
            continue

        score = (delta, confirm[1], candidate_turns)
        if best is None or score < best_score:
            best_score = score
            best = (confirm[0], confirm[1], actual_pos[0], actual_pos[1])

    return best
```

</details>

예를 들어 특정 턴의 행성 위치를 예측했다면, **그 위치를 향해 함대를 보냈을 때 실제로 그 턴에 도착하는지** ETA를 다시 계산해 확인합니다.

{% include interactive/article-lab.html id="games-orbit-intercept" %}

## **6. World model: 함대가 도착할 때 누가 이 행성을 차지하고 있을까?**
{: id="6-월드-모델-도착-턴의-소유권" }

World model로 예측하려는 건 발사 시점이 아니라 도착 시점의 상황입니다.

> 제가 보낸 함대가 도착할 때, 목표 행성은 어떤 상태인가요?

현재 보이는 함대마다 도착 시점을 기록한 뒤 턴별로 함선 생산과 전투를 반영합니다. 여러 함대가 한 턴에 도착하면 우선 소유자별로 병력을 합칩니다. 가장 큰 두 세력이 먼저 맞붙고, 이때 살아남은 병력이 행성 주둔군과 싸웁니다.

행성 `i`의 상태는 다음처럼 볼 수 있습니다.

$$
S_i(t) = \left(o_i(t), g_i(t)\right)
$$

`o_i(t)`는 소유자, `g_i(t)`는 주둔 병력입니다. 소유자가 있는 행성에서는 그 턴에 생산한 함선을 먼저 주둔 병력에 더합니다. 중립 행성에서는 이 단계를 건너뜁니다.

$$
g_i^-(t) =
\begin{cases}
g_i(t-1) + q_i, & o_i(t-1) \ne -1 \\
g_i(t-1), & o_i(t-1) = -1
\end{cases}
$$

그다음 해당 턴에 도착하는 함대를 소유자별로 합칩니다.

$$
A_k(t) = \sum_{f \in \mathcal{F}_{i,t},\ \operatorname{owner}(f)=k} \operatorname{ships}(f)
$$

도착한 함선 수가 가장 많은 두 플레이어를 비교합니다. 두 수가 같으면 살아남는 함선이 없고, 다르면 더 많이 보낸 쪽에 차이만큼 남습니다.

$$
B(t) = A_{k_1}(t) - A_{k_2}(t)
$$

남은 함대가 행성 소유자의 것이면 주둔 병력에 더합니다.

$$
g_i(t) = g_i^-(t) + B(t)
$$

적의 함대라면 그만큼 주둔 병력에서 뺍니다.

$$
g_i(t) = g_i^-(t) - B(t)
$$

이 값이 음수가 될 때만 소유권이 바뀝니다. 그래서 `현재 병력 + 1` 같은 단순 추정이 자주 틀립니다.

예를 들어 생산을 마친 행성에 8척이 주둔하고, 서로 다른 두 상대가 같은 턴에 13척과 5척을 보냈다고 합시다. 두 함대가 맞붙은 뒤 13 − 5 = 8척이 남습니다. 주둔 병력과 정확히 같으므로 기존 소유자가 병력 0척으로 행성을 지킵니다. 첫 번째 상대가 같은 턴에 14척을 도착시켰다면 14 − 5 − 8 = 1척을 남기고 행성을 차지합니다.

<details markdown="1">
<summary>코드: 같은 턴 전투와 행성 시간 전개 simulation</summary>

```python
def resolve_arrival_event(owner, garrison, arrivals):
    by_owner = {}
    for _, attacker_owner, ships in arrivals:
        by_owner[attacker_owner] = by_owner.get(attacker_owner, 0) + ships

    if not by_owner:
        return owner, max(0.0, garrison)

    sorted_players = sorted(by_owner.items(), key=lambda item: item[1], reverse=True)
    top_owner, top_ships = sorted_players[0]

    if len(sorted_players) > 1:
        second_ships = sorted_players[1][1]
        if top_ships == second_ships:
            survivor_owner = -1
            survivor_ships = 0
        else:
            survivor_owner = top_owner
            survivor_ships = top_ships - second_ships
    else:
        survivor_owner = top_owner
        survivor_ships = top_ships

    if survivor_ships <= 0:
        return owner, max(0.0, garrison)

    if owner == survivor_owner:
        return owner, garrison + survivor_ships

    garrison -= survivor_ships
    if garrison < 0:
        return survivor_owner, -garrison
    return owner, garrison


def simulate_planet_timeline(planet, arrivals, player, horizon):
    horizon = max(0, int(math.ceil(horizon)))
    events = normalize_arrivals(arrivals, horizon)
    by_turn = defaultdict(list)
    for item in events:
        by_turn[item[0]].append(item)

    owner = planet.owner
    garrison = float(planet.ships)
    owner_at = {0: owner}
    ships_at = {0: max(0.0, garrison)}
    fall_turn = None

    for turn in range(1, horizon + 1):
        if owner != -1:
            garrison += planet.production

        prev_owner = owner
        group = by_turn.get(turn, [])
        if group:
            owner, garrison = resolve_arrival_event(owner, garrison, group)
            if prev_owner == player and owner != player and fall_turn is None:
                fall_turn = turn

        owner_at[turn] = owner
        ships_at[turn] = max(0.0, garrison)

    return {
        "owner_at": owner_at,
        "ships_at": ships_at,
        "fall_turn": fall_turn,
        "horizon": horizon,
    }
```

</details>

## **7. Simulation으로 필요한 함선 수 구하기**
{: id="7-필요한-함선-수는-시뮬레이션으로-구합니다" }

여러 미션은 겉으로는 달라 보이지만, 내부 질문은 같습니다.

| 미션 | world model 질문 |
|---|---|
| 점령 | 도착한 뒤 이 행성을 차지할 수 있나요? |
| 구조 | 제 행성을 빼앗기기 전에 보강이 도착할 수 있나요? |
| 보강 | 특정 기간까지 소유권을 유지할 수 있나요? |
| 재점령 | 구조가 늦었다면 빠르게 다시 되찾을 수 있나요? |
| 스나이프 | 다른 플레이어의 도착이 필요 병력을 줄여주나요? |
| 스웜 | 여러 출발지의 partial send를 같은 유효 시점에 맞출 수 있나요? |

필요한 함선 수를 계산할 때도 기준은 도착 시점입니다.

> 다른 함대의 도착까지 고려하면, 원하는 턴에 이 행성을 차지하려면 몇 척이 필요할까요?

이를 수식으로 쓰면 다음과 같습니다.

$$
N_i(T, a) =
\min \left\{
n \ge 0 :
o_i\left(T;\ \mathcal{A}_i \cup \{(T,a,n)\}\right) = a
\right\}
$$

여기서 `i`는 목표 행성, `T`는 도착 턴, `a`는 공격자의 ID, $\mathcal{A}_i$는 이미 알려진 도착 기록입니다.

구현에서는 턴별 simulation과 binary search를 조합해 필요한 함선 수를 구합니다. 생산과 이미 확정한 발사, 여러 플레이어의 동시 도착까지 고려해야 해서 간단한 공식으로는 전투 결과를 놓치기 쉽습니다.

도착한 턴에는 함선 수가 늘어도 소유권을 잃지 않으므로 binary search로 최솟값을 찾을 수 있습니다. 도착과 평가 사이에 다른 함대가 들어오면 단조성이 깨질 수 있습니다. 이때는 탐색이 더 적은 함선으로도 가능한 경우를 놓칠 수 있습니다.

방어할 때는 조건이 더 까다롭습니다. 목표 턴에 행성을 지키는 데 그치지 않고 이후 일정 기간까지 소유권을 유지해야 할 수도 있습니다.

$$
H_i(\tau, L) =
\min \left\{
n \ge 0 :
\forall t \in [\tau, L],\
o_i\left(t;\ \mathcal{A}_i \cup \{(\tau,p,n)\}\right) = p
\right\}
$$

`tau`는 보강 도착 턴, `L`은 hold-until 턴, `p`는 제 player ID입니다. 구조와 보강은 목표로 하는 기간이 다릅니다. 구조는 특정 붕괴를 막는 일이고, 보강은 그 뒤 일정 기간까지 버티게 만드는 일입니다.

<details markdown="1">
<summary>코드: 도착 시점 소유권과 유지 조건 질의</summary>

```python
def projected_state(self, target_id, arrival_turn, planned_commitments=None, extra_arrivals=()):
    planned_commitments = planned_commitments or {}
    cutoff = max(1, int(math.ceil(arrival_turn)))
    if not planned_commitments.get(target_id) and not extra_arrivals:
        return state_at_timeline(self.base_timeline[target_id], cutoff)

    arrivals = [
        item for item in self.arrivals_by_planet.get(target_id, []) if item[0] <= cutoff
    ]
    arrivals.extend(
        item for item in planned_commitments.get(target_id, []) if item[0] <= cutoff
    )
    arrivals.extend(item for item in extra_arrivals if item[0] <= cutoff)

    target = self.planet_by_id[target_id]
    dyn = simulate_planet_timeline(target, arrivals, self.player, cutoff)
    return state_at_timeline(dyn, cutoff)


def min_ships_to_own_by(
    self,
    target_id,
    eval_turn,
    attacker_owner,
    arrival_turn=None,
    planned_commitments=None,
    extra_arrivals=(),
    upper_bound=None,
):
    planned_commitments = planned_commitments or {}
    eval_turn = max(1, int(math.ceil(eval_turn)))
    arrival_turn = eval_turn if arrival_turn is None else max(1, int(math.ceil(arrival_turn)))
    if arrival_turn > eval_turn:
        if upper_bound is not None:
            return max(1, int(upper_bound)) + 1
        return self._ownership_search_cap(eval_turn) + 1

    normalized_extra = tuple(
        (
            max(1, int(math.ceil(turns))),
            owner,
            int(ships),
        )
        for turns, owner, ships in extra_arrivals
        if ships > 0 and max(1, int(math.ceil(turns))) <= eval_turn
    )

    owner_before, ships_before = self.projected_state(
        target_id,
        eval_turn,
        planned_commitments=planned_commitments,
        extra_arrivals=normalized_extra,
    )
    if owner_before == attacker_owner:
        return 0

    def owns_at(ships):
        owner_after, _ = self.projected_state(
            target_id,
            eval_turn,
            planned_commitments=planned_commitments,
            extra_arrivals=normalized_extra + ((arrival_turn, attacker_owner, int(ships)),),
        )
        return owner_after == attacker_owner

    if upper_bound is not None:
        hi = max(1, int(upper_bound))
        if not owns_at(hi):
            return hi + 1
    else:
        hi = max(1, int(math.ceil(ships_before)) + 1)
        search_cap = self._ownership_search_cap(eval_turn)
        while hi <= search_cap and not owns_at(hi):
            hi *= 2
        if hi > search_cap:
            hi = search_cap
            if not owns_at(hi):
                return hi + 1

    lo = 1
    while lo < hi:
        mid = (lo + hi) // 2
        if owns_at(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def reinforcement_needed_to_hold_until(
    self,
    planet_id,
    arrival_turn,
    hold_until,
    planned_commitments=None,
    upper_bound=None,
):
    planned_commitments = planned_commitments or {}
    arrival_turn = max(1, int(math.ceil(arrival_turn)))
    hold_until = max(arrival_turn, int(math.ceil(hold_until)))

    def holds_with_reinforcement(ships):
        timeline = self.projected_timeline(
            planet_id,
            hold_until,
            planned_commitments=planned_commitments,
            extra_arrivals=((arrival_turn, self.player, int(ships)),),
        )
        for turn in range(arrival_turn, hold_until + 1):
            if timeline["owner_at"].get(turn) != self.player:
                return False
        return True

    if holds_with_reinforcement(0):
        return 0
    hi = max(1, int(upper_bound)) if upper_bound is not None else 1
    search_cap = self._ownership_search_cap(hold_until)
    while hi <= search_cap and not holds_with_reinforcement(hi):
        hi *= 2

    lo = 1
    while lo < hi:
        mid = (lo + hi) // 2
        if holds_with_reinforcement(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo
```

</details>

## **8. 함께 실행할 임무 고르기**
{: id="8-전략층은-미션-묶음을-고릅니다" }

전략층은 이동 가능한 경로와 도착 시점의 상태를 확인한 뒤에야 후보의 우선순위를 정합니다. 임무마다 충족해야 할 조건이 달라 유형별로 나눠 평가합니다.

각 임무를 다음과 같이 나타낼 수 있습니다.

$$
m = (kind,\ target,\ sources,\ ships,\ T)
$$

유효한 미션 집합은 다음 조건으로 걸러집니다.

$$
\begin{gathered}
m \in \mathcal{M}_{valid}\\
\Longleftrightarrow\ \operatorname{Legal}(m)\\
\land\ \operatorname{TemporalCondition}(m)\\
\land\ \operatorname{OwnershipCondition}(m)
\end{gathered}
$$

그다음에야 가치와 비용을 비교합니다.

$$
Score(m)
=
V(target, kind, T)
- C(ships, T)
- Risk(m)
$$

| 항목 | 의미 |
|---|---|
| `V` | 생산량과 전략적 위치, 상대에게 가하는 압박, 경기 후반의 병력 차이 변화를 반영합니다. |
| `C` | 함선 비용과 이동 시간을 벌점으로 둡니다. |
| `Risk` | 다른 함대와 도착 시점이 겹치는지, 상대가 대응할 시간이 있는지, 출발지에 병력이 충분히 남는지 봅니다. |

경로를 따라 실제로 도착할 수 있는지, 도착했을 때 행성을 차지할 수 있는지를 먼저 확인합니다. 이 두 조건을 모두 만족한 후보에만 점수를 매깁니다.

방어 미션은 특히 구분이 필요합니다.

| 방어 미션 | 언제 어떤 행동이 필요한가 |
|---|---|
| Reinforce-to-hold | 이미 가진 행성을 일정 기간까지 계속 지킵니다. |
| Rescue | 행성을 잃기 전에 증원 함대가 도착해 점령을 막습니다. |
| Recapture | 점령을 막기에는 늦었으므로 빼앗긴 직후 되찾습니다. |
| Salvage | 출발지가 이미 위험하므로 유용한 함선을 다른 곳으로 뺍니다. |

공격도 같은 방식으로 나뉩니다.

| 공격 미션 | 핵심 아이디어 |
|---|---|
| Single-source capture | 한 출발지만으로 목표를 점령합니다. |
| Hostile pressure | 상대의 생산 기지나 병력이 모인 곳을 압박합니다. |
| Neutral snipe | 다른 플레이어의 타이밍을 이용해 중립 목표를 빼앗습니다. |
| Swarm | 여러 출발지에서 함대를 보내 같은 시점에 목표를 점령합니다. |
| Crash exploit | 상대끼리 전투를 벌여 병력이 줄어든 순간을 노립니다. |
| Late follow-up | 남은 시간이 짧을 때는 즉시 병력 차이를 벌릴 수 있는 행동을 우선합니다. |

각 임무에 이름을 붙이고 성립 조건을 정해 두면 어디서 판단이 어긋났는지 추적하기 쉽습니다. 전략층에서는 물리 모델과 world model의 검사를 모두 통과한 임무끼리만 비교합니다.

출발지별 예산도 필요합니다. 행성 `s`에서 공격에 쓸 수 있는 병력은 다음처럼 둡니다.

$$
B_s = \max(0,\ ships_s - R_s)
$$

방어용으로 남겨 두는 함선 수를 reserve라고 합니다. 현재 소유권을 지키는 데 필요한 수와 앞으로 예상되는 위협에 대비하는 데 필요한 수 중 큰 쪽을 택합니다.

$$
R_s = \max\left(
R^{forecast}_s,\ R^{reaction}_s
\right)
$$

확장하거나 상대를 압박할 때도 기존 생산 기지를 지킬 함선은 남겨 둡니다.

## **9. 함선 수를 바꾸면 도착 시점도 달라집니다**
{: id="9-최종-발사-함선-수는-다시-맞춰야-합니다" }

함선 수를 바꾸면 ETA가 달라질 수 있고, 그 사이에 목표의 방어 병력도 변합니다. 그래서 필요 병력을 계산해 발사 규모를 정한 뒤 경로를 다시 확인하는 과정을 반복합니다.

<details markdown="1">
<summary>코드: 미션 구조와 최종 발사량 조정</summary>

```python
@dataclass(frozen=True)
class ShotOption:
    score: float
    src_id: int
    target_id: int
    angle: float
    turns: int
    needed: int
    send_cap: int
    mission: str = "capture"
    anchor_turn: int | None = None


@dataclass
class Mission:
    kind: str
    score: float
    target_id: int
    turns: int
    options: list[ShotOption] = field(default_factory=list)


def settle_plan(
    src,
    target,
    src_cap,
    send_guess,
    world,
    planned_commitments,
    modes,
    policy,
    mission="capture",
    eval_turn_fn=None,
    max_iter=4,
):
    seed_hint = max(1, min(src_cap, int(send_guess)))
    eval_turn_fn = eval_turn_fn or (lambda turns: turns)
    tested = {}

    def evaluate(send):
        send = max(1, min(src_cap, int(send)))
        if send in tested:
            return tested[send]

        aim = world.plan_shot(src.id, target.id, send)
        if aim is None:
            tested[send] = None
            return None

        angle, turns, _, _ = aim
        eval_turn = int(math.ceil(eval_turn_fn(turns)))
        if eval_turn < turns:
            tested[send] = None
            return None

        need = world.min_ships_to_own_by(
            target.id,
            eval_turn,
            world.player,
            arrival_turn=turns,
            planned_commitments=planned_commitments,
            upper_bound=src_cap,
        )
        if need <= 0 or need > src_cap:
            tested[send] = None
            return None

        desired = min(
            src_cap,
            max(need, preferred_send(target, need, turns, src_cap, world, modes, policy)),
        )
        tested[send] = (angle, turns, eval_turn, need, send, desired)
        return tested[send]

    current_send = seed_hint
    for _ in range(max_iter):
        result = evaluate(current_send)
        if result is None:
            return None

        angle, turns, eval_turn, need, actual_send, desired = result
        if desired == actual_send:
            return angle, turns, eval_turn, need, actual_send

        current_send = max(1, min(src_cap, int(desired)))

    result = evaluate(current_send)
    if result is None:
        return None
    angle, turns, eval_turn, need, actual_send, _ = result
    if actual_send < need:
        return None
    return angle, turns, eval_turn, need, actual_send
```

</details>

경로를 탐색할 때 가정한 함선 수와 실제로 보낼 함선 수가 다르면 속도와 ETA가 달라집니다. 이때 경로를 다시 계산하지 않으면 world model이 예측한 조건과 실제 도착 조건이 어긋납니다.

## **10. 발사를 확정할 때마다 남은 임무를 다시 평가하는 이유**
{: id="10-커밋-루프가-전체를-묶습니다" }

각 임무의 점수를 계산했으니 점수가 높은 순서대로 함대를 보내면 어떨까요? 임무끼리 서로 영향을 주지 않는다면 그래도 됩니다. 그런데 한 행성에서 40척을 보내기로 했다면, 다른 임무에 쓸 수 있는 함선은 그만큼 줄어듭니다.

출발지가 달라도 목적지가 같으면 먼저 도착하는 함대가 뒤따라오는 함대의 임무를 바꿀 수 있습니다. 첫 함대가 17턴에 행성을 점령한다면 나중에 도착하는 함대는 그 행성을 점령하는 대신 아군을 지원하게 됩니다.

그래서 발사를 확정할 때마다 출발지에 남은 함선 수와 목적지에 도착할 시점을 기록하고 나머지 후보의 점수를 다시 계산합니다.

| 단계 | 작업 | 의미 |
|---|---|---|
| 1 | 임무 선택 | 실행할 수 있는 후보 중에서 고릅니다. |
| 2 | 발사 방향 재계산 | 최종 함선 수에 따라 속도와 ETA가 달라집니다. |
| 3 | 출발지 inventory 차감 | 같은 함선을 두 임무에 배정하지 않도록 합니다. |
| 4 | planned arrival 추가 | 목적지의 상태를 예측할 때 이미 보낸 함대도 반영합니다. |
| 5 | 남은 임무 재평가 | 바뀐 조건에서 어떤 임무가 가장 유리한지 다시 따집니다. |

행성 `i`의 기본 도착 기록은 다음과 같습니다.

$$
\mathcal{A}_i = \{(T, \operatorname{owner}, \operatorname{ships})\}
$$

발사를 확정할 때마다 새 함대의 도착 정보를 추가합니다.

$$
C_i \leftarrow C_i \cup \{(T_{\text{new}}, player, n_{\text{new}})\}
$$

이후 world model은 기존 도착 기록과 새로 확정한 일정을 합쳐 사용합니다.

$$
\mathcal{A}_i \cup C_i
$$

이제 모든 소유권 예측에 같은 도착 일정이 반영됩니다.

$$
S_i(t \mid \mathcal{A}_i \cup C_i)
$$

함대를 의도적으로 나눠 보낼 때도 각 함대의 도착 시점을 따로 기록합니다. 함선 수에 따라 속도가 달라지므로 작은 두 함대가 함께 도착하도록 조정하는 전략과 큰 함대 하나를 보내는 전략은 서로 다른 결과를 낼 수 있습니다.

<details markdown="1">
<summary>코드: 확정 발사를 미래 도착 기록에 반영하는 루프</summary>

원래 코드에서 `rescue`는 `mission.turns` 시점의 소유권을 확인하고, `reinforce`는 `settle_reinforce_plan`에서 보강 도착부터 유지 기한까지 매 턴을 확인합니다. 아래 발췌에서는 두 분기와 다른 미션의 세부 시간 제약을 생략했습니다.

```python
missions.sort(key=lambda item: -item.score)

for mission in missions:
    target = world.planet_by_id[mission.target_id]

    if mission.kind in ("rescue", "reinforce"):
        continue  # Separate defensive branches omitted here.
    if mission.kind in ("single", "snipe", "recapture", "crash_exploit"):
        option = mission.options[0]
        src = world.planet_by_id[option.src_id]
        left = source_attack_left(option.src_id)
        if left <= 0:
            continue

        plan = settle_plan(
            src,
            target,
            left,
            min(left, option.send_cap),
            world,
            planned_commitments,
            modes,
            policy,
            mission=option.mission,
        )
        if plan is None:
            continue

        angle, turns, _, need, send = plan
        if send < need or need > left:
            continue

        sent = append_move(option.src_id, angle, send)
        if sent > 0:
            planned_commitments[target.id].append((turns, world.player, int(sent)))
        continue
```

</details>

## **11. 경로부터 점령까지 단계별로 검증하기**
{: id="11-일관성-검사는-같은-층-구조를-따릅니다" }

정책은 각 단계에서 다음 계산이 정확하다고 전제합니다.

| 항목 | 확인할 값 |
|---|---|
| Route | 태양과 중간 행성까지의 최소 거리, 예상 도착 턴 |
| State | 특정 턴의 예측 소유자와 주둔 병력 |
| Ownership | 특정 턴에 소유하기 위한 최소 병력 |
| Hold | 일정 기간까지 소유권을 유지하기 위한 최소 보강 |
| Commitment | 발사가 확정된 함대의 도착 시점과 규모 |

각 계산을 독립적으로 확인할 수 있도록 검사를 나눕니다.

| 검사 | 확인할 내용 |
|---|---|
| 태양과 중간 행성 회피 | 경로 합법성 |
| 이동 목표 예측 | ETA를 반영한 목표 위치 |
| 같은 턴 전투 | 같은 소유자의 함대를 합친 뒤 계산한 전투 결과 |
| hold semantics | reinforce/rescue/recapture 구분 |
| swarm timing | 여러 출발지의 동기화된 소유권 확보 |
| crash window timing | 충돌 뒤 기회 |
| commitment 이후 salvage | 미래 상태 일관성 |

이 검사는 전략의 우열을 가리기 전에 전략층이 전제로 삼은 계산이 실제 게임 규칙과 일치하는지 확인합니다.

## **12. 확장 방향**

같은 분해는 이후 개선 방향도 보여줍니다.

| 확장 | 좋아지는 부분 |
|---|---|
| Multi-agent pressure model | 4인전 생존력 |
| Empirical mission-weight calibration | 손으로 맞춘 scoring 의존도 감소 |
| Opponent-specific reaction estimates | contested target 평가 |
| Local search over source allocation | 여러 출발지에서 함께 공격할 때 각 행성에서 보낼 함선 수를 조정합니다. |
| Late-game value function | 제거, blocking, 즉시 병력 swing |
| Layered benchmark protocol | route, forecast, strategy 오류 분리 |

이 확장들도 같은 순서를 보존해야 합니다.

$$
\text{physics} \rightarrow \text{world model} \rightarrow \text{strategy}
$$

전략층은 world model에 질의하고, world model은 물리 모델에 질의할 수 있습니다. 하지만 물리 모델이 전략 선호도에 의존하면 안 됩니다.

## **13. 전략이 달라져도 지켜야 할 조건**
{: id="13-마지막-불변-조건" }

최종 정책은 다음 불변 조건을 지켜야 합니다.

| 불변 조건 | 요구 조건 |
|---|---|
| Route legality | 목표에 닿기 전에 태양이나 다른 행성과 충돌하지 않는지 `Legal(source, target, ships)`로 검사합니다. |
| ETA consistency | 최종 함선 수로 계산한 도착 턴 `T`의 목표 상태를 사용합니다. |
| Ownership validity | 공격 미션은 `N_i(T, player) <= ships_sent`를 만족합니다. |
| Hold validity | 기간 내내 방어하는 미션은 `H_i(tau, L) <= reinforcement_sent`를 만족합니다. |
| Budget validity | 각 출발지는 가용 예산 `B_s`를 넘겨 보내지 않습니다. |
| Commitment consistency | 이후 예측은 모든 확정 발사를 포함합니다. |

짧게 쓰면, 확정된 발사는 다음을 만족해야 합니다.

$$
\operatorname{Legal}(s,i,n)
\land
\operatorname{BudgetSafe}(s,n)
\land
\left[
N_i(T,p) \le n
\ \lor\
H_i(\tau,L) \le n
\right]
$$

전략층은 이 조건을 만족하는 행동들 사이에서만 최적화해야 합니다.

<details markdown="1">
<summary>코드: 환경에 노출되는 래퍼</summary>

```python
def build_world(obs):
    player = _read(obs, "player", 0)
    step = _read(obs, "step", 0) or 0
    raw_planets = _read(obs, "planets", []) or []
    raw_fleets = _read(obs, "fleets", []) or []
    ang_vel = _read(obs, "angular_velocity", 0.0) or 0.0
    raw_init = _read(obs, "initial_planets", []) or []
    comets = _read(obs, "comets", []) or []
    comet_ids = set(_read(obs, "comet_planet_ids", []) or [])

    planets = [Planet(*planet) for planet in raw_planets]
    fleets = [Fleet(*fleet) for fleet in raw_fleets]
    initial_planets = [Planet(*planet) for planet in raw_init]
    initial_by_id = {planet.id: planet for planet in initial_planets}

    return WorldModel(
        player=player,
        step=step,
        planets=planets,
        fleets=fleets,
        initial_by_id=initial_by_id,
        ang_vel=ang_vel,
        comets=comets,
        comet_ids=comet_ids,
    )


def agent(obs, config=None):
    start_time = time.perf_counter()
    world = build_world(obs)
    if not world.my_planets:
        return []
    act_timeout = _read(config, "actTimeout", 1.0) if config is not None else 1.0
    soft_budget = min(SOFT_ACT_DEADLINE, max(0.55, act_timeout * 0.82))
    deadline = start_time + soft_budget
    return plan_moves(world, deadline=deadline)
```

</details>

## **14. 정리**

Orbit Wars에서는 목표를 고른 뒤에도 직선 경로가 있는지 확인하고 도착할 때의 행성 위치와 소유권을 예측해야 합니다. 발사를 하나씩 확정할 때마다 이후 예측에 새 도착 일정을 반영합니다.

한 번의 발사를 결정하는 과정을 요약하면 다음과 같습니다.

```text
물리적으로 가능한가?
-> 도착 턴에 어떤 상태인가?
-> 어떤 미션 계약을 만족하는가?
-> 출발지 예산을 넘지 않는가?
-> 확정한 발사를 이후 예측에 반영했는가?
```

**물리 모델과 world model, 전략층을 분리**해 두면 공격적인 전략이나 학습한 policy도 같은 조건에서 시험할 수 있습니다. 전략이 달라져도 이동할 수 없는 경로에 함선을 보내지 않고, 앞서 확정한 발사까지 반영해 도착 시점의 상태를 예측합니다.
