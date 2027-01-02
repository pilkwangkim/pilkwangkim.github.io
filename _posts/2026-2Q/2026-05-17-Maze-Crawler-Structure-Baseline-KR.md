---
title: "Maze Crawler: 로봇의 생존을 우선하는 rule-based baseline"
date: 2026-05-17 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, maze-crawler, game-ai, pathfinding, rule-based-agent, simulation]
math: true
pin: false
topic: maze-crawler
lang: ko
translation_key: maze-crawler-structured-baseline
image:
  path: /assets/img/posts/2026-05-17-maze-crawler-structure-baseline/cover.png
  alt: "남쪽의 소실 경계를 피해 북쪽 안전 경로를 확보하고, 정찰과 벽 제거를 분담하는 로봇 대열."
  hide_caption: true
  fit: contain
  width: 1916
  height: 821
interactive_labs: [games]
---

# Maze Crawler: 로봇의 생존을 우선하는 rule-based baseline
{: id="maze-crawler-먼저-살아남기--구조적-rule-based-베이스라인" }

대회<br>
[Maze Crawler](https://www.kaggle.com/competitions/maze-crawler)

Kaggle notebook<br>
[Maze Crawler: Structure Baseline](https://www.kaggle.com/code/pilkwang/maze-crawler-structure-baseline)

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-05-17-maze-crawler-structure-baseline/cover.png" alt="Maze Crawler structure baseline cover" width="90%">
</p>

Maze Crawler에서는 맵의 일부만 보입니다. 이 **부분 관측 환경**에서 로봇 무리를 끝까지 살려 북쪽으로 이동시키는 것이 agent의 과제입니다.

남쪽에서 경계선이 올라오는 동안 factory를 북쪽으로 옮기고 시야에 들어온 자원도 수집해야 합니다. 길이 좁을 때는 scout, worker, miner, factory가 서로의 이동을 막지 않도록 순서를 정해야 하지요.

Baseline의 우선순위는 간단합니다.

> **생존을 최우선으로 하고, 그다음에 에너지를 회수합니다. 아군의 행동이 서로 엇갈려 유닛을 잃지 않도록 합니다.**

이 우선순위를 지키기 위해 planner가 맡을 일을 다음과 같이 나눴습니다.

| 층 | 책임 |
|---|---|
| 규칙/물리 처리 | 이동, 벽, cooldown, upkeep, scroll timing, 충돌 위험을 규칙으로 고정합니다. |
| World model | 벽, mine, node의 위치와 로봇의 이동 기록을 저장해 시야 밖의 상태를 추정합니다. |
| 경로 탐색 | 검증된 지도 정보 위에서 제한된 BFS로 목표를 첫 행동으로 바꿉니다. |
| 전략층 | Factory의 전진 시점, worker가 길을 여는 순서, scout의 운반 경로와 mine 활용 여부를 결정합니다. |
| 안전 계획 | 행동을 정규화하고, 다음 칸을 예약하고, 강제 vacate와 불법 행동을 막습니다. |
| 진입점 | `agent(obs, config)`를 통해 Kaggle이 기대하는 action 딕셔너리를 반환합니다. |

의존 방향은 다음과 같습니다.

```text
규칙 -> 기억 -> 경로 후보 -> 전략 의도 -> 안전 장치 -> action dict
```

전략을 바꿔도 같은 상황에 적용되는 게임 규칙은 항상 같아야 합니다. 규칙을 처리하는 코드와 전략을 정하는 코드를 분리해 두면 어떤 변경 때문에 점수가 달라졌는지 추적하기 쉽습니다.

## **1. 게임을 한 장으로 보기**

Maze Crawler에서는 남쪽 경계가 계속 올라옵니다. Factory는 이 경계를 피해 북쪽으로 이동하면서 에너지도 확보해야 합니다. 아무리 많은 에너지를 모아도 경계에 휩쓸리기 전에 다른 로봇이 쓸 수 있는 곳으로 옮기지 못하면 소용이 없습니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-05-17-maze-crawler-structure-baseline/fig-01-map-memory.png" alt="Maze Crawler unit roles: factory, scout, worker, and miner" width="88%">
</p>

| 유닛 | 역할 | 주의할 점 |
|---|---|---|
| Factory | 핵심 유닛 | 잃으면 episode가 끝납니다. 로봇을 만드는 턴에는 북쪽으로 이동할 수 없습니다. |
| Worker | 벽 제거 | 벽을 제거해 factory가 지나갈 길을 확보합니다. |
| Scout | 정찰과 운반 | Crystal을 찾은 뒤 모은 에너지를 다른 로봇에 전달해야 합니다. |
| Miner | 자원 생산 | Mine에서 생산한 에너지를 회수해야 투자한 만큼 이득을 볼 수 있습니다. |

따라서 매 턴 두 가지를 확인합니다.

| Loop | 핵심 질문 | 흔한 실패 |
|---|---|---|
| 생존 루프 | Factory가 scroll boundary 위에서 충분한 margin을 유지할 수 있나요? | build, side-step, idle이 너무 많아 북쪽 진행이 늦어집니다. |
| 에너지 루프 | 모은 에너지가 사라지기 전에 로봇에게 전달되나요? | scout가 에너지를 회수하기 전에 사라지거나, mine energy가 회수되지 못합니다. |

먼저 factory와 남쪽 경계 사이에 몇 줄의 여유가 있는지 계산합니다. 이 값을 factory margin이라고 부르겠습니다.

$$
m_t = \operatorname{row}(\text{factory}_t) - \operatorname{southBound}_t
$$

$m_t$가 작아지면 factory가 북쪽으로 빠져나갈 경로부터 확보합니다. 자원을 계속 모으더라도 이 경로를 막거나 이동을 늦추는 행동은 미뤄야 합니다.

## **2. Greedy agent가 이동 기회를 놓치는 이유**
{: id="2-greedy-에이전트가-깨지는-이유" }

가장 간단한 greedy baseline부터 생각해 보겠습니다.

```text
북쪽으로 이동하고, 가까운 crystal을 먹고, 에너지가 되면 build한다.
```

가까운 crystal이라면 잠깐 들러 에너지를 얻고 로봇을 한 대 더 만들 수도 있습니다. 하지만 옆으로 한 칸 가는 동안에도 남쪽 경계는 올라옵니다. Crystal을 챙긴 뒤에도 북쪽으로 빠져나갈 길이 남아 있을까요?

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-05-17-maze-crawler-structure-baseline/fig-02-greedy-vs-survival.png" alt="Greedy play versus survival-first play in Maze Crawler" width="88%">
</p>

| Greedy 습관 | 숨은 비용 | 대응 |
|---|---|---|
| 에너지가 모이면 바로 build | Factory가 북쪽으로 이동할 기회를 한 번 놓칩니다. | move-first gate와 margin band로 이동부터 해야 할 때를 구분합니다. |
| 보이는 crystal을 모두 쫓아감 | worker와 scout가 대열에서 벗어나 제 역할을 못 할 수 있습니다. | 역할과 pressure state에 따라 target 점수를 다르게 매깁니다. |
| 인접하면 바로 transfer | 에너지를 다 넘긴 로봇이 통로를 막을 수 있습니다. | transfer ledger로 전달량을 기록하고 통로가 비는지 확인합니다. |
| 모든 node를 transform | mine에서 얻은 에너지를 로봇이 제때 회수하지 못할 수 있습니다. | mine의 lifetime과 carrier ETA를 비교해 회수할 시간이 있는지 확인합니다. |
| 현재 시야만 신뢰 | 앞서 확인한 벽, node, mine이 시야에서 사라지면 경로 계산에서 빠집니다. | world memory에 이전 관측값을 저장합니다. |
| 벽을 만나면 무조건 side-step | 당장 벽은 피하지만 북쪽으로 이동할 시간을 잃습니다. | 돌아갈 길을 찾고 jump로 넘을 수 있는지도 확인합니다. |

운영 원칙은 다음과 같습니다.

> **행동을 고르기 전에 그 행동으로 다른 로봇이 무엇을 할 수 없게 되는지도 확인합니다.**

그래서 이 baseline은 기본 봇보다 행동을 검증하는 데 더 많은 코드를 씁니다. 실제로는 허용되지 않는 이동을 시도하거나, 오래된 지도 정보를 믿거나, 아군 로봇이 길을 막거나, factory가 이동할 턴을 낭비하면서 자주 손해를 봅니다.

## **3. module 지도**
{: id="3-모듈-지도" }

구현은 `main.py` 하나로 제출 가능한 agent 형태입니다. 코드는 길지만, 구조는 비교적 단순합니다.

| module | 핵심 질문 | 존재 이유 |
|---|---|---|
| 공통 정의 | 모든 층이 공유할 기본 어휘는 무엇인가요? | unit type, wall bit, direction, action name, profile parameter, dataclass를 정리합니다. |
| 규칙/물리 처리 | 게임 엔진은 무엇을 허용하나요? | 이동, 벽, cooldown, scroll timing, combat danger, upkeep affordability를 다룹니다. |
| world model | fog가 가린 뒤에도 무엇을 알고 있나요? | map memory, resource, mine, visible robot, assignment를 유지합니다. |
| 경로와 목표 | 어떤 유용한 목표가 도달 가능한가요? | 제한된 BFS, factory route probe, frontier, crystal, unload cell, wall job을 만듭니다. |
| 전략과 안전 계획 | 각 robot은 어떤 합법 행동을 해야 하나요? | factory floor, worker vanguard, scout ferry, mine hook, reservation, normalization을 담당합니다. |
| 진입점 | Kaggle은 agent를 어떻게 호출하나요? | `compute_actions(...)`, `agent(obs, config)`, player별 state storage를 제공합니다. |

**보드에서 확인한 사실**과 **policy가 선호하는 행동**을 분리합니다. 그래야 scout의 기준값을 바꿔도 벽 판정은 그대로이고, worker의 행동을 바꿔도 경계의 이동 속도를 추정하는 방식은 달라지지 않습니다.

<details markdown="1">
<summary>코드: 공유 dataclass</summary>

```python
@dataclass(frozen=True)
class Robot:
    uid: str
    rtype: int
    col: int
    row: int
    energy: int
    owner: int
    move_cd: int = 0
    jump_cd: int = 0
    build_cd: int = 0

    @property
    def pos(self):
        return (self.col, self.row)


@dataclass
class Target:
    """High-level intent candidate before primitive action commitment."""

    kind: str
    pos: tuple[int, int]
    score: float


@dataclass(frozen=True)
class RouteQuality:
    """Factory route summary used to price tempo before building units."""

    action: str | None
    next_pos: tuple[int, int] | None
    exists: bool
    uses_jump: bool
    north_gain: int
    margin_surplus: int
    blocked: bool


@dataclass(frozen=True)
class SafetyDecision:
    """Pure factory-destination evaluation result."""

    ok: bool
    forced_actions: dict
    forced_reserved_next: dict
    reserved_next: set
    sacrifice_uids: set
    reason: str = ""
```

</details>

## **4. 게임 규칙: 먼저 가능 여부를 고정합니다**

Maze Crawler에서 먼저 고정해야 할 규칙은 다음과 같습니다.

| 규칙 | 결과 |
|---|---|
| 스크롤 경계 | Factory가 이동할 턴을 다른 일에 쓰면 경계에 따라잡힐 수 있습니다. |
| 벽은 간선 정보 | 이동 가능성은 현재 cell의 wall bit와 이웃 cell의 반대쪽 bit에 의존합니다. |
| 쿨다운 | 경로가 열려 있어도 cooldown이 끝나야 이동할 수 있습니다. |
| 행동 전 upkeep | upkeep을 감당할 수 없는 로봇에는 idle만 허용합니다. |
| 전투 순위 | enemy cell에서 턴을 끝내면 robot이 파괴될 수 있습니다. |
| Jump 쿨다운 | 지금 jump로 시간을 벌면 cooldown이 끝날 때까지 다시 jump로 탈출할 수 없습니다. |

경기가 진행될수록 남쪽 경계가 빠르게 올라옵니다. 같은 거리라도 후반에는 대처할 시간이 더 짧으므로 진행 단계에 따라 위험 구간을 넓힙니다.

$$
d_t =
d_0
+
\left\lfloor
b \cdot
\min\left(1,\frac{t}{T_{\text{ramp}}}\right)
\right\rfloor
$$

여기서 $d_0$는 기본 danger gap, $b$는 ramp bonus, $T_{\text{ramp}}$는 scroll ramp가 끝나는 시점입니다.

<details markdown="1">
<summary>코드: scroll과 wall 규칙</summary>

```python
def action_ready(cd):
    # Cooldowns tick before action validation.
    return int(cd or 0) <= 1


def dynamic_danger_gap_for_step(step, config):
    ramp = int(cfg(config, "scrollRampSteps", 400))
    progress = min(1.0, max(0.0, float(step) / max(1, ramp)))
    return SCROLL_DANGER_GAP + int(SCROLL_DANGER_RAMP_BONUS * progress)


def step_pos(pos, direction, distance=1):
    dc, dr, _ = DIRS[direction]
    return pos[0] + dc * distance, pos[1] + dr * distance


def known_edge_blocked(world, pos, direction):
    """Return True if either known side of an edge has the wall bit set."""
    if direction not in DIRS:
        return False
    _, _, bit = DIRS[direction]
    wall = world.wall_at(pos)
    if wall is not None and (wall & bit):
        return True
    nxt = step_pos(pos, direction)
    if not world.in_bounds(nxt):
        return False
    opposite_wall = world.wall_at(nxt)
    if opposite_wall is None:
        return False
    opposite_bit = DIRS[OPPOSITE[direction]][2]
    return bool(opposite_wall & opposite_bit)
```

</details>

규칙 처리부는 전략의 우선순위를 매기지 않습니다. 단지 다음 질문에 답합니다.

```text
이 robot은 움직일 수 있는가?
upkeep을 낸 뒤에도 행동할 수 있는가?
edge가 막혀 있는가?
도착 칸이 이미 예약되어 있는가?
enemy와 충돌해 파괴되는가?
```

이렇게 하면 전략을 바꾸더라도 어떤 행동이 가능한지 판단하는 기준은 유지됩니다.

## **5. 월드 모델**

매 턴 들어오는 관측값에는 지금 보이는 칸의 정보만 들어 있습니다. 하지만 길을 찾거나 자원 회수를 판단하려면, 이전에 봤던 벽과 node, mine 정보도 계속 써야 합니다. 그래서 현재 관측과 과거 기억을 따로 관리합니다.

world model은 다음을 저장합니다.

| 기억 항목 | 역할 |
|---|---|
| 벽 기억 | 본 wall bit를 저장하고 반대편 edge 정보도 함께 맞춥니다. |
| Node 기억 | 발견한 mineable node를 기억합니다. |
| Mine 기록 | 마지막 관측 시점 이후 시야 밖에서 생산됐을 에너지를 추정합니다. |
| 현재 시야 | 지금 보이는 칸의 crystal과 아군과 적군 로봇을 추적합니다. |
| 배정 기억 | target switching을 줄입니다. |
| Robot 기록 | movement pattern과 stale unit을 파악하는 데 도움을 줍니다. |

이 분리가 중요합니다.

```text
월드 모델은 묻습니다: 우리는 무엇을 알고 있는가?
전략층은 묻습니다: 그 지식으로 무엇을 할 것인가?
```

World model은 지도의 대칭성도 활용합니다. 한쪽에서 벽을 발견하면 대칭 위치에도 벽이 있다고 추정해 기록합니다. 나중에 직접 관측한 결과가 다르면 추정값을 새 관측값으로 교체합니다.

<details markdown="1">
<summary>코드: memory update와 reciprocal wall</summary>

```python
class WorldModel:
    """Observation normalizer and durable memory."""

    def __init__(self, obs, config, state_store=None):
        self.obs = to_plain_dict(obs)
        self.config = to_plain_dict(config)
        self.state_store = STATE_BY_PLAYER if state_store is None else state_store
        self.player = int(self.obs.get("player", 0))
        self.width = int(cfg(self.config, "width", 20))
        self.height = int(cfg(self.config, "height", 20))
        self.step = self._infer_step()
        self.south = self._infer_south_bound()
        self.north = self._infer_north_bound()
        self.state = self._state_for_player()

        self.own = {}
        self.enemies = {}
        self.own_positions = {}
        self.enemy_positions = {}
        self.visible_crystals = {}
        self.visible_nodes = set()
        self.visible_cells = set()
        self.factory = None

        self.update_memory()

    def update_memory(self):
        self._read_robots()
        self._read_visible_cells()
        self._read_walls()
        self._read_resources()
        self._prune_memory()

    def _read_walls(self):
        walls = self.obs.get("walls") or []
        observed = {}
        for idx, wall in enumerate(walls):
            wall = int(wall)
            if wall < 0:
                continue
            pos = (idx % self.width, self.south + idx // self.width)
            if self.in_bounds(pos):
                observed[pos] = wall
                self.state["known_walls"][pos] = wall

        # A wall is an edge fact. If one side is observed and the opposite
        # cell is remembered, synchronize the reciprocal bit.
        for pos, wall in observed.items():
            for direction, (_, _, bit) in DIRS.items():
                nxt = step_pos(pos, direction)
                if not self.in_bounds(nxt) or nxt in observed:
                    continue
                if nxt not in self.state["known_walls"]:
                    continue
                opposite_bit = DIRS[OPPOSITE[direction]][2]
                neighbor_wall = int(self.state["known_walls"][nxt])
                if wall & bit:
                    neighbor_wall |= opposite_bit
                else:
                    neighbor_wall &= ~opposite_bit
                self.state["known_walls"][nxt] = neighbor_wall
```

</details>

시야 밖에 있는 mine에서도 에너지가 계속 쌓일 수 있습니다. 이때 예상 생산량은 갱신하되 `last_seen`은 그대로 둡니다. 그 칸을 직접 다시 봐야 마지막 관측 시각을 바꿀 수 있습니다.

## **6. 경로 탐색과 후보 목표**

목적지를 정한 다음에는 그곳으로 가려면 이번 턴에 어느 방향으로 움직여야 할지 계산합니다. 행동을 정할 수 있는 시간이 제한돼 있어 탐색 범위를 제한한 BFS를 씁니다.

```text
목표 탐색이 너무 비싸면,
턴 제한 시간을 넘기기보다 가까운 안전 이동으로 낮춥니다.
```

경로 탐색층은 다음을 만듭니다.

| 경로 탐색 블록 | 목적 |
|---|---|
| BFS 첫걸음 | 목표로 가는 경로 중 이번 턴에 실제로 이동할 수 있는 방향을 찾습니다. |
| Factory route 확인 | 칸을 예약하기 전에 factory가 북쪽으로 전진할 경로가 남는지 확인합니다. |
| Jump 고려 route | wall 때문에 일반 이동이 막힐 때 jump가 tempo를 지킬 수 있는지 봅니다. |
| Frontier 탐색 | 이미 관측한 칸 중 아직 보지 못한 영역과 맞닿은 칸을 찾습니다. |
| 목표 후보 생성 | crystal, unload cell, wall job, node job, mine harvest, vanguard position을 생성합니다. |
| 목표 고정성 | 비슷한 target 사이에서 계속 바뀌는 현상을 줄입니다. |

경로를 찾을 때는 대개 아군 로봇이 있는 칸을 피합니다. 다만 miner가 `TRANSFORM`으로 사라지는 시점은 로봇이 이동하기 전입니다. 따라서 carrier는 같은 턴에 miner가 비운 칸으로 들어갈 수 있습니다.

<details markdown="1">
<summary>코드: bounded BFS</summary>

```python
def bfs_first_step_and_distance(
    world,
    robot,
    goals,
    reserved_next,
    max_nodes=MAX_BFS_NODES,
    allow_occupied_goal=False,
):
    goals = set(goals)
    if not goals:
        return None, None, None
    start = robot.pos
    if start in goals:
        return "IDLE", start, 0

    queue = deque([start])
    first_dir = {start: None}
    distance = {start: 0}
    seen = {start}
    nodes = 0

    while queue and nodes < max_nodes:
        cur = queue.popleft()
        nodes += 1
        for direction, nxt in world.neighbors(cur, allow_unknown_target=False):
            if nxt in seen:
                continue
            if nxt != start and nxt in reserved_next:
                continue
            if allow_occupied_goal and nxt in goals:
                if crush_danger(robot, world.enemy_at(nxt)):
                    continue
                return direction if cur == start else first_dir[cur], nxt, distance[cur] + 1
            if nxt != start and nxt in world.own_positions:
                continue
            if crush_danger(robot, world.enemy_at(nxt)):
                continue
            seen.add(nxt)
            first_dir[nxt] = direction if cur == start else first_dir[cur]
            distance[nxt] = distance[cur] + 1
            if nxt in goals:
                return first_dir[nxt], nxt, distance[nxt]
            queue.append(nxt)
    return None, None, None
```

</details>

이 함수는 경로가 있는지, 있다면 어느 방향으로 첫발을 떼야 하는지만 알려 줍니다. 그 경로를 따라 crystal을 주우러 갈 만한지는 전략층에서 판단합니다.

## **7. 자원 전환: Scout, Transfer, Miner**

에너지를 모으는 데 성공해도 로봇이 제때 쓸 수 있어야 점수로 이어집니다. 그래서 crystal 수집, transfer, mine transform의 효과를 서로 다른 기준으로 판단합니다.

### Scout Ferry

Scout는 멀리까지 탐색하고 crystal을 빠르게 모읍니다. 다만 factory와 멀리 떨어진 곳에서 많은 에너지를 잃을 위험도 큽니다. 더 탐색할 만한 곳이 없고 모은 에너지가 충분하다면 unload로 전환합니다.

```text
scout energy가 높고 forward value가 약하면:
    factory unload cell 쪽으로 돌아간다.
```

명시적인 threshold를 둡니다.

| parameter | 의미 |
|---|---|
| `SCOUT_RETURN_ENERGY` | 완만하게 복귀를 유도하는 기준입니다. |
| `SCOUT_FORCE_RETURN_ENERGY` | 강제로 복귀시키는 기준입니다. |
| `UNLOAD_FRACTION` | capacity 대비 회수 압력이 얼마나 큰지 나타냅니다. |
| `ENABLE_MARGIN_SURPLUS_SCOUT` | Route margin이 충분할 때만 scout를 허용합니다. |

### Transfer

Transfer는 제자리에서 실행하지만 두 가지 변화를 일으킵니다.

1. 에너지를 보유한 로봇이 바뀝니다.
2. 에너지를 넘긴 로봇이 움직이지 못해 길을 막을 수 있습니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-05-17-maze-crawler-structure-baseline/fig-03-transfer.png" alt="Unsafe transfer versus safer transfer in Maze Crawler" width="88%">
</p>

따라서 transfer를 결정할 때는 남은 에너지와 로봇의 위치를 함께 봅니다. 다음 턴에 factory가 새 로봇을 만들 수 있도록 에너지를 전달하면 유용하지만, 에너지를 다 쓴 로봇이 factory의 통로에 남으면 오히려 손해입니다.

이미 확정한 행동도 고려합니다. Factory가 이번 턴에 build를 확정했다면 이후에 받은 에너지는 그 build에 쓰지 못합니다. 다음 build까지는 cooldown도 남아 있으므로 급하지 않다면 전달을 미루는 편이 좋습니다. TRANSFER는 벽 너머로 쓸 수 없고, 수신 로봇이 더 받을 수 있는 한 송신 로봇의 에너지를 전부 넘깁니다. 양을 직접 지정할 수 없으므로 누가 언제 어느 칸에서 전달할지 결정해야 합니다.

### Miner Transform

Miner가 node를 mine으로 바꾸는 데는 비용이 듭니다. 남쪽 경계가 올라오기 전에 운반 로봇이 mine까지 가서 생산된 에너지를 가져와야 그 비용을 회수할 수 있습니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-05-17-maze-crawler-structure-baseline/fig-04-transform.png" alt="Good transform versus risky transform in Maze Crawler" width="88%">
</p>

현재 설정은 `MINER_TARGET_COUNT = 0`입니다. Miner를 쓰지 않는 조건에서 먼저 factory가 탈출 경로를 얼마나 안정적으로 확보하는지 확인합니다.

## **8. Factory tempo 관리**

가장 아껴야 하는 자원은 factory가 움직일 수 있는 턴입니다. Factory가 제자리에 있는 동안에도 남쪽 경계는 계속 올라옵니다.

Factory의 다음 행동을 두 가지 방식으로 계산합니다.

1. **Floor candidate**는 생존에 필요한 이동 경로부터 확보합니다.
2. **Complete candidate**는 경로를 확보한 뒤 남은 여유를 지원이나 정찰에 씁니다.

선택 규칙은 다음과 같습니다.

$$
a_F =
\begin{cases}
a_{\text{floor}}, & \text{route blocked or margin pressure is high}\\
a_{\text{complete}}, & \text{route healthy and margin surplus available}
\end{cases}
$$

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-05-17-maze-crawler-structure-baseline/fig-05-opening-choice.png" alt="Scout-first opening versus worker-first opening in Maze Crawler" width="88%">
</p>

처음부터 통로가 열려 있으면 scout를 먼저 만들어 주변을 살펴볼 수 있습니다. 길이 막혔거나 갈림길이 적으면 worker부터 만들어 벽을 치우는 편이 유리할 수 있습니다. 첫 행동을 미리 정해 두기보다 실제로 확보한 경로를 보고 결정합니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-05-17-maze-crawler-structure-baseline/fig-06-jump-tradeoff.png" alt="Side-step versus jump north tradeoff in Maze Crawler" width="88%">
</p>

Jump를 쓰면 북쪽으로 빠르게 이동할 수 있지만 다시 쓸 때까지 기다려야 합니다. 남쪽 경계가 가까워지면 적극적으로 쓰고, 우회로가 있거나 worker가 벽을 치워 줄 수 있으면 나중을 위해 아껴 둡니다.

<details markdown="1">
<summary>코드: factory floor와 complete candidate 선택</summary>

```python
def factory_policy(self, robot):
    wall = self.world.current_wall(robot)
    gap = robot.row - self.world.south
    danger = self.dynamic_danger_gap()
    emergency = gap <= danger

    route_quality = self.factory_route_quality(
        robot,
        emergency=emergency,
        apply=False,
    )
    floor = self.factory_floor_candidate(robot, wall, route_quality, emergency)
    if self.factory_floor_pressure(robot, route_quality):
        return floor

    complete = self.factory_complete_candidate(robot, wall, route_quality, emergency)
    if complete is not None:
        return complete
    return floor


def factory_floor_pressure(self, robot, route_quality):
    return (
        route_quality.blocked
        or route_quality.margin_surplus <= FACTORY_FLOOR_PRESSURE_SURPLUS
        or self.front_worker_is_doing_wall_job(robot)
        or (
            route_quality.uses_jump
            and route_quality.margin_surplus <= FACTORY_FLOOR_PRESSURE_SURPLUS + 3
        )
    )
```

</details>

이 설정의 이름은 다음과 같습니다.

```python
PROFILE = "baseline_route_floor_hybrid"
```

이 설정에서는 북쪽으로 빠져나갈 경로를 먼저 확보하고 여유가 남는 만큼만 자원을 수집합니다.

{% include interactive/article-lab.html id="games-maze-tempo" %}

## **9. 전략층과 안전 계획**

전략층에서 정한 목표를 실제 행동으로 옮길 때는 로봇끼리 경로가 겹치는지, 이동에 필요한 자원이 충분한지 확인합니다.

예를 들어 factory가 북쪽으로 움직일 수 있어도 worker가 먼저 그 칸을 차지하면 계획은 어긋납니다.

| 목표 | 실행을 방해하는 조건 |
|---|---|
| Factory를 북쪽으로 이동 | 아군 worker가 목적지를 막습니다. |
| Scout의 에너지 회수 | transfer를 마친 scout가 에너지를 다 써서 통로에 멈춰 섭니다. |
| 벽 제거 | Worker의 에너지가 upkeep과 벽 제거 비용을 모두 감당하기에 부족합니다. |
| Mine에서 에너지 회수 | Carrier의 이동 경로가 다른 로봇이 예약한 칸과 겹칩니다. |
| Jump로 탈출 | Cooldown이 끝나지 않았거나 착지할 칸이 위험합니다. |

Planner는 factory와 남쪽 경계에 가까운 로봇의 행동부터 정합니다. 이들이 먼저 이동할 칸을 예약하면 나머지 로봇은 그 칸을 피해서 경로를 정합니다.

<details markdown="1">
<summary>코드: planning order, reservation, normalization</summary>

```python
def plan(self):
    danger = self.dynamic_danger_gap()
    self.planned_special_actions = self.preplan_special_actions()

    robots = sorted(
        self.world.own.values(),
        key=lambda robot: (
            0 if robot.rtype == FACTORY else 1 if robot.row - self.world.south <= danger else 2,
            0 if robot.rtype == WORKER else 1 if robot.rtype == MINER else 2 if robot.rtype == SCOUT else 3,
            robot.row,
            robot.uid,
        ),
    )

    for robot in robots:
        if robot.uid in self.forced_actions:
            action, next_pos = self.forced_actions[robot.uid]
            self.commit(robot, action, next_pos)
            continue
        if robot.uid in self.planned_special_actions:
            action, next_pos = self.planned_special_actions[robot.uid]
            self.commit(robot, action, next_pos)
            continue
        if self.expired():
            self.commit(robot, "IDLE", robot.pos)
            continue
        action, next_pos = self.policy_action(robot)
        self.commit(robot, action, next_pos)

    self.world.state["last_actions"] = dict(self.actions)
    return self.actions


def commit(self, robot, action, next_pos):
    action, next_pos = self.normalize_action(robot, action)
    self.actions[robot.uid] = action

    if action in DIRS or action.startswith("JUMP_"):
        self.reserved_next.add(next_pos)
    elif action in {"BUILD_SCOUT", "BUILD_WORKER", "BUILD_MINER"}:
        self.reserved_next.add(robot.pos)
        self.reserved_next.add(step_pos(robot.pos, "NORTH"))
    elif action == "TRANSFORM":
        # The miner disappears before movement, so the cell is not reserved.
        pass
    else:
        self.reserved_next.add(robot.pos)
```

</details>

안전 계획층은 유효하지 않은 action을 `IDLE`로 정규화합니다. 실행할 수 없는 행동을 그대로 전달하면 게임 엔진에서 오류가 날 수 있기 때문입니다.

## **10. Action 반환부**

Kaggle이 호출하는 진입점은 일부러 작게 둡니다. 핵심 계획 로직은 `compute_actions(...)`에서 따로 테스트할 수 있고, `agent(obs, config)`는 공유 state store를 연결해 결과만 돌려줍니다.

<details markdown="1">
<summary>코드: 대회 제출용 진입점</summary>

```python
def compute_actions(obs, config, started, state_store=None, strategy_cls=None):
    deadline = started + SOFT_ACT_DEADLINE
    try:
        world = WorldModel(obs, config, state_store=state_store)
        strategy_type = Strategy if strategy_cls is None else strategy_cls
        strategy = strategy_type(world, started, deadline)
        actions = strategy.plan()
        return {uid: action for uid, action in actions.items() if uid in world.own}
    except Exception:
        try:
            player = int(to_plain_dict(obs).get("player", 0))
            store = STATE_BY_PLAYER if state_store is None else state_store
            store[player] = fresh_state(player)
        except Exception:
            pass
        return {}


def agent(obs, config):
    return compute_actions(obs, config, time.perf_counter())
```

</details>

두 가지는 특히 유지할 가치가 있습니다.

| 구조 | 이유 |
|---|---|
| `state_store` 주입 | 테스트에서 memory를 격리할 수 있습니다. |
| `strategy_cls` 주입 | 규칙 처리와 safety를 유지한 채 policy만 바꿔 실험할 수 있습니다. |

이 구조 덕분에 단일 bot을 넘어 실험용 기반으로 쓸 수 있습니다.

## **11. 규칙 단위 검증**

한 경기의 점수는 변동이 큽니다. 전략을 비교하기 전에 규칙별 검사를 실행해 tuning 과정에서 항상 유지돼야 하는 조건이 깨지지 않았는지 확인합니다.

| 검사 묶음 | 보호하는 것 |
|---|---|
| Factory 생존 | route-first 쿨다운 처리, floor-candidate 압력, 안전한 jump |
| Worker 작업 | wall 방향, corridor 개방, vanguard 이동, 보호된 refuel |
| Scout 경제 | 한 scout의 목표 수, active scout 보충, 고에너지 복귀 |
| Mine 운영 | 변환 시점, 시야 밖의 에너지 생산량, carrier 도착 가능성, 변환과 같은 턴에 회수할 수 있는지 확인 |
| Transfer 정책 | 에너지를 소진한 로봇이 길을 막지 않는지, 이미 정한 build와 경로 확보에 필요한 에너지가 남는지 확인 |
| 제출 파일 | compile 성공과 `main.py` / `submission.py` source 동기화 |

규칙 검사에 실패했다면 점수를 해석하기 전에 원인부터 찾아야 합니다. 규칙을 잘못 구현해서 생긴 문제를 전략의 약점으로 오인할 수 있기 때문입니다.

생성된 agent는 독립 실행 가능한 제출 파일로 복사합니다.

```python
Path("submission.py").write_text(Path("main.py").read_text())
```

그리고 제출 파일을 import할 수 있는지, source가 동기화되어 있는지 확인합니다.

## **12. 평가 지표**

전략을 비교할 때는 seed가 같은 경기끼리 짝을 지어 다음 차이를 계산합니다.

$$
d_i = R_i^{\text{candidate}} - R_i^{\text{baseline}}
$$

짝별 보상 차이의 평균과 95% 신뢰구간을 다음 식으로 추정합니다.

$$
CI_{95}
\approx
\bar d
\pm
1.96 \frac{s_d}{\sqrt{N}}
$$

여기서 N은 서로 독립인 seed 쌍의 수이고, 표준편차는 각 쌍에서 계산한 보상 차이로 구합니다. 같은 seed로 두 전략을 한 번씩 실행하면 경기는 두 번이지만 차이는 하나만 얻습니다. 이 근사 구간이 0을 포함한다면 어느 전략의 평균 보상이 더 높은지 아직 분명하지 않습니다.

보상 차이로는 어느 전략이 더 나았는지 알 수 있습니다. 어디서 실패했는지 알아보려면 replay 지표를 함께 봐야 합니다.

| 실패 모양 | 먼저 볼 지표 | 가능한 조정 |
|---|---|---|
| Factory가 일찍 죽음 | `factory_min_margin`, `factory_death_step`, `factory_build_when_route_exists` | floor candidate가 더 자주 우선되게 합니다. |
| 경로가 열려도 전진이 느림 | `factory_idle_when_route_exists`, side-step streak, route cooldown turn | route scoring 또는 worker vanguard support를 개선합니다. |
| Scout 성능이 낮음 | `scout_build_margin_surplus`, `scout_energy_ge_90_turns`, `scout_transfer_count` | scout surplus threshold를 높이거나 floor run에서 scout를 끕니다. |
| Worker가 너무 빨리 나옴 | `factory_build_count`, first worker timing | long route가 막혔거나 dead end에 가까울 때만 worker를 만듭니다. |
| Worker가 벽을 제거하기 전에 에너지를 소진함 | `worker_energy_below_threshold`, failed wall-removal turns, refuel count | route-critical refuel budget을 비교합니다. |
| 위험할 때 jump를 쓸 수 없음 | `noncritical_north_wall_jump_count`, `jump_cd_unavailable_in_danger_count` | 급하지 않은 상황에서는 jump를 아낍니다. |
| Transfer가 점수를 해침 | `factory_worker_refuel_count`, estimated overflow, worker wall action after refuel | refuel purpose gate 또는 overflow budget을 조입니다. |
| 많은 action이 IDLE로 정규화됨 | `normalized_to_IDLE_count` | legality, cooldown, reservation, target conflict를 확인합니다. |

진단 트리는 단순하게 유지합니다.

```text
Factory margin이 무너졌는가?
    yes -> floor candidate가 override되었는지 본다.
    no  -> worker가 route를 열어두지 못했는가?
        yes -> route-critical refuel과 worker wall targeting을 조정한다.
        no  -> scout energy가 안전하게 돌아왔는가?
            no  -> scout surplus / return threshold를 조인다.
            yes -> 이후 economy hook을 고려한다.
```

북쪽으로 갈 경로를 자주 잃는다면 생존 전략부터 조정합니다. Factory가 살아남는데도 점수가 낮다면 수집한 에너지를 얼마나 회수했는지 확인합니다. 두 부분이 안정된 뒤에도 점수가 오르지 않으면 자원 운영 전략을 개선합니다.

## **13. 이 baseline의 역할**
{: id="13-이-베이스라인의-역할" }

Maze Crawler를 위한 실용적인 rule-based 기반은 다음 요소들로 구성됩니다.

| 기반 요소 | 가능해지는 것 |
|---|---|
| 규칙에 맞는 엔진 처리 | 전략을 바꿔도 cooldown, wall, upkeep, collision 규칙을 그대로 적용합니다. |
| 오래 유지되는 world memory | Fog 속 사실을 계획에 쓰되, 오래된 추정을 방금 본 정보처럼 과신하지 않습니다. |
| 제한된 pathing | Action timeout 안에 탐색을 끝내도록 BFS가 확장하는 칸 수를 `max_nodes`로 제한합니다. |
| Factory floor policy | 자원 수집을 미뤄야 할 때에도 생존을 위한 행동을 선택할 수 있습니다. |
| Safety shield | 계획을 실행할 때 각 행동이 게임 규칙을 지키는지 확인합니다. |
| 규칙 검사 | 변동이 큰 점수 비교 전에 실험을 걸러낼 수 있습니다. |

이 baseline을 기준으로 전략을 하나씩 바꾸면 어떤 변화가 실제로 점수를 높였는지 확인할 수 있습니다.

다음 실험은 자연스럽게 이어집니다.

1. factory floor와 complete candidate selector를 조정합니다.
2. paired seed에서 scout surplus threshold를 비교합니다.
3. route survival이 안정된 뒤에만 miner hook을 켭니다.
4. wall-block loss와 resource-conversion loss를 분리하는 replay metric을 추가합니다.
5. 규칙 처리부는 유지한 채 worker vanguard policy만 바꿔 테스트합니다.

마지막 교훈은 첫 규칙과 같습니다.

> **Maze Crawler에서는 안전하게 이동할 경로를 확보해 살아남아야 모아 둔 에너지도 쓸 수 있습니다.**
