---
title: "A* 알고리즘: 남은 비용을 추정해 최적 경로 찾기"
description: "진흙길로 네 걸음, 잔디로 여섯 걸음. 어느 쪽이 더 나을까요? A*가 모든 길을 가 보지 않고도 가장 싼 경로를 찾는 원리를 지도에서 확인해 보세요."
date: 2026-10-24 09:00:00 +0900
categories: ["Data Structure & Algorithm"]
tags: [search-algorithms, a-star, algorithms, breadth-first-search, depth-first-search, dijkstra, heuristics, pathfinding, python]
math: true
interactive_labs: [pathfinding, search-unweighted, search-dijkstra, search-astar, astar-proof, astar-workshop]
pin: false
topic: search-algorithms
lang: ko
translation_key: a-star-from-scratch
image:
  path: /assets/img/posts/2026-10-24-astar-from-scratch/cover-astar.png
  alt: "같은 지도에서 Dijkstra는 55칸, A*는 23칸을 살펴봤습니다. 두 경로의 비용은 모두 16입니다."
  width: 1960
  height: 1120
  fit: contain
  hide_caption: true
---

[Read in English]({{ site.baseurl }}/posts/A-Star-From-Scratch/) / [실행 가능한 Python notebook]({{ site.baseurl }}/assets/notebooks/astar-from-scratch-ko.ipynb)

배달할 곳이 바로 네 칸 앞에 있습니다. 그런데 마침 비가 와서 가운데 세 칸이 전부 진흙탕입니다. 위아래로는 잔디가 깔려 있고요. **그냥 가로질러 갈까요, 아니면 잔디를 밟으며 돌아갈까요?**

출발점 S에서 목적지 G까지 상하좌우로 한 칸씩 움직일 수 있습니다. 한 칸을 옮길 때마다 얼마나 힘이 드는지 비용으로 나타내 봅시다. 잔디에 들어가면 1, 진흙에 들어가면 5가 듭니다. 출발할 때는 비용이 들지 않고, 마지막에 G를 밟을 때는 잔디와 똑같이 1이 듭니다. 먼저 길을 고른 다음 진흙 한 칸을 지나는 비용을 바꿔 보세요.

{% include interactive/article-lab.html id="astar-mud" %}

곧장 가면 네 걸음이면 되지만 비용은 `5 + 5 + 5 + 1 = 16`입니다. 반면 위로 한 칸 올라가 오른쪽으로 네 칸을 간 뒤 한 칸 내려오면 여섯 걸음에 비용은 6밖에 들지 않습니다. 그런데 땅이 말라서 진흙을 밟아도 1밖에 안 든다면 굳이 두 걸음 더 걸을 이유가 없겠죠.

진흙 한 칸을 지나는 비용을 $c$라고 하면 $3c+1=6$일 때 두 경로의 비용이 같습니다. 즉 $c>5/3$이면 돌아가는 편이 낫습니다. 실습에서는 값을 0.1씩 바꿀 수 있으니 1.6과 1.7을 비교해 보세요. 어느 쪽이 더 싼지 뒤바뀝니다. 그런데 혹시 이 둘보다 더 좋은 길도 있지 않을까요?

직진하지 않으면 적어도 여섯 걸음은 걸어야 합니다. 위로 한 칸 올라가면 나중에 다시 내려와야 하고, 왼쪽으로 한 칸 가면 오른쪽으로 그만큼 더 가야 하니까요. 한 걸음에 최소 1이 들므로 그런 길은 아무리 잘 골라도 비용이 6보다 작을 수 없습니다. **다른 길을 일일이 따라가 보지 않고도 그중에 더 나은 길이 없다는 걸 알아낸 셈입니다.**

가로와 세로가 각각 천 칸인 지도라면 이렇게 눈으로 우회로를 찾기는 어렵습니다. 그래도 길을 찾다가 같은 질문을 던질 수는 있습니다. 여기서부터 목적지까지 최대한 수월하게 간다고 해도, 이미 찾아둔 길보다 비용이 덜 들 수 있을까요? A\*(에이 스타)는 이 질문을 바탕으로 다음에 살펴볼 곳을 고릅니다.

## 1. 탐색 대상과 표현 방법
{: id="1-탐색의-대상부터-정하자" }

### 1.1 State, edge, path

**State**는 다음에 어떤 행동을 할 수 있고 비용이 얼마나 드는지 판단하는 데 필요한 정보를 코드로 표현한 것입니다. 단순한 지도라면 좌표 `(x, y)`만 있어도 충분합니다. 열쇠로 문을 여는 미로라면 `(x, y, keys)`처럼 열쇠 보유 여부도 기록해야 합니다. 같은 칸에 서 있어도 열쇠가 있느냐에 따라 갈 수 있는 곳이 달라지므로 서로 다른 state로 구분합니다.

State와 탐색 알고리즘이 관리하는 자료구조는 구분합니다. 지도 좌표는 state이고, stack의 항목은 나중에 처리할 state를 보관한 기록입니다. 보통 stack이나 queue의 내용, 화면에 표시하는 탐색 이력까지 state에 넣지는 않습니다. 반면 열쇠는 열 수 있는 문을 결정하므로 state에 포함합니다. 도착 시간에 따라 이용 가능한 도로가 달라지는 문제라면 시간도 필요합니다. 좌표만 저장해서는 이런 차이를 구분할 수 없습니다.

State들과 그 사이의 이동을 **graph**로 표현합니다.

$$
\begin{gathered}
\mathcal G=(V,E),\\
s\in V,\qquad t\in V.
\end{gathered}
\tag{1}
$$

$V$는 state의 집합입니다. Graph에서 각 state를 나타내는 점을 vertex 또는 node라고 합니다. $E$에는 가능한 이동을 방향과 함께 기록합니다. $s$는 시작점, $t$는 목적지이며, edge $(u,v)$의 비용은 $c(u,v)$입니다. 양방향 통로는 방향이 반대인 두 edge로 표현하면 됩니다. 오르막과 내리막처럼 방향에 따라 비용이 달라도 됩니다.

탐색 문제를 풀기 전에 네 가지를 정해야 합니다. 시작 state, 성공 조건, 각 state에서 가능한 action, 그리고 action별 비용입니다. 아래 코드에서는 특정 goal에 도착했는지 비교합니다. 물통에 물 4리터를 맞추는 퍼즐처럼 여러 state가 성공 조건을 만족할 수도 있습니다. 이때는 특정 배치와 비교하는 대신 성공 조건을 검사하면 됩니다. State와 edge를 표현하는 방식은 그대로 쓸 수 있습니다. Heuristic을 사용한다면 여러 goal 중 **가장 저렴하게 도달할 수 있는 goal**까지의 남은 비용을 추정해야 합니다.

경로 $P=(v_0,v_1,\ldots,v_k)$는 $v_0=s$에서 시작해 매번 edge를 따라 이동하고 $v_k=t$에서 끝납니다. 이 경로의 비용은

$$
\begin{aligned}
C(P)&=\sum_{i=0}^{k-1}c(v_i,v_{i+1}),\\
C^{\ast}&=\min_{P:s\leadsto t}C(P).
\end{aligned}
\tag{2}
$$

입니다. Edge를 몇 번 지나는지는 $k$로, 그 과정에서 드는 비용의 합은 $C(P)$로 구분합니다. 모든 edge의 비용이 1이면 두 값은 항상 같습니다. 비용이 0과 2인 두 edge를 지나는 경우처럼 우연히 합이 이동 횟수와 같을 수도 있습니다. 경로가 없으면 $C^{\ast}=\infty$로 두고 경로를 반환하지 않습니다. $s=t$라면 이동할 필요가 없으므로 비용은 0입니다.

별도로 명시한 경우를 제외하면 graph는 유한하고, 모든 edge cost는 유한한 0 이상의 값이라고 가정합니다. 탐색하는 동안 graph와 비용도 바뀌지 않습니다. 비용이 0인 edge는 허용하지만 음수인 edge는 다루지 않습니다. 음수 비용에는 다른 알고리즘이 필요합니다. 특히 시작점에서 도달 가능한 negative cycle을 거쳐 목적지로 갈 수 있다면, cycle을 한 번 더 돌 때마다 비용이 줄어듭니다. 이런 경우에는 비용이 가장 작은 경로 자체가 존재하지 않을 수 있습니다.

처음 지도에서는 칸 하나가 vertex 하나에 해당합니다. 이제 어떤 후보들이 순서를 기다리는지 한눈에 볼 수 있도록 지점이 다섯 곳뿐인 일방통행 도로망을 생각해 봅시다. 숫자는 이동 시간이고 단위는 분입니다. 아까 진흙길에서처럼, 도로를 적게 거친다고 더 빨리 도착하는 건 아닙니다.

<div class="astar-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-01-search-problem.svg" alt="State와 방향 및 가중치가 있는 edge로 graph를 구성합니다. 경로 비용은 각 edge 비용을 더한 값입니다." width="1512" height="560"></div>
<div class="astar-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-01-search-problem-mobile.svg" alt="일방통행 도로의 소요 시간을 다섯 지점을 잇는 화살표 위에 표시했습니다." width="700" height="980"></div>

*Figure 1. 교차로는 점으로, 일방통행 도로는 화살표로 나타냈습니다. 길이 어떻게 휘어 있든 S → A → G로 가면 11분, S → B → C → G로 가면 5분입니다.*

### 1.2 Adjacency list로 표현하기

작은 graph는 dictionary로 간단히 표현할 수 있습니다. State를 key로 쓰고, 그곳에서 갈 수 있는 `(neighbor, cost)` 쌍을 list에 담습니다.

```python
graph = {
    "S": [("A", 2), ("B", 3)],
    "A": [("G", 9)],
    "B": [("C", 1)],
    "C": [("G", 1)],
    "G": [],
}

def path_cost(graph, path):
    # This example has at most one directed edge between each pair.
    return sum(dict(graph[u])[v] for u, v in zip(path, path[1:]))

assert path_cost(graph, ["S", "A", "G"]) == 11
assert path_cost(graph, ["S", "B", "C", "G"]) == 5
```

`zip(path, path[1:])`는 경로에서 연속한 두 state를 S-B, B-C, C-G처럼 묶습니다. 각 쌍에 해당하는 edge cost를 찾아 더하면 전체 경로의 비용이 됩니다. 마지막 state에 도착한 뒤에는 이동이 없으므로 더할 비용도 없습니다.

Adjacency list에는 각 vertex에서 나가는 edge만 저장합니다. 가능한 모든 vertex 쌍을 matrix로 만드는 방식보다 연결이 드문 graph에 적합합니다. Grid에서는 좌표를 바탕으로 이웃을 그때그때 구할 수도 있습니다. 이 경우에는 지도 전체를 dictionary로 미리 만들 필요도 없습니다.

`graph["S"]`의 `("A", 2)`를 읽으면 “S에서 A로 한 번 이동할 수 있고, 비용은 2다”가 됩니다. 이 2는 A 자체에 붙인 점수가 아니라 **S-A 이동의 비용**입니다. G에는 빈 list를 연결했습니다. G도 graph의 state지만 G에서 나가는 edge는 없습니다. 뒤에서 사용하는 `graph.get(u, [])`는 key가 없을 때도 빈 list를 돌려주므로 같은 방식으로 처리합니다.

가능한 action을 한 번 했을 때 도달하는 다음 state를 **successor**라고 합니다. Successor list를 미리 저장하면 explicit graph이고, 필요할 때 계산하면 implicit graph입니다. Grid에서는 이웃 좌표를 구하고 벽이나 지도 밖인 칸을 제외하면 됩니다. 퍼즐에서는 현재 배치에 가능한 이동을 적용합니다. 어느 쪽이든 탐색 알고리즘에는 `(successor, cost)` 쌍을 넘겨주면 됩니다. 모든 state를 미리 나열하거나 graph를 그림으로 그려 놓을 필요는 없습니다.

### 1.3 Frontier: 아직 살펴보지 않은 후보들

대부분의 탐색 알고리즘은 다음 과정을 반복합니다.

1. **Frontier**에 후보들을 보관합니다.
2. 정해진 규칙에 따라 후보 하나를 꺼냅니다.
3. 그 후보가 목적지이고 알고리즘의 종료 조건을 만족하면 경로를 복원합니다.
4. 그렇지 않으면 그 후보를 **expand**합니다. 즉, 나가는 edge들을 확인하고 후보를 추가하거나 갱신합니다.

State를 처음 발견해 기록하면 **discovered**, 그 state를 꺼내 나가는 edge까지 살펴봤으면 **expanded**라고 합니다. 발견과 처리는 동시에 일어나지 않을 수 있습니다. 발견한 뒤 한참 기다렸다가 expand할 수도 있고, 알고리즘에 따라 같은 state를 여러 번 expand할 수도 있습니다. “Visited”만으로는 어느 시점인지 알기 어렵습니다. 알고리즘이 올바른지 따질 때는 발견한 것인지, expand한 것인지 구분해야 합니다.

Frontier에는 서로 다른 갈래의 후보들이 함께 들어 있습니다. 따라서 frontier에서 꺼낸 순서를 캐릭터의 이동 경로처럼 읽으면 안 됩니다. A 다음에 B를 expand했더라도 A-B가 연결되어 있지 않을 수 있습니다. 컴퓨터가 A의 처리를 마치고 B라는 다른 후보를 살펴본 것입니다. 마지막에 반환하는 경로는 이 처리 순서와 별개로, 실제 graph의 edge들을 따라야 합니다.

경로를 돌려주려면 각 state에 어디서 왔는지도 기록해야 합니다. 이를 `parent` dictionary에 저장합니다. `parent["C"] == "B"`라면 현재 기록한 경로에서는 B 다음이 C입니다. 목적지에서 parent를 하나씩 따라가면 시작점까지 거슬러 올라갈 수 있습니다.

```python
def reconstruct(parent, goal):
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = parent[node]
    return path[::-1]
```

S → B → C → G를 기록했다면 parent에는 `B: S`, `C: B`, `G: C`가 들어 있습니다. 시작점에는 이전 state가 없으므로 `S: None`을 넣습니다. 복원 함수는 G, C, B, S 순서로 따라가고, `None`에서 멈춘 뒤 list를 뒤집습니다. Frontier가 **앞으로 처리할 후보**를 보관한다면, `parent`는 **경로에서 바로 앞에 오는 state**를 기록합니다. 뒤의 코드에서는 `parent`에 key가 있는지를 보고 해당 state를 이미 발견했는지도 확인합니다. 한 dictionary를 두 용도로 사용하는 것입니다.

`path[::-1]`는 list를 역순으로 만드는 Python slice입니다. DFS와 BFS는 위의 `reconstruct` 함수를 사용하고, 뒤의 예제도 앞에서 정의한 탐색 함수를 재사용합니다. 다운로드한 notebook을 위에서 아래로 실행하면 필요한 함수들이 차례로 정의됩니다.

원래 graph와 **search tree**는 node가 나타내는 대상부터 다릅니다. Graph의 node는 state지만, search tree의 node는 그곳에 도착하기까지 선택한 경로도 구분합니다. S → A → X와 S → B → X는 같은 X에 도착해도 서로 다른 경로이므로 search tree에서는 별개의 node입니다. 일반적인 graph DFS와 BFS는 X를 한 번만 기록해 이런 중복을 제거합니다. 반대로 모든 경로를 나열하려면 두 경로를 따로 보관해야 합니다. 같은 graph를 탐색하더라도 계산량이 크게 달라질 수 있습니다.

## 2. DFS로 한 갈래를 먼저 탐색하는 방법
{: id="2-dfs-한-갈래를-먼저-따라간다" }

**Depth-first search**, 줄여서 DFS는 **stack**으로 탐색 순서를 정합니다. Stack에서는 마지막에 넣은 후보를 가장 먼저 꺼냅니다. 접시를 쌓았다가 맨 위부터 꺼내듯이 처리하므로 last in, first out, 즉 LIFO라고 합니다.

아래 코드는 반복문으로 구현한 graph DFS입니다. State를 stack에 넣을 때 발견 여부도 기록합니다. 이웃 list는 역순으로 넣습니다. 그래야 원래 list의 첫 번째 이웃이 stack에서 먼저 나옵니다. 이웃 순서에 따라 반환하는 경로는 달라질 수 있지만, 목적지에 도달할 수 있는지에 대한 답은 같습니다.

```python
def dfs(graph, start, goal):
    stack = [start]
    parent = {start: None}  # Also records states already discovered.

    while stack:
        u = stack.pop()    # LIFO: follow the newest unfinished branch.
        if u == goal:
            return reconstruct(parent, goal)
        for v, _cost in reversed(graph.get(u, [])):
            if v not in parent:
                parent[v] = u
                stack.append(v)
    return None

assert dfs(graph, "S", "G") == ["S", "A", "G"]
```

Stack의 **오른쪽 끝**에서 항목을 꺼낸다고 생각하고 코드를 따라가 보세요. 처음에는 `[S]`만 있습니다. S를 꺼낸 뒤 B, A 순서로 넣으면 `[B, A]`가 됩니다. 다음으로 A를 꺼내 G를 발견하면 `[B, G]`가 됩니다. 이제 G를 꺼내므로 경로를 반환하고 끝납니다. B는 expand할 필요가 없습니다. 처리한 순서는 S, A, G이고 반환 경로도 S → A → G입니다. 이 예에서는 우연히 일치하지만, 다른 graph에서는 처리 순서와 반환 경로가 다를 수 있습니다.

`v not in parent`로 이미 발견한 state를 걸러 내고, 새 state는 stack에 넣을 때 parent도 기록합니다. 따라서 cycle이 있어도 같은 state가 계속 추가되지 않습니다. 이 구현의 stack에는 B처럼 *나중에 살펴볼 다른 갈래*도 들어 있습니다. Stack 전체가 현재 경로인 것은 아닙니다. 반면 recursive DFS의 call stack에는 현재 호출이 끝나기를 기다리는 상위 호출들이 남습니다. 두 구현 모두 목적지에 도달할 수 있는지 알아낼 수 있지만, stack에 담기는 항목은 다릅니다. 갈래 사이에 edge가 있는 graph라면 parent tree도 서로 다를 수 있습니다.

유한한 graph에서 목적지로 가는 경로가 존재하면 DFS는 그중 *하나*를 찾습니다. 가장 저렴한 경로를 고르는 것은 아닙니다. 코드에서 edge cost를 한 번도 비교하지 않으므로, 처음 찾은 경로가 최적 경로보다 얼마나 비쌀지는 보장할 수 없습니다. 위 graph에서도 S의 이웃 순서만 바꾸면 반환 경로의 비용이 11에서 5로 달라집니다.

Adjacency list를 사용하고 dictionary 연산에 평균적으로 constant time이 걸린다고 가정하면, 이 graph DFS의 time complexity는 $O(\lvert V\rvert+\lvert E\rvert)$, 추가 메모리는 $O(\lvert V\rvert)$입니다. 각 state를 stack에 최대 한 번 넣고, 도달한 state에서 나가는 edge도 각각 최대 한 번 확인하기 때문입니다. Recursive DFS에서는 직접 만든 stack 대신 call stack을 씁니다. 한 갈래가 길게 이어지면 호출도 그만큼 깊어져 Python의 recursion limit을 넘을 수 있습니다.

집합을 감싼 세로선은 원소 수를 뜻합니다. V에서는 state 수를, E에서는 edge 수를 셉니다. **Big-O 표기법**은 입력 크기에 따라 연산량이나 메모리 사용량이 얼마나 빠르게 늘어나는지 상한으로 나타냅니다. 상수 배와 더 느리게 증가하는 항은 생략합니다. 위 식은 graph가 충분히 크면 작업량이 state 수와 edge 수를 더한 값의 일정한 상수 배를 넘지 않는다는 뜻입니다. 이 식만으로 실행 시간이 몇 초인지 알 수는 없습니다. 추가 메모리를 계산할 때는 입력 graph를 저장한 공간을 제외합니다.

<details markdown="1">
<summary>더 해보기: DFS로 미로 만들기와 N-Queens 풀기</summary>

### 2.1 DFS로 미로 만들기: stack과 backtracking
{: id="21-dfs로-미로를-만들면-stack이-보인다" }

DFS는 미로를 찾는 데만 쓰는 것이 아니라 미로를 만드는 데도 쓸 수 있습니다. 처음에는 모든 방 사이를 벽으로 막아 둡니다. Stack 맨 위의 방에서 아직 방문하지 않은 이웃 방 하나를 고릅니다. 두 방 사이의 벽을 허물고 새 방을 stack에 넣습니다. 더 갈 이웃이 없으면 현재 방을 꺼내고 이전 방으로 돌아갑니다. 같은 seed로 시작하면 이웃을 고르는 순서도 같아져 같은 미로가 만들어집니다.

{% include interactive/article-lab.html id="search-dfs-maze" %}

한 단계씩 실행하면서 다음에는 통로를 더 뚫을지, 이전 방으로 돌아갈지 예상해 보세요. Seed를 바꾸면 긴 통로와 일찍 막히는 갈래가 어디에 생기는지도 달라집니다. Stack에는 현재 탐색 중인 갈래가 남아 있습니다. 방 하나를 꺼냈다면 그 방에 이웃한 곳은 모두 확인했다는 뜻입니다. 이제 아직 살펴볼 이웃이 있는 방으로 돌아가 작업을 이어 가면 됩니다.

방이 $N$개일 때, 새 통로는 언제나 아직 방문하지 않은 방 하나를 연결합니다. 따라서 완성된 미로의 통로 수는 $N-1$개입니다. 모든 방이 연결되고 cycle은 없으므로, 통로 graph는 **spanning tree**가 됩니다. 어떤 두 방을 골라도 그 사이의 simple route는 하나뿐입니다. 이 미로에서 DFS와 BFS로 길을 찾으면 같은 경로가 나올 수밖에 없습니다. 그 길을 찾기까지 살펴본 방의 수는 달라질 수 있습니다. 통로를 추가로 뚫어 loop를 만들어야 선택할 경로가 여러 개 생깁니다.

여기서 미로 생성과 경로 탐색을 구분합니다. 미로를 만들 때는 알고리즘이 벽을 허물어 edge를 추가합니다. 완성된 미로에서 길을 찾을 때는 이미 있는 edge만 따라갑니다.

이 미로 생성기에서는 현재 방을 stack에 남긴 채 새 방을 하나씩 추가합니다. 그래서 화면의 stack은 만들고 있는 미로의 현재 경로와 일치하고, pop하면 바로 이전 방으로 돌아갑니다. 앞의 `dfs` 함수는 후보를 먼저 꺼낸 뒤 아직 발견하지 않은 이웃을 한꺼번에 넣었습니다. 두 구현에서 stack의 내용이 다른 이유입니다. 마지막에 넣은 항목부터 꺼내는 LIFO 규칙은 같습니다.

### 2.2 N-Queens에서 충돌하는 배치를 미리 제외하는 방법
{: id="22-n-queens-끝까지-놓아-보기-전에-틀린-갈래를-버린다" }

Chessboard의 각 column에 queen을 하나씩 놓아 보겠습니다. 어느 두 queen도 같은 row나 diagonal에 있으면 안 됩니다. 이 문제의 state는 **지금까지 queen들을 놓은 배치 전체**입니다. 예를 들어 `[1, 3]`은 column 0의 queen이 row 1에, column 1의 queen이 row 3에 있다는 배치를 나타냅니다. 다음 column에 queen 하나를 놓으면 새로운 state, 즉 successor가 됩니다.

Python 코드의 row와 column index는 0부터 세고, lab의 안내와 state 표시에서는 row와 column을 1부터 셉니다.

{% include interactive/article-lab.html id="search-dfs-queens" %}

Solver를 실행하기 전에 직접 queen들을 놓아 보세요. 다음 column에 놓을 곳이 없으면 마지막 queen을 빼고 다른 row를 고릅니다. 이후 DFS를 한 단계씩 실행하면 같은 선택과 되돌리기가 stack에서 어떻게 처리되는지 볼 수 있습니다. Queen끼리 충돌하는 배치는 즉시 제외하는데, 이를 **pruning**이라고 합니다. 남은 queen들을 어디에 놓더라도 이미 생긴 충돌을 없앨 수는 없습니다. 그런 배치에서 출발하는 경우를 끝까지 시도할 필요가 없는 이유입니다.

서로 다른 column $i$와 $j$에 놓인 queen의 row index를 각각 $q_i$와 $q_j$라고 합시다. 모든 queen 쌍이 다음 조건을 만족해야 합니다.

$$
q_i\ne q_j,\qquad
\lvert q_i-q_j\rvert\ne\lvert i-j\rvert.
$$

첫 번째 조건은 두 queen이 같은 row에 놓이지 않도록 합니다. 두 번째 조건은 row 차이와 column 차이가 같아지는 diagonal 배치를 제외합니다. Column에는 하나씩만 놓으므로 같은 column인지 따로 검사할 필요는 없습니다. 완성된 해는 모두 같은 수의 queen을 놓아 얻으므로 depth도 같습니다. 여기서는 더 저렴한 경로를 찾는 것이 아니라, 조건을 만족하는 배치를 찾습니다.

<details markdown="1">
<summary>Python으로 pruning 조건 확인하기</summary>

```python
def can_place_queen(partial, row):
    col = len(partial)
    return all(row != old_row and abs(row - old_row) != col - old_col
               for old_col, old_row in enumerate(partial))

def queen_solutions(n, partial=()):
    if len(partial) == n:
        yield partial
        return
    for row in range(n):
        if can_place_queen(partial, row):
            yield from queen_solutions(n, partial + (row,))

assert can_place_queen((1, 3), 0)
assert not can_place_queen((1, 3), 2)
assert len(list(queen_solutions(4))) == 2
```

`enumerate(partial)`은 앞서 놓은 queen의 column과 row를 차례로 꺼냅니다. 새 queen이 이들 모두와 충돌하지 않아야 `all(...)`이 참이 됩니다. `(row,)`는 원소가 하나인 tuple입니다. 기존 tuple에 이를 붙여 새 배치를 만들기 때문에 이전 배치는 바뀌지 않습니다. 해를 찾으면 `yield`로 하나씩 반환하고, 재귀 호출이 찾은 해는 `yield from`으로 전달합니다. 이처럼 값을 하나씩 만드는 함수를 generator라고 합니다. `list(...)`로 해들을 모은 뒤 `len(...)`으로 개수를 셉니다.

`(1, 3)` 다음에 row 2를 고르면 왜 안 될까요? Column 1, row 3에 놓은 queen과 같은 diagonal에 놓이기 때문입니다. 이 문제에서 방문한 칸만 전역 set에 저장하면 충분하지 않습니다. 어떤 칸에 놓을 수 있는지는 지금까지 놓은 queen들의 배치에 따라 달라집니다.

</details>

</details>

## 3. BFS로 이동 횟수가 적은 후보부터 탐색하기
{: id="3-bfs-이동-횟수가-같은-후보부터-차례로-살펴본다" }

**Breadth-first search**, 줄여서 BFS는 stack 대신 **queue**를 씁니다. 먼저 들어온 후보부터 꺼내는 first in, first out, 즉 FIFO 방식입니다. 줄을 선 순서대로 차례가 오는 것과 같습니다.

```python
from collections import deque

def bfs(graph, start, goal):
    queue = deque([start])
    parent = {start: None}

    while queue:
        u = queue.popleft()  # FIFO: finish the older distance layer first.
        if u == goal:
            return reconstruct(parent, goal)
        for v, _cost in graph.get(u, []):
            if v not in parent:
                # Mark on enqueue, not on dequeue: avoid duplicate entries.
                parent[v] = u
                queue.append(v)
    return None

assert bfs(graph, "S", "G") == ["S", "A", "G"]
```

Python list의 `pop(0)`으로도 맨 앞 원소를 꺼낼 수 있지만, 남은 원소들을 앞으로 옮기는 데 선형 시간이 걸립니다. `deque.popleft()`는 나머지 원소를 옮기지 않고 맨 앞 원소를 꺼내므로 이 비용이 들지 않습니다.

이번에는 queue의 **왼쪽 끝**에서 항목을 꺼냅니다. 같은 graph에서 S를 expand하면 `[A, B]`, A를 expand하면 `[B, G]`, B를 expand하면 `[G, C]`가 됩니다. 다음 항목은 G이므로 여기서도 S → A → G를 반환합니다. BFS는 A까지의 비용 2와 B까지의 비용 3을 비교하지 않습니다. A를 먼저 처리한 것은 S의 이웃 list에서 A가 앞에 있었기 때문입니다. G를 C보다 먼저 꺼내는 데도 비용은 고려하지 않습니다. G는 두 번의 이동으로 이미 발견했고, C를 거쳐 G까지 가려면 세 번 이동해야 합니다.

여러 갈래가 같은 state로 이어질 수 있으므로, **queue에 넣는 시점**에 발견 여부를 기록해야 합니다. A와 B에서 모두 X로 갈 수 있다고 합시다. A를 처리하며 X를 넣은 뒤, 아직 X의 차례가 오기 전에 B를 처리할 수 있습니다. 이때 `parent`에 X가 있는지 검사하면 X를 다시 넣지 않습니다. 검사 시점을 꺼낼 때로 미루면, 한 번도 처리하지 않은 state가 queue에 여러 개 쌓일 수 있습니다. Unit cost에서는 처음 발견한 경로가 이미 최단 경로이므로 X를 한 번만 넣어도 충분합니다.

### 3.1 BFS가 edge 수가 가장 적은 경로를 찾는 이유
{: id="31-bfs는-왜-edge-수가-가장-적은-경로를-찾을까" }

시작점에서 어떤 state까지 가는 데 필요한 최소 edge 수를 그 state의 depth로 정의합니다. 맨 처음 queue에는 depth가 0인 시작점만 있습니다. Depth가 $d$인 state를 expand하면 이웃의 depth는 최대 $d+1$입니다. 새로 발견한 이웃은 모두 queue 뒤에 넣으므로, 앞에 있던 더 얕은 후보부터 먼저 처리합니다. 이렇게 하면 짧은 경로를 놓치고 긴 경로로 어떤 state를 먼저 발견할 일이 없습니다. 각 state를 처음 발견했을 때 기록한 경로가 곧 edge 수가 가장 적은 경로입니다.

모든 edge의 비용이 같은 양수 $a$라면

$$
C(P)=a\,k(P),
\tag{3}
$$

이므로 edge 수가 가장 적은 경로는 비용도 가장 작습니다. 모든 edge cost가 0인 경우에도 도달 가능한 경로의 비용이 전부 0이므로 BFS의 답은 최소 비용입니다. 하지만 edge마다 비용이 다르면 이야기가 달라집니다. 위 증명으로 보장하는 것은 최소 이동 횟수이지, 이동 비용의 최소 합이 아닙니다.

DFS와 마찬가지로 유한한 explicit graph에서 graph BFS의 time complexity는 $O(\lvert V\rvert+\lvert E\rvert)$, 추가 공간은 $O(\lvert V\rvert)$입니다. 다른 관점에서 계산할 수도 있습니다. Branching factor가 $b$이고 가장 가까운 goal의 depth가 $d$인 implicit search tree에서는 그 depth까지의 state 수가 대략

$$
\begin{gathered}
1+b+b^2+\cdots+b^d=O(b^d),\\
b>1.
\end{gathered}
\tag{4}
$$

입니다. 앞의 복잡도와 다른 결과처럼 보이지만 세는 기준이 다릅니다. 앞에서는 전체 state 수를 입력 크기로 썼고, 여기서는 depth에 따라 state가 얼마나 늘어나는지 계산했습니다. Implicit state space에서는 depth가 커질수록 state 수 자체가 지수적으로 증가할 수 있습니다. BFS는 이렇게 늘어난 후보들을 frontier에 보관해야 하므로, 실행 시간보다 메모리 한계에 먼저 부딪히는 경우가 많습니다.

식 (4)는 depth $d$까지만 센 값입니다. 위의 `bfs`는 queue에서 꺼낼 때 goal인지 확인합니다. depth $d$에서 goal보다 앞선 state를 먼저 expand하면 depth $d+1$의 state까지 queue에 들어갑니다. 예를 들어 $b=10$, $d=3$이고 goal이 해당 layer의 맨 끝에 있다면, depth 3까지의 1,111개에 depth 4의 9,990개가 더해집니다. 따라서 생성하는 state 수와 메모리 사용량은 최악의 경우 $O(b^{d+1})$입니다. 처음 발견한 시점에 goal인지 확인하면 둘 다 $O(b^d)$에 머뭅니다.

**Branching factor**는 여기서 가정한 full tree의 각 node가 갖는 successor 수입니다. 매번 선택지가 두 개씩 생긴다면 depth 0에는 후보가 1개, depth 1에는 2개, depth 2에는 4개가 있습니다. 실제 graph에서는 갈래가 합쳐질 수 있고 successor 수도 제각각입니다. 따라서 이 식은 모든 지도의 node 수를 정확히 세는 공식보다는, depth에 따라 후보 수가 얼마나 빠르게 증가할 수 있는지 보여 주는 계산입니다. 화면의 BFS frontier에는 먼저 발견한 layer의 남은 후보와 그다음 layer에서 새로 발견한 후보들이 순서대로 기다립니다.

<div class="astar-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-02-dfs-bfs.svg" alt="DFS는 stack으로 한 갈래를 깊이 따라가고, BFS는 queue로 거리가 같은 층을 차례로 처리합니다." width="1512" height="658"></div>
<div class="astar-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-02-dfs-bfs-mobile.svg" alt="State 일곱 개로 이루어진 같은 tree에서 DFS와 BFS가 후보를 꺼내는 순서입니다." width="700" height="1120"></div>

*Figure 2. 일곱 지점이 있는 이 tree에서 S와 A를 차례로 꺼낸 직후를 비교해 보세요. DFS는 stack의 맨 위에 있는 C를, BFS는 queue 맨 앞에 있는 B를 꺼냅니다. 숫자는 실제 이동 경로가 아니라 후보를 꺼내는 순서입니다.*

{% include interactive/article-lab.html id="astar-traversal" %}

DFS를 고르고 **한 단계**를 몇 번 눌러 보세요. 다음에 어떤 후보를 꺼낼지 먼저 예상하면 stack이 어떻게 동작하는지 파악하기 쉽습니다. **초기값으로**를 누른 뒤 BFS로 같은 과정을 반복하고, 반환 경로와 expanded state 수를 비교해 보세요. 더 짧은 경로를 찾은 쪽이 더 적은 state를 살펴봤을까요? 경로의 길이와 탐색에 든 작업량은 따로 비교해야 합니다.

<details markdown="1">
<summary>간단한 퀴즈: BFS는 목적지를 발견하자마자 끝내도 될까요?</summary>

일반적인 unweighted BFS에서는 가능합니다. 처음 발견했을 때 이미 최소 depth의 경로를 얻었기 때문입니다. 위 코드는 뒤의 알고리즘들과 같은 구조로 읽을 수 있도록 queue에서 꺼낼 때 goal을 검사합니다. 반면 Dijkstra와 A\*는 goal을 처음 발견했다고 바로 끝내면 오답이 나올 수 있습니다. Frontier에 남아 있는 다른 후보를 통해 더 저렴하게 goal에 도착할 수도 있습니다.

</details>

<details markdown="1">
<summary>더 해보기: 단어 바꾸기와 물 4리터 맞추기</summary>

### 3.2 Word ladder: 한 글자씩 바꾸는 최단 경로
{: id="32-word-ladder-지도-좌표-없이도-경로를-찾는다" }

한 번에 글자 하나만 바꿔서 `COLD`를 `WARM`으로 만들어 보겠습니다. 매번 바꾼 결과는 화면에 표시된 dictionary에 있는 단어여야 합니다. 단어 하나를 state로 보고, 정확히 한 자리만 다른 두 단어를 edge로 잇습니다. 한 번 바꾸는 비용은 1입니다. 실제 영어 단어를 알고 있더라도 화면의 dictionary에 없으면 사용할 수 없습니다. 이 목록이 이 퍼즐에서 허용하는 state 전부입니다.

{% include interactive/article-lab.html id="search-bfs-words" %}

가능한 다음 단어를 골라 chain을 이어 보세요. 같은 단어를 다시 쓰지 않고 goal까지 갈 수 있을까요? 완성한 chain을 BFS의 답과 비교하고, 각 단어가 어느 distance layer에 놓이는지도 확인해 보세요. Goal과 철자가 비슷해 보여도 최단 경로에 있는 단어가 아닐 수 있습니다.

기본 `COLD` → `WARM` 예제의 답은 `COLD` → `CORD` → `CARD` → `WARD` → `WARM`입니다. 네 번만 바꾸면 됩니다. 처음과 마지막 단어는 네 자리가 모두 다르므로, 어떤 경로를 택해도 최소 네 번은 바꿔야 합니다. 최소 네 번이 필요한데 실제로 네 번 만에 해냈으므로 최단임을 알 수 있습니다. 반면 `HEAD` → `TAIL` 예제에서는 우회가 필요합니다. 마찬가지로 네 자리가 모두 다르지만, 허용된 단어들만으로는 다섯 번을 바꿔야 합니다. 필요한 중간 단어를 목록에서 빼면 경로가 아예 사라질 수도 있습니다.

<details markdown="1">
<summary>Python으로 word graph의 edge 만들기</summary>

```python
ladder_words = ("COLD", "CORD", "CARD", "WARD", "WARM",
                "WORD", "WORM", "BOLD")
word_graph = {
    word: [(other, 1) for other in ladder_words
           if sum(a != b for a, b in zip(word, other)) == 1]
    for word in ladder_words
}
ladder = bfs(word_graph, "COLD", "WARM")
assert len(ladder) - 1 == 4
```

코드의 작은 dictionary만으로도 위 경로를 찾을 수 있습니다. Browser에서는 각 예제에 사용하는 전체 dictionary를 확인할 수 있습니다. 시작 단어와 목표 단어를 그대로 두더라도, 허용할 단어 목록을 바꾸면 다른 graph가 됩니다.

</details>

### 3.3 물통 퍼즐에서 물의 양을 state로 표현하기
{: id="33-물통-퍼즐-장소-대신-물의-양을-state로-둔다" }

용량이 3리터와 5리터인 물통이 하나씩 있습니다. 둘 다 비어 있는 상태에서 시작해 어느 한 통에 정확히 4리터를 담아 보겠습니다. 가능한 action은 통 하나를 가득 채우기, 완전히 비우기, 다른 통으로 붓기입니다. 부을 때는 보내는 통이 비거나 받는 통이 가득 찰 때까지 부어야 합니다. 물의 양이 전혀 바뀌지 않는 action은 제외합니다. 나머지는 옮긴 양에 관계없이 비용을 모두 1로 셉니다.

{% include interactive/article-lab.html id="search-bfs-jugs" %}

BFS의 답을 보기 전에 직접 버튼을 누르며 풀어 보고 action을 몇 번 했는지 세어 보세요. State에는 마지막에 누른 버튼이 아니라 **현재 두 통에 든 물의 양**을 기록합니다. 한 번에 몇 리터를 채우든 action 하나는 edge 하나입니다. 따라서 BFS로 구하는 것은 옮긴 물의 양이나 소비한 물이 가장 적은 해가 아니라, **action 수가 가장 적은 해**입니다.

두 통의 용량이 $A$와 $B$라면 state는 다음 집합 안에 있습니다.

$$
\{0,1,\ldots,A\}\times\{0,1,\ldots,B\}.
$$

3리터/5리터 퍼즐에서 물의 양을 정수로 나타내면 가능한 쌍은 24개뿐입니다. 이 중에서도 허용된 action으로 실제로 도달할 수 있는 쌍은 더 적을 수 있습니다. 현재 물의 양이 `(a, b)`라면 첫 번째 통에서 두 번째 통으로 옮길 수 있는 양과 그 결과는 다음과 같습니다.

$$
\begin{gathered}
\delta=\min(a,B-b),\\
(a,b)\longrightarrow(a-\delta,b+\delta).
\end{gathered}
$$

보내는 통에 남은 양과 받는 통의 빈 공간 중 작은 쪽만큼 옮기는 식입니다. 따라서 어느 통도 용량을 넘지 않고, 붓는 동안 두 통에 든 물의 총량도 같습니다. 반면 채우기는 수도에서 물을 받고 비우기는 배수구로 버리므로, 이때는 두 통 안의 총량이 바뀝니다.

<details markdown="1">
<summary>최단 해 하나와, 풀 수 없는 퍼즐</summary>

기본 퍼즐은 최소 여섯 action이 필요합니다. 먼저 5리터 통을 채우고 3리터 통에 붓습니다. 3리터 통을 비운 뒤, 5리터 통에 남은 2리터를 3리터 통으로 옮깁니다. 이제 5리터 통을 다시 채웁니다. 마지막으로 3리터 통의 빈 공간에 1리터를 채우면 `(3, 4)`가 되어 목표를 달성합니다.

용량이 2와 4인 물통으로는 홀수 리터를 만들 수 없습니다. 위 action들을 어떻게 조합해도 각 통의 물은 2의 배수이기 때문입니다. Lab은 도달 가능한 후보를 전부 확인한 뒤 해가 없다고 표시합니다. State가 유한하므로 끝없이 시도하지 않고도 실패를 판정할 수 있습니다. 다만 통을 끝까지 채우고 비우고 붓는 규칙에서의 결과입니다. 원하는 양만큼 조금씩 부을 수 있다면 문제의 조건이 달라집니다.

</details>

</details>

## 4. Brute force와 DFS의 차이
{: id="4-brute-force와-dfs는-같은-말이-아니다" }

미로에서 DFS는 막다른 길에 이를 때마다 돌아와 다른 길을 택했습니다. 이 과정을 계속 반복하면 결국 모든 경로를 한 번씩 지나갈 것 같습니다. 그런데 처음 작성한 DFS 코드를 보면 교차로를 stack에 넣을 때 바로 방문 표시를 합니다. 나중에 다른 길을 따라 같은 교차로에 도착해도 거기서부터는 더 따라가지 않습니다. 모든 교차로를 한 번씩 방문하는 것과 모든 경로를 하나씩 확인하는 건 다른 문제입니다.

**Brute force**는 가능한 경우를 빠짐없이 확인하는 전략입니다. Stack이나 queue처럼 자료구조를 가리키는 말은 아닙니다. 최단 경로를 brute force로 구하려면 시작점에서 목적지까지의 모든 simple path를 만들어 보고, 비용을 비교해 가장 저렴한 것을 고를 수 있습니다. **Simple path**는 같은 state를 두 번 이상 지나지 않는 경로입니다.

유한한 graph에서 비용이 모두 0 이상이고 목적지로 가는 경로가 존재한다면, 최적 경로 중에는 반드시 simple path가 있습니다. Cycle이 있는 경로에서도 그 부분을 빼면 비용이 늘지 않기 때문입니다. 따라서 simple path만 확인해도 최적해를 찾을 수 있습니다. 여기서 제외하는 것은 **한 경로 안에서 같은 state를 반복하는 경우**입니다. 다른 경로에서 이미 봤다는 이유로 해당 state를 무조건 건너뛰면 안 됩니다. 같은 state에 도착해도 어떤 경로로 왔는지에 따라 비용이 다를 수 있습니다.

```python
def exhaustive_shortest(graph, start, goal):
    best_path, best_cost = None, float("inf")

    def visit(u, path, cost):
        nonlocal best_path, best_cost
        if u == goal:
            if cost < best_cost:
                best_path, best_cost = path[:], cost
            return
        for v, edge_cost in graph.get(u, []):
            if v not in path:  # Path-local cycle check, not a global seen set.
                visit(v, path + [v], cost + edge_cost)

    visit(start, [start], 0)
    return best_path, best_cost

assert exhaustive_shortest(graph, "S", "G") == (["S", "B", "C", "G"], 5)
```

안쪽 `visit` 함수는 `nonlocal`로 바깥 함수의 `best_path`와 `best_cost`를 갱신합니다. `path[:]`는 완성한 경로의 복사본을 저장하고, `path + [v]`는 다음 state를 붙인 새 list를 만듭니다. 각 recursive call에 별도의 후보 경로를 넘기므로, 한 갈래에서 list를 바꿔 다른 갈래에 영향을 주는 일이 없습니다.

이 코드도 후보 경로들을 depth-first 순서로 탐색합니다. 다만 앞의 graph DFS보다 계산량이 훨씬 많습니다. 같은 state라도 도착한 경로가 다르면 각각 탐색하기 때문입니다. 서로 다른 모든 vertex 쌍에 양방향 edge가 있는 **complete directed graph**를 생각해 보겠습니다. 서로 다른 시작점과 목적지를 고정했을 때 simple path의 수는

$$
\sum_{j=0}^{\lvert V\rvert-2}\frac{(\lvert V\rvert-2)!}{(\lvert V\rvert-2-j)!},
\tag{5}
$$

입니다. 시작점과 목적지 이외의 vertex 중 몇 개를 골라 어떤 순서로 지나는지에 따라 경로가 달라지기 때문입니다. Graph가 조금만 커져도 모든 경로를 확인하기는 어려워집니다. 그래서 이 코드는 실제 경로 탐색에 쓰기보다는, 작은 예제의 정답을 독립적으로 확인할 때 유용합니다.

식에서 $j$는 시작점과 goal 사이에 거치는 vertex 수입니다. `!`는 factorial로, 예를 들어 `3! = 3 × 2 × 1`이고 `0! = 1`입니다. Vertex가 다섯 개인 complete graph에서는 중간 vertex를 0개, 1개, 2개, 3개 거치는 경로가 각각 1, 3, 6, 6개입니다. 즉 서로 다른 두 끝점을 고정해도 `1 + 3 + 6 + 6 = 16`개의 simple route가 있습니다. 중간 vertex의 조합뿐 아니라 지나는 순서까지 세기 때문에 factorial이 필요합니다.

계산을 줄이려면 좋아 보이는 경로부터 시도하는 것만으로는 부족합니다. 같은 state에 도착할 때마다 그 이후의 탐색을 반복하지 않아야 합니다. 이후에 가능한 이동과 비용이 현재 state만으로 결정된다면, 그곳까지 더 비싸게 도착한 경로는 버려도 됩니다.

X에 도착하는 두 경로의 비용이 각각 4와 9라고 가정해 보겠습니다. X에서 목적지까지 비용이 6인 경로를 이어 붙이면 전체 비용은 각각 10과 15가 됩니다. X 이후에 어떤 경로를 붙여도 두 경로의 비용 차이는 항상 5입니다. 따라서 최소 비용만 구한다면 X까지의 두 경로 중 저렴한 쪽만 남겨도 충분합니다. 이처럼 한 후보가 다른 후보보다 유리해 나머지를 제외할 수 있는 관계를 **dominance**라고 합니다. 각 state에 도착하는 모든 경로를 저장할 필요 없이 지금까지 찾은 최소 비용만 기록해도 되는 이유입니다.

단, 두 경로로 도착한 뒤에 가능한 선택이 같아야 합니다. 열쇠 없이 X에 온 경우와 열쇠를 가지고 온 경우에는 비용만 비교해서 하나를 버릴 수 없습니다. 이후에 열 수 있는 문이 다르므로 서로 다른 state로 표현해야 합니다. 어떤 자원을 한 번만 쓸 수 있다면 사용 여부도 state에 기록합니다. 중복 경로를 안전하게 제거하려면 먼저 이런 조건이 빠지지 않도록 state를 정의해야 합니다.

## 5. 비용이 다를 때: BFS의 한계와 relaxation

앞의 graph에서 비교할 두 경로는 다음과 같습니다.

$$
S\to A\to G:\quad 2+9=11,
$$

$$
S\to B\to C\to G:\quad 3+1+1=5.
$$

BFS는 edge가 두 개인 경로를 반환합니다. 이동 횟수는 가장 적지만 비용은 최소가 아닙니다. “최단 경로”에서 길이를 이동 횟수로 셀지, 비용의 합으로 셀지에 따라 답이 달라집니다. 알고리즘을 고르기 전에 무엇을 최소화하려는지 정해야 합니다.

<div class="astar-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-03-weighted-detour.svg" alt="Edge가 두 개인 경로의 비용은 11이고, 세 개인 우회 경로의 비용은 5입니다." width="1512" height="574"></div>
<div class="astar-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-03-weighted-detour-mobile.svg" alt="BFS는 edge 수를 최소화합니다. Edge마다 가중치가 다르면 그 합까지 최소화하지는 못할 수 있습니다." width="700" height="980"></div>

*Figure 3. 이동 횟수가 더 많아도 전체 비용은 작을 수 있습니다. 두 경로 중 비용이 적게 드는 쪽을 찾으려면 edge 개수에 그치지 않고 비용의 합인 11과 5를 비교해야 합니다.*

$g(v)$에는 **지금까지 발견한 경로 중** $v$에 도착하는 가장 저렴한 경로의 비용을 기록합니다. 이 값은 실제로 찾은 경로에서 계산하므로, $v$까지의 실제 최소 비용보다 작아지지 않는 upper bound입니다.

$$
\begin{aligned}
g(s)&=0,\\
g(v)&=\infty\quad(v\ne s)\text{ initially}.
\end{aligned}
\tag{6}
$$

실제로 그 비용을 들여 도착할 수 있으므로 진짜 최솟값은 기록한 비용보다 클 수 없습니다. 아직 경로를 찾지 못한 state에는 `infinity`를 씁니다. 이는 “도달하는 경로를 아직 모른다”는 초기 표시일 뿐, 아주 큰 이동 비용을 뜻하거나 도달 불가능하다고 판정한 결과는 아닙니다. 코드에서는 `best_g.get(v, float("inf"))`로 이 기본값을 얻습니다. 모든 state를 dictionary에 미리 등록하지 않아도 됩니다.

$u$를 expand하면서 이웃 $v$를 확인하면, 지금까지의 경로에 edge 하나를 붙인 후보를 만들 수 있습니다.

$$
g_{\mathrm{candidate}}(v)=g(u)+c(u,v).
$$

이 후보가 더 저렴하면 비용과 parent를 함께 갱신합니다.

$$
\begin{gathered}
\text{if }g(u)+c(u,v)<g(v):\\
\begin{aligned}
g(v)&\leftarrow g(u)+c(u,v),\\
\operatorname{parent}(v)&\leftarrow u.
\end{aligned}
\end{gathered}
\tag{7}
$$

이렇게 더 저렴한 경로로 기록을 바꾸는 연산이 **relaxation**입니다. 조건에서 등호를 빼는 것이 중요합니다. 비용이 같은 경로로 바꿔도 최소 비용을 찾는 데 도움이 되지 않습니다. 오히려 zero-cost cycle에서는 같은 비용의 경로를 계속 갱신하게 될 수 있습니다.

앞의 graph에서 A를 expand하면 G에 도착하는 비용이 `2 + 9 = 11`인 경로를 발견합니다. G의 비용을 infinity에서 11로 바꾸고 parent에는 A를 기록합니다. 이후 C를 expand하면 `4 + 1 = 5`인 경로를 발견합니다. 5가 더 작으므로 비용을 5로 낮추고 parent도 C로 바꿉니다. 비용만 바꾸고 parent를 남겨 두면, 경로를 복원할 때 예전 경로를 따라가게 됩니다. 두 기록을 함께 바꿔야 하는 이유입니다. Relaxation은 더 좋은 경로를 발견했을 때 무엇을 갱신할지 정하는 연산이고, 다음에 어떤 state를 expand할지는 frontier의 처리 규칙이 정합니다.

## 6. Dijkstra의 탐색 순서와 누적 비용
{: id="6-dijkstra-지금까지의-비용이-가장-작은-후보를-꺼낸다" }

**Dijkstra's algorithm**은 frontier에서 $g$가 가장 작은 후보부터 꺼냅니다. 특정 목적지를 찾는 데 사용할 때는 **uniform-cost search**라고도 부릅니다. 이런 순서로 후보를 처리하려면 **priority queue**가 필요합니다. Priority queue에서는 언제 넣었는지가 아니라 priority 값이 가장 작은 항목부터 꺼냅니다. Binary min-heap으로 구현하면 삽입과 제거에 각각 로그 시간이 걸립니다.

BFS는 처음 발견한 후보부터 꺼냅니다. Dijkstra는 나중에 발견했더라도 경로 비용이 더 작으면 먼저 꺼냅니다. Edge마다 비용이 다르기 때문이지요. Heap을 쓰면 후보를 넣을 때마다 frontier 전체를 정렬하지 않고도 현재 비용이 가장 작은 후보를 꺼낼 수 있습니다.

```python
from heapq import heappush, heappop
from itertools import count

def dijkstra(graph, start, goal):
    serial = count()  # A unique tie-breaker; nodes need not be comparable.
    heap = [(0, next(serial), start)]
    best_g = {start: 0}
    parent = {start: None}

    while heap:
        g_entry, _order, u = heappop(heap)
        if g_entry != best_g[u]:
            continue  # A newer, cheaper entry superseded this one.
        if u == goal:
            return reconstruct(parent, goal), g_entry

        for v, edge_cost in graph.get(u, []):
            if edge_cost < 0:
                raise ValueError("Dijkstra needs nonnegative edge costs")
            candidate = g_entry + edge_cost
            if candidate < best_g.get(v, float("inf")):
                best_g[v] = candidate
                parent[v] = u
                heappush(heap, (candidate, next(serial), v))
    return None, float("inf")

assert dijkstra(graph, "S", "G") == (["S", "B", "C", "G"], 5)
```

이 코드는 graph의 모든 비용이 유한하다고 가정합니다. 반복문 안에서는 살펴본 edge의 비용이 음수인지 검사합니다. 다만 목적지를 찾으면 모든 edge를 확인하기 전에 끝날 수 있습니다. 따라서 이 검사만으로 graph 전체에 음수 edge가 없다고 보장할 수는 없습니다.

Heap에는 `(cost, serial, state)` 형태의 tuple을 넣습니다. Python은 tuple의 왼쪽 원소부터 비교하므로 cost가 작은 항목이 먼저 나옵니다. Cost가 같으면 `count()`가 만든 서로 다른 serial을 비교해 먼저 넣은 항목을 고릅니다. Serial이 항상 다르기 때문에 state object끼리 직접 비교하다가 오류가 날 일도 없습니다. `g_entry`는 *그 항목을 넣었을 때* 저장한 비용이고, `best_g[u]`는 현재까지 찾은 최소 비용입니다. 두 값이 다르면 더 저렴한 경로가 나온 뒤에도 heap에 남아 있던 예전 항목입니다. Serial은 `_order`로 받아 두지만 꺼낸 뒤의 계산에는 사용하지 않습니다.

앞에서 정의한 graph로 실행 과정을 따라가 보겠습니다. 표의 queue는 꺼내는 순서대로 정렬해서 적었고, serial은 생략했습니다. 실제 heap 배열이 이 순서로 저장되는 것은 아닙니다.

| 꺼낸 유효한 항목 | 갱신 내용 | 처리 후 queue |
| --- | --- | --- |
| S, cost 0 | A는 2, B는 3 | A:2, B:3 |
| A, cost 2 | G는 11, parent는 A | B:3, G:11 |
| B, cost 3 | C는 4 | C:4, G:11 |
| C, cost 4 | G를 5로 개선, parent는 C | G:5, G:11 (예전 항목) |
| G, cost 5 | 최소 비용 확정 후 경로 복원 | G:11은 쓰지 않고 남음 |
{: .astar-worked-table }

G는 C보다 먼저 발견했지만, C의 비용 4가 G의 비용 11보다 작으므로 C를 먼저 처리합니다. 여기서 더 저렴한 경로를 찾으면 queue에 G의 항목이 두 개가 됩니다. 하지만 현재 최소 비용을 기록하는 `best_g["G"]`의 값은 5 하나입니다. 마지막 parent를 따라가면 G ← C ← B ← S이므로 비용 5인 경로를 복원할 수 있습니다.

### 6.1 목적지를 queue에서 꺼낼 때 탐색을 끝내는 이유
{: id="61-왜-발견할-때가-아니라-꺼낼-때-종료할까" }

$g^{\ast}(v)$를 $s$에서 $v$까지의 실제 최소 비용이라고 합시다. Dijkstra에서는 예전 기록이 아닌 유효한 항목을 최소 $g$ 순서로 꺼냈다면, 그 비용은 반드시 $g^{\ast}(v)$입니다. 탐색하는 동안 계속 유지되는 이 성질을 invariant라고 합니다.

최소 비용이 확정된 state를 **settled**라고 합니다. Queue에서 꺼내기 전의 값은 아직 바뀔 수 있는 **tentative** cost입니다. 그림에서 state 옆에 처음 숫자가 표시됐다고 비용이 확정된 것은 아닙니다. Dijkstra의 보장은 “현재 queue에서 가장 작은 값”이라는 사실보다 강합니다. Edge cost가 모두 0 이상이면 유효한 항목을 꺼낸 뒤에는 다른 경로를 더 살펴봐도 그보다 저렴한 경로가 나오지 않습니다.

왜 그럴까요? 방금 꺼낸 state $u$에 도착하는 더 저렴한 경로가 따로 있다고 가정해 보겠습니다. 그 경로를 시작점부터 따라가며 아직 settled가 아닌 첫 state $x$를 고릅니다. 바로 앞 state는 이미 settled이므로 이를 expand할 때 $x$로 가는 항목도 queue에 넣었을 것입니다. 남은 edge cost가 모두 0 이상이니, 이 항목의 비용은 가정한 경로를 따라 $u$까지 가는 비용보다 크지 않습니다. 그러면 $u$보다 먼저 꺼낼 더 저렴한 후보가 queue에 있었다는 결론이 나옵니다. $u$를 최소 비용 후보로 꺼냈다는 사실과 모순입니다.

따라서 목적지의 유효한 항목이 queue의 최소 비용 항목으로 나올 때 탐색을 끝내면 됩니다. 처음 목적지를 발견한 순간에는 이 근거가 없습니다. 앞의 예에서도 A를 expand할 때 비용 11인 경로를 발견했지만, B와 C를 처리하면 비용 5인 경로가 나옵니다.

### 6.2 이전 heap 항목을 그대로 두는 이유
{: id="62-예전-heap-항목은-왜-그대로-둘까" }

Python의 `heapq`에는 기존 항목의 priority를 낮추는 decrease-key 연산이 없습니다. 대신 어떤 state의 비용이 11에서 5로 줄면 새 항목을 넣고 예전 항목은 남겨 둡니다. 나중에 예전 항목을 꺼냈을 때 저장된 비용과 `best_g`가 다르면 버립니다. 필요할 때 오래된 항목을 걸러 내는 이 방식을 **lazy deletion**이라고 합니다. [Python heap 문서](https://docs.python.org/3/library/heapq.html#priority-queue-implementation-notes)에서도 같은 priority queue 구현 방식을 소개합니다.

Heap 배열은 전체를 정렬해 놓은 list와 다릅니다. 최솟값이 root에 있다는 것은 보장하지만 나머지 항목이 비용순으로 나열되지는 않습니다. 화면에 정렬해서 보여 주는 frontier도 읽기 편하게 순서를 바꿔 표시한 것으로, 내부 배열의 배치와 구분해야 합니다.

<details markdown="1">
<summary>더 해보기: 배달 경로와 긴급 출동 시간을 Dijkstra로 계산하기</summary>

### 6.3 배달 경로의 도로 수와 소요 시간
{: id="63-배달-경로-도로-수는-적은데-시간은-더-걸린다" }

여덟 지점을 연결한 도로망입니다. 도로에 적힌 숫자는 이동 시간이며 단위는 분입니다. A-H로 바로 가면 18분, 위쪽의 A-B-C-H로 가면 12분, 아래쪽의 A-D-E-F-G-H로 가면 10분이 걸립니다. 도로를 더 많이 거치는 아래쪽 경로가 가장 빠릅니다. 그림에서 길어 보이는 도로가 반드시 오래 걸리는 것은 아닙니다. 이동 시간은 좌표가 아니라 도로에 적힌 값으로 정합니다.

{% include interactive/article-lab.html id="search-dijkstra-delivery" %}

서로 연결된 지점들을 클릭해 배달 경로를 직접 정하고 Dijkstra의 답과 비교해 보세요. 그다음 교통량을 늘리거나 다리를 막아 보세요. 처음 골랐던 경로가 여전히 가장 빠를까요? 지나갈 수 있는 경로라도 교통량이 달라지면 다른 경로보다 느려질 수 있습니다. 아래쪽 도로의 시간을 세 배로 늘리면 위쪽의 12분 경로가 최적입니다. E-F를 막아도 최적 비용은 12분이 됩니다. H로 통하는 도로를 전부 막으면 배달할 경로가 없습니다.

Solver를 실행하면서 H에 처음 숫자가 표시되는 시점과 H의 유효한 항목을 최소 비용 후보로 꺼내는 시점을 비교해 보세요. 숫자가 처음 뜨면 H로 가는 경로 하나를 찾았다는 뜻입니다. 최소 비용이 확정되는 시점은 그 항목을 꺼낼 때입니다.

직접 클릭해서 만든 것은 실제로 따라갈 배달 경로 하나입니다. 반면 solver의 frontier에는 여러 경로의 후보가 동시에 들어 있습니다. 도로의 숫자와 node의 숫자도 구분합니다. 도로에는 해당 도로를 지나는 데 걸리는 시간을, node에는 A에서 그곳까지의 누적 시간을 표시합니다. 단위는 모두 분이지만 하나는 edge cost이고 다른 하나는 경로 비용입니다. 교통량이나 폐쇄 조건을 바꿨다면 탐색도 다시 시작해야 합니다. 이전 tentative cost는 바꾸기 전의 도로망에서 계산한 값이기 때문입니다.

### 6.4 두 곳에서 동시에 시작하는 multi-source search
{: id="64-두-곳에서-출동하기-시작점이-여러-개여도-한-번에-탐색한다" }

E에 긴급 상황이 생겼고 A와 H에 있는 station 중 한 곳에서 출동한다고 합시다. 구하려는 값은 두 station을 모두 거치는 경로가 아니라 **둘 중 더 빨리 도착할 수 있는 시간**입니다. 두 station을 각각 비용 0으로 같은 priority queue에 넣고 시작하면 됩니다. 이후에는 보통의 relaxation을 하면서 최소 도착 시간과 그 경로의 출발 station을 함께 기록합니다. Station의 집합을 $\mathcal S$, $d(s,v)$를 $s$에서 $v$까지의 최소 이동 시간이라고 하면 다음 값을 구하는 것입니다.

$$
d_{\mathcal S}(v)=\min_{s\in\mathcal S}d(s,v).
$$

{% include interactive/article-lab.html id="search-dijkstra-dispatch" %}

Station의 위치나 도로 조건을 바꾸고 어느 station에서 출동해야 더 빠를지 예상해 보세요. 기본 도로망에서 station이 A와 H라면, E에는 A에서 4분, F에는 H에서 4분 만에 도착합니다. Station을 A와 G에 두면 E까지는 양쪽 모두 4분입니다. 시간이 같을 때 화면에 표시할 담당 station은 정해진 tie-break 규칙으로 고릅니다. 표시된 쪽이 실제로 더 빠른 것은 아닙니다.

이것이 **multi-source Dijkstra**입니다. 각 지점마다 가장 빨리 도착할 station과 시간을 계산합니다. 같은 station이 여러 지점의 담당으로 나올 수 있지만, 이 계산에는 차량 수나 출동 일정이 들어 있지 않습니다. 여러 긴급 상황이 동시에 생겼을 때 차량을 어떻게 나눌지도 별도의 문제입니다.

<details markdown="1">
<summary>Python에서 가상의 super-source 연결하기</summary>

```python
roads = [("A", "H", 18), ("A", "B", 4), ("B", "C", 4), ("C", "H", 4),
         ("A", "D", 2), ("D", "E", 2), ("E", "F", 2), ("F", "G", 2),
         ("G", "H", 2), ("B", "E", 3), ("C", "F", 3)]
town = {name: [] for name in "ABCDEFGH"}
for u, v, minutes in roads:
    town[u].append((v, minutes))
    town[v].append((u, minutes))

super_source = object()
dispatch_graph = {u: edges[:] for u, edges in town.items()}
dispatch_graph[super_source] = [("A", 0), ("H", 0)]
assert dijkstra(town, "A", "H")[1] == 10
assert dijkstra(dispatch_graph, super_source, "E")[1] == 4
assert dijkstra(dispatch_graph, super_source, "F")[1] == 4
```

가상의 시작점에서 각 station으로 비용 0인 edge를 연결하면 기존 `dijkstra` 함수를 그대로 사용할 수 있습니다. 이 edge는 실제 도로가 아니라 여러 출발점을 하나로 묶기 위한 장치입니다. Browser의 실습에서는 가상 vertex 없이 두 station을 직접 비용 0으로 넣습니다. 계산되는 최소 도착 시간은 같습니다.

</details>

</details>

## 7. 아직 찾지 못한 길의 비용을 어떻게 추정할까?
{: id="7-heuristic-더-쉬운-문제의-답으로-남은-비용을-추정한다" }

처음의 잔디밭으로 돌아가 봅시다. S에서 바로 위 칸까지 왔다면 목적지는 여기서 오른쪽으로 네 칸, 아래로 한 칸 떨어져 있습니다. 중간에 뭐가 있든 **적어도 다섯 걸음**은 더 걸어야 합니다. 한 걸음에 아무리 적게 들더라도 1이니, 앞으로 드는 비용은 5 이상입니다. 아직 어떤 길로 갈지도 모르는데 여기까지는 알 수 있습니다.

이렇게 현재 위치 $n$에서 목적지까지 남은 비용을 추정하는 함수를 **heuristic**이라고 하고 $h(n)$으로 씁니다. 이 추정값이 실제 최소 비용을 넘지 않는다는 근거가 있으면 **lower bound**로 쓸 수 있습니다. 추정값이 5라고 해서 꼭 다섯 걸음 만에 도착할 수 있다는 뜻은 아닙니다. 울타리가 가로막고 있다면 두 걸음 더 돌아가야 할 수도 있습니다.

Dijkstra는 출발 후 누적한 비용만 비교합니다. 그 값만으로는 앞으로 목적지까지 가는 데 얼마나 더 들지 알 수 없습니다. 이때 필요한 정보가 heuristic입니다. `best_g`에는 “여기까지 오는 데 든 비용”을 기록하고, heuristic으로는 “여기서 목적지까지 더 들 비용”을 추정합니다. 목적지가 정해져 있다면 현재 state를 입력으로 받는 간단한 함수로 만들 수 있습니다. 탐색 중에는 필요할 때 이 함수만 계산하면 됩니다. 매번 별도의 최단 경로 탐색을 실행할 필요는 없습니다.

같은 state까지 더 저렴한 경로를 찾으면 그곳까지 든 비용의 기록이 바뀝니다. 그렇다고 앞으로 드는 비용까지 달라질까요? State와 목적지, 이후의 이동 규칙이 그대로라면 고정된 heuristic의 값도 그대로입니다. Heuristic은 성공 확률이나 추정의 신뢰도가 아니라 **비용의 추정값**이므로, 실제 경로 비용과 같은 단위를 써야 합니다.

상하좌우로만 움직이는 grid를 생각해 보겠습니다. 벽을 모두 없애고 각 이동 비용을 공통 lower bound $a$로 낮추면 원래보다 쉬운 문제가 됩니다. 실제 수평/수직 이동 비용이 각각 적어도 $a$라면, 이렇게 바꾼 grid에서 $(x,y)$부터 $(x_t,y_t)$까지의 최소 비용은 다음과 같습니다.

$$
\begin{aligned}
h_{\mathrm{Manhattan}}(n)
&=a\bigl(\lvert x-x_t\rvert\\
&\qquad+\lvert y-y_t\rvert\bigr).
\end{aligned}
\tag{8}
$$

이 값이 lower bound가 되는 이유는 이동 규칙에서 찾을 수 있습니다. 목적지에 도착하려면 가로 좌표 차이와 세로 좌표 차이를 모두 없애야 합니다. 상하좌우 이동 한 번으로는 한 좌표만 한 칸 바꿀 수 있습니다. 벽 때문에 돌아가면 이동 횟수가 늘 수는 있지만, 벽이 있다고 꼭 필요한 좌표 변화가 줄어들지는 않습니다.

이처럼 제약을 없애고 기존 이동의 비용도 올리지 않도록 만든 문제가 **relaxed problem**입니다. 쉬워진 문제의 최적 비용은 원래 문제의 최적 비용보다 클 수 없습니다. 따라서 relaxed problem의 정확한 답을 원래 문제의 lower bound로 사용할 수 있습니다. 감으로 숫자를 정하는 대신, 과대평가하지 않는다는 근거까지 갖춘 heuristic을 만드는 방법입니다. Berkeley의 [informed search 강의 노트](https://inst.eecs.berkeley.edu/~cs188/textbook/search/informed.html)도 이 원리로 heuristic을 설명합니다.

예를 들어 현재 위치가 2열 1행이고 목적지가 6열 4행이라고 합시다. 가로로 최소 네 번, 세로로 최소 세 번 이동해야 합니다. 한 번의 이동 비용이 적어도 2라면, 벽을 없애고 비용을 2로 낮춘 문제의 답은 14입니다. 벽을 피해 돌아가느라 실제 최소 비용이 18이 될 수는 있어도 14보다 작아질 수는 없습니다. 14는 좌표와 최소 이동 비용만으로 바로 계산합니다. 실제 답인 18을 알아내려면 벽을 피해 갈 경로를 탐색해야 합니다. Heuristic은 이처럼 정답을 직접 구하는 것보다 적은 계산으로 탐색에 쓸 정보를 제공할 때 유용합니다.

**앞의 도로망에서는 어떻게 추정하면 좋을까요?** A에서 G로 가는 길이 막혀서 지금은 9분이 걸리지만 차가 없을 때는 1분이면 된다고 합시다. 지도를 한 장 더 그려 A → G에만 9 대신 1이라고 적습니다. 이 지도는 시간을 추정할 때만 씁니다. 어느 경로를 택하든 이 지도에서 걸리는 시간은 실제보다 길어질 수 없으니, 여기서 구한 최소 시간은 원래 문제의 lower bound가 됩니다.

G부터 거꾸로 계산하면 간단합니다. G에서는 더 갈 필요가 없으니 0분입니다. C에서는 마지막 한 구간만 가면 되니 1분, B에서는 C까지 1분을 더해 2분입니다. A에서는 추정용 지도에 적힌 대로 1분입니다. S에서는 A를 거치는 `2 + 1 = 3`분과 B를 거치는 `3 + 1 + 1 = 5`분 중 작은 쪽을 고릅니다. 이렇게 하면 다섯 지점의 추정값이 모두 정해집니다.

### 7.1 추정값만 사용하는 greedy best-first search
{: id="71-greedy-best-first-search는-추정값만-사용한다" }

**Greedy best-first search**는 다음 값으로 후보의 순서를 정합니다.

$$
f_{\mathrm{greedy}}(n)=h(n).
\tag{9}
$$

목적지까지 남은 추정 비용이 작은 후보를 우선하므로 빠르게 goal을 찾을 수 있습니다. 다만 그 후보에 도착하기까지 든 비용은 비교하지 않습니다. 목적지에 가까워 보이는 state라도 그곳까지 오는 데 이미 큰 비용을 썼을 수 있습니다.

방금 구한 추정값을 그대로 써 봅시다.

$$
\begin{aligned}
h(S)&=3,\quad h(A)=1,\\
h(B)&=2,\quad h(C)=1,\\
h(G)&=0.
\end{aligned}
$$

어느 지점에서도 남은 시간을 실제보다 길게 잡지 않았습니다. 그렇다면 지금까지 걸린 시간 $g$는 무시해도 될까요?

S에서 갈 수 있는 곳은 A와 B입니다. Greedy는 남은 시간이 더 짧아 보이는 A를 먼저 살펴봅니다. 이제 A를 거쳐 G까지 가는 길을 하나 찾았습니다. 11분이 걸립니다. **바로 이때** 다음 두 후보를 비교해 보세요.

| 후보 | 지금까지 $g$ | 남은 시간 추정 $h$ | 합계 $g+h$ |
| --- | ---: | ---: | ---: |
| B | 3 | 2 | 5 |
| A를 거친 G | 11 | 0 | 11 |
{: .astar-worked-table }

Greedy는 남은 시간만 따지므로 목적지인 G를 고릅니다. Dijkstra는 지금까지 11분이 걸린 G보다 3분밖에 안 걸린 B를 먼저 살펴봅니다. 이번에는 두 경로 모두 **출발지부터 목적지까지 걸리는 시간**을 비교해 봅시다. A를 거치는 길은 11분이 걸립니다. B에서는 아직 나머지 길을 찾지 못했지만, 앞으로 2분이 더 걸린다고 추정하면 총 5분입니다. B 쪽을 더 알아볼 만하겠지요.

이때 A에서 B로 되돌아가는 시간은 셀 필요가 없습니다. 실제로 A까지 걸어간 게 아니라, S에서 출발하는 두 경로를 지도 위에서 비교하고 있으니까요.

<div class="astar-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-04-priority-functions.svg" alt="Dijkstra는 누적 비용, greedy는 남은 비용 추정값, A*는 두 값의 합으로 탐색 순서를 정합니다." width="1512" height="1036"></div>
<div class="astar-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-04-priority-functions-mobile.svg" alt="Priority를 g, h, 두 값의 합 중 무엇으로 정하느냐에 따라 frontier에서 고르는 후보가 달라집니다." width="700" height="1680"></div>

*Figure 4. A에서 나가는 도로를 확인한 직후입니다. Greedy는 G를 고릅니다. Dijkstra와 A\*는 둘 다 B를 고르지만, 전자는 지금까지 걸린 3분을, 후자는 앞으로 걸릴 시간까지 합한 5분을 기준으로 판단합니다.*

## 8. A\*의 누적 비용과 남은 비용 추정값
{: id="8-a-지금까지의-비용과-남은-비용을-더한다" }

A\*는 지금까지 든 비용에 앞으로 들 것으로 추정한 비용을 더해 priority를 정합니다.

$$
f(n)=g(n)+h(n).
\tag{10}
$$

$g(n)$은 시작점에서 현재 위치 $n$까지 찾아낸 경로, 즉 **prefix**에 실제로 든 비용입니다. $h(n)$은 $n$에서 목적지까지 남은 구간, 즉 **suffix**의 최소 비용을 추정합니다. 둘의 합은 **현재 후보 경로를 거쳐 목적지까지 가는 전체 예상 비용**입니다. Heuristic을 계산할 때 장애물을 무시했을 수도 있으므로, 이 추정값과 비용이 정확히 같은 실제 경로가 존재할 필요는 없습니다.

$h\equiv0$으로 놓으면 후보를 비교하는 기준이 Dijkstra와 같아집니다. Tie-break까지 같게 처리하면 동작도 같습니다. A\*는 Dijkstra와 무관한 새 탐색 방식이 아니라, 같은 relaxation에 목적지까지의 추정 비용을 더해 순서를 정하는 알고리즘입니다.

여기서 한 가지 짚고 넘어갈 게 있습니다. **지금 가장 유망해 보이는 길을 끝까지 따라갈 필요는 없습니다.** 합이 가장 작은 후보를 꺼냈다는 건 다음에 어느 지점에서 나가는 길을 살펴볼지 정했다는 뜻입니다. 그 길이 생각보다 비싸다면 다른 후보가 먼저 뽑힐 수 있습니다.

앞의 graph로 실행 순서를 따라가 보겠습니다. 괄호에는 `(g, h, f)`를 적었습니다. 같은 state의 기록이 여러 개라면 현재 유효한 최신 항목만 표시했습니다.

| 방금 expand한 state | 유효한 frontier 항목 | 다음에 꺼낼 항목 |
| --- | --- | --- |
| 아직 없음 | S `(0, 3, 3)` | S |
| S | A `(2, 1, 3)`; B `(3, 2, 5)` | A |
| A | B `(3, 2, 5)`; G `(11, 0, 11)` | B |
| B | C `(4, 1, 5)`; G `(11, 0, 11)` | C |
| C | G `(5, 0, 5)` | G: 비용 5 반환 |
{: .astar-worked-table }

A\*도 처음에는 A를 고릅니다. Heuristic이 첫 선택부터 정답 경로를 알아맞혀야 하는 것은 아닙니다. G까지 가는 길을 하나 찾았더라도 그보다 점수가 낮은 후보가 있다면 그 후보부터 살펴봅니다. C를 expand하면 G까지의 기록이 비용 5인 경로로 바뀝니다. Heap 안에 비용 11인 예전 항목이 남아 있을 수는 있지만, 현재 가장 저렴한 경로는 비용 5인 쪽입니다.

이번에는 **추정용 지도에서만** A → G의 시간을 바꿔 보세요. 이 값을 $r$이라고 하면 $h(A)=r$이고 $h(S)=\min(2+r,5)$입니다. 어느 값을 골라도 실제로 A에서 G로 가면 9분이 걸립니다. 값을 바꿀 때마다 처음부터 다시 탐색합니다.

{% include interactive/article-lab.html id="astar-relax" %}

$r=1$이면 $2+1<3+2$라서 A가 먼저입니다. $r=4$로 바꾸면 $2+4>3+2$이므로 B를 먼저 살펴봅니다. 이번에는 B에서 C를 거쳐 5분 만에 도착하는 길을 찾을 때까지 A가 한 번도 뽑히지 않습니다. $r=3$이면 둘 다 5분으로 동점입니다. 이 실습에서는 남은 시간이 더 짧아 보이는 B를 먼저 고릅니다. 어느 경우에나 정답은 같습니다. 정답을 찾기까지 얼마나 많은 곳을 살펴보느냐가 달라집니다.

그런데 추정값 하나 구하자고 지도를 또 풀어야 한다면 무슨 이득이 있을까요? 지점이 다섯 곳이면 별 차이가 없습니다. 반면 큰 지도에서 벽을 없애고 한 걸음의 비용을 통일하면, 복잡한 길찾기 문제가 가로와 세로로 몇 칸 떨어져 있는지 계산하는 문제로 바뀝니다. 탐색을 덜 해서 절약한 시간이 추정값을 계산하는 데 든 시간보다 길어야 실제로 빨라집니다.

### 8.1 Admissibility와 남은 비용의 lower bound
{: id="81-admissibility-실제-남은-최소-비용보다-크게-추정하지-않는다" }

$n$에서 $t$까지 가는 실제 최소 비용을 $h^{\ast}(n)$이라고 합시다. 0 이상인 heuristic이 다음을 만족하면 **admissible**하다고 합니다.

$$
\begin{gathered}
0\le h(n)\le h^{\ast}(n),\\
h(t)=0.
\end{gathered}
\tag{11}
$$

목적지로 갈 수 없는 state에서는 $h^{\ast}(n)=\infty$이므로 유한한 heuristic을 써도 이 부등식을 만족합니다. 문제는 목적지에 갈 수 있는 state에서 남은 비용을 실제보다 크게 잡는 경우입니다. 실제로는 더 싼 경로인데도 점수가 커져서 차례가 뒤로 밀립니다. 그사이에 더 비싼 경로를 답으로 내놓고 탐색을 끝낼 수도 있습니다.

지금까지 실제로 찾은 경로의 비용 $g(n)$은 어떨까요? 더 싼 길을 아직 찾지 못했을 수는 있어도 $g(n)$이 실제 최소 비용보다 작을 수는 없습니다. 그래서 $g(n)\ge g^{\ast}(n)$입니다.

$g^{\ast}(n)$은 **시작점에서 해당 state까지**의 실제 최소 비용이고, $h^{\ast}(n)$은 **해당 state에서 목적지까지**의 실제 최소 비용입니다. 별표는 최적값을 구분하는 기호입니다. 알고리즘은 이 값들을 미리 알고 시작하지 않습니다. `best_g`에는 지금까지 찾은 가장 저렴한 prefix의 비용을 저장하고, suffix의 비용은 주어진 heuristic으로 추정합니다.

지금까지 찾은 경로를 따라 여기까지 왔다고 합시다. 이 구간에 든 비용은 이미 정해졌고, 남은 구간의 비용은 실제 최솟값을 넘지 않게 추정했습니다. 그러니 **여기까지 오는 길을 바꾸지 않는다면** 목적지까지 가는 데 드는 총비용은 아무리 적어도 $f(n)$입니다. 처음부터 이곳까지 더 싼 길로 올 수 있었다면 어떨까요?

어떤 state까지 현재 기록한 비용은 8, 실제 최소 비용은 4라고 합시다. 여기서 목적지까지 가는 최소 비용이 3이고 heuristic이 2라면, 현재 경로의 총비용 추정치는 10입니다. 하지만 그 state를 거치는 최적 경로의 비용은 7입니다. Heuristic에는 문제가 없습니다. 아직 그 state까지의 최적 prefix를 찾지 못해서 차이가 생겼습니다. 따라서 최적성을 증명할 때는 아무 frontier 항목이 아니라 **prefix 비용이 이미 최적인 항목**이 필요합니다.

### 8.2 Admissible A\*가 최적 경로를 찾는 이유
{: id="82-admissible-a는-왜-최적-경로를-반환할까" }

A에서 나가는 도로까지 확인한 순간에 멈춰 봅시다. G를 발견하자마자 끝냈다면 11분이 걸리는 길을 택했을 겁니다. 대신 **다음**을 누르면서 최적 경로 위의 어느 지점이 순서를 기다리고 있는지 확인해 보세요. B, C, G가 차례로 뽑히고, 뽑힐 때마다 점수는 5입니다. 점선으로 그린 최적 경로는 결과를 확인하기 위해 표시해 둔 겁니다. 알고리즘은 이 경로를 모릅니다.

{% include interactive/article-lab.html id="astar-proof" %}

이번에는 $h(B)=9$로 바꿔 보세요. B의 점수는 $3+9=12$가 됩니다. 이미 찾아둔 G의 점수 11보다 큽니다. 그래서 B에서 어디로 갈 수 있는지 확인하기도 전에 G를 꺼내고 끝납니다. 도로에서 걸리는 시간을 잘못 더한 게 아닙니다. B에서 남은 시간을 너무 길게 잡은 게 문제였습니다.

**그렇다면 남은 시간을 실제 최소 시간보다 길게 잡지 않는 한 이런 일이 절대 없을까요?** 목적지까지 갈 수 있는 유한한 graph에서 최적 경로 하나를 골라 봅시다. 모든 edge cost는 유한하고 0 이상이고, 탐색 중에는 같은 admissible heuristic을 씁니다. 이미 처리한 state라도 더 싼 경로를 찾으면 다시 queue에 넣습니다. 이를 **reopening**이라고 합니다.

1. **최적 경로는 중간까지만 가더라도 최적입니다.** 가령 B까지 더 빨리 가는 길이 있다면 거기까지만 바꾸고 B부터는 원래대로 가면 됩니다. 전체 시간도 줄어들 테니 처음 고른 길이 최적이었다는 가정에 어긋납니다. 단, B에 어떻게 도착했든 이후에 갈 수 있는 길은 같아야 합니다.
2. **시작점부터 최적 경로를 따라가 봅시다.** 그 지점까지의 최소 비용으로는 아직 한 번도 expand하지 않은 첫 state를 $n$이라고 합시다. 시작점이라면 이미 비용 0으로 queue에 들어 있습니다. 아니라면 바로 앞 지점을 최소 비용으로 처리하면서 $n$까지 가는 최소 비용도 계산했을 겁니다.
3. **그 비용으로 들어간 후보는 아직 차례를 기다리고 있습니다.** 이미 최소 비용이니 더 싼 기록으로 교체될 일은 없습니다. 그 비용으로 꺼내서 처리했다면 2번에서 그다음 지점으로 넘어갔겠지요. 예전에 $n$을 더 비싼 비용으로 처리한 적이 있더라도 reopening을 허용했으니 최소 비용으로 다시 들어갑니다.

목적지를 꺼내기 직전까지 매번 이런 후보가 적어도 하나는 있습니다. 위 예제에서는 B, C, G가 차례로 그 역할을 했습니다. 최적 경로를 그 지점에서 둘로 나누면 앞뒤 구간의 실제 최소 비용을 더한 값은 출발점부터 목적지까지의 최소 비용 $C^{\ast}$와 같습니다. 이 후보는 지금까지 든 비용이 정확히 최소이고, 앞으로 들 비용은 실제 최솟값보다 크게 잡지 않았습니다.

$$
\begin{aligned}
f(n)&=g^{\ast}(n)+h(n)\\
&\le g^{\ast}(n)+h^{\ast}(n)\\
&=C^{\ast}.
\end{aligned}
\tag{12}
$$

이제 A\*가 비용 $C>C^{\ast}$인 goal을 꺼내려 한다고 가정해 보겠습니다. 이 goal의 priority는 $C+h(t)=C$입니다. 그러나 frontier에는 priority가 $C^{\ast}$ 이하인 항목이 아직 남아 있습니다. Min-priority queue라면 그 항목을 먼저 꺼내야 하므로 더 비싼 goal을 먼저 꺼낼 수 없습니다. 따라서 반환하는 goal의 비용은 $C^{\ast}$입니다.

코드에서도 이 논리에 맞춰 두 가지를 지켜야 합니다. 첫째, goal의 heuristic은 0으로 둬야 합니다. 그래야 goal의 priority가 기록한 경로 비용과 같아집니다. 둘째, goal을 처음 발견했을 때가 아니라 queue에서 가장 작은 **유효한** 항목으로 꺼냈을 때 종료합니다. 비용 11인 goal을 처음 발견했던 위 예제처럼, 발견 시점에는 더 작은 priority의 다른 후보가 남아 있을 수 있습니다.

여기서 증명한 것은 반환하는 경로의 최적성입니다. *모든* state를 최적 prefix 비용으로만 expand한다는 더 강한 성질을 보장하는 충분조건이 바로 consistency입니다. 또한 A\*는 최종 경로 밖의 state도 탐색할 수 있습니다. Heuristic이 낮은 비용을 예상한 후보가 실제로는 막다른 길로 이어질 수도 있기 때문입니다.

<details markdown="1">
<summary>유한한 graph와 strict update 조건이 중요한 이유</summary>

유한한 graph에서 비용이 0 이상이면, 더 저렴할 때만 갱신하는 strict improvement 조건 덕분에 zero-cost cycle에서 같은 비용으로 갱신을 반복하지 않습니다. 경로가 없을 때는 도달 가능한 후보를 모두 처리하고 실패를 반환할 수 있습니다. 무한한 state space에서는 조건이 더 필요합니다. 해가 있으면 반드시 찾는 성질을 completeness라고 하는데, 이를 보장하려면 보통 각 state의 successor 수가 유한하고 모든 step cost가 양수인 공통 lower bound $\epsilon$ 이상이라고 가정합니다. 그래야 유한한 비용 한도 안에 있는 관련 경로도 유한 개로 제한됩니다. 유한한 grid에서 탐색이 끝났다는 사실만으로 모든 무한 planning 문제에서도 종료한다고 보장할 수는 없습니다.

</details>

## 9. Consistency: 이미 처리한 state를 다시 열어야 하는 이유

Dijkstra는 지금까지 든 비용이 가장 적은 후보부터 꺼냅니다. 비용이 음수인 edge가 없다면, 이보다 비싼 경로를 아무리 연장해도 더 싸질 수는 없습니다. 그래서 stale entry를 제외하고 어떤 state를 처음 꺼내면 그곳까지의 최소 비용이 확정됩니다. A\*도 priority 값이 가장 작은 후보부터 꺼냅니다. 그렇다면 한 번 처리한 state는 다시 볼 필요가 없을까요?

A\*의 priority에는 **지금까지 든 비용과 앞으로 들 비용의 추정값**이 모두 들어갑니다. 한 걸음 가면 그만큼 비용을 더 내지만, 남은 비용의 추정값은 줄어들 수 있습니다. 두 값의 합이 이전보다 작아지지 않으려면 추정값이 줄어든 폭이 한 걸음에 든 비용보다 크지 않아야 합니다.

Admissibility는 각 state의 추정값이 목적지까지 실제로 필요한 최소 비용을 넘지 않는다는 조건입니다. **Consistency**는 이웃한 두 state의 추정값 사이에도 다음 관계가 성립할 것을 요구합니다. 모든 directed edge에서 확인해야 하는 조건입니다.

$$
\begin{gathered}
h(u)\le c(u,v)+h(v),\\
h(t)=0.
\end{gathered}
\tag{13}
$$

$u$에서 바로 다음 state로 이동하는 비용에 그곳의 추정값을 더해 보겠습니다. 이 합이 이동 전의 추정값보다 작아지면 안 됩니다. Triangle inequality와 비슷한 조건입니다. 목적지까지 이어지는 경로의 edge마다 이 부등식을 적용하면 $h(u)\le C(u\leadsto t)$를 얻습니다. 가장 저렴한 경로에도 성립하므로 admissibility도 만족합니다.

두 조건의 차이는 비교 대상에 있습니다. Admissibility는 목적지까지 남은 최소 비용과 추정값을 비교합니다. 두 값을 직접 대조하려면 정답을 알아야 하지만, 7절에서 벽을 없앴을 때처럼 정답을 구하지 않고도 부등식이 성립한다는 걸 증명할 수 있습니다. Consistency는 이웃한 두 state의 추정값과 이미 아는 edge cost 하나만 비교하면 됩니다. 예를 들어 edge cost가 1이고 이동 후 heuristic이 0이라면, 이동 전 heuristic은 최대 1이어야 consistent합니다. 이동 전 값이 4라면 목적지까지 실제로 비용이 4 이상 들더라도 consistency는 위반합니다. 전체 비용은 과대평가하지 않았지만, 비용 1짜리 이동 한 번에 추정값이 4나 줄었기 때문입니다.

발견한 특정 경로에서 $g(v)=g(u)+c(u,v)$이므로

$$
\begin{aligned}
f(v)-f(u)&=c(u,v)\\
&\quad+h(v)-h(u)\\
&\ge0.
\end{aligned}
\tag{14}
$$

입니다. 즉, 이 경로를 따라 한 step씩 이동할 때 priority는 줄어들지 않습니다. Consistent A\*에서는 stale entry를 제외한 첫 expansion 때 해당 state까지의 최적 비용이 확정됩니다. 그러므로 한 번 처리한 state를 permanent closed set에 넣고 다시 처리하지 않아도 됩니다. 반면 admissible하지만 inconsistent한 heuristic에서는 뒤늦게 더 저렴한 경로가 발견될 수 있어, 같은 state를 다시 expand해야 할 수 있습니다.

### 9.1 네 state만으로 만드는 반례

다음 directed edge들을 사용합니다.

$$
\begin{gathered}
S\to A:3,\quad S\to B:1,\\
B\to A:1,\quad A\to G:3,\\
B\to G:100.
\end{gathered}
$$

최적 경로는 $S\to B\to A\to G$이며 비용은 5입니다. Heuristic은 다음과 같이 정합니다.

$$
\begin{aligned}
h(S)&=5,\quad h(A)=0,\\
h(B)&=4,\quad h(G)=0.
\end{aligned}
$$

S, A, B, G에서 목적지까지 남은 최소 비용은 차례로 5, 3, 4, 0입니다. 어느 추정값도 이를 넘지 않으므로 모두 admissible합니다. 하지만 $S\to A$에서는 $5>3+0$, $B\to A$에서는 $4>1+0$이므로 두 edge에서 consistency가 성립하지 않습니다. 특히 두 번째 부등식에 주목해 보세요. B를 거치면 A까지 가는 더 싼 길이 나옵니다.

S를 expand하면 A는 $(g,f)=(3,3)$, B는 $(1,5)$입니다. A의 priority가 더 작으므로 A부터 expand합니다. 이때 G까지 가는 경로를 하나 찾습니다. 비용은 6입니다. 하지만 queue에는 priority가 5인 B가 남아 있습니다. B를 거치면 $g(A)=2$로 줄어듭니다. 이미 처리한 A를 다시 살펴보지 않으면 G까지의 비용은 6에 머뭅니다. A를 priority 2로 다시 열어야 G까지의 비용도 5로 줄어듭니다.

B에서 A로 이동할 때 priority는 줄지만, 실제로 낸 비용은 늘어납니다. Prefix 비용은 1에서 2로 증가합니다. Priority가 5에서 2로 떨어지는 것은 비용 1짜리 edge를 지나는 동안 heuristic이 4에서 0으로 크게 줄기 때문입니다. 한편 A에 도착하는 두 경로를 비교하면, 새 prefix의 비용 2가 예전에 기록한 비용 3보다 작습니다. **B에서 A로 이동하며 비용이 늘어나는 것**과 **A까지 가는 경로를 더 저렴한 것으로 바꾸는 것**은 서로 다른 비교입니다.

Reopening할 때는 A까지의 최소 기록 비용을 2로 고치고, parent를 S에서 B로 바꾼 뒤 frontier에 다시 넣습니다. 이후 A를 다시 expand하면서 G의 비용도 5로 줄입니다. 이때 G의 parent도 필요하면 고치고 새 goal 후보를 넣습니다. 비용만 고치고 parent를 그대로 두면 복원한 경로와 비용이 맞지 않습니다. 반대로 parent만 고치고 A를 다시 expand하지 않으면 G처럼 그 뒤에 있는 state의 비용은 갱신되지 않습니다.

<div class="astar-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-06-reopening.svg" alt="Heuristic이 admissible하지만 inconsistent해서 B를 거쳐 더 저렴한 경로를 찾으면 A를 다시 열어야 합니다." width="1512" height="826"></div>
<div class="astar-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-06-reopening-mobile.svg" alt="비용 3에서 확장한 A를 비용 2에서 다시 열어 목적지까지의 비용이 6에서 5로 줄어듭니다." width="700" height="1344"></div>

*Figure 5. A의 parent는 S에서 B로 바뀌지만 G의 parent는 그대로 A입니다. A까지 가는 비용이 3에서 2로 줄어든 뒤 A에서 나가는 길을 한 번 더 확인해야 G의 비용도 6에서 5로 줄어듭니다.*

여기서 **언제 멈추는가**와 **어느 state를 다시 여는가**는 별개의 결정입니다.

| 종료 조건 | A를 다시 처리 | 반환 비용 |
|---|---|---:|
| G를 처음 발견할 때 | 기회가 없음 | 6 |
| G를 queue에서 꺼낼 때 | 건너뜀 | 6 |
| G를 queue에서 꺼낼 때 | 더 싼 경로가 있으면 허용 | 5 |
{: .astar-worked-table }

앞의 두 경우는 같은 답을 내지만, 첫 번째는 B를 확인하기 전에 멈추고 두 번째는 B에서 찾은 개선을 버립니다.

### 9.2 Heuristic에서 성립하지 않는 조건 찾기
{: id="92-heuristic-탐정-어느-보장이-깨졌는지-찾아보자" }

{% include interactive/article-lab.html id="search-astar-detective" %}

Admissible하지만 inconsistent한 예제를 고르고, 각 단계에서 다음에 꺼낼 state를 먼저 예상해 보세요. Reopening을 켜고 실행한 뒤, 같은 graph에서 reopening만 끄고 다시 실행합니다. A는 비용 3으로 먼저 expand되고, 나중에 B를 통해 비용이 2로 줄어듭니다. Reopening을 허용하면 답은 5지만, 한 번 처리한 A를 계속 무시하면 답은 6입니다. Graph나 목표가 바뀐 것이 아니라, 새로 찾은 저렴한 prefix를 다음 계산에도 반영했는지가 결과를 가릅니다.

이번에는 비용을 과대평가하는 예제를 고릅니다. B에서 남은 실제 최적 비용은 4인데 heuristic은 8입니다. 이 경우 reopening을 켜 두어도 B를 살펴보기 전에 비용 6인 goal에서 종료할 수 있습니다. Reopening은 뒤늦게 찾은 비용 개선을 반영하는 장치입니다. 잘못된 heuristic 때문에 유망한 후보를 너무 늦게 고르는 문제까지 해결하지는 못합니다.

남은 최소 비용을 정확히 쓰는 예제와도 비교해 보세요. **Admissibility**는 state별로, **consistency**는 edge별로 확인합니다. Consistency 부등식을 어기는 edge가 하나라도 있으면 inconsistent합니다. 정답 경로를 한 번 찾았다는 사실만으로는 두 조건을 만족하는지 판단할 수 없습니다.

<details markdown="1">
<summary>Edge cost를 바꿔 A*를 Dijkstra로 해석하는 방법</summary>

새로운 edge cost를 다음과 같이 정의합니다.

$$
\begin{aligned}
c_h(u,v)&=c(u,v)\\
&\quad+h(v)-h(u).
\end{aligned}
\tag{15}
$$

Consistency가 성립한다는 것은 새 비용이 $c_h(u,v)\ge0$을 만족한다는 것과 같습니다. S에서 $n$까지 새 edge cost를 모두 더하면, 중간 state의 heuristic 항들은 서로 상쇄됩니다.

$$
\begin{aligned}
g_h(n)&=g(n)+h(n)-h(s)\\
&=f(n)-h(s).
\end{aligned}
\tag{16}
$$

모든 priority에서 같은 상수 $h(s)$를 빼도 순서는 바뀌지 않습니다. 따라서 consistent A\*의 탐색 순서는 새로 정의한 0 이상의 edge cost에 Dijkstra를 적용했을 때와 같습니다. 시작점부터 목적지까지 이어지는 경로들의 비용에도 같은 상수 $h(t)-h(s)$가 더해지므로, 어떤 경로가 가장 저렴한지도 달라지지 않습니다. Dijkstra의 최적성 보장을 이 새 비용에 적용하면, consistent A\*가 최적 경로를 찾는 이유와 reopening이 필요 없는 이유를 함께 설명할 수 있습니다.

</details>

## 10. Lazy deletion과 reopening을 포함한 Python A\* 구현

`heuristic(node)`는 node를 받아 추정값을 돌려주는 함수이며, 탐색 도중 그 값이 바뀌어서는 안 됩니다. `weight`는 0 이상으로 지정합니다. 일반 A\*는 `weight=1`, Dijkstra는 0을 사용하며, heuristic의 비중을 더 높이는 weighted A\*는 13절에서 다룹니다. Graph는 앞과 같은 adjacency list 형식으로 전달합니다.

```python
import math

def astar(graph, start, goal, heuristic, weight=1):
    # Cache a state-only heuristic: changing estimates during search would
    # invalidate this implementation's stored priorities and its proof.
    h_cache = {}
    def finite(x):
        # math.isfinite coerces very large Python integers to float.
        return isinstance(x, int) or math.isfinite(x)

    if not finite(weight) or weight < 0:
        raise ValueError("weight must be finite and nonnegative")

    def h(node):
        if node not in h_cache:
            value = heuristic(node)
            if not finite(value) or value < 0:
                raise ValueError("heuristic must be finite and nonnegative")
            h_cache[node] = value
        return h_cache[node]

    if h(goal) != 0:
        raise ValueError("the goal heuristic must be zero")
    serial = count()
    best_g = {start: 0}
    parent = {start: None}
    # Tuple fields: priority, h tie-breaker, unique serial, g snapshot, state.
    heap = [(weight * h(start), h(start), next(serial), 0, start)]
    expansion_order = []  # Includes repeated expansions after reopening.

    while heap:
        _priority, _h, _serial, g_entry, u = heappop(heap)
        if g_entry != best_g[u]:
            continue  # Skip an obsolete g snapshot before testing the goal.
        if u == goal:
            return reconstruct(parent, goal), g_entry, expansion_order

        expansion_order.append(u)
        for v, edge_cost in graph.get(u, []):
            if not finite(edge_cost) or edge_cost < 0:
                raise ValueError("edge costs must be finite and nonnegative")
            candidate = g_entry + edge_cost
            if not finite(candidate):
                raise OverflowError("path cost overflow")
            if candidate < best_g.get(v, math.inf):
                best_g[v] = candidate
                parent[v] = u
                # No closed-set rejection: even an expanded state may improve.
                heappush(heap, (candidate + weight * h(v), h(v),
                                next(serial), candidate, v))

    return None, math.inf, expansion_order

H = {"S": 3, "A": 1, "B": 2, "C": 1, "G": 0}
path, cost, expanded = astar(graph, "S", "G", H.__getitem__)
assert path == ["S", "B", "C", "G"] and cost == 5

reopen_graph = {
    "S": [("A", 3), ("B", 1)], "A": [("G", 3)],
    "B": [("A", 1), ("G", 100)], "G": [],
}
RH = {"S": 5, "A": 0, "B": 4, "G": 0}
path, cost, expanded = astar(reopen_graph, "S", "G", RH.__getitem__)
assert cost == 5 and expanded == ["S", "A", "B", "A"]
```

예제에서 `H.__getitem__`은 dictionary의 값을 읽는 함수를 가리킵니다. Node를 인자로 주면 `H[node]`를 반환하므로, `lambda node: H[node]`라고 써도 같습니다. 가능한 이동과 비용은 graph에, 이 목적지에 대한 heuristic은 별도의 dictionary에 저장했습니다.

반환하는 expansion list에는 goal이 빠져 있습니다. Goal을 꺼내면 곧바로 종료하고 outgoing edge를 살펴보지 않기 때문입니다. 일부 도구는 goal을 꺼내는 마지막 동작까지 expansion으로 셉니다. 수치를 비교할 때는 어느 기준으로 셌는지 맞춰야 합니다.

Loop의 relaxation 과정은 Dijkstra와 같습니다. `g_entry`는 heap에 이 항목을 넣을 당시의 prefix 비용을 복사해 둔 값입니다. 그 뒤 더 저렴한 경로를 찾아 `best_g[u]`가 바뀌었다면, 꺼낸 항목은 오래된 기록이므로 건너뜁니다. 이 검사를 통과해야 goal인지 확인하거나 outgoing edge를 살펴봅니다. 각 이웃에 대해 계산하는 `candidate`는 실제 경로 비용입니다. 이 값이 기존 기록보다 작을 때만 `best_g`와 `parent`를 **함께** 고치고 새 항목을 넣습니다. 이미 expand한 state라도 이 갱신을 허용하므로, 별도의 함수 없이 같은 loop 안에서 reopening까지 처리합니다.

Heap에는 node만 넣는 대신 다섯 값으로 이루어진 tuple을 넣습니다. 어떤 후보를 먼저 고를지, 동률이면 어떻게 고를지, 삽입 당시 prefix 비용은 얼마였는지, 실제 state는 무엇인지를 함께 보관하기 위해서입니다. Python은 tuple의 값을 왼쪽부터 차례로 비교합니다. `count()`는 삽입할 때마다 서로 다른 serial 값을 주므로, 그 값까지 비교하면 순서가 반드시 정해집니다. 뒤에 있는 state object끼리 직접 비교할 일은 없습니다. 네 번째 값은 priority가 아니라 stale entry를 가려내기 위한 비용 복사본입니다.

Heap의 두 번째 값에 따라 priority가 같으면 $h$가 작은 후보를 먼저 고릅니다. 일반 A\*에서는 $f$가 정확히 같은 후보 중 $g$가 큰 후보를 고르는 것과 같습니다. 여기까지 같으면 serial number, 즉 삽입 순서로 결정합니다. Tie-break를 바꾸면 최적 비용은 같더라도 반환 경로나 expansion 수는 달라질 수 있습니다.

Stale 검사에서는 heap 항목에 저장한 floating-point 값과, 그때 같은 값을 복사해 둔 `best_g`를 비교합니다. 합을 따로 다시 계산한 뒤 두 계산 결과가 같은지 묻는 검사가 아니므로 이 비교에 등호를 쓸 수 있습니다. 한편 strict relaxation 조건에 큰 tolerance를 넣으면 실제로 더 저렴한 경로까지 무시할 수 있습니다. 정수 비용을 쓰면 이런 수치 문제가 많이 줄어듭니다. Floating-point 비용을 쓴다면 비용이 거의 같은 경로들도 따로 테스트하는 편이 좋습니다.

이 함수는 heuristic 값이 유한하고 0 이상인지, goal에서의 값이 0인지 검사합니다. 실제 남은 비용의 lower bound인지, 즉 admissible한지는 그 heuristic을 설계할 때 따로 확인해야 합니다. Edge cost 역시 탐색 중 실제로 만난 edge에 대해서만 검사합니다. Implicit graph 전체를 미리 생성해 검증하는 구현은 아닙니다.

7절 실험을 직접 재현해 봅시다. 실제 도로망은 그대로 두고 추정값을 담은 표만 바꿉니다.

```python
def relaxed_times(r):
    # Only the estimate uses the cheaper A -> G.
    assert 1 <= r <= 9
    return {"G": 0, "C": 1, "B": 2, "A": r, "S": min(2 + r, 5)}

for r in (1, 2, 3, 4, 9):
    p, total, order = astar(graph, "S", "G", relaxed_times(r).__getitem__)
    assert total == 5 and order == (["S", "A", "B", "C"] if r < 3 else ["S", "B", "C"])
    print(r, order, total)
```

<details markdown="1">
<summary>시작 비용에 0.0 대신 정수 0을 쓰는 이유</summary>

Edge cost, 추정값, weight가 모두 정수라면 Python에서 정수끼리 정확하게 비교할 수 있습니다. 반면 binary64 형식의 실수로 계산하면 `2**53`에 1을 더해도 반올림 때문에 값이 그대로입니다. 아래에서는 그 차이 때문에 B를 거치는 길이 1만큼 더 싸다는 사실을 놓칠 수 있습니다. 대각선 이동이나 소수점이 있는 weight를 쓰면 여전히 실수로 계산합니다.

```python
big = 2**53
large = {"S": [("A", big), ("B", big)], "A": [("G", 1)], "B": [("G", 0)]}
assert astar(large, "S", "G", lambda _: 0)[:2] == (["S", "B", "G"], big)
```

</details>

## 11. 이동 규칙에 맞는 grid heuristic
{: id="11-grid-heuristic은-이동-규칙과-맞아야-한다" }

앞의 탐색 loop는 좌표 없이도 동작합니다. Grid에서는 좌표를 이용해 남은 비용을 간단히 추정할 수 있습니다. 현재 state의 좌표를 `(x, y)`, 목적지의 좌표를 `(x_t, y_t)`라고 합시다. 벽을 무시하면 두 위치의 좌표 차이만으로 이동 횟수를 계산할 수 있습니다. 필요한 기호는 다음과 같습니다.

$$
\begin{aligned}
\Delta x&=\lvert x-x_t\rvert,\\
\Delta y&=\lvert y-y_t\rvert,\\
m&=\min(\Delta x,\Delta y),\\
M&=\max(\Delta x,\Delta y).
\end{aligned}
$$

절댓값을 쓰므로 목적지가 어느 쪽에 있든 좌표 차이는 0 이상입니다. 예를 들어 `(0, 0)`에서 `(3, 2)`까지는 가로로 3칸, 세로로 2칸 떨어져 있습니다. 두 차이 중 작은 값이 `m=2`, 큰 값이 `M=3`입니다. 아래의 $D$와 $D_2$는 거리 대신 **한 번 이동하는 데 드는 비용의 lower bound**를 나타냅니다. $D$는 수평/수직 이동, $D_2$는 대각선 이동의 비용에 해당합니다.

### 11.1 네 방향 이동

모든 수평/수직 이동 비용이 적어도 $D$이면 Manhattan distance는 다음과 같습니다.

$$
h_4=D(\Delta x+\Delta y).
\tag{17}
$$

위 예제에서 한 번 이동하는 비용이 1이라면, 가로로 세 번과 세로로 두 번은 움직여야 합니다. 순서는 바꿀 수 있어도 총 다섯 번보다 적게 움직일 수는 없습니다. 벽 때문에 실제로 일곱 번 움직여야 하더라도, 벽을 무시한 heuristic 값은 여전히 5입니다.

Euclidean distance인

$$
h_E=D\sqrt{\Delta x^2+\Delta y^2},
\tag{18}
$$

도 이 경우에는 lower bound입니다. 다만 보통 Manhattan distance보다 작은 값을 주므로 탐색 후보를 줄이는 데 불리합니다. 익숙한 직선거리라고 해서 grid에서도 가장 좋은 heuristic이 되는 것은 아닙니다.

같은 예제에서 Euclidean distance는 약 3.61이고 Manhattan distance는 5입니다. 수평/수직 이동만 허용되므로 두 점 사이의 직선을 그대로 따라갈 수는 없습니다. 어차피 비용이 5 이상 든다는 사실을 알고 있는데도 약 3.61만 반영하니, Euclidean distance는 유효하지만 더 약한 추정값입니다.

### 11.2 여덟 방향 이동

수평/수직 이동 비용이 적어도 $D$, 대각선 이동 비용이 적어도 $D_2$이고 다음을 만족한다고 합시다.

$$
D\le D_2\le2D.
$$

장애물을 없앤 relaxed grid에서는 대각선으로 $m$번 이동해 가로와 세로 차이를 함께 줄이면 됩니다. 그다음 남은 한 방향으로 $M-m$번 이동합니다.

$$
\begin{aligned}
h_8&=D_2m+D(M-m)\\
&=D(\Delta x+\Delta y)\\
&\quad+(D_2-2D)m.
\end{aligned}
\tag{19}
$$

$D_2=\sqrt2D$이면 이 값을 **octile distance**라고 합니다. 대각선과 수평/수직 이동 비용이 모두 $D$라면 **Chebyshev distance**인 $D\max(\Delta x,\Delta y)$가 됩니다.

`(0, 0)`에서 `(3, 2)`로 갈 때는 대각선으로 두 번 이동하면 가로와 세로 차이가 각각 2씩 줄고, 가로 한 칸만 남습니다. 수평 이동 비용이 1이고 대각선 비용이 약 1.414라면 총비용은 약 3.83입니다. 대각선 비용도 1로 낮추면 같은 세 번의 이동에 비용 3이 듭니다. 목적지가 같아도 허용된 action의 비용에 따라 heuristic 값이 달라집니다.

위에서 정한 비용 범위에서는 대각선 한 번이 수평/수직 두 번보다 비싸지 않고, 수평/수직 한 번보다 싸지도 않습니다. 그래서 가능한 만큼 대각선으로 간 뒤 남은 한 방향으로 이동하면 됩니다. 대각선을 지그재그로 두 번 움직여 한 방향으로만 전진하는 것이 직선 이동보다 저렴해지는 경우도 없습니다. 이 범위를 벗어나면 relaxed grid의 최저 비용 경로부터 다시 계산해야 합니다.

대각선 비용이 $\sqrt2D$일 때 Manhattan distance는 일반적으로 **admissible하지 않습니다**. $(0,0)$에서 $(1,1)$까지 대각선 한 번이면 비용 $\sqrt2D$로 갈 수 있는데, Manhattan distance는 $2D$로 추정하기 때문입니다. 이동 규칙을 조금만 바꿔도 증명은 달라집니다.

대각선 비용이 $\sqrt2$배인 모델에서는 각 이동 비용이 그 이동의 Euclidean 거리에 $D$를 곱한 값 이상이므로, Euclidean distance도 admissible합니다. 반면 대각선 비용이 $D$뿐이라면 같은 배율의 Euclidean distance는 실제 비용보다 커질 수 있습니다. 이때 장애물이 없는 grid의 최저 비용은 Chebyshev distance로 구합니다.

<div class="astar-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-05-grid-heuristics.svg" alt="장애물을 없앤 grid에서 네 방향 이동에는 Manhattan distance, 여덟 방향 이동에는 octile distance로 실제 최소 비용을 구합니다." width="1512" height="756"></div>
<div class="astar-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-05-grid-heuristics-mobile.svg" alt="장애물을 없앤 grid에서는 좌표 차이로 가로와 세로 이동 횟수와 대각선 이동 횟수를 구합니다." width="700" height="1512"></div>

*Figure 6. Heuristic을 정하려면 허용된 이동 방향과 각 이동의 최소 비용을 알아야 합니다. 벽을 없애면 최적 비용은 낮아질 수 있습니다. 대각선 이동을 새로 허용하면 네 방향 이동을 가정한 추정값은 실제 비용을 넘을 수도 있습니다.*

### 11.3 지형 비용과 단위

아래의 지도 편집 lab에서는 도착 칸의 지형에 따라 비용 배율 $q(v)$를 적용합니다.

$$
\begin{gathered}
c(u,v)=\ell(u,v)\,q(v),\\
q(v)\in\{1,5\},\\
\ell(u,v)\in\{1,\sqrt2\}.
\end{gathered}
\tag{20}
$$

탐색을 시작할 때의 비용은 0이고, 이후에는 어느 칸이든 들어갈 때마다 비용을 더합니다. 시작 칸으로 돌아올 때도 마찬가지입니다. $q(v)$는 도착 칸의 배율이므로 같은 두 칸 사이를 오가더라도 방향에 따라 비용이 다를 수 있습니다. 따라서 양방향으로 이동할 수 있는 지도지만, 비용을 표현한 모델은 directed weighted graph입니다.

예를 들어 잔디에서 진흙으로 수평 이동하면 비용은 5이고, 진흙에서 잔디로 돌아오면 비용은 1입니다. 출발 칸의 비용까지 더하거나, 한 칸에 머무는 동안 계속 비용을 더하지는 않습니다. 이런 규칙으로 지형 정보를 edge cost로 바꾸어 relaxation에 사용합니다.

기하학적 heuristic에 곱할 배율은 평균 지형 비용이나 현재 칸의 배율이 아닙니다. 이동 가능한 모든 지형에서 유효한 **global lower bound** $q_{\min}$을 써야 합니다. 여기서는 $q_{\min}=1$입니다. 비용이 0.2인 지형을 추가하면, 한 칸당 비용 1을 가정한 Manhattan heuristic이 과대평가할 수 있습니다. $q_{\min}=0.2$를 곱하면 다시 lower bound가 됩니다. 비용 0인 지형까지 있다면, 그보다 강한 추정값이 유효하다는 근거가 없는 한 $h=0$이 안전합니다.

단위도 맞춰야 합니다. $g$가 초 단위라면 $h$도 초 단위의 lower bound여야 합니다. 예를 들어 직선거리를 실제로 가능한 최대 속도로 나누면 시간의 lower bound를 구할 수 있습니다. 코드에서 둘 다 floating-point 숫자로 저장하더라도, 미터 단위 거리와 초 단위 시간을 그대로 더해서는 안 됩니다.

Lab에서는 **corner cutting**을 금지합니다. 대각선 이동 경로 양옆에 있는 수평/수직 인접 칸이 모두 비어 있어야 그 방향으로 이동할 수 있습니다. Heuristic을 계산할 때는 이 제약을 없애도 됩니다. 더 쉽게 이동할 수 있는 문제의 비용은 lower bound로 쓸 수 있기 때문입니다. 반면 실제 successor를 만들 때까지 무시하면, 벽 모서리를 뚫고 지나가는 잘못된 경로가 생깁니다.

<details markdown="1">
<summary>Python으로 grid edge 생성하기</summary>

`rows[y][x]`에서는 row를 먼저 고른 뒤 그 안의 column을 고릅니다. `(dx, dy)`는 한 번 움직일 방향이고, `free`는 해당 좌표가 지도 안에 있으면서 벽이 아닌지 확인합니다. `math.hypot(dx, dy)`로 구한 이동 길이는 수평/수직일 때 1, 대각선일 때 약 1.414입니다. 여기에 도착 지형의 배율을 곱해 edge cost를 구하고, 앞의 `astar`에 바로 넣을 수 있는 adjacency list로 반환합니다.

```python
def grid_graph(rows, diagonal=False):
    # '#' is blocked; '.'/'S'/'G' cost 1 to enter; '5' costs 5.
    height, width = len(rows), len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("rows must have equal length")
    moves = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # E, S, W, N
    if diagonal:
        moves += [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    def free(x, y):
        return 0 <= x < width and 0 <= y < height and rows[y][x] != "#"
    result = {}
    for y in range(height):
        for x in range(width):
            if not free(x, y):
                continue
            edges = []
            for dx, dy in moves:
                nx, ny = x + dx, y + dy
                if not free(nx, ny):
                    continue
                if dx and dy and not (free(x + dx, y) and free(x, y + dy)):
                    continue  # Both sides of a diagonal must be clear.
                terrain = 5 if rows[ny][nx] == "5" else 1
                edges.append(((nx, ny), math.hypot(dx, dy) * terrain))
            result[(x, y)] = edges
    return result

rows = [".......", ".S555G.", "......."]
grid = grid_graph(rows)
start, goal = (1, 1), (5, 1)
manhattan = lambda n: abs(n[0] - goal[0]) + abs(n[1] - goal[1])
path, cost, _ = astar(grid, start, goal, manhattan)
assert cost == 6  # Six grass steps beat entering three mud tiles (cost 16).
assert len(bfs(grid, start, goal)) - 1 == 4
```

가운데 줄에서 S부터 G까지 직진하면 네 번 움직입니다. 진흙 세 칸을 거쳐 G로 들어가므로 비용은 `5 + 5 + 5 + 1 = 16`입니다. 위로 한 번 올라가 잔디를 따라 오른쪽으로 네 번 이동한 뒤 G로 내려오면, 여섯 번 움직이지만 비용은 6뿐입니다. 그래서 BFS의 assertion은 최소 **이동 횟수**가 4인지, A\*의 assertion은 최소 **비용**이 6인지 확인합니다. `lambda n`은 좌표 쌍 `n`의 `n[0]`과 `n[1]`을 이용해 Manhattan 값을 계산하는 함수를 짧게 쓴 표현입니다.

</details>

{% include interactive/article-lab.html id="astar-weighted" %}

같은 지도에서 BFS, Dijkstra, greedy, A\*를 비교해 보세요. 먼저 네 방향 이동과 heuristic weight 1을 유지합니다. 직행 경로에 진흙을 몇 칸 칠하고, 벽의 위치를 바꿔 우회로도 만들어 보세요. **경로 비용 / 최적 비용**과 **Expanded / reopened**를 함께 확인합니다. 여기서 최적 비용은 Dijkstra로 계산한 reference입니다. 후보를 적게 꺼냈더라도 경로 비용이 더 크다면, 그 수치만으로 더 좋은 탐색이라고 할 수 없습니다.

여덟 방향 이동으로 바꾸면 어떤 heuristic을 고를 수 있는지도 확인해 보세요. Lab에서는 해당 이동 비용에 맞는 lower bound만 선택할 수 있습니다. **클릭 / Enter 동작**에서 편집할 항목을 고른 뒤 칸을 클릭하면 됩니다. 지도에 focus를 두고 화살표 키로 칸을 고른 다음 Enter나 Space를 눌러도 됩니다. 지도를 편집할 때마다 기존 frontier를 비우고 새 탐색을 시작합니다.

<details markdown="1">
<summary>더 해보기: 같은 알고리즘으로 sliding puzzle 풀기</summary>

### 11.4 Sliding tile puzzle에서 board 전체를 state로 표현하기
{: id="114-sliding-tile-puzzle-board-전체가-state-하나다" }

빈칸 바로 옆의 숫자 tile을 상하좌우로 옮겨, 1부터 8까지 순서대로 놓고 마지막 칸을 비워 보겠습니다. State는 row-major 순서로 읽은 아홉 값 전체입니다. Blank와 이웃 tile의 자리를 바꾸는 동작 하나가 비용 1인 edge입니다. 여기서는 칸마다 state가 하나씩 있는 것이 아니라, **board의 배치 전체가 state 하나**라는 점이 중요합니다.

Row-major는 맨 윗줄을 왼쪽부터 읽고, 다음 줄도 같은 방식으로 읽는 순서입니다. 예를 들어 `(1, 2, 3, 4, 5, 6, 7, 0, 8)`에서 0은 blank입니다. Tile 8을 왼쪽으로 옮기면 목표 배치가 됩니다. 이동 전후의 배치가 각각 vertex 하나이고, 두 배치를 잇는 edge는 이 swap에 해당합니다. 모든 edge cost가 1이므로 BFS로도 최소 이동 횟수를 구할 수 있습니다. A\*는 시작 배치에서 같은 횟수만큼 떨어진 후보를 차례로 살펴보는 대신, tile의 위치로 추정한 남은 비용까지 고려해 배치를 고릅니다.

{% include interactive/article-lab.html id="search-astar-tiles" %}

직접 몇 번 움직여 본 뒤, solver에서 Manhattan heuristic과 0을 번갈아 써 보세요. 세 예제의 실제 최소 이동 횟수는 각각 4, 8, 12입니다. Goal에서 거꾸로 BFS를 실행해 확인했으며, 무작위로 몇 번 섞었는지를 세어 붙인 값이 아닙니다. 섞는 동안 앞 동작을 취소하거나 같은 배치를 다시 거치면 섞은 횟수보다 적은 이동으로도 풀 수 있기 때문입니다.

Manhattan heuristic은 각 숫자 tile이 제자리에서 가로와 세로로 얼마나 떨어져 있는지 구해 모두 더한 값입니다. x와 y는 각각 column과 row index이고, 위에 붙인 “goal”은 목표 배치에서의 좌표를 가리킵니다.

$$
\begin{aligned}
h_{\mathrm{tiles}}(s)
&=\sum_{k=1}^{8}\bigl(\lvert x_k-x_k^{\mathrm{goal}}\rvert\\
&\qquad+\lvert y_k-y_k^{\mathrm{goal}}\rvert\bigr).
\end{aligned}
$$

Blank는 계산에서 뺍니다. 한 번에 숫자 tile 하나만 한 칸 움직이므로, 이 합은 한 번의 이동으로 최대 1만 줄어듭니다. 목표 배치에서는 합이 0이어야 하므로, 현재 합만큼은 적어도 움직여야 합니다. 따라서 admissible합니다. 한 번의 이동에서 추정값이 줄어드는 양도 비용 1 이하이므로 consistency도 만족합니다.

<details markdown="1">
<summary>Heuristic을 계산하고 blank를 빼야 하는 이유 확인하기</summary>

```python
def tile_manhattan(board):
    total = 0
    for index, tile in enumerate(board):
        if tile == 0:
            continue  # Blank is an action mechanism, not another goal tile.
        y, x = divmod(index, 3)
        goal_y, goal_x = divmod(tile - 1, 3)
        total += abs(x - goal_x) + abs(y - goal_y)
    return total

assert tile_manhattan((1, 2, 3, 4, 5, 6, 7, 8, 0)) == 0
assert tile_manhattan((1, 2, 3, 4, 5, 6, 7, 0, 8)) == 1
assert tile_manhattan(tuple(map(int, "123687540"))) == 10
```

`divmod(index, 3)`은 3으로 나눈 몫과 나머지를 반환합니다. 한 줄에 칸이 세 개이므로, 이 두 값이 각각 row와 column입니다. `tile - 1`은 tile 번호를 목표 배치의 0-based index로 바꿉니다. 한 번만 움직이면 끝나는 위 배치에서 tile 8의 현재 index는 8, 즉 row 2와 column 2입니다. 목표 index는 7이므로 row 2와 column 1에 있어야 합니다. Tile 8의 거리는 1이고 다른 숫자 tile은 이미 제자리에 있으므로 모두 0입니다.

그런데 이 배치에서 tile 8뿐 아니라 blank의 거리까지 더하면 추정값은 2가 됩니다. 실제로는 한 번의 swap이면 끝나므로 과대평가입니다. 한편 최소 이동 횟수가 12인 예제에서 숫자 tile의 Manhattan 합은 10입니다. Tile들이 서로의 이동을 막아서, 개별 거리의 합에 반영되지 않은 이동이 더 필요합니다. 이처럼 lower bound가 실제 비용보다 작아지는 것은 정상입니다.

</details>

</details>

## 12. A\*가 줄이는 계산과 보장하지 않는 것

### 12.1 최적 비용을 기준으로 나뉘는 탐색 영역

최적 경로의 비용이 16이라고 합시다. 어떤 후보까지의 기록 비용이 7이고 남은 비용의 lower bound가 4라면 priority는 11입니다. 11은 이 후보를 거쳐 goal까지 가는 비용의 lower bound입니다. 11이 16보다 작으므로 이 prefix가 비용 16인 최적 경로의 일부일 가능성이 남아 있습니다. 반면 기록 비용이 12이고 lower bound가 6인 후보의 priority는 18입니다. 비용 16인 goal이 frontier에 있다면 이 goal부터 꺼냅니다. A\*는 최적 비용 16을 미리 알 필요가 없습니다. 앞에서 증명했듯이, 너무 비싼 goal을 꺼내기 전에는 최적 경로로 이어지는 더 작은 priority의 후보가 frontier에 남아 있기 때문입니다.

최적 goal을 꺼내기 전, admissible A\*의 frontier에는 최적 prefix 비용을 가진 $f\le C^{\ast}$ 항목이 남아 있습니다. 따라서 $f>C^{\ast}$인 후보를 먼저 선택하지 않고도 최적해에 도달합니다. Consistent heuristic을 사용하면, 도달 가능한 state 중 $g^{\ast}(n)+h(n)<C^{\ast}$인 state들은 expand됩니다. 등호가 성립하는 경계에서는 tie-break에 따라 goal을 먼저 꺼낼 수도, 다른 state를 먼저 처리할 수도 있습니다.

이 부등식에는 이론적으로 정의한 최적 prefix 비용을 씁니다. 탐색 도중의 `best_g`에는 아직 그보다 큰 값이 들어 있을 수 있습니다. 실제 코드는 현재 priority끼리 비교할 뿐이며, 모르는 최적 비용을 pruning 기준으로 사용하지 않습니다. 이 경계는 탐색이 끝난 뒤에 어느 state를 방문하지 않아도 됐는지 설명해 줍니다.

Lower bound가 커지면 이 경계 안쪽에 들어가는 state를 줄일 수 있습니다. 두 admissible heuristic이 모든 state에서 $h_2(n)\ge h_1(n)$을 만족하면 $h_2$가 $h_1$을 **dominate**한다고 합니다. 그렇다고 모든 실행에서 계산량이 반드시 줄어드는 것은 아닙니다. Priority가 같은 후보가 넓게 모인 plateau, reopening 여부, heuristic 자체의 계산 비용, tie-break도 결과에 영향을 줍니다.

$h=h^{\ast}$라면 다음 한 걸음의 비용에 그곳에서 목적지까지 남은 최소 비용을 더해 어느 쪽으로 가야 가장 싼지 바로 알 수 있습니다. 그런데 여러 방향에서 똑같이 $f=C^{\ast}$가 나온다면 어떨까요? 최적 비용은 같아도 한 경로를 따라 목적지까지 가는 것과 여러 경로를 번갈아 확인하는 것은 탐색량이 다릅니다. 이때는 $h$가 작은 후보를 먼저 꺼내면 한 경로를 따라가기 쉽습니다.

장애물이 없는 15 × 15 지도에서 왼쪽 위 S를 출발해 오른쪽 아래 G로 갑니다. 상하좌우로 한 칸 움직이는 비용은 1입니다. 출발점을 원점으로 놓으면 $(x,y)$까지 가는 데 최소 $x+y$걸음이 필요합니다. 거기서 오른쪽으로 $14-x$칸, 아래로 $14-y$칸 가면 G입니다. 가로막는 게 없으니 이만큼만 걸으면 됩니다.

$$
\begin{aligned}
g^\ast(x,y)&=x+y,\\
h^\ast(x,y)&=(14-x)+(14-y),\\
g^\ast(x,y)+h^\ast(x,y)&=28.
\end{aligned}
$$

어느 칸을 거치든 총 28걸음 만에 G까지 갈 수 있습니다. 비용은 정확히 알지만 동점인 후보가 너무 많아서 어느 쪽을 먼저 살펴볼지 정할 수 없습니다. 29번째 후보를 꺼냈을 때 두 지도를 비교해 보세요.

{% include interactive/article-lab.html id="astar-ties" %}

둘 다 A\*입니다. 동점일 때 먼저 들어온 후보부터 꺼내는 FIFO를 쓰면 출발점에서 한 걸음 떨어진 칸, 두 걸음 떨어진 칸 순으로 살펴봅니다. 마지막에 남는 칸은 G 하나라서 나머지 224칸을 전부 살펴봐야 합니다. 반면 동점일 때 $h$가 작은 쪽을 먼저 고르면 매번 G에 한 걸음 더 가까운 칸을 고릅니다. 28칸을 살펴보고 나면 다음 후보가 바로 G입니다. 최종 비용은 둘 다 28입니다. 여덟 배 차이가 나는 건 이 지도에서의 expansion 횟수이지, 실행 시간이 아닙니다.

### 12.2 구현과 state space에 따른 복잡도
{: id="122-복잡도는-구현과-state-space에-따라-다르다" }

탐색 성능을 볼 때는 무엇을 센 값인지 구분해야 합니다. **Expansion 수**는 successor를 살펴본 state의 수입니다. 한 번 expand하는 동안에도 여러 edge를 검사하고, 여러 heap entry를 넣고, 처음 만난 state의 heuristic을 계산할 수 있습니다. **실행 시간**에는 이런 작업이 모두 포함됩니다. **최대 메모리**는 동시에 보관한 정보가 가장 많았을 때의 사용량입니다. 따라서 heuristic 계산이 비싸면 expansion 수는 적어도 실제로는 더 오래 걸릴 수 있습니다.

아래의 복잡도는 edge cost 조회와 heuristic 계산에 constant time이 들고, dictionary 연산도 평균적으로 constant time에 끝난다고 가정한 상한입니다. Heuristic을 cache해도 처음 만난 state의 값은 한 번 계산해야 합니다. 여기서 $T$는 time complexity, $M$은 추가 메모리를 뜻합니다. 11절에서 좌표 차이 중 큰 값을 나타낸 $M$과 같은 기호지만, 여기서는 메모리라는 다른 뜻으로 씁니다.

유한한 explicit graph에서 Dijkstra나 consistent A\*는 stale entry를 제외하면 각 state를 최대 한 번 expand합니다. Lazy binary heap에는 비용을 줄일 때마다 같은 state의 항목을 추가하므로 $O(\lvert E\rvert)$개의 항목이 쌓일 수 있습니다. 이를 기준으로 잡은 보수적인 상한은

$$
\begin{aligned}
T&=O\bigl(\lvert V\rvert\\
&\qquad+\lvert E\rvert\log(2+\lvert E\rvert)\bigr),\\
M&=O(\lvert V\rvert+\lvert E\rvert).
\end{aligned}
\tag{21}
$$

입니다. Cost/parent map과 lazy heap에 필요한 공간을 포함한 값이며, 입력 graph의 저장 공간은 중복해서 더하지 않았습니다. Edge를 검사할 때 더 저렴한 entry를 추가할 수 있고, heap에 넣거나 꺼내는 데는 heap 크기의 로그에 비례하는 연산이 듭니다. 그래서 edge 수에 로그 항을 곱합니다. Implicit puzzle에서 state 수를 셀 때는 board의 아홉 칸이 아니라 가능한 배치 전체를 세어야 합니다.

<details markdown="1">
<summary>Heap 구현에 따라 복잡도 식이 달라지는 이유</summary>

Decrease-key를 지원하는 indexed heap은 기존 entry의 값을 직접 고치므로 state당 유효한 heap record 하나만 유지하면 됩니다. 이때 time complexity는 $O((\lvert V\rvert+\lvert E\rvert)\log(2+\lvert V\rvert))$, 추가 공간은 $O(\lvert V\rvert)$로 제한됩니다. 위 Python 코드는 더 간단한 lazy 방식을 사용합니다. 오래된 entry도 남겨 두기 때문에, heap record 수가 서로 다른 frontier state 수보다 많아질 수 있습니다.

</details>

Inconsistent heuristic을 쓰면 reopening할 때 같은 edge를 다시 확인할 수 있으므로, state를 한 번씩만 처리한다고 가정한 상한을 적용할 수 없습니다. Implicit search tree에서는 서로 다른 state의 수 자체가 해의 depth에 따라 지수적으로 커질 수도 있습니다. 따라서 A\*를 쓴다고 모든 planning 문제를 다항 시간에 풀 수 있는 것은 아닙니다.

실제로 A\*는 frontier의 여러 후보와 각 state까지의 최소 기록 비용을 함께 보관하므로 DFS보다 훨씬 많은 메모리를 사용할 수 있습니다. Heuristic 계산은 비싼데 유망한 후보를 가려내는 데 별 도움이 되지 않는다면 Dijkstra보다 느릴 수도 있습니다.

<div class="astar-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-07-search-comparison.svg" alt="같은 지형에서 BFS, Dijkstra, greedy search, A*의 경로 비용과 expansion 횟수를 각각 비교합니다." width="1512" height="1316"></div>
<div class="astar-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-07-search-comparison-mobile.svg" alt="같은 지도에서도 네 탐색 알고리즘이 살펴본 영역과 경로 비용이 다릅니다." width="700" height="2632"></div>

*Figure 7. 같은 지도에서 지형 비용, 이웃 순서, tie-break 규칙을 고정하고 경로 비용과 탐색량을 각각 비교했습니다. G에서는 이웃을 확인하지 않으므로 expansion 횟수에 포함하지 않습니다. 다른 지도에서는 처리 횟수나 순위가 달라질 수 있습니다.*

| 탐색 방법 | 비용 | 걸음 수 | Expansion |
| --- | ---: | ---: | ---: |
| BFS | 38 | 10 | 44 |
| Dijkstra | 16 | 16 | 55 |
| Greedy | 38 | 10 | 10 |
| A\* | 16 | 16 | 23 |
{: .astar-worked-table }

표의 한 행을 가로로 읽어 보겠습니다. BFS가 찾은 경로는 열 번만 움직이지만, 진흙 일곱 칸과 일반 칸 세 곳에 들어가므로 비용이 `7 × 5 + 3 = 38`입니다. **이동 횟수**는 최소여도 지형 비용은 최소가 아닙니다. Dijkstra와 A\*는 비용 1인 칸으로 열여섯 번 이동하는 경로를 반환합니다. 둘 다 같은 최적 비용을 얻었지만, 이를 찾는 데 Dijkstra는 55회, A\*는 23회 expand했습니다. Greedy는 열 번만 expand했어도 반환 비용이 38이므로, 탐색량만 보고 더 낫다고 평가해서는 안 됩니다.

지도 편집 lab의 **Map 예제**에서 **Figure 7 비교 maze**를 고르면 같은 지도로 실행할 수 있습니다. **비싼 terrain을 지나는 직선 경로**는 장애물이 더 적은 별도의 preset이므로 최적 비용도 다릅니다. 두 preset 모두 잔디에 들어가는 비용은 1, 진흙에 들어가는 비용은 5입니다.

<details markdown="1">
<summary>정확한 지도와 Python 재현 코드</summary>

```python
comparison_rows = [
    "#############",
    "#...........#",
    "#..###.###..#",
    "#..#.....#..#",
    "#S.5555555.G#",
    "#..#..5..#..#",
    "#..###.###..#",
    "#...........#",
    "#############",
]
comparison_grid = grid_graph(comparison_rows)
cs, ct = (1, 4), (11, 4)  # Zero-based x, y; y increases downward.
ch = lambda n: abs(n[0] - ct[0]) + abs(n[1] - ct[1])
cp, cc, ce = astar(comparison_grid, cs, ct, ch)
assert cc == 16 and len(cp) - 1 == 16 and len(ce) == 23
assert path_cost(comparison_grid, bfs(comparison_grid, cs, ct)) == 38
```

이웃은 동쪽, 남쪽, 서쪽, 북쪽 순서로 생성합니다. Heap 기반 탐색에서는 primary priority가 같으면 Manhattan $h$가 작은 후보를 고르고, 그 값도 같으면 먼저 넣은 후보를 고릅니다. 앞의 짧은 Dijkstra 코드는 $g$가 같을 때 삽입 순서만 사용하므로 최적 비용이 같아도 expansion 수는 달라질 수 있습니다. 그림과 같은 Dijkstra 순서로 실행하려면 `astar(comparison_grid, cs, ct, ch, weight=0)`을 사용합니다. Weight가 0이어도 tuple의 두 번째 값인 $h$는 tie-break에 쓰입니다.

</details>

### 12.3 알고리즘별 비교

| 방법 | 다음 후보 | 최적 경로 보장 조건 | 용도 |
| --- | --- | --- | --- |
| Graph DFS | 가장 최근에 넣은 후보 | 보장하지 않음 | 도달 가능성, graph 구조 탐색, 간단한 구현 |
| Graph BFS | 가장 먼저 넣은 후보 | 동일한 edge cost | Unweighted 문제의 최소 이동 횟수 |
| Exhaustive simple paths | 모든 후보 경로 확인 | 0 이상의 비용이면 보장 | 작은 독립 reference 예제 |
| Dijkstra / UCS | 최소 $g$ | 0 이상의 비용 | 유용한 heuristic이 없거나 여러 goal까지의 거리가 필요할 때 |
| Greedy best-first | 최소 $h$ | 보장하지 않음 | 빠르게 후보 경로를 얻고 품질을 따로 확인할 때 |
| A\* with reopening | 최소 $g+h$ | Admissible $h$ | 하나의 goal과 유용한 남은 비용 lower bound가 있을 때 |
{: .astar-choices }

유한한 graph에서 중복을 적절히 처리하면, 위 방법들은 경로가 없을 때도 탐색을 끝내고 그 사실을 반환할 수 있습니다. Greedy는 최적 비용을 보장하지 않지만, 그렇다고 유한한 graph에서도 반드시 답을 놓치거나 끝없이 실행되는 것은 아닙니다. Greedy가 incomplete할 수 있다는 설명은 무한한 탐색 공간이나 cycle을 제대로 처리하지 않는 구현 등을 전제로 합니다.

## 13. Weighted A\*: heuristic의 비중을 높이는 탐색
{: id="13-weighted-a-최적성의-일부를-양보하고-goal을-더-우선한다" }

“Weighted”는 다음 두 의미를 구분해야 합니다.

- **Weighted graph**는 edge에 비용이 있는 graph입니다. 일반 A\*도 이미 처리할 수 있습니다.
- **Weighted A\***는 heuristic의 비중을 높이도록 priority를 바꾼 알고리즘입니다.

$$
f_w(n)=g(n)+w\,h(n).
\tag{22}
$$

Weight로 바꾸는 것은 도로의 비용이 아니라 **후보를 처리하는 순서**입니다. Frontier에 다음 두 후보가 있다고 합시다. 마지막 두 열에 일반 A\*와 $w=2$일 때의 priority를 계산했습니다.

| 후보 | $g$ | $h$ | $g+h$ | $g+2h$ |
| --- | ---: | ---: | ---: | ---: |
| X | 2 | 5 | 7 | 12 |
| Y | 6 | 2 | 8 | 10 |
{: .astar-worked-table }

일반 A\*는 X를 먼저 고르지만 weight가 2이면 Y를 먼저 고릅니다. Y까지 오는 데 비용이 더 들었어도, 남은 비용의 추정값에 더 큰 비중을 두기 때문입니다. 반환 경로의 비용은 어느 경우든 **원래 edge cost의 합**으로 계산합니다. Priority만 부풀려 탐색 순서를 바꾼 것이며, 경로의 좋고 나쁨을 평가하는 비용 자체는 그대로입니다.

$w=0$이면 primary priority가 Dijkstra와 같아지고, $w=1$이면 일반 A\*가 됩니다. $0<w<1$에서는 0 이상의 admissible heuristic을 줄여 쓴 것이므로 여전히 admissible합니다. 따라서 reopening을 허용한 A\*는 최적해를 반환합니다. 반면 $w>1$이면 $wh$가 실제 비용보다 커질 수 있어, 일반 A\*의 최적성 증명을 그대로 적용할 수 없습니다.

대신 다음 조건에서는 반환 비용이 얼마나 커질 수 있는지 상한을 구할 수 있습니다. Graph가 유한하고 edge cost는 0 이상이어야 합니다. 원래의 $h$는 0 이상의 admissible heuristic이며 $h(t)=0$을 만족하고, 탐색 중 고정된 $w\ge1$을 사용해야 합니다. 더 저렴한 경로를 찾을 때마다 reopening을 허용하고, stale entry가 아닌 goal 항목을 꺼낼 때 종료하면 다음이 성립합니다.

$$
C_{\mathrm{returned}}\le w\,C^{\ast}.
\tag{23}
$$

예를 들어 $w=1.5$이면 위 조건에서 반환 비용이 최적 비용의 1.5배를 넘지 않습니다. 실제로 50% 더 비싼 경로를 반환한다는 예측이 아니라, 그 이상 비싸지지는 않는다는 보장입니다. 실행 시간이 얼마나 줄어들지는 별개의 문제입니다. 지도에 따라서는 $w$를 높여도 expansion 수가 줄지 않을 수 있고, 반환 비용이 계속 커지는 것도 아닙니다.

최적 비용이 16이면 반환 비용의 상한은 24입니다. 여전히 최적 비용 16을 얻을 수도 있고, 16과 24 사이의 비용을 얻을 수도 있습니다. 배율을 곱한 heuristic이 admissible하지 않아도 이런 보장을 할 수 있는 이유는, **원래 heuristic은 admissible하다**는 조건을 유지했기 때문입니다.

<details markdown="1">
<summary>Weighted bound 유도하기</summary>

일반 A\*를 증명할 때처럼, 최적 경로를 따라 탐색을 끝내기 전에는 frontier에 최적 prefix 비용을 가진 항목 $n$이 남아 있습니다. $w\ge1$일 때

$$
\begin{aligned}
f_w(n)&=g^{\ast}(n)+w h(n)\\
&\le g^{\ast}(n)+w h^{\ast}(n)\\
&\le w\bigl(g^{\ast}(n)+h^{\ast}(n)\bigr)\\
&=wC^{\ast}.
\end{aligned}
\tag{24}
$$

입니다. 두 번째 부등식에는 $g^{\ast}(n)\ge0$을 사용했습니다. 유효한 goal을 꺼내는 순간 그 priority는 경로 비용과 같으며, frontier에 남아 있는 이 항목의 priority보다 클 수 없습니다. 따라서 반환 비용에도 같은 상한이 성립합니다. 이 증명은 reopening을 허용해 최적 prefix 항목을 frontier에 유지할 수 있다는 조건에 의존합니다. 임의의 pruning 규칙을 추가해 이 항목을 버리면 보장이 깨질 수 있습니다. [Likhachev, Gordon, Thrun의 ARA\* 논문](https://papers.nips.cc/paper_files/paper/2003/hash/ee8fe9093fbbb687bef15a38facc44d2-Abstract.html)은 bounded-suboptimal search와 anytime heuristic search를 자세히 다룹니다.

</details>

<div class="astar-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-08-weighted-astar.svg" alt="Heuristic weight를 바꾸면서 경로 비용과 탐색량을 측정했습니다. 점선이 최적 비용 16을 나타냅니다." width="1512" height="672"></div>
<div class="astar-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-astar-from-scratch/fig-08-weighted-astar-mobile.svg" alt="Heuristic weight를 높이면 조건에 따라 최적 비용 대신 비용의 상한을 보장할 수 있습니다. 측정 횟수는 한 방향으로만 변하지 않을 수 있습니다." width="700" height="1344"></div>

*Figure 8. 같은 지도에서 weight를 바꿀 때마다 탐색을 새로 실행한 결과입니다. (a)의 점선은 최적 비용 $C^{\ast}=16$입니다. 반환 비용의 상한 $wC^{\ast}$는 그림에 표시하지 않았습니다. $w=3$일 때는 측정값 32가 상한 48보다 작고, $w=5$일 때는 측정값 38이 상한 80보다 작습니다.*

막대 아래의 두 지도도 비교해 보세요. $w=1$에서 $w=2$로 바꾸면 최종 비용은 같은데도 expansion은 23회에서 34회로 **늘어납니다.** 목적지까지 남은 거리를 더 중요하게 따지면서 진흙 위의 후보도 먼저 살펴봅니다. 이 지도에서 실제로 expansion한 진흙 칸은 한 칸에서 다섯 칸으로 늘어납니다. $w=3$에서는 18회 만에 다른 길을 택하지만 비용은 32로 두 배가 됩니다. Weight를 올린다고 무조건 적게 탐색하거나 빨리 끝나는 건 아닙니다.

<details markdown="1">
<summary>Figure 7의 지도로 두 그래프 재현하기</summary>

11절의 grid 코드와 Figure 7의 예제를 먼저 실행해 주세요. 각 줄에 weight, 최종 비용, expansion 횟수가 차례로 나옵니다.

```python
for w in (1, 1.25, 1.5, 2, 3, 5):
    p, total, order = astar(comparison_grid, cs, ct, ch, weight=w)
    assert path_cost(comparison_grid, p) == total <= w * cc
    print(w, total, len(order))
```

</details>

### 13.1 Priority 규칙을 직접 작성하고 테스트하기

{% include interactive/article-lab.html id="astar-priority-lab" %}

기본 식인 `g + 2*h`와 일반 A\*를 동시에 재생해 보세요. 지도 네 개에서 모두 최적 비용을 구합니다. 이번에는 `g + 3*h`로 바꿔 보세요. 네 지도 중 Figure 7에서만 더 비싼 길을 택합니다. 입력란에는 `g`와 `h`를 사용한 산술식을 쓸 수 있습니다. Python 프로그램 전체를 실행하려면 notebook을 이용하세요.

그렇다면 첫 번째 식은 항상 맞을까요? 9.1절의 네 지점으로 돌아가 봅시다. A를 먼저 살펴보고 나면 G까지 가는 비용은 6입니다. 그런데 B의 점수는 $1+2\times4=9$입니다. B를 거쳐 A까지 더 싸게 갈 수 있다는 걸 알아내기 전에 G를 꺼내고 끝납니다. 네 번 다 정답을 맞힌 식의 반례가 이미 앞에 나왔던 겁니다.

## 14. 더 강한 heuristic을 만들고 검증하기

### 14.1 Lower bound를 결합하는 방법
{: id="141-lower-bound를-안전하게-결합한다" }

Sliding puzzle에서는 숫자가 적힌 tile마다 이동할 거리를 구해 모두 더했습니다. 한 번에 숫자 tile 하나만 움직이니 같은 이동을 중복해서 셀 일이 없었지요. 그런데 같은 퍼즐에 대해 서로 다른 두 방법으로 lower bound를 구했다면 한 번만 움직여도 양쪽 추정값이 함께 줄어들 수 있습니다. 그래도 두 추정값이 모두 lower bound라면, 적어도 둘 중 더 큰 값만큼은 움직여야 합니다.

$h_1$과 $h_2$가 admissible하다면

$$
h(n)=\max\{h_1(n),h_2(n)\}
\tag{25}
$$

도 admissible합니다. 두 값 모두 실제 남은 비용 이하이므로, 큰 쪽을 골라도 그 비용을 넘지 않습니다. 어느 하나만 쓸 때보다 작아지지도 않으므로 두 heuristic의 장점을 함께 활용할 수 있습니다. 둘 다 consistent하면 최댓값도 consistent합니다. 이를 확인하려면 $u$에서 최댓값이 된 heuristic을 고르면 됩니다. 그 값은 consistency에 따라 $c(u,v)$에 같은 heuristic의 $v$ 값을 더한 것 이하입니다. 이때 선택한 heuristic의 $v$ 값은 그 위치에서 구한 최댓값보다 클 수 없습니다. 따라서 최댓값으로 만든 새 heuristic에도 consistency 부등식이 성립합니다.

반면 둘을 **더하면** admissibility가 깨질 수 있습니다. 같은 필수 이동의 비용을 두 추정값에서 중복해서 셀 수 있기 때문입니다. 각각 admissible한 추정값을 더하려면 cost partitioning이나 disjoint subproblem을 이용해 비용이 겹치지 않는다는 근거를 마련해야 합니다. 각 추정값이 개별 테스트를 통과했다는 것만으로는 부족합니다.

한 번만 움직이면 끝나는 tile puzzle에 두 방법을 적용해, 각각 올바른 lower bound인 1을 얻었다고 합시다. 최댓값은 1이지만 합은 2이므로 실제 최소 비용을 넘습니다. 꼭 필요한 그 한 번의 이동을 두 번 센 결과입니다. 각 방법이 따로는 맞아도 단순히 더해서는 안 되는 이유입니다.

### 14.2 정확한 거리로 heuristic 검증하기
{: id="142-정확한-거리로-heuristic을-검사한다" }

유한한 graph에서는 모든 edge를 뒤집은 **reversed graph**를 만든 뒤, goal에서 Dijkstra를 실행해 $h^{\ast}(n)$을 구할 수 있습니다. Edge $u\to v$를 뒤집어 $v\to u$로 만들 때 비용은 원래의 $c(u,v)$를 그대로 옮깁니다. 도착 칸의 지형으로 비용을 정했던 모델이라도, 새 도착 칸을 기준으로 비용을 다시 매겨서는 안 됩니다. 그러면 원래 graph와 경로 비용이 달라집니다.

이 방법으로 모든 state에서 goal까지의 최소 비용을 한 번에 구합니다. 처음의 다섯 state 예제에서 S → B → C → G의 비용은 `3 + 1 + 1 = 5`입니다. 뒤집으면 G → C → B → S가 되고 비용은 `1 + 1 + 3 = 5`로 같습니다. 원래 graph에서 G로 가는 각 경로마다, reversed graph에는 G에서 출발하는 같은 비용의 경로가 하나씩 있습니다. 원래 graph에서 edge를 그대로 둔 채 G만 시작점으로 바꾸면, G에는 outgoing edge가 없어 탐색이 진행되지 않습니다. 실제 도로의 통행 방향을 바꾸려는 것이 아니라, 원래 경로들의 비용을 거꾸로 계산하기 위한 변환입니다.

그다음 offline checker에서 다음 조건을 검사합니다.

$$
\begin{gathered}
h(n)\le h^{\ast}(n),\\
h(u)\le c(u,v)+h(v).
\end{gathered}
\tag{26}
$$

모든 state와 edge를 빠짐없이 검사하면 **해당 graph에서** 두 조건이 성립하는지 확인할 수 있습니다. 같은 heuristic 공식을 다른 크기의 지도나 다른 비용 모델에 적용하려면, 그 조건에서도 유효한지 따로 따져야 합니다.

A\*를 딱 한 번 실행할 생각이라면, 정확한 남은 비용을 미리 구하는 일이 원래 문제를 푸는 것만큼 비쌀 수 있습니다. 반면 같은 graph와 goal에서 시작점만 바꿔 여러 번 탐색한다면, 한 번 구한 값을 재사용할 수 있습니다. 더 큰 preprocessing 과정에 이 거리를 활용하는 경우에도 유용합니다.

<details markdown="1">
<summary>Undirected graph에서 landmark로 lower bound 만들기</summary>

가로로 세 칸, 세로로 네 칸 떨어진 두 지점 사이를 벽이 가로막고 있습니다. 한 칸의 비용이 1이고 상하좌우로만 움직인다면 직선거리는 5, Manhattan distance는 7입니다. 그런데 역 L에서 실제 길을 따라 첫 지점까지는 최소 2걸음, 두 번째 지점까지는 최소 13걸음이 필요하다고 합시다. 두 지점 사이를 11걸음보다 적게 걸을 수 있다면 L에서 첫 지점을 거쳐 13걸음도 안 돼 두 번째 지점에 도착합니다. 최소 13걸음이라는 사실에 어긋나죠. 좌표만 봐서는 알 수 없던 우회 거리까지 추정에 반영한 셈입니다.

Edge cost가 0 이상인 undirected graph에서 landmark $L$을 고르면 triangle inequality에 따라

$$
\begin{aligned}
h_L(n)&=\left\lvert d(L,t)-d(L,n)\right\rvert\\
&\le d(n,t).
\end{aligned}
\tag{27}
$$

가 성립합니다. 여기서 $d$는 두 지점 사이의 최소 경로 비용을 뜻하며, 기하학적 거리로 한정하지 않습니다. 계산에 필요한 거리가 유한한 landmark만 써야 하므로, 예를 들어 goal과 같은 connected component에서 고를 수 있습니다. 거리를 구할 수 없는 landmark는 건너뜁니다. 두 무한대의 차는 정의할 수 없기 때문입니다. 사용할 landmark가 하나도 없다면 0을 안전한 lower bound로 씁니다.

여러 landmark에서 구한 값의 최댓값을 쓰면 더 강한 lower bound를 얻습니다. Graph가 고정되어 있으면 landmark까지의 거리는 한 번 미리 계산해 둘 수 있습니다. 단, directed graph에는 위의 절댓값 식을 일반적으로 쓸 수 없습니다. 필요한 거리가 유한하다면 $d(L,t)-d(L,n)$과 $d(n,L)-d(t,L)$, 그리고 0을 lower bound로 사용할 수 있습니다. [Goldberg와 Harrelson의 ALT 연구](https://www.microsoft.com/en-us/research/publication/computing-the-shortest-path-a-search-meets-graph-theory/)는 이처럼 A\*, landmark, triangle inequality를 함께 이용해 경로를 찾는 방법입니다.

</details>

## 15. Priority 규칙으로 해결할 수 없는 모델링 오류

로봇이 교차로 X에 서쪽에서 들어오면 비용이 3, 남쪽에서 들어오면 4입니다. 출구는 북쪽으로 한 칸 앞에 있고, 한 칸 전진하는 비용은 1, 90도 회전하는 비용은 2입니다. 서쪽에서 왔다면 몸을 돌려야 하므로 총비용이 `3 + 2 + 1 = 6`입니다. 반면 남쪽에서 왔다면 이미 북쪽을 보고 있으니 `4 + 1 = 5`입니다. `best_g[X]` 하나만 남기면 정작 더 좋은 길을 버립니다. 로봇이 바라보는 방향에 따라 `(X, east)`와 `(X, north)`를 구분해야 합니다.

**State에 필요한 정보가 빠진 경우.** 같은 칸에 도착했더라도 남은 연료, 가진 열쇠, 바라보는 방향, 도착 시각에 따라 다음에 할 수 있는 행동이 달라질 수 있습니다. 이때는 위치만으로 state를 정해서는 안 됩니다. 같은 좌표까지 오는 데 쓴 $g$가 작아도 연료가 거의 없다면, 비용은 더 들었지만 연료가 많이 남은 경로보다 나쁘게 이어질 수 있습니다. 이후 행동에 영향을 주는 변수를 state에 넣거나 적절한 multi-label 방법을 사용해야 합니다.

**원하는 것과 다른 목표를 최적화하는 경우.** 가장 짧은 경로가 가장 빠르거나, 안전하거나, 에너지가 적게 드는 경로라는 보장은 없습니다. 회전이 적은 경로를 원할 수도 있습니다. 여러 penalty를 비용에 더하려면 단위를 맞추고, 서로 얼마나 중요하게 볼지 tradeoff 계수를 정해야 합니다. A\*가 최소화하는 것은 입력한 scalar 비용의 합입니다. 원하는 선호는 비용식에 직접 반영해야 합니다.

**탐색 중에 비용을 바꾸는 경우.** 앞의 증명은 탐색하는 동안 graph가 바뀌지 않는다는 가정에 따른 것입니다. 문이 닫히거나 지형 비용이 달라졌는데 예전 비용과 parent를 계속 사용하면 잘못된 결과가 나올 수 있습니다. 작은 문제라면 탐색을 처음부터 다시 실행하면 됩니다. 지도가 자주 바뀐다면 이전 탐색 정보를 갱신하며 재사용하는 incremental planning 방법이 적합합니다.

**충돌 모델을 지나치게 단순화한 경우.** 로봇은 너비와 회전 반경이 있으므로 칸 중심을 잇는 선이 장애물을 지나지 않더라도 실제로 이동할 수 있는 것은 아닙니다. 필요한 여유 거리만큼 장애물 영역을 넓히거나, state 사이를 이동하는 동안 충돌하는지 검사하거나, 더 자세한 configuration-space 모델을 써야 합니다. Graph에서 유효한 경로를 찾은 뒤에도 실제 움직임을 위한 continuous trajectory planning이 필요할 수 있습니다.

**Shortcut을 무시해서 생긴 과대평가.** 벽을 없애면 이동이 더 쉬워지므로 lower bound를 만드는 데 쓸 수 있습니다. 하지만 사용할 수 있는 teleport를 heuristic 계산에서 빼는 것은 반대입니다. 실제로는 teleport로 저렴하게 갈 수 있는데도 걸어서 가는 비용을 추정하므로, 벽을 모두 없앤 보행 거리조차 실제 비용보다 커질 수 있습니다.

**비교 조건이 다른 benchmark.** 시작점과 goal뿐 아니라 장애물, 비용 모델, 이동 규칙, tie-break, 종료 조건까지 같게 맞춰야 합니다. Expansion 수, 생성된 항목 수, 최대 frontier 크기, 경로 비용, 실행 시간은 따로 기록합니다. Browser animation에는 한 step씩 눈으로 볼 수 있도록 일부러 기다리는 시간도 들어갑니다. 따라서 animation 재생 시간을 알고리즘의 실행 시간으로 비교해서는 안 됩니다.

## 16. A\*의 활용과 다른 방법이 더 적합한 경우

### 게임과 navigation mesh

Grid의 칸, polygon 영역, waypoint 교차점 등을 state로 삼아 경로를 찾을 수 있습니다. 목적지가 정해져 있고 기하학적 거리로 남은 비용을 저렴하게 추정할 수 있다면 A\*가 유용합니다. 찾은 경로를 실제로 따라가려면 별도의 이동 제어와 충돌 처리가 필요합니다. 많은 유닛이 같은 고정 goal로 간다면, 유닛마다 A\*를 실행하기보다 reverse shortest-path tree나 flow field를 함께 쓰는 편이 효율적일 수 있습니다.

Waypoint를 쓰는 경우라면 waypoint 하나가 state, 실제로 통과할 수 있는 연결이 edge, 그 구간의 이동 시간이 cost가 됩니다. 목적지 waypoint가 goal입니다. **Navigation mesh**는 이동 가능한 공간을 정사각형 tile 대신 서로 연결된 polygon으로 표현합니다. **Flow field**는 목적지까지 남은 비용을 미리 계산해 두고, 각 위치에서 다음에 어느 방향으로 가야 할지 여러 유닛에게 공통으로 알려 주는 방식입니다.

<details markdown="1">
<summary>Grid에 특화된 확장: Jump Point Search</summary>

**Jump Point Search**는 uniform-cost grid의 특정 이동 조건에서, 대칭적인 경로를 중복해서 탐색하지 않도록 후보를 줄입니다. Terrain weight가 제각각인 지도에 같은 pruning 규칙을 그대로 적용할 수는 없습니다. Harabor와 Grastien의 [원 논문](https://ojs.aaai.org/index.php/AAAI/article/view/7994)에 적용 가능한 grid 조건과 pruning 규칙이 나와 있습니다.

</details>

### 로봇과 변하는 지도

옆으로 움직일 수 없는 로봇은 어느 방향을 보고 있는지에 따라 다음 동작이 달라집니다. 따라서 위치만 적기보다 `(x, y, heading)`을 state로 쓰는 편이 낫습니다. 짧은 전진이나 가능한 회전 하나가 edge이고, 소요 시간이나 에너지가 edge cost입니다. **Motion primitive**는 이런 짧은 동작을 미리 정해 둔 것입니다. 충돌 검사는 해당 edge로 이동해도 되는지 판단하고, 탐색 priority는 허용된 edge 중 어느 쪽을 먼저 살펴볼지 정합니다.

각 primitive가 끝난 뒤의 위치와 방향들을 state로 모으면 로봇의 discrete **configuration space**가 됩니다. 이 모델에서 표현할 수 있는 자세들의 집합입니다. A\*는 이 state들을 탐색하고, heuristic은 장애물을 없애거나 차원을 낮춘 더 쉬운 문제에서 구할 수 있습니다. 지도가 바뀌는 경우 **D\* Lite**는 관련 edge cost가 바뀔 때마다 처음부터 다시 탐색하는 대신 이전 정보를 재사용합니다. 자세한 방법은 [Koenig와 Likhachev](https://www.cs.cmu.edu/afs/cs/Web/People/motionplanning/papers/sbp_papers/integrated3/koenig_dstarlite_aaai02b.pdf)의 논문에 설명되어 있습니다.

<details markdown="1">
<summary>Any-angle 경로를 위한 확장: Theta*</summary>

**Theta\***는 두 state 사이를 장애물 없이 직선으로 이을 수 있으면 parent를 직접 연결합니다. 그래서 grid에서도 정해진 이동 방향에만 묶이지 않는 any-angle 경로를 만들 수 있습니다. 일반 grid A\*와는 graph와 relaxation 규칙이 다르며, continuous 공간에서의 실제 최단 경로를 항상 찾는 것은 아닙니다. [Daniel 등의 논문](https://arxiv.org/abs/1401.3843)에 알고리즘과 한계가 설명되어 있습니다.

</details>

### 도로 경로 탐색과 대규모 고정 graph

<details markdown="1">
<summary>양쪽에서 출발해 중간에서 만나면 더 빠를까요?</summary>

한 번 움직일 때마다 세 갈래로 갈라진다고 합시다. 한쪽에서 여덟 번 움직이면 마지막 단계에만 6,561개 경로가 생깁니다. 양쪽에서 네 번씩 움직이면 각각 81개입니다. 매번 세 갈래씩 뻗는 tree에서 경로 수를 비교한 것이므로 실제 도로망에서도 그만큼 빨라진다는 뜻은 아닙니다. 일방통행 도로에서는 목적지 쪽 탐색에 방향만 뒤집고 비용은 그대로 둔 graph를 씁니다.

이동 비용이 제각각이면 양쪽이 처음 만났다고 끝내면 안 됩니다. 앞의 다섯 지점에서 출발점 쪽은 A까지 비용 2, 목적지 쪽은 A까지 비용 9인 길을 찾을 수 있습니다. 두 길을 이으면 11이지만 정답은 5입니다. Bidirectional Dijkstra는 양쪽을 이은 경로 중 가장 싼 비용을 기록하고, 두 queue를 보고 더 싼 길이 나올 가능성이 없는지 판단합니다. [MIT 6.006 강의 노트](https://courses.csail.mit.edu/6.006/fall09/lecture_notes/lecture17.pdf)에 종료 조건이 나옵니다.

</details>

직선거리를 실제로 가능한 최대 속도로 나누면 이동 시간의 lower bound로 쓸 수 있습니다. 같은 도로망에서 경로를 반복해서 찾는다면 preprocessing에 더 많은 계산을 투자할 수 있습니다. ALT 같은 landmark 방법으로 A\*의 heuristic을 강화하거나, hierarchical 방법과 contraction-based routing으로 도로망의 구조를 활용할 수 있습니다. 실제 지도 서비스의 전체 경로 탐색을 A\* 하나만으로 설명할 수 있는 것은 아닙니다.

### 퍼즐과 symbolic planning

Sliding-tile puzzle에서는 tile 배치 전체가 state 하나이고, blank와 이웃 tile의 자리를 바꾸는 것이 한 번의 이동입니다. 이동 비용이 1일 때, blank를 제외한 각 tile의 Manhattan distance를 모두 더하면 admissible heuristic이 됩니다. 한 번에 tile 하나만 움직여 그 거리를 최대 1만 줄일 수 있기 때문입니다. 더 강한 **pattern database**는 relaxed subproblem을 정확히 푼 거리를 저장해 사용합니다. 여러 pattern의 값을 더할 때는 같은 비용을 중복해서 세지 않는다는 근거가 필요합니다.

Planning도 같은 구조로 표현합니다. 현재 어떤 사실들이 성립하는지 state에 기록하고, 가능한 action을 edge로 연결하며, 최소화하려는 값을 cost로 정합니다. 실제로는 heap을 구현하는 것보다 필요한 정보를 빠뜨리지 않으면서 state를 작게 만들고, 강한 lower bound를 찾는 일이 더 어려운 경우가 많습니다.

예를 들어 `(room, have_key, door_open)`으로 현재 방, 열쇠 유무, 문이 열렸는지를 기록할 수 있습니다. 열쇠 줍기, 문 열기, 옆방으로 이동하기가 action입니다. 각 action을 실행할 수 있는 조건과 실행 후 바뀌는 값을 정하면 successor를 만들 수 있습니다. 모든 action의 비용이 1이고 특정 방에 도착하는 것이 goal이라면, 탐색으로 최소 action 수를 구합니다. 물통 퍼즐과 successor 규칙만 다를 뿐, frontier에서 후보를 고르는 원리는 같습니다.

### 메모리 제한과 anytime 알고리즘

일반 A\*는 여러 후보를 나중에 비교할 수 있도록 보관합니다. 메모리가 부족하다면 일부 정보를 버리고 필요할 때 다시 계산하는 방식이 필요합니다. 한편 **anytime** 방법은 시간 제약에 대응합니다. 우선 실행 가능한 답을 내놓고, 시간이 더 있으면 계산을 이어 가며 답을 개선합니다.

<details markdown="1">
<summary>메모리와 시간 제약에 대응하는 IDA*와 ARA*</summary>

**IDA\***는 $f$ threshold를 정해 depth-first search를 반복합니다. 일반적인 tree search에서는 같은 계산을 일부 반복하는 대신 메모리 사용량을 크게 줄일 수 있습니다. **ARA\***는 heuristic을 크게 부풀려 빠르게 초기 해를 구한 뒤, 이전 탐색 결과를 재사용하며 해를 개선합니다. IDA\*는 메모리 부족에, ARA\*는 제한된 시간 안에서 점차 좋은 답을 내야 하는 상황에 대응합니다. 거대한 state space에서 일반 A\*를 그대로 실행할 때 생기는 메모리 문제는 여전히 별도로 고려해야 합니다.

</details>

### A\*보다 다른 방법이 나은 경우

모든 edge cost가 같고 graph가 크지 않으면 BFS로 충분합니다. 유용한 heuristic이 없거나, 한 시작점에서 여러 목적지까지의 거리가 필요하면 Dijkstra가 적합합니다. Directed acyclic graph는 topological order로 처리하는 최단 경로 알고리즘이 더 단순할 수 있고 음수 edge도 다룹니다. 일반 graph에 음수 edge가 있다면 negative cycle까지 처리하는 Bellman-Ford 같은 방법을 써야 합니다. 여러 agent가 서로 충돌하지 않아야 하는 문제에서는 각자 single-agent A\*로 경로를 찾는 것만으로 부족합니다. Agent들의 이동을 함께 조정해야 합니다.

## 17. 구현이 맞는지 확인하는 연습문제

### 17.1 그림을 보고 풀어 보는 다섯 문제

각 문제의 graph나 이동 규칙을 보고 답을 골라 보세요. Goal의 종료 조건, reopening, 이동 비용, 경계 조건, 거리로 만든 lower bound를 차례로 확인할 수 있습니다. 답을 고르면 해설이 나타납니다. 문제를 바꿔도 이전 답은 남고, 막히면 힌트를 열어 볼 수 있습니다.

<span id="문제-1-목적지를-너무-일찍-발견했다면"></span>
<span id="문제-2-admissible하지만-consistent하지-않은-경우"></span>
<span id="문제-3-이동-규칙-하나를-바꿔-보자"></span>
<span id="문제-4-코드의-경계-조건을-검사하자"></span>
<span id="문제-5-heuristic을-만들고-근거를-설명하자"></span>

{% include interactive/article-lab.html id="astar-quiz" %}

### 17.2 Coding test: A*의 핵심 채우기

**문제.** `astar_cost(graph, start, goal, h)`를 완성합니다. 입력은 edge cost가 모두 0 이상인 유한 directed graph와, 0 이상의 admissible heuristic입니다. `h[goal] == 0`이며, heuristic이 consistent하다는 보장은 없습니다. 최소 경로 비용을 반환하고, 경로가 없으면 `None`, start와 goal이 같으면 `0`을 반환해야 합니다. 이미 확장한 state라도 더 싼 경로를 찾으면 비용을 갱신할 수 있어야 합니다.

Heap, 비용 snapshot, stale entry 검사, 새 entry를 넣는 코드는 제공합니다. 직접 채울 부분은 세 가지입니다. `g`와 `h`로 priority를 계산하는 식, `candidate`와 `old_g`를 비교하는 갱신 조건, 그리고 goal을 확인할 위치입니다. Priority가 같으면 `h`가 작은 쪽을, 그 값도 같으면 먼저 넣은 쪽을 고릅니다. Expansion 수에는 goal을 포함하지 않습니다.

그림의 예제에서 A의 heuristic은 0입니다. 가까워 보인다는 이유로 A만 따라가면, 마지막 A→G 구간에서 큰 비용을 내게 됩니다.

```python
exercise_graph = {
    "S": [("A", 1), ("B", 4)],
    "A": [("G", 20)],
    "B": [("G", 1)],
    "G": [],
}
exercise_h = {"S": 5, "A": 0, "B": 1, "G": 0}

# Expected output for astar_cost: 5, from S -> B -> G.
# Check the same input with the complete search from section 10.
assert astar(exercise_graph, "S", "G", exercise_h.__getitem__)[1] == 5
```

채점에서는 반환 비용과 함께, 두 테스트에 명시한 expansion 상한도 확인합니다. 그중 장애물이 없는 15×15 grid의 상한은 40회입니다. 위 tie-break를 쓰면 일반 A*는 28개 state를, Dijkstra는 224개 state를 확장합니다. Dijkstra도 최적 비용은 맞힙니다. 이 테스트는 정답 여부와 별개로, 주어진 heuristic을 활용해 탐색량을 줄였는지 확인하는 것입니다. 28회와 224회는 이 grid에서의 결과이며, 모든 지도에서의 속도 차이를 뜻하지는 않습니다.

{% include interactive/article-lab.html id="astar-code-test" %}

브라우저에서는 정해진 탐색 코드에 입력한 두 Python식 표현과 goal 확인 위치만 적용합니다. Python 프로그램 전체를 실행하는 환경은 아닙니다. 한 번에 heap에서 최대 5,000개 항목까지만 꺼내므로, 같은 비용을 계속 갱신하는 실수를 해도 페이지가 멈추지 않습니다. 실행 제한에 걸린 경우와 경로가 없는 경우는 따로 표시합니다.

함수 전체를 직접 고치려면 [Python 문제와 테스트 파일]({{ site.baseurl }}/assets/code/astar-code-test.py)을 내려받으면 됩니다. [실행 가능한 notebook]({{ site.baseurl }}/assets/notebooks/astar-from-scratch-ko.ipynb)에도 같은 그림 문제 다섯 개, 코드 뼈대, 테스트 입력 여덟 개, 별도의 reference solution이 들어 있습니다. 먼저 직접 풀어 본 뒤 정답을 열어 보세요. 한 번 통과했다면 세 결정 중 하나만 바꿔 보고, 어느 테스트에서 왜 실패하는지도 확인해 보세요.

### 17.3 여덟 문제를 다 맞혔는데도 틀릴 수 있을까?

위에서 식은 `g + 1.1*h`, 비용 갱신 조건은 `candidate < old_g`, 종료 시점은 유효한 후보를 꺼낸 직후로 설정해 보세요. 여덟 문제를 모두 통과합니다. 뒤의 두 조건은 그대로 두고 아래 삼각형에서 **직행 비용이 더 비싼데도** 직행을 고르게 할 수 있을까요? 실선이 알고리즘이 고른 경로입니다. 위에서 직접 쓴 식을 가져와 시험해 봐도 좋습니다.

{% include interactive/article-lab.html id="astar-break" %}

<details markdown="1">
<summary>남은 비용을 정확히 알아도 틀리는 예</summary>

A → G의 비용과 추정값은 둘 다 20으로 두고 직행 비용을 24에서 22로 내려 보세요. A를 거치면 21이지만 A의 점수는 $1+1.1\times20=23$입니다. G의 점수는 22라서 직행을 고릅니다. 추정값 자체는 정확했는데 여기에 1.1을 곱하면서 더 이상 lower bound로 쓸 수 없게 됐습니다. `g + h`로 바꾸면 다시 21이 나옵니다.

```python
trap = {"S": [("G", 22), ("A", 1)], "A": [("G", 20)], "G": []}
exact = {"S": 21, "A": 20, "G": 0}
assert astar(trap, "S", "G", exact.__getitem__, weight=1.1)[1] == 22
assert astar(trap, "S", "G", exact.__getitem__)[1] == 21
```

</details>

## 18. 알고리즘을 구분하는 핵심

DFS는 가장 최근에 넣은 갈래부터 이어 가고, BFS는 가장 먼저 넣은 후보부터 살펴봅니다. Dijkstra는 지금까지의 비용이 가장 작은 prefix를, greedy는 목적지까지의 추정 비용이 가장 작은 state를 고릅니다. A\*는 이 둘을 함께 봅니다. **지금까지 든 비용과 앞으로 필요한 비용의 lower bound를 더한 값**이 가장 작은 prefix를 고릅니다.

A\*는 graph로 표현할 수 있는 다양한 문제에 적용할 수 있습니다. 조건에 맞게 구현하면 최적 경로를 보장하면서도, 좋은 heuristic으로 탐색 범위를 크게 줄일 수 있습니다. 대신 여러 후보를 보관하느라 메모리를 많이 쓰고, heuristic이 약하면 계산량도 별로 줄지 않습니다. Heuristic이 과대평가하거나 state에 필요한 정보가 빠지면 앞서 증명한 보장은 적용할 수 없습니다.

$f=g+h$를 계산하는 것만으로는 충분하지 않습니다. Edge cost와 state를 정확히 정의하고, strict relaxation으로 비용과 parent를 갱신해야 합니다. Stale entry는 건너뛰고 유효한 goal을 꺼낼 때 탐색을 끝냅니다. Consistency를 보장할 수 없다면 reopening도 허용해야 합니다. 이 조건을 모두 지켜야 앞서 증명한 최적성을 구현에서도 보장할 수 있습니다.

처음 잔디밭에서 더 싼 우회로가 없다는 걸 확인할 때도 모든 길을 걸어 볼 필요는 없었습니다. A\*는 아직 다 가 보지 않은 경로마다 같은 질문을 던집니다. 그런데 이렇게 고른 최적 경로가 다른 사람에게는 유일한 통로였다면 어떨까요? [From A\* to Chip Routing]({{ site.baseurl }}/posts/From-A-Star-to-Chip-Routing-KR/)에서는 두 배선이 같은 공간을 써야 할 때, 첫 배선의 최단 경로를 정확히 찾고도 두 번째 배선을 연결하지 못하는 이유를 살펴봅니다.

## 참고문헌과 더 읽을 자료

- Peter E. Hart, Nils J. Nilsson, Bertram Raphael, [A Formal Basis for the Heuristic Determination of Minimum Cost Paths](https://doi.org/10.1109/TSSC.1968.300136), 1968. A\*를 처음 정식화한 논문.
- Edsger W. Dijkstra, [A Note on Two Problems in Connexion with Graphs](https://doi.org/10.1007/BF01386390), 1959. Dijkstra 최단 경로 알고리즘의 원 논문.
- UC Berkeley CS 188, [Uninformed Search](https://inst.eecs.berkeley.edu/~cs188/textbook/search/uninformed.html), [Informed Search](https://inst.eecs.berkeley.edu/~cs188/textbook/search/informed.html). 탐색 방식, relaxed problem, heuristic의 근거를 설명합니다.
- Python 문서, [heapq: priority-queue implementation notes](https://docs.python.org/3/library/heapq.html#priority-queue-implementation-notes), [collections.deque](https://docs.python.org/3/library/collections.html#collections.deque). 코드에서 사용한 표준 라이브러리 자료구조.
- Amit Patel, [Introduction to A\*](https://www.redblobgames.com/pathfinding/a-star/introduction.html), [Implementation of A\*](https://www.redblobgames.com/pathfinding/a-star/implementation.html). 원 저자가 직접 만든 interactive 설명과 구현상의 선택.
- Maxim Likhachev, Geoffrey J. Gordon, Sebastian Thrun, [ARA\*: Anytime A\* with Provable Bounds on Sub-Optimality](https://papers.nips.cc/paper_files/paper/2003/hash/ee8fe9093fbbb687bef15a38facc44d2-Abstract.html), 2003. Bounded-suboptimal search와 점진적인 답 개선.
- Andrew V. Goldberg, Chris Harrelson, [Computing the Shortest Path: A\* Search Meets Graph Theory](https://www.microsoft.com/en-us/research/publication/computing-the-shortest-path-a-search-meets-graph-theory/), 2004 (technical report). 반복적인 경로 질의를 위한 landmark lower bound.
- Daniel Harabor, Alban Grastien, [Online Graph Pruning for Pathfinding on Grid Maps](https://ojs.aaai.org/index.php/AAAI/article/view/7994), 2011. Jump Point Search와 grid에 관한 가정.
- Sven Koenig, Maxim Likhachev, [D\* Lite](https://www.cs.cmu.edu/afs/cs/Web/People/motionplanning/papers/sbp_papers/integrated3/koenig_dstarlite_aaai02b.pdf), 2002. 정보가 바뀔 때 이전 결과를 활용하는 incremental replanning.
- Kenny Daniel, Alex Nash, Sven Koenig, Ariel Felner, [Theta\*: Any-Angle Path Planning on Grids](https://arxiv.org/abs/1401.3843), 2010. Grid edge의 방향에만 제한되지 않는 경로.

