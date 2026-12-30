C = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]

def greedy(cost):
    offers = sorted((price, i, j)
                    for i, row in enumerate(cost)
                    for j, price in enumerate(row))
    used, pick = set(), {}
    for price, i, j in offers:
        if i not in pick and j not in used:
            pick[i] = j
            used.add(j)
    return sum(cost[i][j] for i, j in pick.items())

assert greedy(C) == 6


from itertools import permutations

def exhaustive(cost):
    rows = range(len(cost))
    return min((sum(cost[i][p[i]] for i in rows), p)
               for p in permutations(rows))

assert exhaustive(C) == (5, (1, 0, 2))


from collections import deque

def tight_path(start, tight, owner):
    queue = deque([(start,)])
    seen = set()
    while queue:
        path = queue.popleft()
        for col in tight[path[-1]]:
            if col in seen:
                continue
            seen.add(col)
            step = path + (col,)
            if col not in owner:
                return step
            queue.append(step + (owner[col],))
    return None

# Labels match the printed table, not Python indices.
before = {"A": [2], "B": [2]}
assert tight_path("B", before, {2: "A"}) is None

after = {"A": [2, 3], "B": [1, 2], "C": [1]}
assert tight_path("C", after, {1: "B", 2: "A"}) == (
    "C", 1, "B", 2, "A", 3)


def hungarian(cost):
    """Nonempty square table of finite integer costs."""
    n = len(cost)
    if not n or any(len(row) != n for row in cost):
        raise ValueError("expected a nonempty square table")
    u, v = list(map(min, cost)), [0] * n
    pick, owner = [-1] * n, [-1] * n

    for root in range(n):
        reached, used = [], [False] * n
        best, via = [float("inf")] * n, [-1] * n
        i = root
        while True:
            reached.append(i)
            # Only the newly reached row can improve best[j].
            for j in range(n):
                if not used[j]:
                    gap = cost[i][j] - u[i] - v[j]
                    if gap < best[j]:
                        best[j], via[j] = gap, i

            # The first index wins a tie.
            fresh = (j for j in range(n) if not used[j])
            j = min(fresh, key=best.__getitem__)
            delta = best[j]
            for r in reached:
                u[r] += delta
            for col in range(n):
                if used[col]:
                    v[col] -= delta
                else:
                    best[col] -= delta

            used[j] = True
            if owner[j] == -1:
                break
            i = owner[j]

        # Walk backward from the free column to the root.
        while j != -1:
            i = via[j]
            old = pick[i]
            pick[i], owner[j] = j, i
            j = old

    return pick, u, v


def check(cost):
    p, u, v = hungarian(cost)
    ids = range(len(cost))
    assert sorted(p) == list(ids)
    assert all(u[i] + v[j] <= cost[i][j]
               for i in ids for j in ids)
    total = sum(cost[i][p[i]] for i in ids)
    assert total == sum(u) + sum(v)
    return total

assert check(C) == 5
assert check(C[:2] + [[1, 2, 2]]) == 4


from random import Random

rng = Random(17)
for n in range(1, 7):
    for _ in range(20):
        c = [[rng.randint(-3, 5) for j in range(n)]
             for i in range(n)]
        assert check(c) == exhaustive(c)[0]

print("All assignment checks passed.")
