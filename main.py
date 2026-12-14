import os
import sys

sys.setrecursionlimit(10000)


def leaf_reduce(adj, n):
    """Remove isolated vertices and leaves (a leaf's neighbour is in some
    minimum cover). Returns (cover vertices taken, remaining vertex mask)."""
    deg = [adj[v].bit_count() for v in range(n)]
    stack = [v for v in range(n) if deg[v] <= 1]
    if not stack:
        return 0, (1 << n) - 1
    removed = [False] * n
    rem = (1 << n) - 1
    add = 0
    while stack:
        v = stack.pop()
        if removed[v] or deg[v] > 1:
            continue
        if deg[v] == 0:
            removed[v] = True
            rem &= ~(1 << v)
            continue
        # leaf: take its only remaining neighbour into the cover
        nb = adj[v] & rem
        if not nb:
            removed[v] = True
            rem &= ~(1 << v)
            continue
        u = (nb & -nb).bit_length() - 1
        add += 1
        for x in (v, u):
            removed[x] = True
            rem &= ~(1 << x)
        m = adj[u] & rem
        while m:
            lsb = m & -m
            w = lsb.bit_length() - 1
            m ^= lsb
            deg[w] -= 1
            if deg[w] <= 1:
                stack.append(w)
    return add, rem


def bipartite_cover(adj, rem):
    """Size of a minimum vertex cover if the graph on rem is bipartite
    (Koenig: maximum matching), else None."""
    color_a = 0
    color_b = 0
    unseen = rem
    while unseen:
        s = (unseen & -unseen).bit_length() - 1
        frontier = 1 << s
        color_a |= frontier
        unseen ^= frontier
        turn_a = True
        while frontier:
            nb = 0
            m = frontier
            while m:
                lsb = m & -m
                nb |= adj[lsb.bit_length() - 1]
                m ^= lsb
            nb &= rem
            if turn_a:
                if nb & color_a:
                    return None
                new = nb & ~color_b
                color_b |= new
            else:
                if nb & color_b:
                    return None
                new = nb & ~color_a
                color_a |= new
            unseen &= ~new
            frontier = new
            turn_a = not turn_a
    if color_a.bit_count() <= color_b.bit_count():
        left, right = color_a, color_b
    else:
        left, right = color_b, color_a
    match_r = {}

    def augment(u, seen):
        m = adj[u] & right
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            if v in seen:
                continue
            seen.add(v)
            if v not in match_r or augment(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    verts = []
    m = left
    while m:
        lsb = m & -m
        verts.append(lsb.bit_length() - 1)
        m ^= lsb
    verts.sort(key=lambda v: (adj[v] & right).bit_count())
    total = 0
    for v in verts:
        if augment(v, set()):
            total += 1
    return total


def max_independent(adj, comp, comp_mask, deg_sum):
    """Maximum independent set size of one component, as a maximum clique
    in the complement graph with a greedy-colouring bound (Tomita style).
    Sparse components are renumbered in reverse degeneracy order of the
    complement first, which makes the colouring bound much tighter in
    practice; dense ones keep their ids, as renumbering costs more than
    the search it saves there."""
    k = len(comp)
    if deg_sum > 10 * k:
        nadj = [0] * 40
        cadj = [0] * 40
        for v in comp:
            nadj[v] = adj[v] & comp_mask
            cadj[v] = comp_mask & ~adj[v] & ~(1 << v)
        return clique_search(nadj, cadj, comp_mask, comp[:8])
    # degeneracy order: repeatedly remove a highest-degree vertex
    deg = [0] * 40
    max_deg = 0
    for v in comp:
        d = (adj[v] & comp_mask).bit_count()
        deg[v] = d
        if d > max_deg:
            max_deg = d
    buckets = [[] for _ in range(max_deg + 1)]
    for v in comp:
        buckets[deg[v]].append(v)
    removed = [False] * 40
    seq = []
    cur = max_deg
    while len(seq) < k:
        while cur >= 0 and not buckets[cur]:
            cur -= 1
        v = buckets[cur].pop()
        if removed[v] or deg[v] != cur:
            continue
        removed[v] = True
        seq.append(v)
        m = adj[v] & comp_mask
        while m:
            lsb = m & -m
            w = lsb.bit_length() - 1
            m ^= lsb
            if not removed[w]:
                deg[w] -= 1
                buckets[deg[w]].append(w)
    order = seq[::-1]
    pos = [0] * 40
    for i, v in enumerate(order):
        pos[v] = i
    nadj = [0] * k
    for i, v in enumerate(order):
        m = adj[v] & comp_mask
        nm = 0
        while m:
            lsb = m & -m
            nm |= 1 << pos[lsb.bit_length() - 1]
            m ^= lsb
        nadj[i] = nm
    full = (1 << k) - 1
    cadj = [full & ~nadj[i] & ~(1 << i) for i in range(k)]
    return clique_search(nadj, cadj, full, list(range(8 if k > 8 else k)))


def clique_search(nadj, cadj, full, starts):
    # greedy cliques in the complement (independent sets here) for a bound
    best = 0
    for s in [-1] + starts:
        if s < 0:
            cand = full
            size = 0
        else:
            cand = cadj[s]
            size = 1
        while cand:
            lsb = cand & -cand
            size += 1
            cand &= cadj[lsb.bit_length() - 1]
        if size > best:
            best = size

    def expand(depth, cand):
        nonlocal best
        # greedy colouring of the complement: each colour class is a
        # clique of the original graph, so depth + colour bounds the
        # clique reachable from here
        order_c = []
        color = 0
        p = cand
        while p:
            color += 1
            avail = p
            base = color << 6
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                order_c.append(v | base)
                p ^= lsb
                avail &= nadj[v]
                avail &= p
        for i in range(len(order_c) - 1, -1, -1):
            code = order_c[i]
            if depth + (code >> 6) <= best:
                return
            v = code & 63
            new_cand = cand & cadj[v]
            if new_cand:
                expand(depth + 1, new_cand)
            elif depth + 1 > best:
                best = depth + 1
            cand ^= 1 << v

    expand(0, full)
    return best


def solve_one(adj, n):
    add, rem = leaf_reduce(adj, n)
    if not rem:
        return add
    total = add
    unseen = rem
    while unseen:
        s = (unseen & -unseen).bit_length() - 1
        comp_mask = 1 << s
        frontier = comp_mask
        while frontier:
            nb = 0
            m = frontier
            while m:
                lsb = m & -m
                nb |= adj[lsb.bit_length() - 1]
                m ^= lsb
            frontier = nb & rem & ~comp_mask
            comp_mask |= frontier
        unseen &= ~comp_mask
        size = comp_mask.bit_count()
        if size == 2:
            total += 1
            continue
        if size == 3:
            total += 2
            continue
        comp = []
        deg_sum = 0
        m = comp_mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            comp.append(v)
            deg_sum += (adj[v] & comp_mask).bit_count()
        if deg_sum <= 6 * size:
            cover = bipartite_cover(adj, comp_mask)
            if cover is not None:
                total += cover
                continue
        total += size - max_independent(adj, comp, comp_mask, deg_sum)
    return total


def run(data):
    ints = list(map(int, data.split()))
    if not ints:
        return []
    out = []
    i = 1
    for _ in range(ints[0]):
        n, m_edges = ints[i], ints[i + 1]
        i += 2
        adj = [0] * n
        seg = ints[i:i + 2 * m_edges]
        i += 2 * m_edges
        for u, v in zip(seg[0::2], seg[1::2]):
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out.append(str(solve_one(adj, n)))
    return out


def main():
    try:
        names = os.listdir('/input')
    except OSError:
        names = []
    if names:
        name = names[0]
        with open('/input/' + name, 'rb') as f:
            data = f.read()
        text = '\n'.join(run(data)) + '\n'
        out_name = name[:-3] + '.out' if name.endswith('.in') else name + '.out'
        try:
            with open('/output/' + out_name, 'w') as f:
                f.write(text)
        except OSError:
            os.makedirs('/output', exist_ok=True)
            with open('/output/' + out_name, 'w') as f:
                f.write(text)
    else:
        data = sys.stdin.buffer.read()
        sys.stdout.write('\n'.join(run(data)) + '\n')


if __name__ == '__main__':
    main()
