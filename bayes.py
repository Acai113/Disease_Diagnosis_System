"""星形贝叶斯网络：疾病类别节点 -> 16 个二值证据，推理用变量消元。

图结构是固定的（给定疾病后各证据条件独立），实验只从训练集估计条件概率表。
推理时每个 CPT 先按证据固定列，再对隐藏变量逐个"相乘 -> 求和"，最后归一化。
"""

from collections import Counter, defaultdict


def learn(train, features, labels, alpha=1.0):
    """从训练集估计先验与各证据的 CPT，alpha 是拉普拉斯平滑计数。

    CPT 的键是先父节点取值、后本节点取值，例如 ("pneu", 1) 表示
    肺炎类别下该证据为"是"的概率。
    """
    if not train:
        raise ValueError("训练集为空")
    if alpha <= 0:
        raise ValueError("平滑系数必须为正")

    n = len(train)
    total = Counter(row["label"] for row in train)                    # 每类样本数
    ones = Counter(                                                 # 每类中该证据为 1 的样本数
        (row["label"], key)
        for row in train
        for key in features
        if row["x"][key] == 1
    )

    net = {}
    # 疾病节点没有父节点，键里只有它自己。
    net["Disease"] = {
        "parents": (),
        "domain": tuple(labels),
        "cpt": {(d,): (total[d] + alpha) / (n + alpha * len(labels)) for d in labels},
    }
    for key in features:
        cpt = {}
        for d in labels:
            # 分子分母同时平滑，"是"与"否"两项相加仍为 1。
            p = (ones[d, key] + alpha) / (total[d] + 2 * alpha)
            cpt[(d, 0)] = 1.0 - p
            cpt[(d, 1)] = p
        net[key] = {"parents": ("Disease",), "domain": (0, 1), "cpt": cpt}
    return net


# 因子统一写成 (scope, table)：scope 是列名顺序，table 的键按同一顺序存放各列取值。


def restrict(scope, table, evidence):
    """按证据固定列，只保留与观测一致的行。未观测的列原样留下。"""
    keep = [i for i, key in enumerate(scope) if key not in evidence]
    fixed = [(i, evidence[key]) for i, key in enumerate(scope) if key in evidence]
    out = {}
    for values, weight in table.items():
        if all(values[i] == value for i, value in fixed):
            out[tuple(values[i] for i in keep)] = weight
    return tuple(scope[i] for i in keep), out


def join(left, right):
    """合并两个因子：共享变量取值相同的行才配对，权重相乘。"""
    scope_a, table_a = left
    scope_b, table_b = right
    shared = [(i, scope_b.index(key)) for i, key in enumerate(scope_a) if key in scope_b]
    extra = [j for j, key in enumerate(scope_b) if key not in scope_a]
    scope = scope_a + tuple(scope_b[j] for j in extra)

    table = defaultdict(float)
    for values_a, weight_a in table_a.items():
        for values_b, weight_b in table_b.items():
            if all(values_a[i] == values_b[j] for i, j in shared):
                table[values_a + tuple(values_b[j] for j in extra)] += weight_a * weight_b
    return scope, dict(table)


def sum_out(factor, variable):
    """消去一个变量：去掉该列后，把其余取值相同的行权重相加。"""
    scope, table = factor
    index = scope.index(variable)
    rest = scope[:index] + scope[index + 1:]
    out = defaultdict(float)
    for values, weight in table.items():
        out[values[:index] + values[index + 1:]] += weight
    return rest, dict(out)


def infer(net, query="Disease", evidence=None):
    """返回 (后验列表, 归一化分母, 消元记录)，后验按概率降序。

    evidence 只放已知项；想表达"不知道"就不要把这个键放进去。
    """
    evidence = dict(evidence or {})
    if query not in net:
        raise ValueError(f"未知查询变量：{query}")
    if query in evidence:
        raise ValueError("查询变量不能同时作为证据")
    for key, value in evidence.items():
        if key not in net or value not in net[key]["domain"]:
            raise ValueError(f"非法证据：{key}={value}")

    # 查询变量保留，证据变量已固定，剩下的才需要消去。
    hidden = [key for key in net if key != query and key not in evidence]
    factors = [
        restrict(node["parents"] + (key,), node["cpt"], evidence)
        for key, node in net.items()
    ]

    trace = []
    for variable in hidden:
        # 只合并含当前变量的因子。其余因子不依赖它，留到后面再算，
        # 这样就不必先把整张联合分布展开。
        picked = [factor for factor in factors if variable in factor[0]]
        if not picked:
            continue
        product = picked[0]
        for other in picked[1:]:
            product = join(product, other)
        scope, table = sum_out(product, variable)
        trace.append({
            "variable": variable,
            "joined": len(picked),
            "rows": len(product[1]),
            "result": len(table),
        })
        factors = [factor for factor in factors if variable not in factor[0]]
        factors.append((scope, table))

    final = factors[0]
    for other in factors[1:]:
        final = join(final, other)
    _, table = final

    # 此时只剩下查询变量，每行是 P(查询取值, 证据)，求和即 P(证据)。
    normalizer = sum(table.values())
    if normalizer <= 0:
        raise ValueError("该证据的联合概率为 0，后验无定义")
    posterior = [
        (value, table.get((value,), 0.0) / normalizer)
        for value in net[query]["domain"]
    ]
    posterior.sort(key=lambda item: -item[1])
    return posterior, normalizer, trace
