"""ID3 决策树：按信息增益挑分裂特征，带最大深度与最小叶样本数两个限制。"""

from collections import Counter, defaultdict
from math import log2


def entropy(rows):
    """标签的信息熵 H = -Σ p·log2(p)。只遍历出现过的类别，不会算到 log2(0)。"""
    counts = Counter(row["label"] for row in rows)
    total = len(rows)
    return -sum((c / total) * log2(c / total) for c in counts.values())


def split_by(rows, feature):
    """按某特征取值分组，同时算分裂后的加权熵。"""
    groups = defaultdict(list)
    for row in rows:
        groups[row["x"].get(feature)].append(row)
    total = len(rows)
    mixed = sum(len(group) / total * entropy(group) for group in groups.values())
    return mixed, dict(groups)


def build(rows, features, max_depth=4, min_leaf=8):
    """递归建树。max_depth=None 表示不设上限。"""
    if not rows:
        raise ValueError("训练集为空")
    if min_leaf < 1:
        raise ValueError("最小叶样本数至少为 1")
    if max_depth is not None and max_depth < 0:
        raise ValueError("深度不能为负数")

    def grow(subset, available, depth):
        counts = Counter(row["label"] for row in subset)
        # 内部节点也记下多数类：预测碰到缺失或没见过的取值时回退到它。
        majority = min(counts, key=lambda key: (-counts[key], key))
        node = {"label": majority, "counts": dict(counts), "n": len(subset)}

        # 已经纯净，或再分就超过深度上限，当前节点作叶子。
        if len(counts) == 1 or (max_depth is not None and depth >= max_depth):
            return node

        base = entropy(subset)
        best = None
        best_gain = 1e-9  # 太小的正增益多半是浮点误差，不值得为它分叉
        for feature in available:
            mixed, groups = split_by(subset, feature)
            if len(groups) < 2:
                continue
            # 预剪枝：任何一个子集样本太少，就放弃这个候选。
            if min(len(group) for group in groups.values()) < min_leaf:
                continue
            gain = base - mixed
            if gain > best_gain:
                best_gain, best = gain, (feature, groups)
        if best is None:
            return node

        feature, groups = best
        # 离散特征在一条路径上只用一次：走到这个子集时该特征取值已经定了。
        rest = [key for key in available if key != feature]
        node["feature"] = feature
        node["gain"] = best_gain
        node["children"] = {
            value: grow(group, rest, depth + 1) for value, group in groups.items()
        }
        return node

    return grow(rows, list(features), 0)


def predict(node, x):
    """从根节点开始按特征取值下行，返回类别、走过的路径和叶内分布。"""
    path = []
    while "children" in node:
        feature = node["feature"]
        value = x.get(feature)
        child = node["children"].get(value)
        path.append({"feature": feature, "value": value, "fallback": child is None})
        if child is None:
            # 特征没给值，或训练时没见过这个取值：停在当前节点。
            break
        node = child
    return {
        "label": node["label"],
        "counts": dict(node["counts"]),
        "n": node["n"],
        "confidence": node["counts"][node["label"]] / node["n"],
        "path": path,
        "fallback": bool(path) and path[-1]["fallback"],
    }


def rules(node, conditions=()):
    """遍历到每个叶子输出一条规则，附覆盖样本数与叶内多数类比例。"""
    if "children" not in node:
        return [{
            "conditions": conditions,
            "label": node["label"],
            "n": node["n"],
            "confidence": node["counts"][node["label"]] / node["n"],
        }]
    return [
        rule
        for value, child in node["children"].items()
        for rule in rules(child, conditions + ((node["feature"], value),))
    ]


def size(node):
    """统计节点数、叶子数与深度（深度的边从 0 开始数）。"""
    if "children" not in node:
        return {"nodes": 1, "leaves": 1, "depth": 0}
    kids = [size(child) for child in node["children"].values()]
    return {
        "nodes": 1 + sum(kid["nodes"] for kid in kids),
        "leaves": sum(kid["leaves"] for kid in kids),
        "depth": 1 + max(kid["depth"] for kid in kids),
    }
