"""命令行入口：跑一条病例，对比贝叶斯后验与决策树路径；可选整集评估与 HTML 报告。

用法示例：
    python main.py
    python main.py --case 156 --hide E_123 --html missing.html
    python main.py --evaluate --html evaluation.html
    python main.py --rules --trace
"""

import argparse
from collections import Counter
from pathlib import Path

import bayes
import data
import report
import tree

BAR = 30  # 概率条的字符宽度


def show_value(value):
    return {1: "是", 0: "否", None: "不知道"}.get(value, str(value))


def display_width(text):
    """中文按两格算，用于表格对齐。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)


def pad(text, width):
    return text + " " * max(width - display_width(text), 0)


def bar(probability):
    filled = int(round(probability * BAR))
    return "#" * filled + "." * (BAR - filled)


def percent(probability):
    """很小的概率改用科学计数，避免整列都显示 0.00%。"""
    return f"{probability:.2%}" if probability >= 1e-4 else f"{probability:.1e}"


def evaluate(rows, labels, classify):
    """统计 (真实类, 预测类) 出现次数，返回准确率与混淆矩阵。"""
    pairs = Counter((row["label"], classify(row["x"])) for row in rows)
    codes = list(labels)
    # 行是真实类别，列是预测类别，两轴顺序一致，所以对角线上就是分对的。
    matrix = [[pairs[actual, guessed] for guessed in codes] for actual in codes]
    correct = sum(matrix[i][i] for i in range(len(codes)))
    return correct / len(rows), matrix


def show_matrix(matrix, labels):
    names = list(labels.values())
    width = max(display_width(name) for name in names)
    print("  " + pad("真实\\预测", width) + "".join(f"{i:>6}" for i in range(len(names))))
    for i, name in enumerate(names):
        print("  " + pad(name, width) + "".join(f"{value:>6}" for value in matrix[i]))
    print("  列号：" + "  ".join(f"{i}={name}" for i, name in enumerate(names)))


def main():
    parser = argparse.ArgumentParser(
        description="知识表达实验：贝叶斯网络推理 + ID3 决策树"
    )
    parser.add_argument("--case", type=int, default=156, help="测试集行号，默认 156")
    parser.add_argument("--depth", type=int, default=4, help="树的最大深度，默认 4")
    parser.add_argument("--min-leaf", type=int, default=8, help="最小叶样本数，默认 8")
    parser.add_argument("--hide", nargs="*", default=[], help="当作未观测的特征，如 E_123")
    parser.add_argument("--evaluate", action="store_true", help="在测试集上评估准确率")
    parser.add_argument("--rules", action="store_true", help="打印全部 IF-THEN 规则")
    parser.add_argument("--trace", action="store_true", help="打印变量消元过程")
    parser.add_argument("--html", type=Path, help="把结果写成一份可离线打开的 HTML 报告")
    args = parser.parse_args()

    train, test, features, labels = data.load()
    all_features = dict(features, age="年龄段", sex="性别")

    if not 0 <= args.case < len(test):
        parser.error(f"行号需在 0 到 {len(test) - 1} 之间")
    unknown = set(args.hide) - set(all_features)
    if unknown:
        parser.error("未知特征：" + "、".join(sorted(unknown)))

    print(f"数据：训练 {len(train)} 条，测试 {len(test)} 条；"
          f"{len(features)} 个二值证据 + 年龄 + 性别；{len(labels)} 类疾病")
    print("说明：训练集按类别等量抽样，类别比例不代表真实发病率。\n")

    # 只用训练集估参数、建树。贝叶斯网络吃 16 个二值证据，
    # 决策树多两个特征，用来展示两种方法可用的输入并不相同。
    net = bayes.learn(train, features, labels)
    model = tree.build(train, list(all_features), args.depth, args.min_leaf)

    case = test[args.case]
    evidence = {key: value for key, value in case["x"].items() if key not in args.hide}
    observed = {key: value for key, value in evidence.items() if key in features}
    name_of = lambda key: all_features.get(key, key)  # noqa: E731

    print(f"病例 {case['id']}（测试集第 {args.case} 行）")
    print("  已知证据：" + "、".join(
        f"{name_of(key)}={show_value(value)}" for key, value in evidence.items()
    ))
    print(f"  真实标签：{labels[case['label']]}\n")

    print("[贝叶斯网络] 变量消元求后验")
    posterior, normalizer, trace = bayes.infer(net, "Disease", observed)
    for code, probability in posterior:
        print(f"  {pad(labels[code], 14)}{percent(probability):>9}  {bar(probability)}")
    print(f"  Z = {normalizer:.3e}，消去 {len(trace)} 个隐藏变量")
    if args.trace:
        for step in trace:
            print(f"    消去 {step['variable']}：合并 {step['joined']} 个因子，"
                  f"{step['rows']} 行 -> {step['result']} 行")
    best = labels[posterior[0][0]]
    print(f"  预测：{best}（{percent(posterior[0][1])}）"
          f"{'，与真实标签一致' if best == labels[case['label']] else '，与真实标签不符'}\n")

    print(f"[决策树] 深度上限 {args.depth}，最小叶样本数 {args.min_leaf}")
    pred = tree.predict(model, evidence)
    if pred["path"]:
        for i, step in enumerate(pred["path"], 1):
            note = "（无此分支，回退到当前节点多数类）" if step["fallback"] else ""
            print(f"  {i}. {name_of(step['feature'])} = {show_value(step['value'])}{note}")
    else:
        print("  根节点直接给出分类")
    print(f"  叶节点：{labels[pred['label']]}，{pred['n']} 条训练样本，"
          f"置信度 {pred['confidence']:.2%}")
    print("  节点类别分布：" + "、".join(
        f"{labels[code]} {count} 条" for code, count in pred["counts"].items()
    ))
    print(f"  {'命中' if pred['label'] == case['label'] else '未命中'}真实标签\n")

    shape = tree.size(model)
    all_rules = tree.rules(model)
    print(f"树规模：{shape['nodes']} 个节点 / {shape['leaves']} 个叶子 / 深度 {shape['depth']}")
    print(f"规则条数：{len(all_rules)}（每个叶子对应一条规则）")

    rule_list = []
    for rule in all_rules:
        condition = " AND ".join(
            f"{name_of(key)}={show_value(value)}" for key, value in rule["conditions"]
        ) or "TRUE"
        rule_list.append({
            "condition": condition,
            "label": labels[rule["label"]],
            "n": rule["n"],
            "confidence": rule["confidence"],
        })
        if args.rules:
            print(f"  IF {condition} THEN {labels[rule['label']]}"
                  f"（覆盖 {rule['n']} 条，置信度 {rule['confidence']:.2%}）")

    # 评估用完整的测试集。展示病例时的 --hide 只影响这一条，不影响整集。
    evaluation = []
    if args.evaluate:
        print(f"\n[整集评估] {len(test)} 条测试记录")
        baseline = tree.build(train, list(all_features), None, 1)

        def by_bayes(x):
            return bayes.infer(net, "Disease", {
                key: value for key, value in x.items() if key in features
            })[0][0][0]

        for name, classify, info in [
            ("贝叶斯网络", by_bayes, None),
            ("预剪枝决策树", lambda x: tree.predict(model, x)["label"], shape),
            ("不设预剪枝", lambda x: tree.predict(baseline, x)["label"], tree.size(baseline)),
        ]:
            accuracy, matrix = evaluate(test, labels, classify)
            evaluation.append({
                "name": name, "accuracy": accuracy, "matrix": matrix, "size": info,
            })
            detail = (
                f"（{info['nodes']} 节点 / {info['leaves']} 叶 / 深度 {info['depth']}）"
                if info else ""
            )
            print(f"  {pad(name, 16)}{accuracy:7.2%}{detail}")
        print()
        for item in evaluation:
            print(f"  {item['name']} 的混淆矩阵")
            show_matrix(item["matrix"], labels)
            print()
    else:
        print("\n加 --evaluate 可在 1000 条测试集上看准确率与混淆矩阵。")

    if not args.html:
        return

    result = {
        "case": case["id"],
        "index": args.case,
        "gold": labels[case["label"]],
        "evidence": [(name_of(key), show_value(value)) for key, value in evidence.items()],
        "hidden": [name_of(key) for key in args.hide],
        "posterior": [(labels[code], probability) for code, probability in posterior],
        "normalizer": normalizer,
        "trace": trace,
        "tree": {
            "label": labels[pred["label"]],
            "counts": [(labels[code], count) for code, count in pred["counts"].items()],
            "n": pred["n"],
            "confidence": pred["confidence"],
            "path": [
                {
                    "name": name_of(step["feature"]),
                    "value": show_value(step["value"]),
                    "fallback": step["fallback"],
                }
                for step in pred["path"]
            ],
        },
        "shape": shape,
        "rules": rule_list,
        "train_size": len(train),
        "params": {"depth": args.depth, "min_leaf": args.min_leaf},
        "labels": labels,
        "evaluation": evaluation,
    }
    args.html.write_text(report.render(result), encoding="utf-8")
    print(f"\n报告已写入 {args.html.resolve()}")


if __name__ == "__main__":
    main()
