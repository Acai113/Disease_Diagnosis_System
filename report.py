"""把一次实验的结果渲染成一份自包含的 HTML 报告（不引用外部资源）。

report.render(result) 只负责拼 HTML，所有计算都在调用方完成，
这样报告和终端输出用的必然是同一份结果。
"""

from html import escape

STYLE = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body {
  font: 16px/1.7 "Microsoft YaHei", system-ui, sans-serif;
  max-width: 880px; margin: 0 auto; padding: 36px 20px 60px;
  color: #1b2333; background: #fbfbfd;
}
h1 { font-size: 26px; margin: 0 0 6px; letter-spacing: .5px; }
h2 { font-size: 17px; margin: 0 0 14px; padding-bottom: 8px; border-bottom: 1px solid #e3e7f1; }
h3 { font-size: 15px; margin: 18px 0 8px; color: #2b3550; }
.sub { color: #6b7488; font-size: 13px; margin: 0 0 4px; }
.note { color: #8a6d3b; background: #fdf6e3; border: 1px solid #f0e0bd;
        border-radius: 8px; padding: 10px 14px; font-size: 13px; margin: 18px 0; }
section { background: #fff; border: 1px solid #e3e7f1; border-radius: 12px;
          padding: 20px 22px; margin: 18px 0; }
.meta { font-size: 14px; color: #444d63; }
.meta b { color: #1b2333; font-weight: 600; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { border: 1px solid #e3e7f1; padding: 7px 10px; text-align: left; }
th { background: #f4f6fb; font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
tr.diag td { background: #eef7ee; }
.chart { margin: 6px 0 2px; }
.row { display: grid; grid-template-columns: 120px 1fr 86px; gap: 12px;
       align-items: center; margin: 9px 0; font-size: 14px; }
.row .name { color: #2b3550; }
.row .val { text-align: right; font-variant-numeric: tabular-nums; color: #444d63; }
.track { background: #e9ecf4; border-radius: 5px; height: 12px; overflow: hidden; }
.fill { display: block; height: 100%; border-radius: 5px;
        background: linear-gradient(90deg, #4a76f0, #7b9cff); }
.fallback { color: #b3541e; }
ol.path { margin: 8px 0 12px; padding-left: 22px; font-size: 14px; }
ol.path li { margin: 4px 0; }
details { margin-top: 12px; }
summary { cursor: pointer; font-size: 14px; color: #3b6ef5; }
details pre { background: #f6f7fb; border: 1px solid #e3e7f1; border-radius: 8px;
              padding: 10px 12px; font-size: 12.5px; max-height: 320px; overflow: auto; }
.legend { font-size: 12.5px; color: #6b7488; margin: 8px 0 0; }
"""


def _pct(p):
    return f"{p:.2%}" if p >= 1e-4 else f"{p:.1e}"


def _bar(p):
    # 极小的概率也给一点宽度，否则整列都是空白。
    return f'<span class="fill" style="width:{max(p * 100, 0.6):.2f}%"></span>'


def _posterior(rows):
    return "".join(
        f'<div class="row"><span class="name">{escape(name)}</span>'
        f'<span class="track">{_bar(p)}</span>'
        f'<span class="val">{_pct(p)}</span></div>'
        for name, p in rows
    )


def _trace(trace):
    if not trace:
        return '<p class="legend">所有证据都已观测，没有隐藏变量需要消去。</p>'
    body = "".join(
        f'<tr><td>{escape(step["variable"])}</td>'
        f'<td class="num">{step["joined"]}</td>'
        f'<td class="num">{step["rows"]}</td>'
        f'<td class="num">{step["result"]}</td></tr>'
        for step in trace
    )
    return (
        "<table><thead><tr><th>消去的变量</th><th class='num'>合并因子数</th>"
        "<th class='num'>乘积行数</th><th class='num'>结果行数</th></tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )


def _path(steps):
    if not steps:
        return '<p class="legend">根节点就是叶子，直接给出分类。</p>'
    items = []
    for i, step in enumerate(steps, 1):
        tail = '（无此分支，回退到当前节点多数类）' if step["fallback"] else ""
        cls = ' class="fallback"' if step["fallback"] else ""
        items.append(
            f'<li><span{cls}>{escape(step["name"])} = {escape(step["value"])}{tail}</span></li>'
        )
    return f'<ol class="path">{"".join(items)}</ol>'


def _rules(rules, total):
    body = "".join(
        f'<tr><td>{escape(rule["condition"])}</td><td>{escape(rule["label"])}</td>'
        f'<td class="num">{rule["n"]}</td><td class="num">{rule["confidence"]:.2%}</td></tr>'
        for rule in rules
    )
    return (
        f"<p class='legend'>共 {len(rules)} 条规则，覆盖训练样本 {total} 条"
        "（每条记录恰好落入一个叶子）。</p>"
        "<table><thead><tr><th>条件</th><th>结论</th>"
        "<th class='num'>覆盖样本</th><th class='num'>叶内比例</th></tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )


def _matrix(matrix, names):
    head = "".join(f"<th class='num'>{escape(name)}</th>" for name in names)
    body = ""
    for i, name in enumerate(names):
        cells = "".join(
            f'<td class="num">{value}</td>' for value in matrix[i]
        )
        # 对角线是分对的样本，加底色便于一眼看出。
        body += f'<tr class="diag"><th>{escape(name)}</th>{cells}</tr>'
    return (
        f"<table><thead><tr><th>真实 ＼ 预测</th>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )


def _evaluation(evaluation, names):
    if not evaluation:
        return (
            '<section><h2>留出集评估</h2><p class="legend">'
            "运行时加上 <code>--evaluate</code>，这里会显示 1000 条测试记录的准确率和混淆矩阵。</p></section>"
        )
    blocks = ""
    for item in evaluation:
        size = item.get("size")
        detail = (
            f" · {size['nodes']} 节点 / {size['leaves']} 叶 / 深度 {size['depth']}"
            if size else ""
        )
        blocks += (
            f'<h3>{escape(item["name"])} · 准确率 {item["accuracy"]:.2%}{detail}</h3>'
            + _matrix(item["matrix"], names)
        )
    return f'<section><h2>留出集评估</h2>{blocks}</section>'


def render(result):
    names = list(result["labels"].values())
    evidence = "、".join(
        f"{escape(name)}={escape(value)}" for name, value in result["evidence"]
    ) or "无"
    hidden = result["hidden"]
    hidden_note = (
        f'<p class="sub">已设为未观测：{escape("、".join(hidden))}</p>' if hidden else ""
    )
    tree = result["tree"]
    distribution = "、".join(
        f"{escape(name)} {count}" for name, count in tree["counts"]
    )
    shape = result["shape"]

    return f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>疾病诊断实验报告 · {escape(result["case"])}</title>
<style>{STYLE}</style>
<h1>疾病诊断实验报告</h1>
<p class="sub">贝叶斯网络推理与 ID3 决策树 · 病例 {escape(result["case"])}</p>
<p class="note">本页由 main.py --html 自动生成，仅用于教学演示，不构成医疗建议或临床决策依据。</p>

<section>
  <h2>病例信息</h2>
  <p class="meta"><b>记录编号</b>　{escape(result["case"])}（测试集第 {result["index"]} 行）</p>
  <p class="meta"><b>真实标签</b>　{escape(result["gold"])}</p>
  <p class="meta"><b>输入证据</b>　{evidence}</p>
  {hidden_note}
</section>

<section>
  <h2>贝叶斯网络后验分布</h2>
  <p class="legend">给定证据后各疾病类别的条件概率，按概率降序排列。</p>
  <div class="chart">{_posterior(result["posterior"])}</div>
  <p class="meta"><b>归一化分母</b>　Z = {result["normalizer"]:.4e}（即证据的联合概率 P(e)）</p>
  <details><summary>展开变量消元过程（{len(result["trace"])} 步）</summary>
  {_trace(result["trace"])}</details>
</section>

<section>
  <h2>决策树判定路径</h2>
  <p class="legend">深度上限 {result["params"]["depth"]}，最小叶样本数 {result["params"]["min_leaf"]}。</p>
  {_path(tree["path"])}
  <p class="meta"><b>预测类别</b>　{escape(tree["label"])}　
  <b>叶节点样本</b>　{tree["n"]} 条　<b>叶内比例</b>　{tree["confidence"]:.2%}</p>
  <p class="meta"><b>节点类别分布</b>　{distribution}</p>
  <p class="meta"><b>树规模</b>　{shape["nodes"]} 个节点 / {shape["leaves"]} 个叶子 / 深度 {shape["depth"]}
  {f"　<b>与真实标签</b>　{'一致' if tree["label"] == result["gold"] else '不一致'}"}</p>
  <details><summary>展开 IF–THEN 规则（{len(result["rules"])} 条）</summary>
  {_rules(result["rules"], result["train_size"])}</details>
</section>

{_evaluation(result.get("evaluation"), names)}
</html>
"""
