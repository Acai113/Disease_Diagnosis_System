"""读取 DDXPlus 教学子集，把每条记录拆成模型输入 x 与标签 label。

数据文件本身是一段 JS 赋值语句：window.DDXPLUS = {...};
这里只切出等号右侧的 JSON 文本交给 json.loads，不执行任何脚本。
"""

import json
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parent / "data" / "ddxplus.js"
MARK = "window.DDXPLUS ="


def age_band(age):
    """ID3 按离散取值分叉，先把连续年龄折成 4 段。"""
    if age < 18:
        return "未成年"
    if age < 40:
        return "18-39"
    if age < 65:
        return "40-64"
    return "65+"


def load(path=DATA_FILE):
    """返回 (train, test, features, diseases)。

    features / diseases 都是 {代码: 中文名}，保持文件里的先后顺序；
    因此 list(diseases) 的第 i 项就是原始记录中疾病索引 i 的代码。
    """
    text = Path(path).read_text(encoding="utf-8")
    _, mark, body = text.partition(MARK)
    if not mark:
        raise ValueError(f"{path} 里找不到 {MARK}")
    raw = json.loads(body.strip().rstrip(";"))

    features = {item["k"]: item["n"] for item in raw["features"]}
    diseases = {item["k"]: item["n"] for item in raw["diseases"]}
    codes = list(diseases)

    def decode(split):
        rows = []
        # 每条原始记录是 [年龄, 性别, 疾病索引, 证据位掩码]
        for i, (age, sex, code, mask) in enumerate(raw[split]):
            # 第 bit 位对应 features 里第 bit 个特征，右移后与 1 取与即可读出。
            x = {key: (mask >> bit) & 1 for bit, key in enumerate(features)}
            x["age"] = age_band(age)
            x["sex"] = "男" if sex else "女"
            # x 交给模型，label 只用于训练和核对，预测时不传进去。
            rows.append({"id": f"{split}-{i}", "x": x, "label": codes[code]})
        return rows

    return decode("train"), decode("test"), features, diseases
