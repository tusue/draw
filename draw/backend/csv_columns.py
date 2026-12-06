"""Map deployment CSV headers to the names used by the phase classifier."""

import json

REQUIRED_COLUMNS = ("T", "H_p", "N_TC", "K1", "K2")
CSV_SUFFIXES = frozenset({".csv", ".txt"})


def read_column_map(path):
    overrides = json.loads(path.read_text(encoding="utf-8-sig")) if path else {}
    if not isinstance(overrides, dict) or set(overrides) - set(REQUIRED_COLUMNS):
        raise ValueError("列名映射必须使用 T、H_p、N_TC、K1、K2 作为键")
    names = {column: overrides.get(column, column) for column in REQUIRED_COLUMNS}
    if any(not isinstance(name, str) or not name.strip() for name in names.values()):
        raise ValueError("输入列名必须是非空字符串")
    if len(set(names.values())) != len(names):
        raise ValueError("每个检测参数必须对应不同的输入列")
    return {name: column for column, name in names.items()}
