# -*- coding: utf-8 -*-
"""飞参 CSV 预处理：删掉每个文件开头 N 行废数据 + 表头改成短名。

处理 data/（或 --root 指定目录）下所有 CSV，递归，只改表头那一个字节段，数据字节原样透传。

    python tools/prep_plane11.py                     # 干跑，只看数字，不落盘
    python tools/prep_plane11.py --apply             # 就地改（先干跑看清行数！）
    python tools/prep_plane11.py --out data_clean    # 不改原文件，清洗结果写到另一棵树
    python tools/prep_plane11.py --root data/raw --drop 0 --apply   # 只改表头，不删行

⚠ 删行不可重复执行：处理过的文件再跑一次 --apply 会再删掉 50 行。
   默认 --drop 50 是给「原始导出」用的；已清洗的目录请传 --drop 0，或用 --out 输出到别处。

编码/换行：不改。原样保留 UTF-8(有无 BOM 都识别) + CRLF/LF + 文件末尾换行。
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

# 目标表头（列顺序固定）
TARGET = ['T', 'H_p', 'N_TC', 'K1', 'K2']

# 原始/中间/最终 名字都收，映射到短名；已改好的名字映到自身，保证幂等
COLUMN_MAP = {
    '时间': 'T',
    '气压高度': 'H_p',
    '涡轮冷却器转速信号': 'N_TC',
    '涡轮冷却器转速': 'N_TC',
    '左发高压转子相对转速K': 'K1',
    '右发高压转子相对转速K': 'K2',
    'T': 'T', 'H_p': 'H_p', 'N_TC': 'N_TC', 'K1': 'K1', 'K2': 'K2',
}

HEADER_RE = re.compile(rb'(\xef\xbb\xbf)?([^\r\n]*)(\r\n|\n)')
NL_RE = re.compile(rb'\r\n|\n')


def prepare(raw: bytes, drop: int, path: str) -> tuple[bytes, dict]:
    """返回 (新字节, 统计信息)。任何不符合预期的情况直接抛错，绝不猜。"""
    m = HEADER_RE.match(raw)
    if not m:
        raise ValueError('没有可解析的表头行')
    bom, nl = m.group(1) or b'', m.group(3)
    cols = m.group(2).decode('utf-8').split(',')
    if len(cols) != len(TARGET):
        raise ValueError('期望 %d 列，实际 %d 列: %s' % (len(TARGET), len(cols), ','.join(cols)))
    unknown = [c for c in cols if c not in COLUMN_MAP]
    if unknown:
        raise ValueError('表头有未知列名: %s' % ', '.join(unknown))
    new_cols = [COLUMN_MAP[c] for c in cols]
    if new_cols != TARGET:
        raise ValueError('映射后不是目标表头: %s' % ','.join(new_cols))

    # 从表头之后数第 drop 个换行，那之后就是保留起点
    pos = m.end()
    if drop:
        seen = 0
        for nm in NL_RE.finditer(raw, pos):
            seen += 1
            if seen == drop:
                pos = nm.end()
                break
        else:
            raise ValueError('数据行不足 %d 行，拒绝删除' % drop)

    out = bom + ','.join(new_cols).encode('utf-8') + nl + raw[pos:]
    before = raw.count(b'\n') - 1          # 数据行数（去掉表头那一个换行）
    return out, {
        'before': before,
        'after': out.count(b'\n') - 1,
        'header_old': ','.join(cols),
        'header_new': ','.join(new_cols),
        'renamed': cols != new_cols,
        'bom': bool(bom),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description='飞参 CSV：删开头 N 行 + 表头改短名',
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data', help='要处理的目录，默认 data（递归）')
    ap.add_argument('--drop', type=int, default=50, help='删除每个文件开头多少数据行，默认 50；0 = 不删')
    ap.add_argument('--apply', action='store_true', help='真正落盘；不加则只干跑')
    ap.add_argument('--out', help='把结果写到这棵树（镜像相对路径），不碰原文件')
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.root, '**', '*.csv'), recursive=True))
    if not files:
        print('在 %s 下没找到 csv' % a.root, file=sys.stderr)
        return 2

    rows_before = rows_after = changed = 0
    problems: list[tuple[str, str]] = []
    per_dir: dict[str, list[int]] = {}
    detail: list[tuple[str, int, int, bool]] = []

    for p in files:
        try:
            out, st = prepare(open(p, 'rb').read(), a.drop, p)
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            problems.append((p, str(exc)))
            continue
        rows_before += st['before']
        rows_after += st['after']
        changed += 1 if (st['renamed'] or a.drop) else 0
        d = os.path.dirname(p)
        agg = per_dir.setdefault(d, [0, 0, 0])
        agg[0] += 1
        agg[1] += st['before']
        agg[2] += st['after']
        detail.append((p, st['before'], st['after'], st['renamed']))

        dest = p if a.apply and not a.out else os.path.join(a.out, os.path.relpath(p, a.root)) if a.out else None
        if dest:
            os.makedirs(os.path.dirname(dest) or '.', exist_ok=True)
            tmp = dest + '.tmp'
            with open(tmp, 'wb') as f:
                f.write(out)
            os.replace(tmp, dest)

    print('%s | root=%s drop=%d 文件=%d（其中要改动 %d）'
          % ('已落盘 ' if a.apply else '干 跑', a.root, a.drop, len(files), changed))
    if a.out:
        print('输出目录: %s（原文件未改动）' % a.out)
    print('数据行合计: %d -> %d (%+d)' % (rows_before, rows_after, rows_after - rows_before))
    print()
    for d in sorted(per_dir):
        n, b, aft = per_dir[d]
        print('  %-40s %3d 个  %9d -> %9d' % (d, n, b, aft))
    print()
    print('%-58s %9s %9s  %s' % ('文件（前 5 个）', '改前', '改后', '改了表头'))
    for p, b, aft, ren in detail[:5]:
        print('%-58s %9d %9d  %s' % (os.path.basename(p)[:58], b, aft, '是' if ren else '否'))

    if problems:
        print()
        print('!! %d 个文件被跳过（未改动）:' % len(problems))
        for p, why in problems:
            print('   %s: %s' % (p, why))
        return 1

    if not a.apply:
        print()
        print('干跑，未写任何文件。确认数字无误后加 --apply（或 --out 目录）。')
    elif a.drop:
        print()
        print('注意: 这些文件已删过 %d 行，再跑一次 --apply 会再删 %d 行；后续请加 --drop 0。' % (a.drop, a.drop))
    return 0


if __name__ == '__main__':
    sys.exit(main())
