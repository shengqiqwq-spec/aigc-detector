# -*- coding: utf-8 -*-
"""中文真人语料抽样目检 (P0 中文补采配套)

用途: v2ex 节点只是**候选文体**, 必须证明该节点的文本真的是这个文体, 否则
又会踩 §1.7 的 "site!=genre" 坑。本脚本只做三件事, 不做自动判定:
  1. 统计每个节点/每个文体的条数、长度分布(决定够不够 150 条)
  2. 打印每节点 N 条样本原文(截断), 供人工目检
  3. 打印粗粒度"文体特征命中率"(仅作提示, 不能替代目检)

用法:
    python scripts/p0_zh_genre_probe.py --stats
    python scripts/p0_zh_genre_probe.py --show 4          # 每节点 4 条
    python scripts/p0_zh_genre_probe.py --show 4 jobs life
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

DIR = r"D:\ai_train\data\genre_human_zh"

# 粗粒度特征(仅提示): 只用来发现"这个节点压根不是该文体", 不作为标签依据
MARKERS = {
    "instructional": ["步骤", "首先", "然后", "安装", "配置", "设置", "方法", "操作", "教程",
                      "打开", "点击", "运行", "版本", "命令", "代码", "编译", "部署"],
    "descriptive": ["感觉", "看起来", "画面", "剧情", "喜欢", "推荐", "体验", "外观", "手感",
                    "音质", "镜头", "性能", "对比", "值得"],
    "formal": ["岗位职责", "任职要求", "薪资", "福利", "简历", "面试", "五险一金", "职责",
               "要求", "待遇", "公司", "上班", "招聘", "投递"],
    "colloquial": ["我", "吧", "啊", "哈哈", "感觉", "真的", "其实", "咋", "啥", "就", "了"],
}
MIN_HIT = 3


def load():
    out = {}
    for fp in sorted(glob.glob(os.path.join(DIR, "raw_*.jsonl"))):
        node = os.path.basename(fp)[4:-6]
        rows = []
        for line in open(fp, encoding="utf-8"):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    pass
        out[node] = rows
    return out


def hit_rate(rows, genre):
    if not rows:
        return 0.0
    ms = MARKERS[genre]
    n = sum(1 for r in rows if sum(1 for m in ms if m in r["text"]) >= MIN_HIT)
    return n / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--chars", type=int, default=170)
    ap.add_argument("nodes", nargs="*", default=None)
    a = ap.parse_args()
    data = load()
    if not data:
        sys.exit("没有数据, 先跑 scripts/collect_human_genres_zh.py")

    if a.stats or not a.show:
        per_genre = collections.Counter()
        print("%-14s %-14s %5s %8s %8s  %s" % ("node", "genre", "n", "中位长度", ">=300字", "特征命中率"))
        for node, rows in data.items():
            if not rows:
                continue
            top = rows[0]["top"]
            lens = sorted(len(r["text"]) for r in rows)
            med = lens[len(lens) // 2]
            long_n = sum(1 for x in lens if x >= 300)
            per_genre[top] += len(rows)
            print("%-14s %-14s %5d %8d %8d  %.0f%%" % (
                node, top, len(rows), med, long_n, 100 * hit_rate(rows, top)))
        print("\n按文体合计: " + ", ".join("%s=%d" % (k, v) for k, v in sorted(per_genre.items())))
        lens = sorted(len(r["text"]) for rows in data.values() for r in rows)
        if lens:
            print("全池 %d 条, 中位 %d 字, 最短 %d, 最长 %d" % (
                len(lens), lens[len(lens) // 2], lens[0], lens[-1]))

    if a.show:
        nodes = a.nodes or [n for n in data if data[n]]
        for node in nodes:
            rows = data.get(node, [])
            print("\n===== %s (%s, n=%d) =====" % (node, rows[0]["top"] if rows else "?", len(rows)))
            for r in rows[:a.show]:
                print("  [%d字] %s" % (len(r["text"]), re.sub(r"\s+", " ", r["text"])[:a.chars]))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    main()
