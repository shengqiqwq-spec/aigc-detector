# -*- coding: utf-8 -*-
"""P0 v4: 生成配平版数据集 genre_bal/ (英文门禁3已解除, 中文标注不足)"""
import os, json, glob, collections, random
D=r"D:\ai_train\data\genre"; OUT=r"D:\ai_train\data\genre_bal"
os.makedirs(OUT,exist_ok=True)
for lang in ["en","zh"]:
    rows=[json.loads(l) for l in open(os.path.join(D,lang,"train.jsonl"),encoding="utf-8")]
    rows+=[json.loads(l) for l in open(os.path.join(D,lang,"val.jsonl"),encoding="utf-8")]
    rows+=[json.loads(l) for l in open(os.path.join(D,lang,"test.jsonl"),encoding="utf-8")]
    c=collections.defaultdict(lambda:{"ai":[],"human":[]})
    for r in rows:c[r["top"]]["ai" if r["is_ai"] else "human"].append(r)
    bal=[];random.seed(11)
    for top,v in c.items():
        n_ai=len(v["ai"]);n_h=len(v["human"])
        cap=min(300,max(n_ai,n_h))
        if n_ai==0 or n_h==0:
            # 单类: 取到cap, 标注该文体单类不可用
            bal.extend(random.sample(v["ai"] or v["human"],min(cap,len(v["ai"] or v["human"]))))
            continue
        ai=random.sample(v["ai"],min(cap,len(v["ai"])))
        hum=random.sample(v["human"],min(len(ai),len(v["human"])))
        bal.extend(ai);bal.extend(hum)
    random.shuffle(bal)
    # 按gkey重新切分(防泄漏)
    groups=collections.defaultdict(list)
    for r in bal:groups[r["gkey"]].append(r)
    gk=sorted(groups);random.shuffle(gk)
    sp={"train":[],"val":[],"test":[]};sz={k:0 for k in sp};tgt=len(bal)
    targets={"train":tgt*.7,"val":tgt*.1,"test":tgt*.2}
    for k in gk:
        arr=groups[k];kk=min(sp,key=lambda s:(sz[s]-targets[s])/targets[s])
        sp[kk].extend(arr);sz[kk]+=len(arr)
    ld=os.path.join(OUT,lang);os.makedirs(ld,exist_ok=True)
    for name,arr in sp.items():
        with open(os.path.join(ld,name+".jsonl"),"w",encoding="utf-8") as f:
            for r in arr:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    # 门禁3
    cc=collections.defaultdict(lambda:collections.Counter())
    for r in bal:cc[r["top"]]["ai" if r["is_ai"] else "human"]+=1
    correct=sum(max(v.values()) for v in cc.values())
    print("%s 配平集: train=%d val=%d test=%d 文体猜AI=%.1f%%"%(lang,len(sp["train"]),len(sp["val"]),len(sp["test"]),correct/len(bal)*100))
    print("  文体分布:",{k:dict(v) for k,v in cc.items()})
print("输出:",OUT)
