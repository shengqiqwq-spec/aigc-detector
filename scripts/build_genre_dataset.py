# -*- coding: utf-8 -*-
"""P0 v3: 合并 StackExchange 真人语料, 重跑门禁3"""
import os, glob, json, re, random, hashlib, collections
D=r"D:\ai_train\data";OUT=os.path.join(D,"genre")
FINE2TOP={"公文通知":"formal","内部邮件":"formal","会议纪要":"formal","求职信":"formal",
 "正式":"formal","个人观点":"formal","教师评语":"formal","学术致谢":"formal",
 "memo":"formal","minutes":"formal","support":"formal","support_reply":"formal",
 "微博吐槽":"colloquial","朋友圈动态":"colloquial","口语":"colloquial",
 "小红书种草":"colloquial","知乎回答":"colloquial","点评短评":"colloquial",
 "论坛求助":"colloquial","casual_post":"colloquial","forum_post":"colloquial",
 "social_post":"colloquial","personal_opinion":"colloquial","casual_chat":"colloquial",
 "教程":"instructional","学习方法":"instructional","guide":"instructional",
 "how_to":"instructional","问答回复":"instructional",
 "学术":"academic","学术摘要":"academic","academic_abstract":"academic",
 "通俗":"descriptive","产品介绍":"descriptive","旅游攻略":"descriptive",
 "影评":"descriptive","marketing":"descriptive","客服话术":"descriptive",
 "产品评论":"descriptive","简历自评":"descriptive","meeting_notes":"descriptive",
 "product_review":"descriptive","short":"descriptive","review":"descriptive"}
def clean(t):
    t=re.sub(r"^```.*?\n","",t);t=re.sub(r"```","",t)
    t=re.sub(r"[（(]\s*\d+\s*字\s*[）)]\s*$","",t).strip();return t.replace("**","").strip()
def lang_of(fn):
    b=os.path.basename(fn)
    if b.startswith("ai_en") or "en_" in b:return "en"
    if b.startswith("ai_zh") or "zh_" in b:return "zh"
    return None
def build():
    rows=[];seen=set()
    # AI文本
    for f in sorted(glob.glob(os.path.join(D,"ai_*.jsonl"))):
        lang=lang_of(f)
        if not lang:continue
        for l in open(f,encoding="utf-8",errors="ignore"):
            try:d=json.loads(l)
            except:continue
            lab=d.get("genre") or d.get("style");top=FINE2TOP.get(lab)
            if not top:continue
            t=clean(d.get("text") or "")
            if len(t)<40:continue
            h=hashlib.md5(t.encode()).hexdigest()
            if h in seen:continue
            seen.add(h)
            rows.append(dict(text=t,top=top,fine=lab,lang=lang,source=os.path.basename(f),
                             model=d.get("model","?"),is_ai=1,gkey="AI|"+os.path.basename(f)+"|"+str(d.get("model","?"))))
    # 真人 academic论文
    for l in open(os.path.join(D,"academic.jsonl"),encoding="utf-8",errors="ignore"):
        try:d=json.loads(l)
        except:continue
        if str(d.get("label"))!="0":continue
        t=clean(d.get("text") or "")
        if len(t)<40:continue
        h=hashlib.md5(t.encode()).hexdigest()
        if h in seen:continue
        seen.add(h)
        rows.append(dict(text=t,top="academic",fine="academic_paper",lang="en",source="academic.jsonl",
                         model="human",is_ai=0,gkey="H|acad|"+str(int(h,16)%100)))
    # 真人 HC3
    for fn,lang in [("hc3_all.jsonl","zh"),("hc3_en_real.jsonl","en")]:
        n=0
        for l in open(os.path.join(D,fn),encoding="utf-8",errors="ignore"):
            if n>=1200:break
            try:d=json.loads(l)
            except:continue
            for a in (d.get("human_answers") or []):
                if not isinstance(a,str):continue
                t=clean(a);h=hashlib.md5(t.encode()).hexdigest()
                if len(t)<40 or len(t)>1500 or h in seen:continue
                seen.add(h)
                rows.append(dict(text=t,top="colloquial",fine="general_human",lang=lang,source=fn,
                                 model="human",is_ai=0,gkey="H|hc3|"+str(int(h,16)%100)))
                n+=1
                if n>=1200:break
    # ★ NEW: StackExchange 真人多文体
    for f in sorted(glob.glob(os.path.join(D,"genre_human","en","raw_*.jsonl"))):
        site=os.path.basename(f).replace("raw_","").replace(".jsonl","")
        for l in open(f,encoding="utf-8"):
            d=json.loads(l);t=clean(d["text"])
            if len(t)<40:continue
            h=hashlib.md5(t.encode()).hexdigest()
            if h in seen:continue
            seen.add(h)
            rows.append(dict(text=t,top=d["top"],fine=site,lang="en",source="stackexchange:"+site,
                             model="human",is_ai=0,gkey="H|se|"+site))
    os.makedirs(OUT,exist_ok=True);stats={}
    for lang in ["zh","en"]:
        lr=[r for r in rows if r["lang"]==lang]
        random.seed(42);random.shuffle(lr)
        groups=collections.defaultdict(list)
        for r in lr:groups[r["gkey"]].append(r)
        gkeys=sorted(groups);random.shuffle(gkeys)
        splits={"train":[],"val":[],"test":[]};sizes={k:0 for k in splits}
        total=len(lr);target={"train":total*.7,"val":total*.1,"test":total*.2}
        for k in gkeys:
            arr=groups[k]
            kk=min(splits,key=lambda s:(sizes[s]-target[s])/max(target[s],1))
            splits[kk].extend(arr);sizes[kk]+=len(arr)
        ld=os.path.join(OUT,lang);os.makedirs(ld,exist_ok=True)
        for sp,arr in splits.items():
            random.shuffle(arr)
            with open(os.path.join(ld,sp+".jsonl"),"w",encoding="utf-8") as f:
                for r in arr:f.write(json.dumps(r,ensure_ascii=False)+"\n")
        stats[lang]={sp:len(arr) for sp,arr in splits.items()}
        stats[lang]["by_top"]=dict(collections.Counter(r["top"] for r in lr))
        stats[lang]["ai_vs_human"]=dict(collections.Counter("ai" if r["is_ai"] else "human" for r in lr))
        print("%s: train=%d val=%d test=%d %s %s"%(lang,len(splits["train"]),len(splits["val"]),len(splits["test"]),stats[lang]["by_top"],stats[lang]["ai_vs_human"]))
    json.dump({"fine2top":FINE2TOP,"stats":stats},open(os.path.join(OUT,"label_map.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2)
    # 门禁3重检
    print("\n=== 门禁3重检: 文体猜AI准确率 ===")
    for lang in ["zh","en"]:
        lr=[r for r in rows if r["lang"]==lang]
        c=collections.defaultdict(lambda:collections.Counter())
        for r in lr:c[r["top"]]["ai" if r["is_ai"] else "human"]+=1
        correct=sum(max(v.values()) for v in c.values())
        acc=correct/len(lr)*100
        print("  %s: %.1f%% %s"%(lang,acc,"✅ 门禁解除" if acc<80 else "❌ 仍阻塞"))
        print("     明细:",{k:dict(v) for k,v in c.items()})
build()
