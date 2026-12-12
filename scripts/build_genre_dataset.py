# -*- coding: utf-8 -*-
"""
⚠️ BLOCKED / 不可直接用于训练 (P0 门禁3触发, 见 docs/DEV_PLAN_GENRE_ROUTER.md §1.5)
本脚本产出的数据集存在"文体≈AI标签"混淆(用文体猜AI准确率 96.7%/99.7%),
因为本机缺乏真人多文体语料。产物仅作 P0 探测记录, 禁止用于训练文体分类器。
待真人多文体语料到位后需重新设计配平策略再启用。

原 P0 产出 v2: 修复分组切分失衡 (超大组按hash打散)
"""
import os, glob, json, re, random, hashlib, collections

D = r"D:\ai_train\data"; OUT = os.path.join(D, "genre")
FINE2TOP = {
    "公文通知":"formal","内部邮件":"formal","会议纪要":"formal","求职信":"formal",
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
    "product_review":"descriptive","short":"descriptive","review":"descriptive",
}
TOPS=["formal","colloquial","instructional","academic","descriptive"]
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
    for f in sorted(glob.glob(os.path.join(D,"ai_*.jsonl"))):
        lang=lang_of(f)
        if not lang:continue
        src=os.path.basename(f)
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
            rows.append(dict(text=t,top=top,fine=lab,lang=lang,source=src,
                             model=d.get("model","?"),is_ai=1,gkey="AI|"+src+"|"+str(d.get("model","?"))))
    # 人类 academic: 每条独立 (用自身hash做gkey, 不整组)
    for l in open(os.path.join(D,"academic.jsonl"),encoding="utf-8",errors="ignore"):
        try:d=json.loads(l)
        except:continue
        if str(d.get("label"))!="0":continue
        t=clean(d.get("text") or "")
        if len(t)<40:continue
        h=hashlib.md5(t.encode()).hexdigest()
        if h in seen:continue
        seen.add(h)
        # 每100条hash聚一个子组, 既防相邻泄漏又避免单组过大
        rows.append(dict(text=t,top="academic",fine="academic_paper",lang="en",
                         source="academic.jsonl",model="human",is_ai=0,gkey="H|acad|"+str(int(h,16)%100)))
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
                rows.append(dict(text=t,top="colloquial",fine="general_human",lang=lang,
                                 source=fn,model="human",is_ai=0,gkey="H|hc3|"+str(int(h,16)%100)))
                n+=1
                if n>=1200:break
    os.makedirs(OUT,exist_ok=True);stats={}
    for lang in ["zh","en"]:
        lr=[r for r in rows if r["lang"]==lang]
        random.seed(42);random.shuffle(lr)
        groups=collections.defaultdict(list)
        for r in lr:groups[r["gkey"]].append(r)
        gkeys=sorted(groups);random.shuffle(gkeys)
        # 按组大小加权分配到 train/val/test, 目标 70/10/20
        splits={"train":[],"val":[],"test":[]};sizes={k:0 for k in ["train","val","test"]}
        total=len(lr);target={"train":total*.7,"val":total*.1,"test":total*.2}
        for k in gkeys:
            arr=groups[k]
            # 选当前相对目标缺口最大的split
            kk=min(["train","val","test"],key=lambda s:(sizes[s]-target[s])/max(target[s],1))
            splits[kk].extend(arr);sizes[kk]+=len(arr)
        ld=os.path.join(OUT,lang);os.makedirs(ld,exist_ok=True)
        for sp,arr in splits.items():
            random.shuffle(arr)
            with open(os.path.join(ld,sp+".jsonl"),"w",encoding="utf-8") as f:
                for r in arr:f.write(json.dumps(r,ensure_ascii=False)+"\n")
        stats[lang]={sp:len(arr) for sp,arr in splits.items()}
        stats[lang]["by_top"]=dict(collections.Counter(r["top"] for r in lr))
        stats[lang]["ai_vs_human"]=dict(collections.Counter("ai" if r["is_ai"] else "human" for r in lr))
        print("%s: train=%d(%.0f%%) val=%d test=%d | %s | %s"%(
            lang,len(splits["train"]),len(splits["train"])/total*100,
            len(splits["val"]),len(splits["test"]),
            stats[lang]["by_top"],stats[lang]["ai_vs_human"]))
    json.dump({"fine2top":FINE2TOP,"tops":TOPS,"stats":stats},
              open(os.path.join(OUT,"label_map.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2)
    print("输出:",OUT)

build()
