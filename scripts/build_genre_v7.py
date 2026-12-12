# -*- coding: utf-8 -*-
"""P0 v7: 全量利用 HC3真人口语 + StackExchange真人, 大规模配平"""
import os,json,glob,collections,random,hashlib,re
D=r"D:\ai_train\data";OUT=r"D:\ai_train\data\genre_v7"
FINE2TOP={"公文通知":"formal","内部邮件":"formal","会议纪要":"formal","求职信":"formal",
 "正式":"formal","个人观点":"formal","教师评语":"formal","memo":"formal","minutes":"formal",
 "support":"formal","support_reply":"formal","writing":"formal","workplace":"formal","politics":"formal",
 "微博吐槽":"colloquial","朋友圈动态":"colloquial","口语":"colloquial","知乎回答":"colloquial",
 "点评短评":"colloquial","论坛求助":"colloquial","casual_post":"colloquial","forum_post":"colloquial",
 "social_post":"colloquial","personal_opinion":"colloquial","casual_chat":"colloquial",
 "教程":"instructional","学习方法":"instructional","guide":"instructional","how_to":"instructional",
 "问答回复":"instructional","stackoverflow":"instructional","superuser":"instructional",
 "unix":"instructional","cooking":"instructional",
 "通俗":"descriptive","产品介绍":"descriptive","旅游攻略":"descriptive","影评":"descriptive",
 "marketing":"descriptive","客服话术":"descriptive","产品评论":"descriptive","简历自评":"descriptive",
 "meeting_notes":"descriptive","product_review":"descriptive","short":"descriptive","review":"descriptive",
 "photo":"descriptive","travel":"descriptive","movies":"descriptive"}
def clean(t):
    t=re.sub(r"^```.*?\n","",t);t=re.sub(r"```","",t)
    return t.replace("**","").strip()
def h(t):return hashlib.md5(t.encode()).hexdigest()
rows=[];seen=set();random.seed(23)
# === AI样本(英文) ===
for f in sorted(glob.glob(os.path.join(D,"ai_*.jsonl"))):
    if "en_" not in os.path.basename(f):continue
    for l in open(f,encoding="utf-8",errors="ignore"):
        try:d=json.loads(l)
        except:continue
        lab=d.get("genre") or d.get("style");top=FINE2TOP.get(lab) or FINE2TOP.get(d.get("model",""))
        if not top:continue
        t=clean(d.get("text") or "")
        if len(t)<40:continue
        k=h(t)
        if k in seen:continue
        seen.add(k)
        rows.append(dict(text=t,top=top,is_ai=1,gkey="AI|"+os.path.basename(f)+"|"+str(d.get("model","?"))))
print("AI:",dict(collections.Counter(r["top"] for r in rows)))
# === StackExchange真人 (按site映射, 覆盖所有4类) ===
se_by=collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(D,"genre_human","en","raw_*.jsonl"))):
    site=os.path.basename(f).replace("raw_","").replace(".jsonl","")
    for l in open(f,encoding="utf-8"):
        d=json.loads(l);t=clean(d["text"])
        if len(t)<40:continue
        k=h(t)
        if k in seen:continue
        seen.add(k)
        top=FINE2TOP.get(site)
        if top:se_by[top].append(dict(text=t,top=top,is_ai=0,gkey="H|se|"+site))
print("SE真人:",{k:len(v) for k,v in se_by.items()})
# === HC3真人口语(英文), 大批量 ===
hc3=[]
for l in open(os.path.join(D,"hc3_en_real.jsonl"),encoding="utf-8",errors="ignore"):
    try:d=json.loads(l)
    except:continue
    for a in (d.get("human_answers") or []):
        if not isinstance(a,str):continue
        t=clean(a)
        if not (60<=len(t)<=1200):continue
        k=h(t)
        if k in seen:continue
        seen.add(k)
        hc3.append(dict(text=t,top="colloquial",is_ai=0,gkey="H|hc3|"+str(int(k,16)%100)))
        if len(hc3)>=1800:break
    if len(hc3)>=1800:break
print("HC3口语真人:",len(hc3))
se_by["colloquial"]=se_by.get("colloquial",[])+hc3
# === 双向配平, 每类上限800 ===
by=collections.defaultdict(lambda:{"ai":[],"h":[]})
for r in rows:by[r["top"]]["ai"].append(r)
for top,v in se_by.items():by[top]["h"].extend(v)
bal=[]
for top,v in by.items():
    if not v["ai"] or not v["h"]:
        print("  跳过单类:",top,"ai",len(v["ai"]),"h",len(v["h"]));continue
    target=min(max(len(v["ai"]),len(v["h"])),800)
    a=random.choices(v["ai"],k=target) if len(v["ai"])<target else random.sample(v["ai"],target)
    hh=random.choices(v["h"],k=target) if len(v["h"])<target else random.sample(v["h"],target)
    bal+=a+hh
    print("  %-14s ai=%d h=%d -> 各%d"%(top,len(v["ai"]),len(v["h"]),target))
random.shuffle(bal)
# === 细粒度切分防泄漏 ===
groups=collections.defaultdict(list)
for i,r in enumerate(bal):
    groups[r["gkey"]+"|"+str(int(h(r["text"]+str(i)),16)%50)].append(r)
gk=sorted(groups);random.shuffle(gk)
sp={"train":[],"val":[],"test":[]};sz={k:0 for k in sp};tgt={"train":.7,"val":.1,"test":.2}
for k in gk:
    arr=groups[k];kk=min(sp,key=lambda s:(sz[s]-tgt[s]*len(bal))/max(tgt[s]*len(bal),1))
    sp[kk].extend(arr);sz[kk]+=len(arr)
os.makedirs(OUT,exist_ok=True)
for name,arr in sp.items():
    random.shuffle(arr)
    with open(os.path.join(OUT,name+".jsonl"),"w",encoding="utf-8") as f:
        for r in arr:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print("%s: %d %s"%(name,len(arr),dict(collections.Counter(r["top"] for r in arr))))
cc=collections.defaultdict(lambda:collections.Counter())
for r in bal:cc[r["top"]]["ai" if r["is_ai"] else "h"]+=1
cor=sum(max(v.values()) for v in cc.values())
print("文体猜AI: %.1f%% (门禁3阈值<80)"%(100*cor/len(bal)))
