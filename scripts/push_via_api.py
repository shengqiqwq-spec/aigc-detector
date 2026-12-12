# -*- coding: utf-8 -*-
"""用 gh api 推送（本机 github.com 直连不通，git push 走不了）

远端的 commit sha 与本地 `git log` 的 sha 天然不同（同一棵树、不同提交对象），
所以"远端与本地一致"的判定标准是**逐个文件比对 blob sha**（内容寻址，字节级相同）。

用法:
    D:/ai_train/venv/Scripts/python.exe scripts/push_via_api.py [文件1 文件2 ...]
不带参数时推送下面 DEFAULTS 里的文件（改了别的文件就把路径传进来）。
"""
import base64
import json
import os
import subprocess
import sys

REPO = "shengqiqwq-spec/aigc-detector"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BRANCH = "master"
DEFAULTS = [
    "docs/DEV_PLAN_GENRE_ROUTER.md",
]


def gh(args, payload=None, method=None):
    cmd = ["gh", "api"] + args
    if method:
        cmd += ["-X", method]
    if payload is not None:
        cmd += ["--input", "-"]
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    r = subprocess.run(cmd, input=json.dumps(payload) if payload is not None else None,
                       capture_output=True, text=True, env=env, encoding="utf-8")
    if r.returncode != 0:
        sys.exit(f"gh api failed: {args}\n{r.stderr[:800]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def main(paths):
    head = gh([f"repos/{REPO}/commits?sha={BRANCH}&per_page=1"])[0]
    head_sha = head["sha"]
    head_tree = gh([f"repos/{REPO}/git/commits/{head_sha}"])["tree"]["sha"]
    print("remote HEAD", head_sha[:12], "tree", head_tree[:12])

    entries = []
    for p in paths:
        data = open(os.path.join(ROOT, p), "rb").read()
        blob = gh([f"repos/{REPO}/git/blobs"],
                  {"content": base64.b64encode(data).decode(), "encoding": "base64"})
        entries.append({"path": p.replace("\\", "/"), "mode": "100644", "type": "blob", "sha": blob["sha"]})
        print(f"  blob {p} {len(data)}B {blob['sha'][:10]}")

    tree = gh([f"repos/{REPO}/git/trees"], {"base_tree": head_tree, "tree": entries})
    msg = subprocess.run(["git", "-C", ROOT, "log", "-1", "--pretty=%B"], capture_output=True,
                         text=True, encoding="utf-8").stdout.strip() or "docs: update"
    commit = gh([f"repos/{REPO}/git/commits"], {"message": msg, "tree": tree["sha"], "parents": [head_sha]})
    print("new commit", commit["sha"])
    gh([f"repos/{REPO}/git/refs/heads/{BRANCH}"], {"sha": commit["sha"], "force": False}, method="PATCH")

    for e in entries:
        c = gh([f"repos/{REPO}/contents/{e['path']}?ref={BRANCH}"])
        assert c["sha"] == e["sha"], f"mismatch {e['path']}"
    print(f"verified {len(entries)} blobs identical on remote")


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULTS)
