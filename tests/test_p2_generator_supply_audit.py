# -*- coding: utf-8 -*-
"""P2 生成器供应链审计（scripts/p2_generator_supply_audit.py → docs/p2_generator_supply_audit.json）

回检#19: §1.17/#11 定量出 P2 第二子项目缺口 = instructional 池 +79 AI / colloquial 池
+56 AI（且要第二生成器），§1.21 证明盘上余量 0 → 只能新生成。但 §1.1 声称的三套生成器
（ov_qwen1.5b OV IR / Qwen3-14B GGUF / Qwen3-VL-30B GGUF）回检开始时在盘上全缺。
本组守卫锁八件事:
1. 发现要留档：三套生成器全缺这个事实（不是可选项，别让文档继续假装它们都在）。
2. 本轮恢复的模型完整（required files 齐、总字节对得上、来源是 hf-mirror int4-ov）。
3. 冒烟**真的跑过**（两个文体各一条，chars/gen_s/chars_per_s 算术自洽，load_s>0）。
4. 本地模型文件与 JSON 记账一致（有本地环境时；CI 无 D:/ai_train 则跳过）。
5. 缺口数字来自 §1.21 的 p2_pool_supply_audit.json（79/56），不是手抄。
6. 投影算术对得上实测吞吐，并且把「短帖会被 bad_en 的 400 字下界判坏」写成 caveat。
7. 第二生成器的角色要写清：对 colloquial 算第二生成器、对 instructional 只是加条数。
8. 未生成任何样本 / 未改数据；note 必须写明「冻结切分作废」与「拍板」。
9. 脚本只读：唯一写操作是自己的 JSON。
"""
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "p2_generator_supply_audit.json")
SCRIPT = os.path.join(ROOT, "scripts", "p2_generator_supply_audit.py")
SUPPLY = os.path.join(ROOT, "docs", "p2_pool_supply_audit.json")
LOCAL_MODEL = r"D:/models/ov_qwen1.5b"

pytestmark = pytest.mark.skipif(
    not os.path.exists(OUT), reason="p2_generator_supply_audit.json 未生成")


@pytest.fixture(scope="module")
def aud():
    return json.load(open(OUT, encoding="utf-8"))


class TestGeneratorSupplyAudit:
    def test_discovery_records_all_generators_missing(self, aud):
        d = aud["discovery"]
        assert d["gguf_files_found"] == 0
        assert d["openvino_model_xml_found"] == 0
        assert d["safetensors_files_found"] == 0
        assert d["llama_server_binaries_found"] == 0
        assert d["d_models_dir_existed"] is False
        assert "全部找不到" in d["verdict"] or "全缺" in d["verdict"]
        assert aud["discovery_live"]["ai_train_models_dir_empty"] is True

    def test_restore_is_complete_and_from_hf_mirror_int4_ov(self, aud):
        r = aud["restore"]
        assert r["restored_this_round"] is True
        assert r["complete"] is True
        assert r["required_files_missing"] == []
        assert r["source_repo"] == "OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov"
        assert "hf-mirror.com" in r["source"]
        assert r["target"] == "D:/models/ov_qwen1.5b"
        assert r["n_files"] == len(r["files"]) and r["n_files"] >= 10
        assert r["total_bytes"] == sum(r["files"].values())
        # int4 1.5B IR：权重 bin 应在 GB 级以下几百 MB~1GB
        assert 500_000_000 < r["files"]["openvino_model.bin"] < 1_500_000_000
        assert r["total_bytes"] > 800_000_000

    def test_smoke_really_ran_on_both_genres(self, aud):
        s = aud["smoke"]
        assert s["ran"] is True
        assert s["device"] in ("GPU", "CPU")
        assert 0 < s["load_s"] < 180
        runs = {x["genre"]: x for x in s["runs"]}
        assert set(runs) == {"instructional", "colloquial"}
        for g, r in runs.items():
            assert r["chars"] > 0 and r["gen_s"] > 0, g
            # chars_per_s == chars/gen_s（四舍五入到 0.1）
            expect = round(r["chars"] / r["gen_s"], 1)
            assert abs(r["chars_per_s"] - expect) <= max(0.2, 0.05 * expect), g
            assert r["sample_head"], g

    def test_local_model_files_match_record_when_local_env_present(self, aud):
        if not os.path.isdir(r"D:/ai_train"):
            pytest.skip("无本地训练环境（CI），跳过盘上文件核对")
        assert os.path.isdir(LOCAL_MODEL), "restore 记录说模型在 D:/models/ov_qwen1.5b，但盘上没有"
        for fn, sz in aud["restore"]["files"].items():
            fp = os.path.join(LOCAL_MODEL, fn)
            assert os.path.isfile(fp), fn
            assert os.path.getsize(fp) == sz, fn

    def test_gap_budget_comes_from_pool_supply_audit(self, aud):
        sup = json.load(open(SUPPLY, encoding="utf-8"))
        assert aud["gap_budget"]["instructional_ai_test"] == sup["gap_budget"]["instructional_ai_test"]
        assert aud["gap_budget"]["colloquial_ai_test"] == sup["gap_budget"]["colloquial_ai_test"]
        assert aud["gap_budget"]["instructional_ai_test"]["need"] == 79
        assert aud["gap_budget"]["colloquial_ai_test"]["need"] == 56

    def test_projection_arithmetic_and_short_post_caveat(self, aud):
        proj = aud["generation_projection"]
        pg = proj["per_genre"]
        assert set(pg) == {"instructional", "colloquial"}
        for g, p in pg.items():
            if p["measured_chars_per_s"] is None:
                continue
            expect_s = p["need_rows"] * p["assumed_chars_per_sample"] / p["measured_chars_per_s"]
            assert abs(p["est_seconds"] - round(expect_s, 1)) <= 0.2, g
            assert abs(p["est_minutes"] - round(expect_s / 60.0, 1)) <= 0.1, g
        mins = [p["est_minutes"] for p in pg.values() if p["est_minutes"] is not None]
        if len(mins) == len(pg):
            assert abs(proj["total_est_minutes"] - round(sum(mins), 1)) <= 0.1
        assert "400" in proj["caveat"] and "colloquial" in proj["caveat"]

    def test_second_generator_role_is_scoped(self, aud):
        sg = aud["second_generator"]
        assert sg["colloquial_existing_generators"] == ["Qwen3-VL-30B-A3B"]
        assert sg["colloquial_second_generator_ok"] is True
        assert "Qwen2.5-1.5B" in sg["restored_model_family"]
        # 对 instructional 不能吹成「新生成器」
        assert "只是加条数" in sg["instructional_note"] or "不是新生成器" in sg["instructional_note"]

    def test_no_samples_generated_and_caveat_present(self, aud):
        assert aud["read_only"] is True
        assert len(aud["not_done"]) >= 2
        joined = " ".join(aud["not_done"]) + aud["note"]
        assert "未生成" in joined
        assert "冻结切分作废" in joined
        assert "拍板" in joined
        # 不能把「恢复了供应链」写成「补样完成」
        assert "冒烟通过" in aud["note"]

    def test_script_only_writes_own_json(self):
        src = open(SCRIPT, encoding="utf-8").read()
        writes = re.findall(r'open\([^)]*"w"', src)
        assert len(writes) == 1, writes
        assert "open(OUT, \"w\"" in src
        assert "np.savez" not in src and "joblib" not in src and "pickle" not in src
