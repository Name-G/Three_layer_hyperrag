"""Generate clinical questions from patient records.

The script asks the configured LLM for structured questions with gold answer,
gold points, patient evidence quotes, guideline facts and optional UMLS concept
links.  Output count is controlled by the per-type generation options, and the
output filename includes the user-supplied dataset identity.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import OUTPUT_ROOT, THREE_LAYER_ROOT, LLM_BASE_URL, LLM_MODEL  # noqa: E402
from common.run_spec import add_dataset_args, dataset_slug, output_file  # noqa: E402
PAT_DIR = THREE_LAYER_ROOT / "files" / "patient" / "患者病例"
PROCESSED = THREE_LAYER_ROOT / "processed"

APPROVED_P1 = [
    {
        "patient_id": "patient001",
        "id": "patient001_N1",
        "type": "patient_guideline",
        "question": "患者既往最高血压 160/120 mmHg，入院查体血压 134/98 mmHg，出院诊断为“高血压病3级，很高危组”。请结合高血压分级和危险分层原则说明该诊断的依据，并给出该类患者的血压控制目标及主要处理措施。",
        "gold_answer": "患者既往最高血压 160/120 mmHg，其中舒张压 120 mmHg 达到 3 级高血压标准（舒张压≥110 mmHg）；入院 134/98 mmHg 仍提示舒张压升高，既往吲达帕胺控制不佳。患者合并 2 型糖尿病、糖尿病肾病 G1A2、高脂血症、吸烟、超重及颈动脉斑块等心肾代谢危险因素或靶器官损害，属于很高危组。血压控制目标为 <130/80 mmHg；应进行低盐低脂饮食、运动、戒烟减重等生活方式干预，规律使用降压药（本例为阿利沙坦酯氨氯地平片 10 mg qd），并监测血压、肾功能和电解质。",
        "gold_points": [
            "患者既往最高血压 160/120 mmHg，舒张压 120 mmHg 达到 3 级高血压标准（舒张压≥110 mmHg）；入院 134/98 mmHg 仍提示舒张压升高，既往吲达帕胺控制不佳",
            "“很高危”依据是合并 2 型糖尿病、糖尿病肾病、血脂异常、吸烟、超重/颈动脉斑块等多重心肾代谢危险因素或靶器官损害",
            "血压控制目标为 <130/80 mmHg",
            "处理措施包括生活方式干预、规律降压药物治疗（本例使用阿利沙坦酯氨氯地平片 10 mg qd）以及监测血压、肾功能/电解质并按结果调整方案",
        ],
        "patient_evidence_quotes": [
            "最高血压160/120mmHg",
            "血压134/98mmHg",
            "高血压病3级 很高危组",
            "阿利沙坦酯氨氯地平片10mg口服Qd",
            "血压控制目标：BP<130/80mmHg",
        ],
        "key_concepts": ["高血压病3级", "很高危组", "血压控制目标", "阿利沙坦酯氨氯地平片"],
        "guideline_facts": ["3级高血压", "舒张压≥110mmHg", "心血管危险分层", "血压控制目标 <130/80mmHg", "生活方式干预"],
        "umls_support": ["高血压"],
        "source": "approved_sample",
    },
    {
        "patient_id": "patient001",
        "id": "patient001_N2",
        "type": "bridge",
        "question": "患者住院期间使用并出院继续服用达格列净二甲双胍缓释片。请结合患者病情与指南推荐，说明医生选择达格列净的依据（包括其药物类别及获益），并指出需要关注的不良反应或随访要点。",
        "gold_answer": "患者为 2 型糖尿病且血糖控制差（入院随机血糖 19.8 mmol/L，HbA1c 12.85%→13.10%），同时合并糖尿病肾病 G1A2、高血压、高脂血症、超重和吸烟等心肾代谢危险因素。达格列净属于 SGLT2 抑制剂；指南推荐 T2DM 合并 CKD 或心血管/肾脏高危患者使用具有心血管和肾脏获益的 SGLT2 抑制剂，因此医生选择达格列净具有降糖和心肾保护依据。用药期间需注意泌尿/生殖道感染、容量不足、低血压、酮症等风险，监测肾功能/电解质，按出院医嘱多饮水并关注尿路感染症状、定期随访。",
        "gold_points": [
            "患者为 2 型糖尿病，病程 5 年余且血糖控制差：入院随机血糖 19.8 mmol/L、HbA1c 12.85%（117.49 mmol/mol），复查 HbA1c 13.10%",
            "患者合并糖尿病肾病 G1A2（尿微量白蛋白/肌酐比值 805.73 mg/g，后复查 137.94 mg/g），并合并高血压、高脂血症、超重/吸烟等多重心肾代谢危险因素",
            "达格列净属于 SGLT2 抑制剂（钠-葡萄糖协同转运蛋白2抑制剂）；指南推荐 T2DM 合并 CKD 或心血管/肾脏高危患者使用具有心血管和肾脏获益的 SGLT2 抑制剂，无论 HbA1c 是否达标均应考虑",
            "需关注泌尿/生殖道感染、容量不足/低血压、酮症等风险，监测肾功能和电解质；按出院医嘱多饮水、注意尿路感染症状并定期随访",
        ],
        "patient_evidence_quotes": [
            "2型糖尿病伴血糖控制不佳",
            "糖尿病肾病（G1A2期）",
            "随机血糖：19.8mmol/L",
            "%HBAlC:12.85%",
            "糖化血红蛋白A1c：117.49↑mmol/mol",
            "糖化血红蛋白 13.10%",
            "尿微量白蛋白/肌酐比值805.73mg/g",
            "尿微量白蛋白/尿肌酐137.94mg/g↑",
            "达格列净二甲双胍缓释片（10mg:1g*28片）",
            "多饮水，使用后注意有无尿路感染情况",
        ],
        "key_concepts": ["2型糖尿病", "糖尿病肾病G1A2", "达格列净", "SGLT2抑制剂"],
        "guideline_facts": ["SGLT2抑制剂", "钠-葡萄糖协同转运蛋白2抑制剂", "具有心血管和肾脏获益", "无论HbA1c是否达标", "2型糖尿病合并慢性肾脏病"],
        "umls_support": ["SGLT2抑制剂", "Sodium-Glucose Cotransporter 2 Inhibitor"],
        "source": "approved_sample",
    },
]


def norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s).lower())


def parse_array(text: str):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        obj = json.loads(text)
    except Exception:
        obj = None
    if obj is None:
        i, j = text.find("["), text.rfind("]")
        if i >= 0 and j > i:
            obj = json.loads(text[i : j + 1])
        else:
            i, j = text.find("{"), text.rfind("}")
            if i >= 0 and j > i:
                obj = json.loads(text[i : j + 1])
    if isinstance(obj, dict):
        for k in ("questions", "items", "data"):
            if isinstance(obj.get(k), list):
                return obj[k]
        return [obj]
    if isinstance(obj, list):
        return obj
    raise ValueError("cannot parse json")


FORBIDDEN_RE = re.compile(r"CUI|UMLS", re.I)


def validate_questions(arr, raw_norm: str, expected: dict[str, int]):
    good = []
    for q in arr or []:
        if not isinstance(q, dict):
            continue
        qtype = str(q.get("type") or "").strip()
        if qtype not in ("patient_guideline", "bridge"):
            continue
        question = str(q.get("question") or "").strip()
        gold_answer = str(q.get("gold_answer") or "").strip()
        points = q.get("gold_points") or []
        if isinstance(points, str):
            points = [points]
        points = [str(x).strip() for x in points if str(x).strip()]
        quotes = q.get("patient_evidence_quotes") or []
        if isinstance(quotes, str):
            quotes = [quotes]
        quotes = [str(x).strip() for x in quotes if str(x).strip()]
        kc = q.get("key_concepts") or []
        if isinstance(kc, str):
            kc = [kc]
        kc = [str(x).strip() for x in kc if str(x).strip()]
        gf = q.get("guideline_facts") or []
        if isinstance(gf, str):
            gf = [gf]
        gf = [str(x).strip() for x in gf if str(x).strip()]
        us = q.get("umls_support") or []
        if isinstance(us, str):
            us = [us]
        us = [str(x).strip() for x in us if str(x).strip()]
        if len(question) < 12 or not gold_answer or len(points) < 3:
            continue
        if len(gf) < 2:
            continue
        if FORBIDDEN_RE.search(question) or FORBIDDEN_RE.search(gold_answer) or any(FORBIDDEN_RE.search(x) for x in points):
            continue
        ok_quotes = [x for x in quotes if norm(x) and norm(x) in raw_norm]
        if len(ok_quotes) < 2:
            for x in kc:
                if norm(x) and norm(x) in raw_norm and x not in ok_quotes:
                    ok_quotes.append(x)
            if len(ok_quotes) < 2:
                continue
        good.append({
            "type": qtype,
            "question": question,
            "gold_answer": gold_answer,
            "gold_points": points[:6],
            "patient_evidence_quotes": ok_quotes[:6],
            "key_concepts": kc[:6],
            "guideline_facts": gf[:5],
            "umls_support": us[:3],
        })
    # 按类型配额筛选
    selected = []
    counts = {"patient_guideline": 0, "bridge": 0}
    for q in good:
        if counts[q["type"]] < expected.get(q["type"], 0):
            counts[q["type"]] += 1
            selected.append(q)
    return selected


def build_prompt(pid: str, raw: str, n_by_type: dict[str, int], exclude_questions=None):
    ex = ""
    if exclude_questions:
        ex = "\n已有题目（不要重复这些主题）：\n" + "\n".join(f"- {x}" for x in exclude_questions) + "\n"
    total = sum(n_by_type.values())
    type_desc = []
    if n_by_type.get("patient_guideline"):
        type_desc.append(f"{n_by_type['patient_guideline']} 道 patient_guideline 型")
    if n_by_type.get("bridge"):
        type_desc.append(f"{n_by_type['bridge']} 道 bridge 型")
    return f"""你是 CKM（心血管-肾脏-代谢）临床研究出题员。下面是一份患者病历原文。
请严格只根据病历原文生成 {total} 道临床问题，题型分布：{', '.join(type_desc)}。

核心要求：
1. 问题必须从病历里的具体患者事实出发（数值、症状、诊断、药物、检查、医疗措施），不能编造病历外事实。
2. 禁止要求回答 UMLS 概念名、CUI 或概念定义；问题、gold_answer、gold_points 中不要出现 “CUI” 或 “UMLS” 字眼。
3. patient_guideline 型：从患者某个指标/诊断/风险出发，问如何按指南判断分级/分类、控制目标是什么、应采取哪些措施或监测。
4. bridge 型：医生已经采取了某个措施（用药、检查、治疗、随访），问其依据是什么/为什么这样做；答案应需要患者适应证或危险因素 + 指南推荐/阈值/获益，不能只靠病历里一句话直接抄完。必要时可由 UMLS 提供概念桥（如达格列净→SGLT2抑制剂、某缩写→标准概念），但问题本身不问 CUI。
5. 每道题必须是多要点临床问题，gold_points 3-5 条，覆盖患者事实、指南标准/推荐、措施/监测。
6. patient_evidence_quotes 必须是病历原文中逐字出现的短引文（2-5 条，每条 <=80 字），用于校验患者层证据。
7. guideline_facts 写 2-4 个指南层需要出现的关键词/阈值/推荐术语（no CUI）。
8. umls_support 可选，0-2 个可能的第三层概念桥术语（如药物类别/标准概念名），没有就空数组；不要写 CUI。
9. 只输出 JSON 数组，不要输出其它文字。每个对象字段：
   type, question, gold_answer, gold_points, patient_evidence_quotes, key_concepts, guideline_facts, umls_support
{ex}
病历原文：
{raw}
"""


async def gen_patient(client, sem, pid, raw, n_by_type, exclude_questions=None):
    prompt = build_prompt(pid, raw, n_by_type, exclude_questions)
    raw_norm = norm(raw)
    last_err = None
    for attempt in range(3):
        async with sem:
            try:
                r = await client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=3200,
                    temperature=0 if attempt == 0 else 0.25,
                    timeout=600,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                txt = r.choices[0].message.content or ""
            except Exception as e:
                last_err = e
                print(f"[retry] {pid} attempt {attempt+1} request error: {e}", flush=True)
                await asyncio.sleep(3)
                continue
        try:
            arr = parse_array(txt)
            good = validate_questions(arr, raw_norm, n_by_type)
        except Exception as e:
            last_err = e
            good = []
        total_expected = sum(n_by_type.values())
        if len(good) == total_expected:
            for i, q in enumerate(good, 1):
                q["patient_id"] = pid
                q["id"] = f"{pid}_N{i}"
                q["source"] = "generated_v2"
            return good
        last_err = f"valid {len(good)}/{total_expected} (raw {len(arr) if 'arr' in dir() else '?'})"
        print(f"[retry] {pid} attempt {attempt+1}: {last_err}", flush=True)
        await asyncio.sleep(2)
    print(f"[fail] {pid}: {last_err}", flush=True)
    return []


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="", help="Output JSON path (default includes dataset identity)")
    ap.add_argument("--patients", default="", help="Comma-separated patient IDs; empty uses all txt files")
    ap.add_argument("--patient-guideline-per-patient", type=int, default=2)
    ap.add_argument("--bridge-per-patient", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    add_dataset_args(ap)
    args = ap.parse_args()

    if args.out:
        out_path = Path(args.out)
    else:
        out_path = PROCESSED / f"three_layer_questions_{dataset_slug(args)}.json"
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    # 确保 approved 样例存在
    if "patient001" not in results or not results["patient001"]:
        results["patient001"] = [dict(q) for q in APPROVED_P1]
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

    client = AsyncOpenAI(api_key="no-need", base_url=LLM_BASE_URL, timeout=600)
    sem = asyncio.Semaphore(args.workers)
    pids = [x.strip() for x in args.patients.split(",") if x.strip()]
    if not pids:
        pids = sorted(p.stem for p in PAT_DIR.glob("*.txt"))

    async def work(pid):
        if pid in results and len(results[pid]) >= 4:
            print(f"[skip] {pid} has {len(results[pid])}", flush=True)
            return
        raw = (PAT_DIR / f"{pid}.txt").read_text(encoding="utf-8")
        if pid == "patient001":
            n_by_type = {"patient_guideline": 1, "bridge": 1}
            existing = [q["question"] for q in APPROVED_P1]
        else:
            n_by_type = {"patient_guideline": args.patient_guideline_per_patient,
                         "bridge": args.bridge_per_patient}
            existing = None
        t0 = time.time()
        good = await gen_patient(client, sem, pid, raw, n_by_type, existing)
        if not good:
            return
        if pid == "patient001":
            base = [dict(q) for q in APPROVED_P1]
            for i, q in enumerate(good, len(base) + 1):
                q["id"] = f"{pid}_N{i}"
            results[pid] = base + good
        else:
            results[pid] = good
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[done] {pid}: {len(results[pid])} questions in {time.time()-t0:.1f}s", flush=True)

    await asyncio.gather(*[work(pid) for pid in pids])
    # 确保所有类型计数/数量打印
    print("SUMMARY", {k: len(v) for k, v in results.items()}, flush=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
