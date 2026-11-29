"""项目自检脚本：演示前体检，保证项目处于一致、可辩护状态。

================================================================================
【这个文件做什么】
    一键检查整个项目「是否健康、是否自洽」，输出分级报告（✅ PASS / ⚠️ WARN /
    ❌ FAIL）到控制台 + `reports/project_check.md`。演示前跑一遍，能提前发现
    「文档写了一个数字、产物是另一个数字」「数据/权重缺失」「文档里混入本地
    路径或个人元叙述」这类问题，避免现场被问倒。

【设计原则】
    1. 只读：不改任何源文件/数据/权重，只写一份体检报告；
    2. 不 import src：只用标准库，避免两个项目共用顶层 `src` 包时互相串台；
    3. 以产物为准：文档里的关键数字必须能在 reports/*.json 中找到出处；
    4. 有 FAIL 时以非零码退出，可接入 CI。

【检查维度】
    1. 环境      —— Python / torch / CUDA / 关键依赖
    2. 测试      —— pytest 是否全绿（可用 --skip-pytest 跳过）
    3. 数据      —— SROIE 624 张图 + 624 份标注、XFUND、样例图
    4. 权重      —— Qwen2.5-VL-3B 本地快照完整
    5. 产物      —— reports 必需文件存在且 json 可解析
    6. 文档一致性 —— 量化结论与 eval_*.json 对得上
    7. 卫生      —— 文档无本地绝对路径 / 密钥 / 个人元叙述

用法::

    py -3.11 scripts/check_project.py                # 完整体检
    py -3.11 scripts/check_project.py --skip-pytest  # 跳过单测，更快
    py -3.11 scripts/check_project.py --json         # 额外输出 project_check.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"

REQUIRED_REPORTS = [
    "eval_bnb4_2M.json",
    "eval_bf16_2M.json",
    "quant_summary.md",
    "accuracy_positioning.md",
    "error_analysis_bnb4.md",
    "xfund_generalization.md",
    "visual_tokens_kv.md",
    "w2_quant_stage1.md",
    "w2_quant_stage2.md",
    "w3_batching.md",
    "w3_kvquant.md",
    "w3_prefix_cache.md",
    "w4_serving.md",
    "demo_api_extract.png",
]

BANNED_TERMS = ["复试", "面试", "答辩", "浙大", "软院", "本科背景"]
ABSOLUTE_PATH_PATTERNS = [r"[A-Za-z]:\\Users\\", r"\bG:\\"]


class Result:
    def __init__(self) -> None:
        self.items: list[tuple[str, str, str]] = []  # (level, name, detail)

    def add(self, level: str, name: str, detail: str = "") -> None:
        self.items.append((level, name, detail))

    def ok(self, name: str, detail: str = "") -> None:
        self.add("PASS", name, detail)

    def warn(self, name: str, detail: str = "") -> None:
        self.add("WARN", name, detail)

    def fail(self, name: str, detail: str = "") -> None:
        self.add("FAIL", name, detail)

    def counts(self) -> tuple[int, int, int]:
        c = {"PASS": 0, "WARN": 0, "FAIL": 0}
        for level, _, _ in self.items:
            c[level] += 1
        return c["PASS"], c["WARN"], c["FAIL"]


def check_env(r: Result) -> None:
    print("[1/7] 环境")
    major, minor = sys.version_info[:2]
    if (major, minor) >= (3, 10):
        r.ok("Python 版本", f"{major}.{minor}")
    else:
        r.fail("Python 版本", f"{major}.{minor} < 3.10")

    for mod in ("torch", "transformers", "fastapi", "bitsandbytes"):
        if importlib.util.find_spec(mod) is None:
            r.fail(f"依赖 {mod}", "未安装")
        else:
            r.ok(f"依赖 {mod}", "已安装")

    if importlib.util.find_spec("torch") is None:
        return
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            r.ok("CUDA", torch.cuda.get_device_name(0))
        else:
            r.warn("CUDA", "不可用；演示请走静态讲解兜底")
    except Exception as exc:  # pragma: no cover - 环境相关
        r.fail("torch 导入", str(exc))


def check_tests(r: Result, skip: bool) -> None:
    print("[2/7] 单元测试")
    if skip:
        r.warn("pytest", "已按 --skip-pytest 跳过")
        return
    r_ = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    tail = (r_.stdout + r_.stderr).strip().splitlines()
    summary = tail[-1] if tail else "无输出"
    if r_.returncode == 0:
        matched = re.search(r"(\d+) passed", summary)
        r.ok("pytest", f"{matched.group(1)} passed" if matched else "全部通过")
    else:
        r.fail("pytest", summary)


def check_data(r: Result) -> None:
    print("[3/7] 数据完整性")
    img_dir = PROJECT_ROOT / "data/raw/sroie/img"
    key_dir = PROJECT_ROOT / "data/raw/sroie/key"
    n_img = len(list(img_dir.glob("*.jpg"))) if img_dir.is_dir() else 0
    n_key = len(list(key_dir.glob("*.json"))) if key_dir.is_dir() else 0
    if n_img == 624:
        r.ok("SROIE 图片", f"{n_img} 张")
    elif n_img == 0:
        r.fail("SROIE 图片", "缺失；先跑 py -3.11 -m src.data.download_sroie")
    else:
        r.warn("SROIE 图片", f"{n_img} 张（期望 624）")
    if n_key == 624:
        r.ok("SROIE 标注", f"{n_key} 份")
    else:
        r.warn("SROIE 标注", f"{n_key} 份（期望 624）")

    xfund = PROJECT_ROOT / "data/raw/xfund_zh/zh.val.json"
    if xfund.is_file():
        try:
            with xfund.open(encoding="utf-8") as fh:
                docs = len(json.load(fh).get("documents", []))
            r.ok("XFUND 验证集", f"{docs} 份文档")
        except Exception as exc:
            r.fail("XFUND 验证集", f"解析失败：{exc}")
    else:
        r.warn("XFUND 验证集", "缺失；跨域泛化无法复跑")

    sample = PROJECT_ROOT / "data/raw/sample_ticket.png"
    r.ok("合成样例图", "存在" if sample.is_file() else "缺失（可选，演示前可重新生成）")


def check_models(r: Result) -> None:
    print("[4/7] 权重完整性")
    base = PROJECT_ROOT / "models/models/Qwen--Qwen2.5-VL-3B-Instruct/snapshots"
    snaps = sorted([p for p in base.glob("*") if p.is_dir()]) if base.is_dir() else []
    if not snaps:
        r.fail("模型快照", "缺失；先跑 py -3.11 -m src.utils.model_download --model Qwen/Qwen2.5-VL-3B-Instruct")
        return
    snap = snaps[-1]
    if (snap / "config.json").is_file():
        r.ok("模型配置", str(snap.relative_to(PROJECT_ROOT)))
    else:
        r.fail("模型配置", "config.json 缺失")
    shards = sorted(snap.glob("model-*-of-*.safetensors"))
    total_gb = sum(p.stat().st_size for p in shards) / 1024**3
    if len(shards) == 2 and total_gb > 5:
        r.ok("模型权重", f"{len(shards)} 个分片 / {total_gb:.1f} GB")
    else:
        r.fail("模型权重", f"{len(shards)} 个分片 / {total_gb:.1f} GB")


def check_artifacts(r: Result) -> None:
    print("[5/7] 产物完整性")
    for name in REQUIRED_REPORTS:
        path = REPORTS / name
        if not path.is_file():
            r.fail(f"报告 {name}", "缺失")
            continue
        if path.suffix == ".json":
            try:
                with path.open(encoding="utf-8") as fh:
                    json.load(fh)
                r.ok(f"报告 {name}", "可解析")
            except Exception as exc:
                r.fail(f"报告 {name}", f"解析失败：{exc}")
        else:
            r.ok(f"报告 {name}", "存在")


def check_doc_consistency(r: Result) -> None:
    print("[6/7] 文档-产物一致性")
    try:
        with (REPORTS / "eval_bnb4_2M.json").open(encoding="utf-8") as fh:
            bnb4 = json.load(fh)
        with (REPORTS / "eval_bf16_2M.json").open(encoding="utf-8") as fh:
            bf16 = json.load(fh)
    except Exception as exc:
        r.fail("量化结论", f"无法读取 eval json：{exc}")
        return

    expected = {
        "bf16 exact": f"{bf16['f1_exact']['f1']:.4f}",
        "bf16 norm": f"{bf16['f1_normalized']['f1']:.4f}",
        "bnb4 exact": f"{bnb4['f1_exact']['f1']:.4f}",
        "bnb4 norm": f"{bnb4['f1_normalized']['f1']:.4f}",
        "bf16 延迟均值": f"{bf16['latency_s_mean']:.2f}",
        "bf16 延迟中位": f"{bf16['latency_s_median']:.2f}",
        "bf16 峰值显存": f"{round(bf16['gpu_peak_mb_max'])}",
        "bnb4 延迟均值": f"{bnb4['latency_s_mean']:.2f}",
        "bnb4 延迟中位": f"{bnb4['latency_s_median']:.2f}",
        "bnb4 峰值显存": f"{round(bnb4['gpu_peak_mb_max'])}",
        # 加速比按原始秒数计算（与 plot_quant_pareto.py 同口径），防止用表中舍入值反推出 2.85
        "中位加速比": f"{bf16['latency_s_median'] / bnb4['latency_s_median']:.2f}×",
        "均值加速比": f"{bf16['latency_s_mean'] / bnb4['latency_s_mean']:.2f}×",
    }
    summary = (REPORTS / "quant_summary.md").read_text(encoding="utf-8")
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    for label, value in expected.items():
        if value in summary:
            r.ok(f"{label}={value}", "与 quant_summary.md 一致")
        else:
            r.fail(f"{label}={value}", "quant_summary.md 中找不到")

    for label, key in (
        ("bf16 exact", bf16["f1_exact"]["f1"]),
        ("bf16 norm", bf16["f1_normalized"]["f1"]),
        ("bnb4 exact", bnb4["f1_exact"]["f1"]),
        ("bnb4 norm", bnb4["f1_normalized"]["f1"]),
    ):
        if f"{key:.4f}" in readme:
            r.ok(f"README {label}", f"{key:.4f}")
        else:
            r.warn(f"README {label}", f"{key:.4f} 未在 README 出现")

    for label, value in (("中位加速比", "×2.84"), ("均值加速比", "×2.76")):
        if value in readme:
            r.ok(f"README {label}", value)
        else:
            r.warn(f"README {label}", f"{value} 未在 README 出现")


def check_hygiene(r: Result) -> None:
    print("[7/7] 文档卫生")
    doc_files = [PROJECT_ROOT / "README.md", *sorted((PROJECT_ROOT / "docs").glob("*.md"))]
    leaks: list[str] = []
    for path in doc_files:
        text = path.read_text(encoding="utf-8")
        for term in BANNED_TERMS:
            if term in text:
                leaks.append(f"{path.name}: {term}")
        for lineno, line in enumerate(text.splitlines(), 1):
            if "你的用户名" in line:  # 教程里的合法占位符
                continue
            for pattern in ABSOLUTE_PATH_PATTERNS:
                if re.search(pattern, line):
                    leaks.append(f"{path.name}:{lineno}: 本地绝对路径 {pattern}")
        if re.search(r"sk-[A-Za-z0-9]{16,}", text):
            leaks.append(f"{path.name}: 疑似 API key")
    if leaks:
        r.warn("文档卫生", "；".join(leaks[:6]))
    else:
        r.ok("文档卫生", "无个人元叙述 / 本地绝对路径 / 明文密钥")

    env_file = PROJECT_ROOT / ".env"
    if env_file.is_file():
        r.warn(".env", "存在；确认未被 git 跟踪（只在本地放密钥）")
    else:
        r.ok(".env", "不存在（交付包只带 .env.example）")


def render(r: Result) -> str:
    p, w, f = r.counts()
    lines = [
        "# 项目自检报告（VLM-Doc-Deploy）",
        "",
        "> 自动生成于 `py -3.11 scripts/check_project.py`，以 `reports/*.json` 为权威来源比对文档。",
        "",
        f"> 结论：**{p} 通过 / {w} 警告 / {f} 失败**",
        "",
        "| 级别 | 检查项 | 说明 |",
        "|---|---|---|",
    ]
    icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}
    for level, name, detail in r.items:
        lines.append(f"| {icon[level]} {level} | {name} | {detail} |")
    lines += ["", "---", ""]
    if f:
        lines.append("**结论：存在 FAIL，先修复再演示。**")
    elif w:
        lines.append("**结论：无 FAIL；WARN 项确认后可演示。**")
    else:
        lines.append("**结论：全部通过，可放心演示。**")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="VLM-Doc-Deploy 演示前自检")
    ap.add_argument("--skip-pytest", action="store_true", help="跳过单元测试（更快）")
    ap.add_argument("--json", action="store_true", help="额外输出 reports/project_check.json")
    ap.add_argument("--output", default=str(REPORTS / "project_check.md"), help="报告输出路径")
    args = ap.parse_args()

    import time

    t0 = time.time()
    r = Result()
    check_env(r)
    check_tests(r, args.skip_pytest)
    check_data(r)
    check_models(r)
    check_artifacts(r)
    check_doc_consistency(r)
    check_hygiene(r)

    elapsed = time.time() - t0
    p, w, f = r.counts()
    print("\n" + "=" * 60)
    print(f"结论：{p} 项通过 / {w} 项警告 / {f} 项失败（{elapsed:.1f}s）")
    if f:
        print("[FAIL] 存在失败项，先修复再演示")
    elif w:
        print("[WARN] 无失败项；确认警告项后可演示")
    else:
        print("[OK] 项目健康，可放心演示")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(r), encoding="utf-8")
    print(f"体检报告已写入 {out}")

    if args.json:
        payload = {
            "passed": p,
            "warned": w,
            "failed": f,
            "items": [{"level": lv, "name": n, "detail": d} for lv, n, d in r.items],
        }
        json_path = out.with_suffix(".json")
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON 已写入 {json_path}")

    return 1 if f else 0


if __name__ == "__main__":
    raise SystemExit(main())
