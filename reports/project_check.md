# 项目自检报告（VLM-Doc-Deploy）

> 自动生成于 `py -3.11 scripts/check_project.py`，以 `reports/*.json` 为权威来源比对文档。

> 结论：**47 通过 / 0 警告 / 0 失败**

| 级别 | 检查项 | 说明 |
|---|---|---|
| ✅ PASS | Python 版本 | 3.11 |
| ✅ PASS | 依赖 torch | 已安装 |
| ✅ PASS | 依赖 transformers | 已安装 |
| ✅ PASS | 依赖 fastapi | 已安装 |
| ✅ PASS | 依赖 bitsandbytes | 已安装 |
| ✅ PASS | CUDA | NVIDIA GeForce RTX 5060 Laptop GPU |
| ✅ PASS | pytest | 全部通过 |
| ✅ PASS | SROIE 图片 | 624 张 |
| ✅ PASS | SROIE 标注 | 624 份 |
| ✅ PASS | XFUND 验证集 | 50 份文档 |
| ✅ PASS | 合成样例图 | 存在 |
| ✅ PASS | 模型配置 | models\models\Qwen--Qwen2.5-VL-3B-Instruct\snapshots\master |
| ✅ PASS | 模型权重 | 2 个分片 / 7.0 GB |
| ✅ PASS | 报告 eval_bnb4_2M.json | 可解析 |
| ✅ PASS | 报告 eval_bf16_2M.json | 可解析 |
| ✅ PASS | 报告 quant_summary.md | 存在 |
| ✅ PASS | 报告 accuracy_positioning.md | 存在 |
| ✅ PASS | 报告 error_analysis_bnb4.md | 存在 |
| ✅ PASS | 报告 xfund_generalization.md | 存在 |
| ✅ PASS | 报告 visual_tokens_kv.md | 存在 |
| ✅ PASS | 报告 w2_quant_stage1.md | 存在 |
| ✅ PASS | 报告 w2_quant_stage2.md | 存在 |
| ✅ PASS | 报告 w3_batching.md | 存在 |
| ✅ PASS | 报告 w3_kvquant.md | 存在 |
| ✅ PASS | 报告 w3_prefix_cache.md | 存在 |
| ✅ PASS | 报告 w4_serving.md | 存在 |
| ✅ PASS | 报告 demo_api_extract.png | 存在 |
| ✅ PASS | bf16 exact=0.8451 | 与 quant_summary.md 一致 |
| ✅ PASS | bf16 norm=0.9501 | 与 quant_summary.md 一致 |
| ✅ PASS | bnb4 exact=0.8304 | 与 quant_summary.md 一致 |
| ✅ PASS | bnb4 norm=0.9330 | 与 quant_summary.md 一致 |
| ✅ PASS | bf16 延迟均值=19.57 | 与 quant_summary.md 一致 |
| ✅ PASS | bf16 延迟中位=17.09 | 与 quant_summary.md 一致 |
| ✅ PASS | bf16 峰值显存=7799 | 与 quant_summary.md 一致 |
| ✅ PASS | bnb4 延迟均值=7.09 | 与 quant_summary.md 一致 |
| ✅ PASS | bnb4 延迟中位=6.01 | 与 quant_summary.md 一致 |
| ✅ PASS | bnb4 峰值显存=3710 | 与 quant_summary.md 一致 |
| ✅ PASS | 中位加速比=2.84× | 与 quant_summary.md 一致 |
| ✅ PASS | 均值加速比=2.76× | 与 quant_summary.md 一致 |
| ✅ PASS | README bf16 exact | 0.8451 |
| ✅ PASS | README bf16 norm | 0.9501 |
| ✅ PASS | README bnb4 exact | 0.8304 |
| ✅ PASS | README bnb4 norm | 0.9330 |
| ✅ PASS | README 中位加速比 | ×2.84 |
| ✅ PASS | README 均值加速比 | ×2.76 |
| ✅ PASS | 文档卫生 | 无个人元叙述 / 本地绝对路径 / 明文密钥 |
| ✅ PASS | .env | 不存在（交付包只带 .env.example） |

---

**结论：全部通过，可放心演示。**
