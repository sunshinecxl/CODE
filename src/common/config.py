"""全局配置与常量。

所有模块统一从这里读取路径、容量、故障与阈值等实验参数，
避免魔法数字散落在各处；修改实验规模只需改这里。
"""
from __future__ import annotations
from pathlib import Path

# ============ 基础路径 ============
CODE_ROOT = Path(__file__).resolve().parents[2]      # /home/admin/cxl/CODE
MODEL_PATH = Path('/home/admin/cxl/DeepSeek-V4.1-Flash')
RAW_TRACE_DIR = Path('/home/admin/cxl/ARRP-1/trace/WildChat-1M')
EVENTS_PATH = RAW_TRACE_DIR / 'wildchat_request_events.jsonl'
PARQUET_DIR = RAW_TRACE_DIR / 'data'
TRACE_DIR = CODE_ROOT / 'trace_ds'                  # DeepSeek 重 tokenize 输出
L2_STORAGE = CODE_ROOT / 'L2_storage'
RESULTS_DIR = CODE_ROOT / 'results'
LOGS_DIR = CODE_ROOT / 'logs'

# ============ DeepSeek V4.1 特殊 token（已与 chat 模板逐 token 对齐验证） ============
TOKEN_BOS = 0                # <｜begin▁of▁sentence｜>
TOKEN_EOS = 1                # <｜end▁of▁sentence｜>
TOKEN_USER_TAG = 128803      # <｜User｜>
TOKEN_ASSISTANT_TAG = 128804 # <｜Assistant｜>
TOKEN_NEWLINE = 128822       # 行首换行（模板在 AssistantTag 后追加）

# ============ 模型并行与 KV 字节估算 ============
MODEL_TP_SIZE = 8                                   # 8 张 H20 做张量并行
# 每 token 每 rank 的 KV 序列化字节数（V4.1 含压缩层，按 528B 估算；
# 正式实验前用真实落盘文件校准）

# ============ KV / L2 桶配置 ============
N_BUCKETS = 200
BUCKET_CAPACITY_BYTES = 20 * 10**9                  # 十进制 20GB
CHUNK_TOKENS = 256                                  # 与 lmcache server --chunk-size 一致
# 固定副本数上限：v3 起「固定副本数-可用性研究」扩展至 k=10
MAX_REPLICAS = 10
# 每 token 的 KV 落盘字节数（全局口径，含全部 TP rank 合计与传输组开销）。
# v2 实测：LMCache 0.5.8 fs adapter 落盘 458,240 B/chunk（256 token），
# 即 1790 B/token（见 results/calibration_full.json bucket_stats）。
BYTES_PER_TOKEN = 1790

# ============ 故障模型：每逻辑小时随机清空 2 个桶（200 桶的 1%） ============
FAIL_BUCKETS_PER_HOUR = 2
FAILURE_SEEDS = [42, 1042, 2042]                   # 六个策略共享的三个种子

# ============ 固定副本数-可用性研究（v3，k=1..10 扫描） ============
FIXED_K_RANGE = tuple(range(1, 11))                  # 固定副本数扫描范围 1..10
# 主扫描使用 10 个固定故障种子（保留原有 3 个，新增 7 个，全部固定可复现）；
# 高 k 下丢失事件稀有，10 种子用于收紧 Poisson 涨落
FIXED_K_SEEDS = (42, 1042, 2042, 3042, 4042, 5042, 6042, 7042, 8042, 9042)
# 消融与敏感性实验沿用原 3 种子
ABLATION_SEEDS = (42, 1042, 2042)
# 故障率敏感性：每小时清桶数（200 桶的 0.5% / 2%）
SENSITIVITY_FAIL_PER_HOUR = (1, 4)
SENSITIVITY_K = (2, 3, 5)

# ============ 策略与阈值 ============
# 顺序即 README 展示与实验执行顺序：先基线，再按用户指定顺序运行预测器
STRATEGIES = ('fixed_2', 'fixed_3', 'lightgbm', 'mlp', 'lpc', 'wa')
FIXED_REPLICAS = {'fixed_2': 2, 'fixed_3': 3}
# 预测概率阈值网格：p>=a 存 3 副本；b<=p<a 存 2 副本；p<b 存 1 副本（要求 b<a）
# v2.1 起细化 0.51~0.69 区间：WA 等预测器的主要概率质量集中在 0.5~0.7，
# 旧网格在该区间无候选点，会把 WA 逼成全 3 副本（退化为 fixed_3）。
THRESHOLD_GRID = sorted(set(
    [0.0, 0.001, 0.002, 0.005]
    + [x / 100 for x in range(1, 70)]
    + [0.7, 0.9, 1.0]
))

# 阈值选择的可用性约束（期望可用性下限，与实验优秀线一致）；
# 估计口径见 src/predictors/thresholds.py（正样本粒度、单次故障事件解析近似）
SLA_TARGET = 0.999

# ============ 数据切分（按会话根请求时间 5:2:3；train 尾部 5% 作 calibration） ============
SPLIT_RATIOS = {'train': 0.5, 'validation': 0.2, 'test': 0.3}
CALIBRATION_FRACTION = 0.05

# ============ 预测目标 ============
PREDICTION_HORIZON_SECONDS = 3600                   # 未来 1 小时内同会话是否有下一轮

# ============ 回放实验参数 ============
MAX_CONTEXT_TOKENS = 131072          # 单请求上下文上限（超限会话从超限轮起跳过）
# 以下两个 TTFT 解析模型参数为策略间对比所用；正式报告前需用真实 vLLM
# prefill 吞吐与 LMCache L2 读延迟校准（冒烟阶段实测替换）。
# v2 实测（vLLM 0.33.0 + LMCache 0.5.8，full 校准 300 会话/1431 轮，R²=0.741）：
PREFILL_TOKENS_PER_SECOND = 28209.344889819527
LOAD_SECONDS_PER_CHUNK = 0.0023092954765146305
# TTFT 每请求固定开销（调度/RPC/LMCache lookup 地板延迟），full 实测拟合值
TTFT_INTERCEPT_SECONDS = 0.059804588314595536

# ============ 生成参数（等长复现 trace 的 assistant 正文长度） ============
SAMPLING_TEMPERATURE = 1.0
SAMPLING_TOP_P = 0.95

# ============ 服务端口 ============
LMCACHE_PORT = 5555
VLLM_PORT = 8000
# LMCache HTTP 管理端口：提供 /cache/clear（清 L1）等诊断端点
LMCACHE_HTTP_PORT = 8080

# ============ TTFT 校准（真实 vLLM + LMCache 服务） ============
# 校准专用 L2 桶：LMCache 的 fs adapter 直接读写该真实目录
CALIBRATION_BUCKET = L2_STORAGE / 'bucket-00000'
# 两个校准档位：smoke 先打通全链路，full 作为最终校准值
CALIBRATION_PROFILES = {'smoke': 50, 'full': 300}
CALIBRATION_SAMPLING_SEED = 42
# 校准阶段限制生成长度，避免长 decode 淹没 TTFT 测量
CALIBRATION_MAX_OUTPUT_TOKENS = 256
# 服务启动/健康检查超时（模型 476GB，加载需 20~40 分钟）
CALIBRATION_SERVICE_TIMEOUT_SECONDS = 3600
CALIBRATION_SAMPLE_MAX_CONTEXT_TOKENS = 32768
