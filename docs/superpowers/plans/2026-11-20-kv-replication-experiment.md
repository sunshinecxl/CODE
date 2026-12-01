# KV Cache 多副本可用性实验系统实现计划

## 目标
在 `/home/admin/cxl/CODE/` 构建并运行一套基于 vLLM + LMCache 的 DeepSeek-V4.1-Flash 推理实验系统，使用 WildChat-1M 逐轮请求回放，比较固定 2 副本、固定 3 副本、LightGBM、MLP、WA、LPC 六种策略下的存储、命中、TTFT 与可用性。

## 总体架构
- `src/trace/`：DeepSeek tokenizer 重算 WildChat-1M，输出逐轮 token 序列与会话结构。
- `src/predictors/`：四种预测器的训练、验证、阈值选择与统一推理接口。
- `src/storage/`：200 个 20GB L2 桶、容量记账、每 chunk 贪心 top-k 副本放置、故障模拟。
- `src/runtime/`：vLLM 与 LMCache MP 服务启动、请求发送、KV 生命周期控制。
- `src/experiments/`：按策略串行回放、指标统计、断点续跑。
- `README.md`：项目结构、实验方法、真实结果表。

## 执行顺序
1. 初始化项目骨架与公共配置。
2. 实现 DeepSeek trace 重 tokenize。
3. 实现 200 桶存储模拟与贪心副本放置。
4. 实现预测器训练与阈值选择。
5. 实现 vLLM/LMCache 服务控制与请求客户端。
6. 实现实验 runner 与指标统计。
7. 冒烟验收。
8. 依次运行 fixed_2、fixed_3、lightgbm、mlp、lpc、wa。
9. 每个实验完成后立即把真实结果写入 README。

## 验收标准
- 所有代码有中文注释，模块边界清晰。
- 每个实验的原始指标 JSON 与 README 表格一致。
- 未运行的实验明确标记“未运行”，绝不伪造数据。
