# SLIME 项目最近3个月更新总结

> 统计时间范围：2025年11月26日 — 2026年2月25日
> 提交数量：约 428 个 commits
> 项目简介：SLIME 是一个基于 Megatron + SGLang 的分布式大模型 RL 后训练框架

---

## 版本发布时间线

| 版本 | 发布日期 | 主要变化 |
|---|---|---|
| v0.2.0 | 2025-11-28 | 首个 0.2.x 正式版，支持真在线策略训练 |
| v0.2.0.post1 | 2025-12-01 | 补丁修复 |
| v0.2.1 | 2025-12-12 | Actor 初始化 bug 修复，FSDP 改进 |
| v0.2.2 | 2026-01-18 | sglang 回归修复，KL loss mask 修正 |
| SGLang v0.5.9 | 2026-02-25 | Docker 基础镜像升级 |

---

## 一、训练算法与强化学习

### 1.1 新算法支持
- **DeepSeek v3.2 离线策略序列掩码**（Off-Policy Sequence Masking）：实现 DeepSeek v3.2 提出的 DAPO 相关机制，对 off-policy 样本在序列维度进行掩码 (#999)
- **无偏 KL 估计**（Unbiased KL Estimation）：引入 DeepSeek-V3.2 的无偏 KL 估计方法，替换原来的近似 KL (#1004)
- **重要性采样掩码**（Masked Importance Sampling, MIS）：FSDP 后端支持掩码重要性采样 (#1122)
- **On-Policy 蒸馏**（On-Policy Distillation, OPD）：支持 Megatron 后端的在线策略蒸馏训练，并迁移至 `slime/rollout` 目录 (#1538, #1610)
- **PPO 算法文档**：新增 PPO 算法文档，并修复 PPO utils 中的 bug (#1448, #1396)
- **REINFORCE++ KL loss mask 修正**：修复 REINFORCE++ 返回值计算中 KL 损失的 loss mask 应用错误 (#1372)

### 1.2 INT4 量化训练（全三阶段完成）
- Part1：基础 INT4 量化训练框架 (#1362)
- Part2：完善量化训练流程 (#1172)
- Part3：INT4 RL 训练集成 (#1368)
- **非对称 INT4 QAT** 支持 (#1472)
- **无校准数据集的 INT4 量化转换**脚本 (#1489)

### 1.3 损失函数与训练细节
- **Per-token loss scaling** 修复与端到端 CI 验证 (#990)
- **Recompute loss function** 选项（默认关闭）以节省内存 (#1083)
- **Loss mask** 修复：修复 partial rollout 中 off-policy 掩码的 loss mask (#1445)

---

## 二、多模态（VLM）支持扩展

### 2.1 Megatron 后端 VLM
- **Qwen2.5-VL 系列 Megatron 支持**（3/N 全部合入）：包括多模态处理、Megatron-Bridge 下 VLM rotary embedding 修复 (#1210, #1123, #1165)
- **VLM 多轮对话训练**（Megatron + FSDP）(#1387)
- **VLM Checkpoint 转换**：支持 VLM 模型权重的 HF ↔ torch_dist 格式转换 (#1475, #1491)

### 2.2 FSDP 后端 VLM
- **FSDP VLM 训练支持**（从 WIP 到正式合入）(#501)
- **VLM True On-Policy 训练**（FSDP 后端）(#1056)
- **混合文本-多模态数据集处理 bug 修复** (#1559, #1535, #1516)

### 2.3 新模型支持
- **Qwen3 VL MoE 支持** (#1171)
- **Qwen3 MoE 后端 Kernel** (#1071)
- **GLM4.7 Flash** 支持及示例脚本 (#1460, #1467)
- **GLM5** 支持 (#1599)
- **Qwen3-Coder-30B-A3B-Instruct** 示例脚本 (#1213)
- **Qwen3-next MTP 支持** (#1503)

---

## 三、Rollout 架构重构

### 3.1 大规模重构（2026年2月）
- **提取 RolloutServerGroup**：将 RolloutServer 的引擎状态管理和操作代理给 RolloutServerGroup (#1605, #1606)
- **EngineGroup 非阻塞化**：使 EngineGroup 操作非阻塞，在 RolloutServer 层批量 ray.get (#1613)
- **PD 解耦重构**：将 Prefill-Decode 解耦分拆为独立的 EngineGroups (#1609)
- **两阶段参数解析**：将 sglang 参数与 megatron 参数分离，实现两阶段解析 (#1600)
- **ReloadableProcessGroup 优化**：跳过非通信查询函数的内存检查 (#1625)

### 3.2 PD 解耦（Prefill-Decode Disaggregation）
- **PD 解耦正式支持**：初始实现合入 (#1080)
- **相同配置 P/D 支持** (#1046)
- **内存泄漏修复** (#1525)
- **NSA + HiCache 集成修复** (#1494, #1549, #1566)
- **PD 端口错误修复** (#1175)

### 3.3 Rollout 功能增强
- **一致性哈希路由策略**（Consistent Hashing Routing）：为 rollout 添加一致性哈希负载均衡 (#1588)
- **路由回放**（Rollout Routing Replay）：支持路由专家回放，修复 padding 和截断 bug (#941, #1045, #1052)
- **DataSource 抽象**：新增 `DataSource` 抽象层和 `--data-source-path` 选项 (#912, #1518)
- **自定义样本过滤**：支持 `--rollout-sample-filter-path` 自定义过滤逻辑 (#961)

---

## 四、FSDP 后端改进

### 4.1 True On-Policy 训练
- **FSDP2 True On-Policy 训练**：从 WIP 到正式合入，支持真在线策略 (#934, #1001)
- **FSDP 不依赖 rollout logp 的训练** (#945)

### 4.2 内存与性能优化
- **Rank-0 广播优化模型加载**：优化 FSDP2 模型加载，通过 rank-0 广播减少内存压力 (#915)
- **支持 Qwen3-30B-A3B FSDP 运行** (#1010)
- **LR Scheduler 支持** (#1040)
- **去除 TIS（Tensor Inference Server）依赖**：简化 FSDP 依赖关系 (#1444, #1443)

### 4.3 Checkpoint
- **异步保存 + 训练末尾额外保存** (#1143)
- **AMD GPU 支持 HF→Mcore checkpoint 转换** (#279)
- **FSDP checkpoint 转换工具完善** (#1100, 多个 PR)

---

## 五、Megatron-Bridge 增强

- **Megatron-Bridge 正式支持 VLM**：Qwen2.5-VL 系列权重同步、转换 (#1573, #1624)
- **量化格式处理**：weight sync 中处理量化格式兼容性 (#1624)
- **Megatron Checkpoint Resume 修复** (#1577)
- **Pipeline Parallelism 参数透传修复** (#1486)
- **MLA 权重更新逻辑抽取** (#960)
- **DeepSeek v3.2 MTP 层转换支持** (#1169)

---

## 六、工程基础设施

### 6.1 CI/CD 完善
- **True On-Policy CI** 测试 (#938)
- **权重版本更新 CI** (#1120)
- **Checkpoint 加载/保存 CI** (#1104)
- **R3（Replay Reward）CI** (#1407)
- **容错 CI** (#1222)
- **所有密集并行配置梯度 Norm 一致性 CI** (#1000)
- **GitHub Actions 升级**（兼容 Node 24）(#1590)
- **Issue Templates 新增** (#1602)

### 6.2 代码质量
- **Ruff 全量代码 Lint**（4 个 PR 分步完成）(#991-994)
- **代码清理**：去除 `iter_utils.py`、`metric checker`、冗余示例脚本等 (#1437, #1603)
- **统一 Megatron & FSDP 训练后端**：通用 utils 重构 (#1373)

### 6.3 安全修复
- **SymPy 解析器沙箱限制**：防止任意代码执行漏洞 (#1587)
- **SafeUnpickler 白名单**：允许 slime 模块通过 (#1409)

### 6.4 依赖与 Docker
- **GB200 Docker 镜像支持** (#946)
- **SGLang 基础镜像迁移**（从 lmsysorg → slimerl/sglang）(#1447)
- **FLA 升级至 0.4.1** (#1452)
- **SGLang 版本升级**：v0.5.5 → v0.5.6 → v0.5.7 → v0.5.9
- **NSATokenToKVPool Offload 支持** (#1429)

---

## 七、开发者体验与文档

- **Developer Guide** 新增 CI 章节（中英文）(#1612)
- **FSDP 使用文档**（中英文完整）(#1092)
- **PD 解耦文档** (#1434)
- **SGLang Router 文档** (#1499)
- **R2/R3 算法文档** (#1382)
- **PPO 文档** (#1448)
- **低精度训练示例整合入主文档** (#1432)
- **AMD GPU 支持说明**

---

## 八、agentic RL 与工具使用

- **Strands-Agents 集成**：支持 agentic RL 示例 (#976, #1359)
- **TITO（Tool-Integrated Thinking Optimization）支持** (#1359)
- **Retool 示例修复**：修复工具调用次数上限处理逻辑 (#1427)
- **Search-R1 示例修复** (#1182)
- **自定义工具键名支持**（`--tool-keys`）(#1352)

---

## 总结

过去三个月，SLIME 项目的核心发展方向可归纳为：

1. **VLM 多模态能力全面铺开**：从 Megatron 到 FSDP 后端均实现了 VLM 的 true on-policy 训练支持
2. **Rollout 架构大规模重构**：PD 解耦、EngineGroup 非阻塞化、一致性哈希路由，向生产级可靠性迈进
3. **低精度训练生态完善**：INT4 QAT 三阶段完成，FP8 Rollout + FP8 训练工具链成熟
4. **算法层追齐 DeepSeek 前沿**：无偏 KL、off-policy 掩码、OPD 蒸馏等 DeepSeek v3.2 特性快速集成
5. **工程质量大幅提升**：Ruff 全量 Lint、多条 CI 流水线建立、安全漏洞修复
