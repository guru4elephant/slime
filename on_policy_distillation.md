# On-Policy Distillation (OPD) 快速上手

## 什么是 On-Policy Distillation

On-Policy Distillation（OPD）是一种让小模型（student）从大模型（teacher）学习的训练方法。其核心思想是：在 student 模型自己生成的 rollout 数据上，额外施加一个 KL 散度惩罚，使 student 的 token 级别概率分布向 teacher 靠拢。

**OPD 与 advantage estimator 正交**，它不是独立的 advantage estimator，而是叠加在 GRPO、PPO、REINFORCE++ 等任意 estimator 之上的 KL 惩罚项：

```
Â_t = A_t - λ_opd · KL(P_teacher || P_student)_t
```

其中 `λ_opd` 由 `--opd-kl-coef` 控制（默认 1.0），KL 散度为 token 级别的 reverse KL：`log_student - log_teacher`。

## 两种 Teacher 模式

| 模式 | Teacher 位置 | 适用场景 |
|------|-------------|---------|
| `sglang` | 外部 SGLang 服务器 | Teacher 架构与 student 不同，或显存不够同时加载 |
| `megatron` | 加载进 Megatron 训练进程 | Teacher 与 student/ref 模型架构相同 |

---

## 快速开始：SGLang Teacher 模式

这是最常用的场景：用大模型（如 Qwen3-32B）作为 teacher，训练小模型（如 Qwen3-8B）。

### Step 1：下载模型和数据

```bash
# Teacher 模型（大模型）
hf download Qwen/Qwen3-32B --local-dir /root/Qwen3-32B

# Student 模型（待训练的小模型）
hf download Qwen/Qwen3-8B --local-dir /root/Qwen3-8B

# 训练数据
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/dapo-math-17k
```

### Step 2：转换 Student 模型格式

Slime 的 actor 训练使用 Megatron 格式，需要将 HuggingFace checkpoint 转换：

```bash
cd /root/slime
source scripts/models/qwen3-8B.sh  # 加载模型结构参数到 MODEL_ARGS

PYTHONPATH=/root/Megatron-LM python tools/convert_hf_to_torch_dist.py \
    ${MODEL_ARGS[@]} \
    --hf-checkpoint /root/Qwen3-8B \
    --save /root/Qwen3-8B_torch_dist
```

> Teacher 模型（Qwen3-32B）在 SGLang 模式下**不需要**转换格式，直接以 HF 格式加载到 SGLang 服务器。

### Step 3：直接运行示例脚本

```bash
bash examples/on_policy_distillation/run-qwen3-8B-opd.sh
```

### 脚本内部做了什么

1. **启动 Teacher SGLang 服务器**（后台运行）：
   ```bash
   CUDA_VISIBLE_DEVICES=7 python3 -m sglang.launch_server \
       --model-path /root/Qwen3-32B \
       --host 0.0.0.0 \
       --port 13141 \
       --tp 1 \
       --chunked-prefill-size 4096 \
       --mem-fraction-static 0.6
   ```

2. **等待服务器就绪**，轮询 `/health_generate` 接口。

3. **启动 Ray 并提交训练任务**：
   ```bash
   ray start --head --node-ip-address 127.0.0.1 --num-gpus 8

   ray job submit --address="http://127.0.0.1:8265" \
       -- python3 train.py \
       --actor-num-nodes 1 \
       --actor-num-gpus-per-node 2 \   # Actor 使用 2 张 GPU
       --rollout-num-gpus 4 \          # Rollout 使用 4 张 GPU
       # ... 其余参数
   ```

4. **训练结束后清理进程**（sglang、ray、python）。

### 关键参数说明（SGLang 模式）

```bash
# OPD 相关
--use-opd                          # 开启 OPD（必须）
--opd-type sglang                  # 使用 SGLang teacher 模式
--opd-kl-coef 1.0                  # KL 惩罚系数，越大越强制向 teacher 靠拢

# 指向 Teacher 服务器
--rm-url http://127.0.0.1:13141/generate
--custom-rm-path slime.rollout.on_policy_distillation.reward_func
--custom-reward-post-process-path slime.rollout.on_policy_distillation.post_process_rewards

# Checkpoint 路径
--hf-checkpoint /root/Qwen3-8B         # Student HF 格式（用于 tokenizer）
--ref-load /root/Qwen3-8B_torch_dist   # Reference model，Megatron 格式
--load /root/Qwen3-8B_slime/           # 训练断点续训路径
--save /root/Qwen3-8B_slime/           # 保存路径
```

---

## 快速开始：Megatron Teacher 模式

当 teacher 与 student 架构相同时，可以直接将 teacher 加载进训练进程，无需额外启动服务器。

### Step 1：准备 Student 和 Teacher checkpoint

```bash
cd /root/slime

# Student 转换（同上）
source scripts/models/qwen3-8B.sh
PYTHONPATH=/root/Megatron-LM python tools/convert_hf_to_torch_dist.py \
    ${MODEL_ARGS[@]} \
    --hf-checkpoint /root/Qwen3-8B \
    --save /root/Qwen3-8B_torch_dist

# Teacher 转换（需使用 teacher 模型对应的 MODEL_ARGS）
# 如果 teacher 也是 Qwen3-8B（自蒸馏示例）：
PYTHONPATH=/root/Megatron-LM python tools/convert_hf_to_torch_dist.py \
    ${MODEL_ARGS[@]} \
    --hf-checkpoint /root/YourTeacherModel \
    --save /root/YourTeacherModel_torch_dist
```

### Step 2：修改脚本中的 Teacher 路径

编辑 `examples/on_policy_distillation/run-qwen3-8B-opd-megatron.sh`，找到以下部分并修改：

```bash
GRPO_ARGS=(
   --advantage-estimator grpo
   --use-opd
   --opd-type megatron
   --opd-kl-coef 1.0
   --opd-teacher-load /root/YourTeacherModel_torch_dist  # 改为你的 teacher 路径
   ...
)
```

### Step 3：运行

```bash
bash examples/on_policy_distillation/run-qwen3-8B-opd-megatron.sh
```

### Megatron 模式注意事项

- Teacher **必须**与 policy/ref 模型架构相同
- Teacher checkpoint **必须**是 Megatron 格式（`torch_dist` 或 `torch`）
- Teacher 会占用额外显存，需要确保 GPU 内存足够同时容纳 policy + ref + teacher 三个模型
- 不需要设置 `--rm-url` 和 `--custom-rm-path`

---

## 参数速查表

| 参数 | 必填 | 描述 | 示例值 |
|------|------|------|--------|
| `--use-opd` | 是 | 开启 OPD | 无值（flag） |
| `--opd-type` | 是 | Teacher 模式 | `sglang` 或 `megatron` |
| `--opd-kl-coef` | 否 | KL 惩罚强度（默认 1.0） | `1.0` |
| `--opd-teacher-load` | megatron 模式必填 | Teacher checkpoint 路径 | `/root/Teacher_torch_dist` |
| `--opd-teacher-ckpt-step` | 否 | 指定 teacher 的 checkpoint step | `1000` |
| `--rm-url` | sglang 模式必填 | Teacher 服务器地址 | `http://127.0.0.1:13141/generate` |
| `--custom-rm-path` | sglang 模式必填 | reward_func 路径 | `slime.rollout.on_policy_distillation.reward_func` |
| `--custom-reward-post-process-path` | sglang 模式必填 | 后处理函数路径 | `slime.rollout.on_policy_distillation.post_process_rewards` |

---

## 常见错误和解决方法

**1. `--use-opd` without `--opd-type`**
```
ValueError: --opd-type must be specified when --use-opd is set
```
解决：添加 `--opd-type sglang` 或 `--opd-type megatron`。

**2. `--opd-type megatron` without `--opd-teacher-load`**
```
ValueError: --opd-teacher-load is required for megatron mode
```
解决：添加 `--opd-teacher-load /path/to/teacher_torch_dist`。

**3. `--opd-type sglang` with `--opd-teacher-load` 同时设置**
```
ValueError: --opd-teacher-load must not be set when using sglang mode
```
解决：sglang 模式下 teacher 通过 `--rm-url` 指定，移除 `--opd-teacher-load`。

**4. Teacher 服务器未就绪就开始训练**

脚本已有轮询等待逻辑，但如果网络不稳定，可适当增大 `sleep` 时间或检查 `$LOG_FILE` 中的 sglang 日志。

**5. Teacher checkpoint 格式错误（megatron 模式）**

Teacher 必须是通过 `tools/convert_hf_to_torch_dist.py` 转换的 Megatron 格式，不能直接用 HF checkpoint。

---

## 实验结果参考

以 Qwen3-8B-Base 在部分 [OpenThoughts3-1.2M](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M) 数据上 SFT，用 Qwen3-32B 作为 teacher 做 OPD，在 Math500 上评估：

| 配置 | Pass@1 |
|------|--------|
| Qwen3-8B-Base + SFT | 76% |
| Qwen3-8B-Base + SFT + OPD | **94%** |

---

## 核心实现文件

| 文件 | 作用 |
|------|------|
| `slime/rollout/on_policy_distillation.py` | SGLang 模式的 `reward_func` 和 `post_process_rewards` |
| `slime/backends/megatron_utils/loss.py` | `apply_opd_kl_to_advantages()` 将 KL 惩罚叠加到 advantage |
| `slime/backends/megatron_utils/actor.py` | Teacher checkpoint 加载与 forward pass |
| `slime/utils/arguments.py` | OPD 相关参数定义和合法性校验 |
| `examples/on_policy_distillation/run-qwen3-8B-opd.sh` | SGLang 模式完整示例脚本 |
| `examples/on_policy_distillation/run-qwen3-8B-opd-megatron.sh` | Megatron 模式完整示例脚本 |

---

## 参考资料

1. [On-Policy Distillation Blog Post](https://thinkingmachines.ai/blog/on-policy-distillation/)
2. [GKD: Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649)
3. [DistiLLM: Token-Level KL Distillation](https://arxiv.org/abs/2306.08543)
