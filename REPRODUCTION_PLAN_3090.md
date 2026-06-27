# AsyncOPD 8卡3090复现计划

> 硬件: 8x NVIDIA RTX 3090 (24GB VRAM each)
> 目标: 完整复现AsyncOPD核心流程，掌握LLM后训练技术

---

## 一、硬件资源评估

### 1.1 3090 vs A100 对比

| 指标 | RTX 3090 | A100 80GB | 影响 |
|------|----------|-----------|------|
| 显存 | 24GB | 80GB | 需要更小模型/更低batch |
| FP16算力 | 35.6 TFLOPS | 312 TFLOPS | 训练速度慢~9x |
| BF16支持 | 模拟 | 原生 | 可能有精度差异 |
| NVLink | 无 | 有 | 通信效率低 |
| 适合场景 | 研究/小规模 | 生产/大规模 | 配置需调整 |

### 1.2 显存需求估算

**模型显存（FP16/BF16）**:
```
Qwen2.5-0.5B:  ~1GB (权重) + ~2GB (优化器) = ~3GB
Qwen2.5-1.5B:  ~3GB + ~6GB = ~9GB
Qwen3-1.7B:    ~3.5GB + ~7GB = ~10.5GB
Qwen2.5-3B:    ~6GB + ~12GB = ~18GB
```

**训练显存额外需求**:
```
Transformer激活: 取决于序列长度和batch_size
LM Head/Log-softmax: 取决于vocab_size和chunk_size
KV Cache (推理): 取决于序列长度和并发数
```

**3090显存预算分配**:
```
Teacher (vLLM推理): ~18GB可用
Rollout (vLLM推理): ~18GB可用
Trainer (FSDP训练): ~20GB可用（需要gradient checkpointing）
```

### 1.3 可行配置矩阵

| 配置 | Student | Teacher | 模式 | 可行性 | 备注 |
|------|---------|---------|------|--------|------|
| 配置A | 0.5B | 1.5B | OPD | ✅ 完全可行 | 推荐起步 |
| 配置B | 0.5B | 0.5B | GRPO | ✅ 完全可行 | 无teacher开销 |
| 配置C | 1.7B | 7B | OPD | ⚠️ 需优化 | 需要量化 |
| 配置D | 1.7B | 30B | OPD | ❌ 不可行 | teacher太大 |
| 配置E | 0.5B | 1.5B | SFT | ✅ 完全可行 | 最简单 |

---

## 二、分阶段复现计划

### Phase 0: 环境搭建与基础验证（Day 1）

**目标**: 确保代码能跑通，理解项目结构

**步骤**:
```bash
# 0.1 创建环境
conda create -n opd python=3.12 -y
conda activate opd

# 0.2 安装依赖
# 注意: 3090需要CUDA 11.8或12.1，不是12.8
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e . --no-deps

# 0.3 验证安装
opd-train --help
opd-eval --help

# 0.4 CPU单元测试
python -m pytest tests/test_cli_entrypoints.py tests/test_data_format.py \
  tests/test_kl_loss.py tests/test_packing.py tests/test_sft_loss.py \
  -q -o addopts="" -m "not slow"

# 0.5 CPU端到端测试
python -m pytest tests/test_cpu_stub_pipeline.py -q -o addopts=""
```

**学习点**:
- 项目依赖关系
- 测试覆盖范围
- CLI接口设计

**预期时间**: 2-4小时

---

### Phase 1: 单机最小OPD复现（Day 2-3）

**目标**: 在4卡3090上跑通最小OPD配置

**配置创建**: `configs/3090/opd_gsm8k_0.5b_4gpu_3090.yaml`
```yaml
# 4x RTX 3090 适配配置
# GPU 0: teacher (Qwen2.5-1.5B) - ~9GB
# GPU 1: rollout (Qwen2.5-0.5B) - ~3GB
# GPU 2-3: trainer (FSDP) - ~20GB each

model:
  path: Qwen/Qwen2.5-0.5B-Instruct

teacher:
  path: Qwen/Qwen2.5-1.5B-Instruct
  gpu_ids: '0'
  scoring_batch_size: 4  # 降低: 8→4
  vllm:
    tensor_parallel_size: 1
    n_logprobs: 1
    max_model_len: 1024  # 降低: 2048→1024
    gpu_memory_utilization: 0.75  # 降低: 0.65→0.75 (3090需要更多)
    enforce_eager: true

data:
  train_files: hf:openai/gsm8k:main
  val_files: hf:openai/gsm8k:main:test
  prompt_template: '{problem}\nLet''s think step by step and output the final answer after ####.'
  answer_key: answer
  enable_thinking: false
  prompt_key: question
  max_prompt_length: 256  # 降低: 512→256
  max_response_length: 512  # 降低: 1024→512

rollout:
  gpu_ids: '1'
  n_gpus: 1
  temperature: 1.0
  vllm:
    max_model_len: 768  # 降低: 1536→768
    max_num_seqs: 128  # 降低: 256→128
    gpu_memory_utilization: 0.75

trainer:
  gpu_ids: 2,3
  n_gpus: 2
  batch_size: 16  # 降低: 32→16
  micro_batch_size: 2  # 降低: 4→2
  use_torch_compile: false  # 3090兼容性问题
  use_sequence_packing: true
  kl_chunk_size: 512  # 新增: 降低显存
  total_steps: 100  # 降低: 600→100 (验证用)
  total_epochs: 5
  save_freq: -1
  gradient_checkpointing: true  # 新增: 降低显存
  optim:
    lr: 1e-6
    lr_decay_style: constant
    weight_decay: 0.01

algorithm:
  mode: opd
  opd:
    kl_loss_mode: forward_kl

pipeline:
  n_step_off:
    step_off: 0  # 先用同步模式验证

eval:
  freq: 50
  mode: [post_allgpu]
  before_train: false
  n_samples: 1

weight_sync:
  backend: nccl
```

**运行命令**:
```bash
# 1.1 最小smoke测试（1步）
python -m opd.cli.train \
  --config configs/3090/opd_gsm8k_0.5b_4gpu_3090.yaml \
  --overwrite \
  --set trainer.total_steps=1 trainer.total_epochs=1 \
       eval.freq=-1 eval.before_train=false trainer.save_freq=-1

# 1.2 检查输出
ls results/*/opd_gsm8k_0.5b_4gpu_3090/
# 应该有: log.jsonl, run.log, trace.json

# 1.3 查看日志
cat results/*/opd_gsm8k_0.5b_3090/run.log | tail -20
cat results/*/opd_gsm8k_0.5b_3090/log.jsonl | head -5

# 1.4 完整训练（100步）
python -m opd.cli.train \
  --config configs/3090/opd_gsm8k_0.5b_4gpu_3090.yaml \
  --overwrite
```

**学习点**:
- OPD训练流程: rollout → teacher scoring → training
- 显存优化: micro_batch_size, kl_chunk_size, gradient_checkpointing
- 同步模式调试: step_off=0

**预期时间**: 4-8小时（含调试）

---

### Phase 2: GRPO复现与对比（Day 4-5）

**目标**: 理解GRPO与OPD的区别，对比训练效果

**配置创建**: `configs/3090/grpo_gsm8k_0.5b_4gpu_3090.yaml`
```yaml
# GRPO配置 - 无teacher开销
model:
  path: Qwen/Qwen2.5-0.5B-Instruct

teacher:
  path: Qwen/Qwen2.5-0.5B-Instruct  # 同模型作为reference
  gpu_ids: '0'
  vllm:
    tensor_parallel_size: 1
    n_logprobs: 1
    max_model_len: 1024
    gpu_memory_utilization: 0.6
    enforce_eager: true

data:
  train_files: hf:openai/gsm8k:main
  val_files: hf:openai/gsm8k:main:test
  prompt_template: '{problem}\nLet''s think step by step and output the final answer after ####.'
  answer_key: answer
  enable_thinking: false
  prompt_key: question
  max_prompt_length: 256
  max_response_length: 512

rollout:
  gpu_ids: 0,1  # 与teacher共享GPU
  n_gpus: 2
  temperature: 1.0
  vllm:
    max_model_len: 768
    max_num_seqs: 256  # GRPO需要更多并发（group_size * batch）
    gpu_memory_utilization: 0.5  # 降低，共享GPU

trainer:
  gpu_ids: 2,3
  n_gpus: 2
  batch_size: 24  # group_size=5, 所以实际是 24/5 ≈ 5 prompts
  micro_batch_size: 4
  use_torch_compile: false
  kl_chunk_size: 512
  total_steps: 100
  total_epochs: 5
  save_freq: -1
  gradient_checkpointing: true
  optim:
    lr: 1e-6
    lr_decay_style: constant
    weight_decay: 0.01

algorithm:
  mode: grpo
  grpo:
    group_size: 5
    clip_eps: 0.2
    kl_beta: 0.001
    kl_type: low_var_kl
    clip_ratio_c: 3.0
    reward_fn: correctness

pipeline:
  n_step_off:
    step_off: 1

eval:
  freq: 50
  mode: [post_allgpu]
  before_train: false
  n_samples: 1

weight_sync:
  backend: nccl
```

**实验对比**:
```bash
# 2.1 GRPO训练
python -m opd.cli.train \
  --config configs/3090/grpo_gsm8k_0.5b_4gpu_3090.yaml \
  --overwrite

# 2.2 对比OPD和GRPO的训练曲线
# 查看 log.jsonl 中的 kl_loss, reward, accuracy
```

**学习点**:
- GRPO: group relative advantage, reward function
- 与OPD的区别: 无teacher打分，用reward
- group_size对训练的影响

**预期时间**: 4-6小时

---

### Phase 3: 异步模式与Staleness分析（Day 6-8）

**目标**: 验证异步训练效果，理解staleness问题

**配置创建**: `configs/3090/opd_gsm8k_0.5b_4gpu_3090_async.yaml`
```yaml
# 异步模式配置
# 基于Phase 1配置，修改pipeline部分

# ... (继承Phase 1配置)

pipeline:
  n_step_off:
    step_off: 2  # 启用异步
    # 或者完全异步:
    # scheduling_mode: fully_async
    # fully_async:
    #   staleness_threshold: 4
    #   evict_stale: false
```

**实验设计**:
```bash
# 3.1 同步模式 baseline
python -m opd.cli.train \
  --config configs/3090/opd_gsm8k_0.5b_4gpu_3090.yaml \
  --overwrite \
  --set pipeline.n_step_off.step_off=0 \
       trainer.total_steps=50

# 3.2 Step-off=1
python -m opd.cli.train \
  --config configs/3090/opd_gsm8k_0.5b_4gpu_3090.yaml \
  --overwrite \
  --set pipeline.n_step_off.step_off=1 \
       trainer.total_steps=50

# 3.3 Step-off=2
python -m opd.cli.train \
  --config configs/3090/opd_gsm8k_0.5b_4gpu_3090.yaml \
  --overwrite \
  --set pipeline.n_step_off.step_off=2 \
       trainer.total_steps=50

# 3.4 分析结果
# 对比: 训练时间, 最终精度, 吞吐量
```

**分析脚本**:
```python
# scripts/analyze_async.py
import json
import sys

def analyze_log(log_path):
    with open(log_path) as f:
        lines = [json.loads(l) for l in f if l.strip()]
    
    if not lines:
        print("Empty log")
        return
    
    # 提取指标
    steps = [l['step'] for l in lines if 'step' in l]
    kl_losses = [l.get('kl_loss', 0) for l in lines]
    throughputs = [l.get('throughput_tok_per_s', 0) for l in lines]
    
    print(f"Total steps: {len(steps)}")
    print(f"Final KL loss: {kl_losses[-1]:.4f}")
    print(f"Avg throughput: {sum(throughputs)/len(throughputs):.1f} tok/s")
    
    # 计算总时间
    if 'wall_time' in lines[0] and 'wall_time' in lines[-1]:
        total_time = lines[-1]['wall_time'] - lines[0]['wall_time']
        print(f"Total time: {total_time/3600:.2f} hours")

if __name__ == '__main__':
    analyze_log(sys.argv[1])
```

**学习点**:
- Staleness的含义和影响
- 吞吐量 vs 精度的trade-off
- trace.json分析

**预期时间**: 6-10小时

---

### Phase 4: SFT复现与对比（Day 9）

**目标**: 理解SFT作为baseline，对比OPD/GRPO

**配置创建**: `configs/3090/sft_gsm8k_0.5b_2gpu_3090.yaml`
```yaml
# SFT配置 - 最简单
model:
  path: Qwen/Qwen2.5-0.5B-Instruct

data:
  train_files: hf:openai/gsm8k:main
  val_files: hf:openai/gsm8k:main:test
  prompt_template: '{problem}'
  answer_key: answer
  prompt_key: question
  max_prompt_length: 256
  max_response_length: 512

trainer:
  gpu_ids: 0,1
  n_gpus: 2
  batch_size: 32
  micro_batch_size: 4
  use_torch_compile: false
  kl_chunk_size: 512
  total_steps: 200
  total_epochs: 2
  gradient_checkpointing: true
  optim:
    lr: 5e-6
    lr_decay_style: cosine
    lr_warmup_steps_ratio: 0.05
    weight_decay: 0.01

algorithm:
  mode: sft
  sft:
    loss_mode: ce

eval:
  freq: 50
  mode: [perplexity]
  before_train: true
```

**学习点**:
- SFT: 监督学习的baseline
- 对比: SFT vs OPD vs GRPO
- 理解为什么需要RL/OPD

**预期时间**: 2-4小时

---

### Phase 5: 高级特性探索（Day 10-12）

**目标**: 深入理解论文核心贡献

**5.1 Forward KL vs Reverse KL 对比**
```yaml
# configs/3090/opd_reverse_kl_3090.yaml
algorithm:
  mode: opd
  opd:
    kl_loss_mode: policy_gradient_kl
    pg_clip_eps: 0.0  # 不用clipping
    pg_online_advantage: true
```

**5.2 Multi-sample MC 对比**
```yaml
# configs/3090/opd_mc4_3090.yaml
algorithm:
  mode: opd
  opd:
    kl_loss_mode: multi_sample_policy_gradient_kl
    pg_kl_n_total_samples: 4  # 4样本MC
    pg_clip_eps: 0.0
```

**5.3 DAPO扩展**
```yaml
# configs/3090/dapo_gsm8k_3090.yaml
algorithm:
  mode: grpo
  grpo:
    group_size: 8
    clip_eps: 0.2
    clip_ratio_low: 0.2
    clip_ratio_high: 0.28  # 非对称clipping
    clip_ratio_c: 10.0  # dual-clip
    filter_groups: true  # 过滤零方差组
    loss_agg_mode: token-mean  # DAPO聚合方式
```

**学习点**:
- KL方向对训练的影响
- MC样本数的效果
- DAPO各组件的作用

**预期时间**: 8-12小时

---

### Phase 6: 评估与分析（Day 13-14）

**目标**: 全面评估训练结果，准备面试展示

**评估命令**:
```bash
# 6.1 评估OPD模型
python -m opd.cli.eval \
  --config configs/3090/opd_gsm8k_0.5b_4gpu_3090.yaml \
  --model student \
  --gpus 0 \
  --dp 1 \
  --datasets MATH-500

# 6.2 评估GRPO模型
python -m opd.cli.eval \
  --config configs/3090/grpo_gsm8k_0.5b_4gpu_3090.yaml \
  --model student \
  --gpus 0 \
  --dp 1 \
  --datasets MATH-500

# 6.3 多数据集评估
python -m opd.cli.eval \
  --config configs/3090/opd_gsm8k_0.5b_4gpu_3090.yaml \
  --model student \
  --gpus 0,1 \
  --dp 2 \
  --datasets AIME25 AMC MATH-500
```

**结果分析**:
```python
# scripts/compare_results.py
import json
import glob

def load_results(pattern):
    results = {}
    for path in glob.glob(pattern):
        name = path.split('/')[-2]  # 配置名
        with open(path) as f:
            lines = [json.loads(l) for l in f if l.strip()]
        results[name] = lines
    return results

def compare(results):
    print("=" * 60)
    print(f"{'Config':<30} {'Steps':<10} {'KL Loss':<10} {'Throughput':<15}")
    print("=" * 60)
    for name, lines in results.items():
        if not lines:
            continue
        last = lines[-1]
        print(f"{name:<30} {len(lines):<10} {last.get('kl_loss', 0):<10.4f} "
              f"{last.get('throughput_tok_per_s', 0):<15.1f}")
```

**学习点**:
- 评估指标: Avg@N, greedy accuracy
- 不同数据集的难度差异
- 模型能力的全面评估

**预期时间**: 4-6小时

---

## 三、关键调试技巧

### 3.1 OOM问题排查

```bash
# 1. 查看显存使用
nvidia-smi

# 2. 逐步降低参数
# 优先级: micro_batch_size > kl_chunk_size > max_response_length > max_num_seqs

# 3. 使用gradient checkpointing
trainer:
  gradient_checkpointing: true

# 4. 降低kl_chunk_size
trainer:
  kl_chunk_size: 256  # 或128
```

### 3.2 训练异常排查

```bash
# 1. 查看详细日志
tail -f results/*/run.log

# 2. 检查loss曲线
cat results/*/log.jsonl | jq '.kl_loss'

# 3. 检查显存峰值
nvidia-smi --query-gpu=memory.used --format=csv -l 1

# 4. 使用trace分析
# 打开 results/*/trace.json 在 chrome://tracing
```

### 3.3 性能优化

```bash
# 1. 启用sequence packing
trainer:
  use_sequence_packing: true

# 2. 调整batch_size
# 大batch → 高throughput，但显存压力大

# 3. 使用torch.compile（如果兼容）
trainer:
  use_torch_compile: true  # 可能有3090兼容问题

# 4. 调整vLLM并发
rollout:
  vllm:
    max_num_seqs: 256  # 根据显存调整
```

---

## 四、学习检查点

### Phase 0 完成标准
- [ ] 能解释项目目录结构
- [ ] 能说出OPD/GRPO/SFT的区别
- [ ] 能运行CPU测试

### Phase 1 完成标准
- [ ] 能解释OPD训练流程
- [ ] 能说出显存优化的3种方法
- [ ] 能独立创建3090适配配置

### Phase 2 完成标准
- [ ] 能解释GRPO的group advantage
- [ ] 能说出reward function的作用
- [ ] 能对比OPD和GRPO的结果

### Phase 3 完成标准
- [ ] 能解释staleness的含义
- [ ] 能说出step_off的作用
- [ ] 能分析异步训练的trace

### Phase 4 完成标准
- [ ] 能解释SFT的局限性
- [ ] 能说出为什么需要RL/OPD
- [ ] 能对比三种方法的结果

### Phase 5 完成标准
- [ ] 能解释Forward KL vs Reverse KL
- [ ] 能说出Multi-sample MC的原理
- [ ] 能解释DAPO各组件的作用

### Phase 6 完成标准
- [ ] 能评估模型在多个数据集上的表现
- [ ] 能分析训练曲线和异常
- [ ] 能总结项目的核心贡献

---

## 五、时间线总览

```
Day 1:      Phase 0 - 环境搭建
Day 2-3:    Phase 1 - 最小OPD复现
Day 4-5:    Phase 2 - GRPO复现
Day 6-8:    Phase 3 - 异步模式
Day 9:      Phase 4 - SFT复现
Day 10-12:  Phase 5 - 高级特性
Day 13-14:  Phase 6 - 评估分析

总计: 约2周（全职）或3-4周（兼职）
```

---

## 六、风险与应对

### 6.1 显存不足

**风险**: 3090 24GB可能不够
**应对**:
1. 使用更小模型（0.5B而不是1.7B）
2. 降低所有batch相关参数
3. 使用gradient checkpointing
4. 降低kl_chunk_size到128

### 6.2 训练速度慢

**风险**: 3090比A100慢约9x
**应对**:
1. 减少total_steps（100而不是600）
2. 使用更小的评估集
3. 减少eval频率

### 6.3 兼容性问题

**风险**: 3090 + CUDA 11.8/12.1 可能有兼容问题
**应对**:
1. 使用PyTorch官方wheel
2. 禁用torch_compile
3. 使用enforce_eager模式

### 6.4 vLLM版本问题

**风险**: vLLM 0.16.0可能有3090兼容问题
**应对**:
1. 检查vLLM文档
2. 可能需要降级vLLM
3. 使用HF backend作为备选

---

## 七、成功标准

### 最低标准（必须达成）
- [ ] 跑通OPD smoke test（1步）
- [ ] 跑通GRPO smoke test（1步）
- [ ] 理解三种训练模式的区别
- [ ] 能解释核心算法原理

### 进阶标准（尽量达成）
- [ ] 完成100步OPD训练
- [ ] 完成100步GRPO训练
- [ ] 对比同步/异步训练效果
- [ ] 分析训练曲线和异常

### 理想标准（完美达成）
- [ ] 完成所有Phase
- [ ] 在MATH-500上评估模型
- [ ] 复现论文核心发现
- [ ] 准备好面试展示

---

*最后更新: 2026-06-27*
*硬件: 8x RTX 3090 (24GB)*
