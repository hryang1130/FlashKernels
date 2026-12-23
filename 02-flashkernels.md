# FlashKernels 开发文档 · Qwen3 分页 Decode 与 KV 量化

**项目二 · GPU 计算后端**　｜　2026-12-16　｜　接口 v1 草案　｜　[项目一 · LlmGo](01-llmgo-serving.md)

项目交付一个可独立安装和测试的 Python 算子包。它接收 Q、K、V 投影和页表，在 GPU 上完成逐头归一化、旋转位置编码、KV 写入和分页 GQA Decode Attention。先用合成张量证明每步写到了正确的物理页，再接入 LlmGo 验证整模型收益。

**当前状态**　工作区已有 [LlmGo 参考前向](../LlmGo/engine/models/qwen3.py)、[基础算子](../LlmGo/engine/layers.py) 与 [分页缓存](../LlmGo/engine/cache.py)。独立的 `FlashKernels/` 包、下述接口、GPU 测试和性能数据均待开发。先完成 K0–K2 即可首次联调。

[开发顺序](#plan) · [接口 v1](#contract) · [首个可运行样例](#fixture) · [融合与分页计算](#kernels) · [Graph 回放](#graph) · [FP8](#fp8) · [测量与交付](#experiments)

<a id="plan"></a>
## 1. 范围与开发顺序

先固定单卡、Decode 每条序列一步一个 token、BF16、页长 256。以 [Qwen3-0.6B 配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) 的 28 层、16 个 Q 头、8 个 KV 头、每头 128 维为主形状。其他模型从配置读取维度并检查支持范围。长输入的 Prefill Attention 继续由引擎负责。训练反向、多 GPU 通信和通用 GEMM 不在本期范围。

| 阶段 | 实现与独立验收 | 与 LlmGo 的关系 |
|---|---|---|
| K0　参考与样例 | 纯 Torch 小型参考、页表生成器、随机重排、哨兵检查、计时器 | 只需要共享接口与输入样例，可与 M1.5 并行 |
| K1　预处理融合 | 先融合 Q/K RMSNorm + RoPE，再把 K/V 写入合并。保留两个版本用于对照 | 用 M2 的 Torch Attention 消费结果，确认没有重复写 |
| K2　直接分页读取 | 从逐 Q 头实现开始，加入 GQA 组内复用。通过跨页和变长测试 | 形成第一个可接入的 BF16 后端，无需先做 Graph 或量化 |
| K3　长上下文 | 两阶段 Split-K、工作区复用、按形状选择路径 | 交付选路表和未参与调优的测试结果 |
| K4　Graph 兼容 | 固定桶、持久缓冲、设备端补齐，验证多次回放 | LlmGo M5 负责整模型捕获，库提供可捕获的算子 |
| K5　FP8 KV | 静态校准优先，打通 Prefill 写、Decode 追加和历史读取，验证质量、速度与容量 | M5 在同一物理显存预算下复测可服务并发，动态 scale 为扩展 |

规划目录如下。`flashkernels` 不导入 `engine`，可独立生成输入。服务侧适配器和后端选择放在 LlmGo 中。

```text
FlashKernels/
├── pyproject.toml
├── flashkernels/
│   ├── api.py                 接口版本、元数据、能力检查
│   ├── reference.py           独立 Torch 参考
│   ├── fusion.py              逐头归一化、RoPE、分页写
│   ├── attention.py           直接读取、GQA 复用、Split-K 归并
│   ├── quantization.py        校准、量化、反量化
│   └── dispatch.py            离线选路与工作区大小
├── tests/                     数值、布局、越界、Graph、量化
└── benchmarks/                单算子、整条 Decode 路径、环境记录
```

<a id="contract"></a>
## 2. 两个项目共用的接口 v1

### 2.1 所有权与执行顺序

LlmGo 持有模型、请求生命周期、物理页、输出缓冲和 CUDA Graph。它在一次前向开始前构建页表与 slot，所有层共用这份元数据。FlashKernels 只读元数据，按层操作传入的 KV 视图。各算子使用调用方当前 CUDA stream。默认禁止设备全局同步。

```python
# 拟定的 Python 接口。所有输出原地写入，方法不返回新分配的 Tensor。
def store_prefill(k_rot, v, *, slots, cache) -> None: ...

def prepare_qkv(q, k, v, *, q_weight, k_weight, cos, sin,
                eps, meta, cache, q_out) -> None: ...

def decode_attention(q, *, meta, cache, out, workspace) -> None: ...
```

1. **Prefill** 用引擎已旋转的 K 和原始 V，展平本次输入为 `[T,Hkv,D]`，调用 `store_prefill` 一次。BF16 初版允许用已有写入逻辑实现此接口。调用后不能再写第二次。
2. **Decode** 在 `q_proj/k_proj/v_proj` 之后取 `[:,0]` 视图，传给 `prepare_qkv`。该调用写 `q_out` 及本步 K/V。随后 `decode_attention(q_out, ...)` 读取包括本步在内的历史，输出交还模型执行 `o_proj`。跳过旧路径的归一化、RoPE、KV 写入和 gather。
3. **回退** 在任何写操作之前检查设备、dtype、头维、stride、页长和工作区。BF16 可按显式配置回到 Torch。FP8 必须使用能解释同一格式和 scale 的路径。执行中失败交给引擎中止并回收，请勿对可能已部分写入的层原地重试。

### 2.2 张量与布局

令 `B` 为真实批量或 Graph 桶大小，`P` 为页长，`N` 为物理页数，`M` 为页表宽度。所有输入在同一设备，末维连续，头或 batch 的真实 stride 作为参数传入。

| 字段 | 形状与类型 | 约束 |
|---|---|---|
| `q / k / v` | BF16，`[B,Hq,D]`、`[B,Hkv,D]`、`[B,Hkv,D]` | 三个独立指针。避免为满足接口而每层执行 `torch.cat` |
| `q_weight / k_weight` | BF16，分别为 `[D]` | 读取实际权重与 `rms_norm_eps`。每个头单独归一化 |
| `cos / sin` | 两张 `[max_position,D]` 表 | 直接沿用引擎缓冲，两个半区频率重复。按逻辑位置取行 |
| `meta.positions / slots` | 各 `[B]`，int64 | 前者是从零起算的逻辑位置，后者是物理槽。Prefill 的 `slots` 为 `[T]` |
| `meta.block_tables` | `[B,M]`，int32 | 逻辑页到物理页的映射。LlmGo 适配器在每步开始时统一转换，所有层复用 |
| `meta.seq_lens` | `[B]`，int32 | 含刚写入的 token。连续位置首版满足 `positions[b] = seq_lens[b] - 1`，有效行长度至少 1 |
| `cache.k / cache.v` | 单层分别为 `[N,P,Hkv,D]` | BF16 或 FP8 E4M3FN。引擎在层维取视图，K 与 V 各一份 |
| `cache.k_scale / v_scale` | BF16 模式为空，FP8 首版各 `[Hkv]` FP32 | 每层每个 KV 头独立标定。Prefill 和 Decode 使用同一套参数 |
| `q_out / out` | BF16，分别为 `[B,Hq,D]` | 前者是旋转后的 Q，后者是 Attention 结果。无效行均写零 |
| `workspace` | 预分配的临时区 | 由选路和最大 split 数决定大小。直接读取可传空，跨 stream 使用须隔离 |

有效行的物理槽必须互异。`slot = physical_page * P + offset`。对于逻辑位置 `t`，先取 `physical_page = block_tables[b, t // P]`，再取 `offset = t % P`。有效页号、位置和缓存容量由调用方检查。补齐行统一用 `slot=-1, seq_len=0, position=0`，先屏蔽读写再寻址。禁止将 −1 当作 Python 负索引。

<a id="fixture"></a>
### 2.3 第一个跨页样例

在任意 Python 3 环境可运行以下检查，不需要模型、Torch 或 GPU。它定义了双方共享的地址样例，不能代替算子数值测试。

```python
P, N = 256, 4
block_tables = [[3, 1], [2, 0]]
seq_lens = [257, 3]
positions = [n - 1 for n in seq_lens]

def slot(b, t):
    assert 0 <= t < seq_lens[b]
    page = block_tables[b][t // P]
    assert 0 <= page < N
    return page * P + t % P

slots = [slot(b, t) for b, t in enumerate(positions)]
assert positions == [256, 2] and slots == [256, 514]
assert slot(0, 255) == 1023 and slot(0, 256) == 256
assert len(set(slots)) == len(slots)
print(slots)
```

生成 K0 张量时用固定种子 17。保留物理页 0 作哨兵，页 3 填满历史，页 2 填前两个位置，页 1 从位置 0 开始写新 token。第二条序列的页表补零不能读到页 0。复制一份初始缓存，执行后只允许物理槽 256、514 的 K/V 改变。检查有效 Q、Attention 输出，以及未写位置逐字节一致。

**已验证的范围**　2026-12-16 在 LlmGo 的 M1 CPU 路径上，用 `SequenceKV.append_slots`、`KVBatch.build`、`KVCache.write` 和 `gather_batched` 核对了该样例。两处槽号、前缀内容和新写入的 BF16 K/V 均符合预期，其他槽保持原值，解除全部引用后 4 页全部归还。K0 需要把这组断言固化成独立回归测试，后续 GPU 实现也要通过。

<a id="kernels"></a>
## 3. BF16 路径

### K0–K1　先复现数值，再合并访存

以 [LlmGo 的 RMSNorm 与 RoPE](../LlmGo/engine/layers.py) 为集成参考，独立写一个直接按逻辑序列计算的 Torch 参考，避免对照双方共用同一段错误的页表代码。

1. Q、K 分别在 FP32 中沿 D 求平方均值与 `rsqrt(mean(x²)+eps)`。乘归一化因子后转回 BF16，再乘该分支的权重。
2. 将 `x` 分为等长的 `u,v`，`rotate_half(x)=concat(-v,u)`。查两张独立表并转成输入 dtype，按原版 Eager 的乘法和加法舍入位置计算 `x*cos + rotate_half(x)*sin`。若 Triton 用更高精度中间量或融合乘加，独立标记并测误差，不能直接声称逐位相等。
3. 第一个实现每个 program 处理一个头，输出旋转后的 Q/K，用独立写入操作存 KV。第二个实现直接写 Q 和目标物理槽。每个 KV 头只由一个 program 写入，禁止两个 Q 头竞争更新同一个槽。BF16 路径的 V 必须按位一致。
4. 微基准从三个投影完成开始，到 Q 就绪且本步 KV 写完结束。部分融合与原版的独立写入也计时。把全局内存流量、启动次数和整步时间一起保存。

### K2　分页 GQA Attention

每次 Decode 的 Query 长度为 1。先实现每个 `(batch, q_head)` 独立执行的直接路径。令 `group = Hq / Hkv`，`kv_head = q_head // group`。只读有效历史，按页表定位数据，越过页边界后重新计算物理页号。随后让同组 Q 头复用 K/V 加载，对比寄存器占用与延迟。

对每个有效 tile 计算 `s = QKᵀ / sqrt(D)`，保留 FP32 状态 `m`、`l` 和未归一化向量 `a`。初始值分别为负无穷、0、零向量。

```text
m_new = max(m, max(s))
alpha = exp(m - m_new)
p     = exp(s - m_new)
l     = alpha * l + sum(p)
a     = alpha * a + p @ V
m     = m_new
out   = a / l                 # 仅在所有有效 tile 完成后计算
```

尾部无效位置必须在求最大值之前屏蔽。整块无有效元素时跳过，避免负无穷相减。使用 `exp2` 时需统一换底。参考 [Triton Fused Attention 教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) 的分块归约方法，页表与 Decode 调度由本项目实现。

### K3　Split-K 与执行路径选择

对小 batch、长序列，把逻辑 KV 区间分给多个 program，第一阶段只输出局部 `(m_j,l_j,a_j)`。第二阶段用全局最大值 `m=max(m_j)` 重标定，按下式归并。空分片不参与计算。

```text
w_j = exp(m_j - m)
out = sum(w_j * a_j) / sum(w_j * l_j)
```

- 只使用未归一化的 `a_j`。全空行直接写零。验证 split 为 1、2、4、8 及长度不能整除时均与直接路径对齐。
- FP32 临时区上界为 `B × Hq × splits × (D+2) × 4` 字节，另计对齐开销。报告需包含第二次 kernel 启动和归并成本。
- 离线比较直接、GQA 组内复用及 Split-K。按设备、dtype、头形状、页长、批量和长度区间保存选择。预留 batch 8 与未见过的长度做验证。没有匹配项先用已验证的直接路径。
- 调度器在 CPU 已知序列长度时选择桶，不在每层读回 GPU 值。Graph 选路在捕获前固定，跨桶时选另一张图或显式回退 Eager。

<a id="graph"></a>
## 4. K4 · CUDA Graph 回放

**库负责算子可捕获，引擎负责整步捕获。** 首版只覆盖固定形状的 Decode。先做批量桶 `1、2、4、8、16`，每个桶保留输入、输出、页表、有效长度、临时区和固定的选路配置。

| 操作 | 预期结果 |
|---|---|
| 在独立 stream 上预热 JIT 和调优，固定所有缓冲地址后捕获桶 4 | 捕获区不创建变长张量，不启动新编译，不读回设备标量 |
| 对同一张图依次重放 4、3、1、4 条有效请求 | 第 4 行先有效再失效，再次激活时只读新元数据。补齐行 Q 与输出归零，历史 KV 未改变 |
| 更换 positions、页序、slot 和长度，触发 255→256→257 的边界 | 输出与同输入的 Eager 参考对齐，旧页不会被再次写入 |
| 超过页表宽度或工作区容量 | 在捕获外切换桶或拒绝计划，无越界访问，记录回退原因 |

用 `copy_` 更新持久输入内容，不能只替换 Python 变量引用。为原版对照提供固定形状的独立 KV 写入，移除 `bool(valid.any())`、动态筛选和 `int(seq_lens.max())`。若某路径无法安全捕获，在结果表标为不可用，不能拿它的 Eager 耗时当成 Graph 对照。参见 [PyTorch CUDA Graph 约束](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs)。

<a id="fp8"></a>
## 5. K5 · FP8 KV Cache

只改变 KV 存储，投影权重、Q 和输出继续用 BF16。首版固定 `fp8_e4m3fn`，启动时对目标设备、编译器和类型做小张量往返、饱和与有限值测试。若不支持，仅运行 BF16 和 CPU 数值模拟，模拟数据不进入硬件性能表。

### 5.1 一套格式覆盖整个请求

1. **校准**　用与评测集隔离的固定输入收集旋转后 K 和原始 V 的绝对峰值，按层、KV 头和 K/V 通道分别统计。设 `F` 为目标格式的最大有限值，`s=max(amax/F, eps_scale)`。全零组可固定 `s=1`，非有限输入应报错。记录模型、数据摘要、格式和 scale 版本。量化与校准背景见 [vLLM KV 量化文档](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/)。
2. **写入**　使用 `q8=cast_fp8(clamp(x/s, -F, F))`。Prefill 通过 `store_prefill` 写完整输入块。Decode 在 `prepare_qkv` 内写新槽。记录每层每头饱和比例。静态 scale 在缓存存活期间保持不变。
3. **读取**　按页加载 FP8，局部转换后计算 `x_hat=float(q8)*s`。直接和 Split-K 两条路径都必须应用正确的 K、V scale。生产 Decode 不能先构造完整 BF16 历史。分块 Prefill 读取历史时允许先用参考解量化路径，单独标记其时间和临时显存。
4. **一致性**　前缀缓存键包含格式和校准摘要。更换 scale 后清池或启用新隔离域。恢复、取消、页复用和全命中仍按项目一约定执行。若扩展为每 token 每 KV 头动态 scale，需要同时设计按物理槽排列的元数据、额外访存和回收测试。

### 5.2 先算理论容量，再测实际承载量

```text
KV 数据字节/token = 2 × 层数 × Hkv × D × 每元素字节
单页字节          = 页长 × KV 数据字节/token
可分配页数        = floor((KV 总预算 - 固定元数据) / (单页字节 + 每页元数据))
```

对 28 层、8 个 KV 头、D=128、页长 256 的模型，BF16 每 token 112 KiB，每页 28 MiB。FP8 数据本体每 token 56 KiB，每页 14 MiB。静态 FP32 scale 另需 `2 × 28 × 8 × 4 = 1792` 字节。实际测试还要扣除权重、激活、Graph 池、临时区与分配器开销。理论上数据宽度减半不能直接推出并发翻倍。

| 对照 | 固定项 | 结论范围 |
|---|---|---|
| 速度 | 固定页数、同一批序列、同一 attention 路径、关闭 Graph 后先测 | 分析带宽节省能否抵消转换开销 |
| 容量 | 固定服务显存上限，重新计算各格式可分配页数 | 报告可驻留 token、无抢占并发和达标吞吐 |
| 质量 | 固定输入 token、参考答案、上下文区间、采样和权重 | 报告逐步 logits 差、Top-1 一致率、平均 NLL 差与任务分数 |

质量门限在校准后、正式评测前冻结。起始候选为相对 BF16 平均 NLL 增量不超过 0.02 nat/token、固定任务得分下降不超过 1 个百分点。报告样本数和不确定性。样本不足时只给出观测差异，不声称质量等价。若未达标，保留 BF16 默认路径并追查最易饱和的层和头。

## 6. 正确性测试清单

| 层级 | 必测用例 | 判定 |
|---|---|---|
| 数值 | 随机、全零、放大输入、非单位 norm 权重、非零 position、不同 stride | 有效输出无 NaN/Inf。BF16 Q/K 与 Attention 起始门限 `rtol=0.02, atol=0.02`，记录最大绝对误差和相对 L2 |
| 物理寻址 | 第 2.3 节样例，页序随机交换、尾页、不同长度、共享只读前缀 | V 在 BF16 下按位相同。未写区域逐字节相同，重复有效 slot 在调试模式下拒绝 |
| 分组及归并 | GQA 比例 2、单 KV 头小样例、长度 1/255/256/257/1025，分片多于有效块 | 先对照独立连续 Torch 参考，再对照直接分页实现。空分片与 padding 均无污染 |
| 量化 | 全零 scale 保护、正负极值、超界截断、不同层和头使用不同 scale | 与显式量化再反量化的 Torch 参考对齐。另测相对 BF16 的模型质量，两个结果分表 |
| 集成 | 固定 32 个后继输入逐步对齐，再做贪心生成。混合短长序列、跨页、取消后复用 | 每步记录 logits、Top-1 和首个分歧。先排除页表、重复写入和位置错误，再分析浮点累积误差 |

测试在每次运行前克隆同一份初始缓存。写入测试用非零哨兵，另做一轮页尾填充异常值的掩码测试。高性能实现和参考实现不能顺序覆盖同一份缓存。数值门限需要和数据分布一起保存，超限后先定位最早出错的步骤。

<a id="experiments"></a>
## 7. 测量设计与独立交付

### 7.1 把后端更换和算子融合拆开测

下表均用 BF16，预处理包含当前 token 的 KV 写入。K0–K5 表示开发阶段，E0–E6 只表示实验配置。每次成对比较保持 QKV 投影、输入、缓存、精度和运行模式相同。

| 组别 | 预处理 | Attention | 模式 | 对比 |
|---|---|---|---|---|
| E0 | 原始分步 | Gather + SDPA | Eager | 引擎原始基线 |
| E1 | 原始分步 | 自研直接分页 | Eager | E0 → E1 测移除 gather 与后端更换的合计影响 |
| E2 | Norm + RoPE，单独写 KV | 同 E1 | Eager | E1 → E2 测预处理融合 |
| E3 | Norm + RoPE + KV 写入 | 同 E1 | Eager | E2 → E3 测合并写入 |
| E4 | 同 E3 | GQA 复用，再逐项增加 Split-K 与自动选路 | Eager | 每个子配置独立记录，保留未获益形状 |
| E5a / E5b | Graph 兼容的分步写入 / 完整融合 | 两组固定同一分页实现 | Graph | 比较 Graph 下的融合收益，另用相同路径的 Eager 版测 Graph 收益 |
| E6 | 同 E3 | FlashInfer 分页 Decode | Eager | 与固定形状下的自研实现对照，记录库版本、布局转换和计划成本 |

使用 [FlashInfer 的分页 Decode 接口](https://docs.flashinfer.ai/api/attention.html) 时，在适配器中将二维页表转成有效页索引、行指针和末页长度。Q、K 已旋转，禁用二次位置编码。每次计划准备与逐层执行分开计时。若设备或页长不支持，在双方都支持的配置下另开一组，保留原配置不可用的记录。

### 7.2 计时与报告

- **形状**　主测 batch 1、4、16，长度 256、1024、4096，另加同批变长。batch 3 在桶 4 验证补齐，batch 8 和长度 1537 留作选路验证。显存不足时记录失败形状，合成单层结果不能冒充整模型并发。
- **计时**　编译、自动调优和预热在测量前完成。每个形状先预热 20 轮，使用同一 CUDA stream 上的 events 分组计时，建议每组 100 次、至少 5 组。计时外等待结束，报告组均值的中位数与范围。标注热缓存重复读取或轮换工作集。模型端另报 CPU 墙钟时间。
- **三个范围**　分别测“投影后至 Q/KV 就绪”“分页 Attention 含归并”“固定输入的模型单步 Decode”。采样、页表准备和计划开销单列。用一次 Nsight Systems 采样定位启动空隙，选代表形状用 Nsight Compute 查实际读写、寄存器与占用率。正式计时关闭分析工具。
- **解释结果**　若目标区间占整步比例为 `f`，局部加速为 `s`，串行近似整步加速为 `1 / (1 - f + f/s)`。对照实测值解释差距。对小 batch、短序列出现负收益的形状保留回退路径。

### 7.3 仓库交付条件

- [ ] K0 完成后，在不安装 LlmGo、不下载模型的干净环境中，从 `FlashKernels/` 执行 `python -m pip install -e ".[test]"` 和 `python -m pytest -q`。这是计划提供的安装与测试入口。缺 GPU 时报告具体跳过项。
- [ ] 每次实验保留 `manifest.json`、`correctness.json`、`timings.jsonl`、`dispatch.json`、运行命令和一份失败或退化案例。记录代码提交、GPU、驱动、CUDA、PyTorch、Triton 和可选基线版本。
- [ ] K2 与 M2 首次联调先跑第 2.3 节样例，再用完整模型做固定输入检查。K4、K5 各自单独通过后，再测组合。端到端负载复用 [LlmGo 正式压测轨迹](01-llmgo-serving.md#bench)。
- [ ] 交付分形状延迟表、整步耗时分解图和 FP8 质量与容量表。简历示例为“实现分页 GQA Decode 与 Q/K 预处理融合。在 [GPU、batch、上下文] 上相对 [基线]，预处理由 [A] 变为 [B] μs，整步由 [C] 变为 [D] ms。相同显存预算下驻留 [N] 个 token，平均 NLL 变化 [Δ]。”只保留已实测的项目。
