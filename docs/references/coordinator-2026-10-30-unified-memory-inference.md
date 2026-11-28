# Coordinator conversation export: 统一内存推理优化 (2026-10-30)

Conversation 6ae54f3c-725c-83ea-abde-b6462f1f8943, exported 2026-10-31 by the coordinator from the conversation archive. User turns and assistant final answers only; hidden reasoning and tool outputs omitted. The original UI markup (<box>, <Cite>, <Link>) is left as is. Claims here are the coordinator's and partly unverified; see ../related-work.md.



######## USER turn 1 [node 1] ########
说起来，假设我机器只想推理，如果不要整个 os 的抽象，能不能性能改进？尤其对于统一内存

(recap [node 21]: Worked for 1m 59s)

-------- ASSISTANT [node 22] (6983 chars) --------
**可以，而且我认为这是一个值得研究的系统方向。** 但如果你的机器只用于 LLM inference，我不会简单地把 Linux 换成 bare-metal runtime。更有价值的设计是：**把整台机器变成一个专用的 inference appliance，让模型执行、内存分配和调度尽可能不经过传统 OS 的运行路径。**

尤其对于 DGX Spark、Grace Blackwell 这种 CPU/GPU 共享物理内存的架构，可以重新设计推理运行时，而不只是优化现有的 CUDA 程序。

不过要区分三件事：

1. **去掉 OS overhead**：减少系统调用、上下文切换、驱动交互和 CPU 调度。
2. **去掉 GPU 软件栈 overhead**：减少 kernel launch、CPU/GPU 同步、显存分配和推理引擎调度。
3. **重新设计统一内存管理**：避免不必要的数据迁移、page fault、重复缓存和内存带宽争用。

其中第二、第三项通常比第一项更值得投入。特别是 decode 阶段，如果瓶颈已经是 DRAM bandwidth，去掉 Linux 并不会让物理带宽变高。

## 1. 这个方向已经有直接的研究证据

我查到了几篇很相关的论文，特别是 2026 年的工作。

| 工作 | 核心设计 | 对你的启发 |
|---|---|---|
| <Link url="https://arxiv.org/abs/2604.07609" title="Blink (2026)"/> | SmartNIC + GPU persistent scheduler，从稳态推理路径移除 host CPU | 证明 CPU-free inference 可行 |
| <Link url="https://www.usenix.org/conference/osdi26/presentation/zhang-yangyu" title="MoonBright (OSDI '26)"/> | GPU 直接参与页表构建，延迟 TLB 同步 | 内存管理不一定都要由 CPU 执行 |
| <Link url="https://arxiv.org/abs/2512.22219" title="Mirage Persistent Kernel"/> | 把多个 GPU 算子融合成一个持久化执行的 megakernel | 减少 kernel launch 和中间同步 |
| <Link url="https://arxiv.org/abs/2610.20354" title="Grace-Blackwell Unified Memory (2026)"/> | 研究 GB200、GH200、GB10 的统一内存行为 | 共享地址空间不等于均匀的访问性能 |

Blink 的结果尤其值得注意：论文报告，相比 vLLM、SGLang 和 TensorRT-LLM，在测试配置下最高实现 **2.1× decode throughput、3.4× 更低的 P99 TPOT**。其 GPU 自己负责 batching、调度和 KV cache 管理，CPU 不再参与每个 token 的执行循环。<Cite refs={["turn312709academia46","turn603641search7","turn603641search0","turn312709academia47"]}/>

但 Blink 仍然使用操作系统和 CUDA 驱动完成启动、资源配置等工作，并不是真正的 bare-metal GPU 系统。

这说明一个重要事实：**不一定要移除 OS 才能得到 OS-free steady-state execution。**

对你来说，直接重复 Blink 的设计，研究新颖性可能不够。更值得探索的是如何利用 CPU/GPU 物理共享内存，消除现有 GPU-centric inference 架构中的其他冗余。

## 2. 统一内存下，究竟还能去掉哪些开销？

这里必须区分不同硬件架构。

| 架构 | 实际物理内存 | 主要优化空间 |
|---|---|---|
| DGX Spark / GB10 | CPU/GPU 共享 128GB LPDDR5X | 共享内存调度、TLB、KV 管理、带宽竞争 |
| GH200 / GB200 | CPU LPDDR 与 GPU HBM 分离，但地址空间可统一 | 数据放置、迁移、NUMA-aware scheduling |
| RTX 5090 / R9700 | GPU VRAM 与主机 DRAM 分离 | 数据传输、显存管理、减少 offloading |

NVIDIA 官方确认，GB10 的 CPU/GPU 使用统一的物理 DRAM，理论带宽 273GB/s。Grace Blackwell 还支持硬件辅助地址翻译及缓存一致性机制。<Cite refs={["turn108669search5","turn108669search4","turn448299search3"]}/>

这意味着，对于 Spark：

- CPU 和 GPU 之间已经可以共享数据，不必默认先做一次 RAM → VRAM copy。
- 仍然存在虚拟内存地址翻译、TLB、内存分配及同步开销。
- CPU 和 GPU 使用同一组内存带宽资源，CPU 执行任务可能反而拖慢 GPU。
- 模型、KV cache 和中间张量如果预先分配并保持驻留，可以减少运行时内存管理。

**这里的机会不是消除内存复制本身，而是让 CPU 和 GPU 直接协作，同时避免传统推理引擎反复执行的资源管理操作。**

例如，一块共享内存可以同时承载请求队列、调度状态和 KV cache 元数据，而不需要每次 decode 都切回 CPU 去操作这些结构。

## 3. 我会怎样设计一个专用 Inference Runtime

<box border radius="lg" padding={3} gap={2}>
  <box background="surface-secondary" radius="md" padding={3} align="center" gap={1}>
    **Minimal Linux / CUDA Driver**

    <caption>只负责设备初始化、网络 I/O、模型加载、异常恢复</caption>
  </box>
  <box align="center" gap={1}>
    <icon name="arrow-down-up" color="secondary" size="lg"/>
  </box>
  <grid columns={2} gap={2}>
    <grid-item>
      <box background="surface-secondary" padding={3} radius="md" gap={2} height="100%">
        **CPU**

        <text size="xs">网络服务</text>
        <text size="xs">Tokenization</text>
        <text size="xs">请求预处理</text>
        <text size="xs">资源监控</text>
      </box>
    </grid-item>
    <grid-item>
      <box background="rgba(29,120,220,0.08)" border={{size:1,color:"info"}} padding={3} radius="md" gap={2} height="100%">
        **GPU Resident Runtime**

        <text size="xs">Batch scheduling</text>
        <text size="xs">CUDA Graph dispatch</text>
        <text size="xs">KV cache management</text>
        <text size="xs">Token sampling</text>
      </box>
    </grid-item>
  </grid>
  <box align="center">
    <icon name="arrow-down-up" color="secondary" size="lg"/>
  </box>
  <box border={{size:1,color:"info"}} radius="md" padding={3} align="center" gap={1}>
    **Shared Physical Memory**

    <text size="xs" textAlign="center">Request Ring Buffer · Model Weights · KV Cache · Metadata</text>
    <caption>预分配内存、减少动态映射、CPU/GPU 共享控制状态</caption>
  </box>
</box>

这里我倾向于把 GPU 当作真正的执行主体，CPU 只负责 GPU 不擅长的任务。

CPU 把请求写入共享内存队列，GPU 的 persistent scheduler 自己决定运行哪个请求、选择哪个 CUDA Graph、管理 KV block、完成 token sampling，最后把输出写回共享队列。

可以利用 ATS 和 system-scope atomics 进行 CPU/GPU 同步，但必须正确实现内存顺序，不能把 cache coherence 直接等同于线程同步。CUDA 也已支持 device-side graph launch，虽然 graph 的创建、更新仍存在 host 侧要求。<Cite refs={["turn108669search1","turn448299search1"]}/>

还有一个问题值得注意：常驻 GPU scheduler 本身会占用 SM 资源。如果为了省下几微秒调度开销，却牺牲了推理算子的 occupancy，整体性能反而可能下降。

## 4. 能快多少？统一内存机器的上限很明显

以单台 DGX Spark 运行约 42.5GB 的 70B Q4 dense 模型为例。

假设每生成一个 token 需要从 DRAM 读取完整模型权重，并且忽略 KV cache、计算开销和其他流量：

\[
T_{\text{decode}}\geq\frac{42.5\ \text{GB}}{273\ \text{GB/s}}
\approx156\ \text{ms}
\]

即理论上限约 **6.4 tokens/s**。

实际 llama.cpp 相关测试中的 Llama 3.3 70B Q4_K_M 大约为 4.78 tokens/s，符合这一带宽限制。<Cite refs={["turn448299search8","turn108669search0"]}/>

假设原来每个 token 有额外 5ms 的 host-side 调度时间，即使将其完全消除，156ms 的内存读取仍然存在。示意性加速只有：

\[
\frac{156+5}{156}\approx1.032\times
\]

反过来，如果是小型 MoE 模型，GPU 一次 decode 只需要 10ms，额外 host overhead 为 5ms，那么完全消除这部分开销，理论加速就能达到 1.5×。

所以我会把优化重点放在 **MoE、小模型、高并发、动态 KV cache 和低延迟推理**，而不是期待 OS-free 把单路 70B dense decode 提升几倍。

另外，已有 CPU/GPU 协同研究也表明，共享内存下让 CPU 参与 prefill 有时有效，但 decode 可能因为共享带宽竞争而没有收益。<Cite refs={["turn849413search8","turn849413search3"]}/>

## 5. 那完全不要 Linux，直接 Bare Metal 呢？

技术上可以构建专用的最小 OS 或 bare-metal 环境，但在现有 NVIDIA GPU 上代价很高。

你仍然需要 GPU firmware 初始化、驱动、MMU 和页表管理、CUDA 上下文、设备通信、中断及错误恢复。这些工作并不会因为不运行 Linux 就自动消失。

尤其是 CUDA 软件生态依赖 NVIDIA 驱动和用户态 runtime。真正移除 Linux，可能需要大量驱动移植或重新实现，未必能带来可观的 steady-state 性能收益。

我建议的实现顺序是：

| 阶段 | 实现 | 研究目标 |
|---|---|---|
| A | Linux + 现有 vLLM / TensorRT-LLM | 建立性能基线 |
| B | 静态内存池 + CUDA Graph + KV cache 预分配 | 测量内存管理成本 |
| C | GPU-resident scheduler + 共享内存控制队列 | 消除每 token 的 host 调度 |
| D | 单进程、精简 Linux、固定资源 | 测量剩余 OS 干扰 |
| E | 专用内存和设备管理机制 | 仅在前面测出显著瓶颈后尝试 |

其中 A 到 C 都可以在现有 Linux 上完成，不需要马上开发新 OS。

## 6. 对你四台 DGX Spark，我觉得还有更有意思的问题

如果考虑你现有的四台 Spark，问题就不止是如何减少单机调度开销。

四台 Spark 总共拥有 512GB 物理 DRAM，但它们并不是一个统一的 512GB UMA。每台 273GB/s 的本地内存带宽，而 200Gbps ConnectX-7 网络链路的理论单向上限只有 25GB/s，约为本地带宽的十一分之一。<Cite ref="turn108669search0"/>

因此，跨节点直接访问远端权重往往不划算。真正值得研究的是怎样让模型、专家和 KV cache 尽可能靠近实际执行它们的 GPU，同时协调四台机器的调度。

我觉得可以把研究问题定义为：

**Can a specialized inference runtime exploit hardware-coherent unified memory to eliminate host orchestration and dynamically co-schedule CPU/GPU work under shared memory-bandwidth constraints?**

它比单纯的 OS-less inference 更有意思，因为重点不再是删掉 Linux，而是重新设计计算、调度、内存之间的关系。

不过 Blink 已经研究了 CPU-free scheduling，SuperInfer (MLSys 2026) 研究了 Superchip 的 KV 内存调度，MoonBright 研究了 GPU-side page table 管理。因此，还需要找出具体未解决的机制，而不能只把这几个功能组合起来就声称有研究创新。<Cite refs={["turn849413search5","turn312709academia46","turn603641search0"]}/>

**我的建议是先在一台 Spark 上验证两个假设：**

第一，完全不经过 CPU 的 token-level control loop，究竟还能比高度优化的 CUDA Graph 推理减少多少延迟？

第二，利用 CPU/GPU 真正共享的物理内存，把 KV 管理、请求状态和内存生命周期设计成一个整体，能否比现有 GPU-centric 运行时获得更高的有效内存带宽、更低的 P99 延迟或更高的并发容量？

如果第一项收益很小，而第二项收益明显，那么论文的核心就应该是 **unified-memory-aware inference runtime**，而不是 bare-metal inference OS。<MemoryCite />


######## USER turn 2 [node 23] ########
所以是模型专用的 runtime，启动之后脱离 os 管理？工程最少？

(recap [node 32]: Worked for 30s)


######## USER turn 3 [node 33] ########
这样能不能有很大的收益？你想想 workload？不一定 spark，别的平台？

(recap [node 34]: Worked for 9s)


######## USER turn 4 [node 35] ########
npvelty？

-------- ASSISTANT [node 37] (106 chars) --------
我会按论文选题来判断：先核对现有 GPU-resident / CPU-free inference 工作，再找真正可能产生数量级收益的 workload 和硬件，最后区分“工程优化”和“能独立发表的研究问题”。

(recap [node 63]: Worked for 2m 50s)

-------- ASSISTANT [node 64] (7806 chars) --------
对。你要的是一种 **Bootstrapped Inference Runtime**：

**Linux 负责启动和初始化，之后模型运行尽量脱离 OS 的调度和管理。**

但从工程量最少的角度，我不建议真的关闭 Linux 或重写 GPU 驱动。更合理的是实现一个 **GPU-resident inference runtime**：Linux 仍然存在，但不再参与每个 token 的执行过程。

## 最小架构

```text
Linux（仅启动、维护）
  │
  ├─ 初始化 CUDA context
  ├─ 加载模型权重
  ├─ 预分配 KV cache / buffer
  ├─ 创建共享内存请求队列
  │
  └─ 启动 GPU persistent runtime
               │
               ▼
       GPU 常驻执行循环
       ├─ 读取请求
       ├─ 执行模型
       ├─ 更新 KV cache
       ├─ 生成 token
       └─ 写回结果
               │
               └── 持续运行
```

核心区别：

- **OS 不参与逐 token 调度**：不需要每生成一个 token 就让 CPU 提交下一批 GPU 工作。
- **模型内存长期驻留**：不再动态申请和释放主要 GPU 内存。
- **CPU/GPU 共享请求队列**：DGX Spark 的统一内存可以让 CPU 直接提交请求、GPU 读取。
- **Linux 仍保留驱动和资源所有权**：只从推理的 steady-state fast path 移除 OS/CPU。

这比真正的 bare-metal OS 简单很多，也更容易测量性能收益。

## 结论：有机会获得数倍甚至更大的收益，但单纯“启动后脱离 OS”已经不够新

我查了截至 2026 年 10 月的相关工作。我的判断是：

**真正值得研究的不是 OS-less inference，而是一个 workload-specialized、device-autonomous inference runtime。**

也就是不仅绕开 Linux 调度，而且让推理运行时根据具体 workload，重新决定计算由谁执行、数据放在哪里、何时调度，以及何时需要 CPU 介入。

已经有三个直接竞争的方向：

- <Link url="https://arxiv.org/abs/2604.07609" title="Blink (2026)"/>：SmartNIC + GPU 接管推理服务的稳态执行，最高报告 2.1× decode throughput、8.47× 更低的 P99 TTFT。
- <Link url="https://www.usenix.org/conference/osdi26/presentation/cheng" title="Mirage Persistent Kernel (OSDI '26)"/>：把模型推理编译成 GPU 常驻 megakernel，最高实现约 1.7× 的端到端延迟改善。
- <Link url="https://proceedings.mlsys.org/paper_files/paper/2026/hash/07fd64f9316f40193c6a4d87d8afa011-Abstract-Conference.html" title="SuperInfer (MLSys '26)"/>：已经专门研究 GH200 上的 CPU/GPU 内存协同、KV cache 和 SLO-aware scheduling。<Cite refs={["turn726632academia56","turn613151search3","turn561593search1"]}/>

所以，如果你的 proposal 是：

> Linux 初始化 GPU，然后 persistent kernel 自己执行模型，不再经过 host CPU。

我会给 **novelty：低**。Blink 已经非常接近这个定义。

但换一种 workload 和资源管理抽象，机会就不一样了。

## 1. 哪些 workload 最可能有很大的收益？

下面的潜力是研究假设，不是已经测得的加速比。

| Workload | 潜力 | 真正的瓶颈 |
|---|---|---|
| 高频、小模型、低 batch 推理 | 高 | 每次推理的 host 调度和 kernel dispatch |
| 多模型 / 多 LoRA / 多 agent 混合推理 | 很高，但未验证 | 模型切换、KV 驻留、动态调度、资源竞争 |
| MoE 的短 decode step | 高 | GPU 工作很短，CPU 控制成本比例高 |
| 实时语音、视频、机器人控制 | 很高 | 连续触发、同步和严格 deadline |
| 超长上下文、KV cache 超容量 | 有条件地高 | 数据放置、缺页、缓存搬运 |
| 单用户超大 dense LLM | 低 | 模型权重读取带宽 |

注意最后一项：如果每个 token 都要扫描几十 GB 权重，而 GPU 已经接近内存带宽上限，OS-less 基本不解决问题。

相反，**每次 GPU 只工作几十到几百微秒，却需要反复 CPU/GPU 同步**的场景，非常值得试。

## 2. 特别值得注意：GPUOS 已经覆盖了很大一部分想法

我还找到了 <Link url="https://arxiv.org/abs/2604.17861" title="GPUOS: A GPU Operating System Primitive for Transparent Operation Fusion"/>（2026 年 4 月），作者中包括 Yusheng Zheng 和 Andi Quinn。

它与这里讨论的设计非常接近：

- 一个长期运行的 GPU persistent kernel。
- Host-managed work queue。
- 通过 NVRTC JIT 编译并动态注入 GPU operator。
- 用 TorchDispatch 透明接入 PyTorch。
- 在大量小型 tensor operation 的 workload 上，相比普通 PyTorch 最高报告 **15.3× speedup**。<Cite ref="turn405556academia35"/>

这是比传统 LLM token decode 更有希望实现大幅加速的 workload。

但这个 15.3× 是特定小算子 workload 对普通 PyTorch 的结果，不能等同于比优化后的 CUDA Graph、MPK 或 TensorRT-LLM 快 15.3×。

既然已有 GPUOS 这样的机制，我觉得新工作不应该只做 GPU persistent execution。**应该进一步研究：如何把 GPUOS 式的执行机制提升为一个具有自主资源管理能力、专门面向某类模型 workload 的 runtime。**

## 3. 我认为还有哪些值得做的 novelty？

| 研究方向 | 新颖性判断 | 工程成本 |
|---|---|---|
| Linux 启动后 GPU 独立运行 | 低，Blink 已覆盖 | 中 |
| GPU persistent kernel 加速小算子 | 低，GPUOS / MPK 已覆盖 | 低到中 |
| GPU 自主管理多个模型及其执行依赖 | 中，有进一步研究空间 | 中 |
| GPU 自主管理统一内存中的权重、KV 和请求调度 | 中，有机会但相关工作密集 | 中到高 |
| 面向实时、多模型、动态控制流的 autonomous runtime | 中到高，取决于新机制 | 中 |
| 完全移除 Linux 和 GPU driver | 架构差异大，但不等于研究贡献 | 极高 |

我最看好两个具体方向。

### 方向 A：Autonomous Multi-Model Inference Runtime

让 GPU 不只是执行一个模型，而是执行动态的模型工作流。

例如：

```text
外部请求 / 传感器事件
          │
          ▼
 GPU-resident scheduler
          │
    ┌─────┴─────┐
    ▼           ▼
 Model A      Model B
    │           │
    └─────┬─────┘
          ▼
   动态判断下一步
          │
     ┌────┴────┐
     ▼         ▼
   Model C   Model D
     │         │
     └────┬────┘
          ▼
     输出 / 更新状态
```

所有模型长期驻留，GPU 直接执行跨模型调度、数据传递和状态管理。CPU 只负责外部事件和 GPU 不能执行的操作。

适合的 workload 包括实时语音处理、视觉感知管线、小模型路由、动态模型级联，以及多个模型协作的 agent 系统。

不过，这里也已有先例：2026 年的 Wave Persistent Kernel 正是针对连续语音模型提出的 GPU 常驻执行机制，其厂商报告在特定实时语音任务中支持 56× 的并发会话数。它还不是经过独立验证的通用结论。<Cite ref="turn405556search2"/>

因此，新意不能只是“执行多个模型”，而应当落在**GPU 自主处理动态工作流、模型间依赖、资源竞争及 deadline 调度**上。

### 方向 B：Device-Owned Inference Memory Runtime

我觉得这个更符合你对统一内存的兴趣。

在 GPUOS 中，GPU 负责执行，但内存仍由 PyTorch allocator 管理。<Cite ref="turn105523view1"/>

可以进一步变成：

```text
Linux: 初始化 GPU / 预留物理内存
                    │
                    ▼
       GPU-owned memory arena
       ├── Model weights
       ├── KV cache
       ├── Request state
       ├── Intermediate buffers
       └── Free memory pool
                    │
                    ▼
          GPU scheduler
          自主分配 / 复用 / 回收
```

这并不要求 GPU 自己修改 OS 页表。最小设计只需要 Linux 在启动时预分配并映射好内存，GPU 在这块 arena 内管理对象的生命周期。

可以研究模型权重、KV cache、执行队列之间的联合资源分配。

但边界也很明确：MoonBright（OSDI '26）已研究 GPU-side page-table construction；DirectKV（OSDI '26）已研究 GH200/GB200 的零复制 KV 访问；WiSP 也已研究 MoE expert 与 KV cache 竞争同一 GPU 内存预算。<Cite refs={["turn405556search0","turn561593search7","turn960510academia46"]}/>

所以仅仅实现一个 GPU allocator 并不够。需要证明设备自主调度与内存管理的联合设计，在某类真实 workload 上解决了现有系统没有解决的问题。

## 4. 如果换硬件，哪里最值得做？

<box gap={2}>
  <row align="start" gap={3}>
    <AsyncImage query="AMD Instinct MI300A APU accelerator module official product" aspectRatio="1:1" maxWidth="112px"/>
    <box flex="1" gap={1}>
      **<Entity category="product" value="AMD Instinct MI300A" disambig="AMD CPU GPU unified HBM accelerator"/>**

      128GB CPU/GPU coherent HBM3，5.3TB/s 理论带宽。

      我最看好的统一内存实验平台。CPU、GPU 共享物理 HBM，适合研究共享带宽竞争和零复制任务状态。缺点是 ROCm/HIP 的 device-side dispatch 方案需要额外验证。<Cite ref="turn726632search5"/>
    </box>
  </row>
  <divider color="subtle"/>
  <row align="start" gap={3}>
    <AsyncImage query="NVIDIA Grace Hopper GH200 superchip module official NVIDIA" aspectRatio="1:1" maxWidth="112px"/>
    <box flex="1" gap={1}>
      **<Entity category="product" value="NVIDIA GH200 / Grace Blackwell" disambig="NVIDIA coherent CPU GPU superchip systems"/>**

      CPU LPDDR 与 GPU HBM 是不同物理内存，通过 coherent NVLink-C2C 连接。

      适合研究跨内存层级的设备自主调度和 MoE expert / KV placement。相比 MI300A，数据位置更重要，也已有大量相关研究。<Cite ref="turn756636search3"/>
    </box>
  </row>
  <divider color="subtle"/>
  <row align="start" gap={3}>
    <AsyncImage query="NVIDIA Jetson AGX Thor developer kit official product" aspectRatio="1:1" maxWidth="112px"/>
    <box flex="1" gap={1}>
      **<Entity category="product" value="Jetson AGX Thor" disambig="NVIDIA embedded AI robotics compute system"/>**

      最高 128GB LPDDR5X、273GB/s。

      最适合实时机器人、多模态流式推理。研究收益应以 P99 deadline misses、并发会话容量和功耗衡量，而不只是 tokens/s。<Cite ref="turn756636search10"/>
    </box>
  </row>
</box>

## 5. 如何用最少工程验证它值不值得写论文？

先不写 OS，也不写完整 LLM engine。

我建议直接复用 GPUOS 式的 persistent execution 机制，做一个小型、可测量的原型：同一 GPU 上部署 2–4 个不同模型，运行具有动态分支和状态复用的事件工作流，分别测试 host-orchestrated 与 GPU-orchestrated 两种实现。

必须对比优化后的 CUDA Graph、GPUOS，以及适用时的 MPK 或其他专用 runtime，而不只是 eager PyTorch。

这里可以用一个简单的 Amdahl 上界来筛选 workload：

\[
S_{\max}=\frac{T_{\mathrm{GPU}}+T_{\mathrm{host}}}{T_{\mathrm{GPU}}}
\]

当不可重叠的 host overhead 只有总执行时间的 10% 时，完全消除它也只有 1.11×；要实现 2×，必须消除至少 50% 的原执行时间。这个公式只估算移除开销的收益，不包括缓存复用、计算融合等额外机制。

因此第一轮实验要测出每种 workload 的 host critical-path 时间、GPU 空闲间隙、内存带宽利用率、P99 延迟，以及常驻 scheduler 占用的 SM 资源。

顺便说一句，GPUOS 论文中把单操作约 8µs 降至 3.1µs，同时讨论了 15.3× 的 workload 加速。前一组数字本身只对应约 2.6×，所以后续实验应明确区分单操作延迟、整体吞吐和端到端收益的统计口径。<Cite ref="turn676984view1"/>

## 我的最终选题判断

我不会把论文命名为 *OS-less LLM Inference*。这个说法太容易被 Blink、GPUOS 和 MPK 覆盖。

更有潜力的命题是：

**Device-Autonomous Inference for Stateful, Dynamic Workloads on Coherent CPU–GPU Systems**

核心贡献应当是：一种让设备自主管理模型执行状态、跨模型依赖及共享内存资源的新抽象，并证明它能在 CPU 干扰、动态负载和严格延迟目标下，比现有 host-driven 与 GPU-resident runtime 都表现更好。

如果以最小工程量为第一目标，我会先选择**小模型的动态多模型工作流**，而不是重新实现一个完整的 70B LLM 推理引擎。前者更容易暴露 CPU/GPU 调度成本，也更容易确定新的 runtime 抽象到底有没有价值。


######## USER turn 5 [node 65] ########
这里是不是有一些不一致？宣传上面，和实际效果，我们确实是想要 启动之后，整个机器被我们的 runtime 完全接管？就叫 bare metal inference？也不一定只限定 gpu

(recap [node 82]: Worked for 1m 40s)

-------- ASSISTANT [node 83] (7206 chars) --------
**对，前面的设计确实存在概念和实际实现不一致的问题。** 我之前描述的主要是 *GPU-resident inference* 或 *OS-bypass inference*，而你现在提出的是更彻底的东西：

**Bare-Metal Inference：机器启动后，整个硬件平台由专用 inference runtime 接管，而不是由通用操作系统管理。**

而且不应该限定 GPU。CPU、GPU、NPU、内存、网络、存储都应该纳入同一个系统设计。

这个区别会直接改变研究问题、架构和 novelty。

## 1. 先明确：到底接管到什么程度？

| 方案 | OS 是否仍管理硬件 | Runtime 控制范围 | 算不算真正 Bare Metal |
|---|---|---|---|
| vLLM / TensorRT-LLM | 是 | 推理执行及模型资源 | 否 |
| GPU persistent kernel | 是 | GPU 上的部分执行循环 | 否 |
| DPDK + CUDA + CPU isolation | 是 | 绕过部分 OS 快路径 | 否，属于 OS-bypass |
| Linux 初始化，之后由专用内核接管 | 否，前提是完成设备和资源所有权转移 | 整台机器 | 是 |
| UEFI / firmware 直接启动 inference runtime | 否 | 整台机器 | 是 |

因此，**让 Linux 进入 idle 状态不等于脱离 Linux**。只要 GPU context、内存映射、IOMMU、设备中断和硬件资源的所有权仍依赖 Linux，就不能声称已经实现了完整的 bare-metal inference。

真正的目标应该是：

> Boot once, take ownership of the machine, and run inference without a general-purpose operating system.

Linux 可以作为启动阶段的辅助，但最终稳态系统不应该依赖它继续提供操作系统服务。

## 2. 现有 Bare-Metal AI 工作证明了这个方向，但也暴露了宣传与实测的差距

这次找到一篇与你设想高度重叠的工作：

**<Link url="https://arxiv.org/abs/2604.09565" title="AEG: A Baremetal Framework for AI Acceleration via Direct Hardware Access in Heterogeneous Accelerators"/>**（2026 年，AMD 等机构作者）。

AEG 把模型执行转换为低层硬件控制命令，使用专用 runtime 管理中断、DMA、内存和网络，不依赖 Linux 或 RTOS 参与执行。它在 AMD Versal AI Engine 上运行 ResNet-18。

论文报告 9.2× 更高的每 tile 计算效率、3–7× 的传输控制开销改善、某个完整初始化及执行流程 40× 的加速。

但是看论文 Table 3，会发现：

| ResNet-18 指标 | AEG Bare Metal | Linux + Vitis AI |
|---|---:|---:|
| AIE tiles | 28 | 304 |
| 相对推理延迟 | 1.18 | 1.00 |
| 每 tile 计算效率 | 9.2× | 1.0× |
| 延迟变异系数 CV | 0.03% | 0.63% |

**Bare-metal 的实际单次模型推理延迟反而比 Linux baseline 高约 18%。** 原因是两边使用了不同数量的计算资源与不同的映射方案。9.2× 是按每 tile 归一化的效率，不是模型端到端加速。<Cite ref="turn315385view0"/>

这篇论文很值得看，但也说明不能仅凭消除 OS 就声称模型推理会明显加速。

此外，完整 bare-metal 模型执行也不是空白领域：

- <Link url="https://iree.dev/guides/deployment-configurations/bare-metal/" title="IREE Bare-Metal"/> 已支持在没有 OS 的 CPU 平台上执行编译后的模型。
- <Link url="https://nightrun.io/" title="NightRun"/> 提供从 UEFI 启动的 CPU LLM runtime，作者公开了推理结果与 benchmark。
- <Link url="https://github.com/tomstuhl/agentos" title="AgentOS"/> 声称已在真实 AMD EPYC 服务器上实现 Ring-0 CPU LLM inference，但其性能数字仍是项目自身报告，缺少充分的独立验证。<Cite refs={["turn926523search0","turn392516search0","turn392516search2"]}/>

所以 **Bare-Metal Inference 可以作为系统的名称，但“无 OS 运行模型”本身已经不足以成为论文的主要创新。**

## 3. 真正的设计应该是 Inference Unikernel

我建议采用以下系统边界：

<box border radius="lg" padding={3} gap={2}>
  <box background="surface-secondary" padding={3} radius="md" align="center" gap={1}>
    **Firmware / UEFI / Bootloader**
    <caption>硬件发现、引导、可选模型预加载</caption>
  </box>
  <row justify="center" align="center" gap={2}>
    <icon name="arrow-down" color="secondary"/>
    <text color="secondary" size="xs">一次性 handoff</text>
  </row>
  <box border={{size:2,color:"info"}} radius="lg" padding={3} gap={3}>
    <box align="center" gap={1}>
      <title size="lg">Bare-Metal Inference Runtime</title>
      <caption>唯一拥有机器资源控制权的专用内核</caption>
    </box>
    <grid columns={2} gap={2}>
      {#each ["Inference scheduler","Model executor","Memory manager","Device drivers","Networking / I/O","Fault handling"] as item}
        <grid-item>
          <box background="surface-secondary" radius="sm" padding={2} align="center" justify="center" height="100%">
            <text textAlign="center" size="xs" weight="medium">{item}</text>
          </box>
        </grid-item>
      {/each}
    </grid>
    <divider color="subtle"/>
    <grid columns={3} gap={2}>
      {#each [{name:"CPU",icon:"cpu"},{name:"GPU / NPU",icon:"circuit-board"},{name:"NIC / SSD",icon:"network"}] as device}
        <grid-item>
          <box border radius="md" padding={2} align="center" gap={1}>
            <icon name={device.icon} size="lg"/>
            <text size="xs" weight="medium">{device.name}</text>
          </box>
        </grid-item>
      {/each}
    </grid>
    <box background="surface-secondary" padding={2} radius="sm" align="center">
      <text size="xs">统一的物理资源管理、执行与数据流控制</text>
    </box>
  </box>
</box>

这里没有通用的进程调度、文件系统、用户态服务或容器抽象。Runtime 仍然需要设备驱动、中断、内存保护及错误恢复，但它们都针对 inference workload 实现。

严格来说，它仍然是一个操作系统，只不过是高度专用的 **unikernel**。准确的宣传是 *No general-purpose OS in the steady state*，而不是完全没有任何 OS 功能。

### Linux 启动后再接管，可行吗？

可以设计，但不是简单地 `kexec` 一下就完成。

```text
Linux bootstrap
  │
  ├─ 加载模型权重到 RAM
  ├─ 探测硬件、配置启动参数
  ├─ 准备专用 runtime image
  └─ 交出控制权
          │
          ▼
  Inference Unikernel
  ├─ 接管 CPU、内存、设备中断
  ├─ 初始化自己的设备管理
  ├─ 恢复预留的模型数据
  └─ 独立处理 inference
```

Linux 已有 <Link url="https://cdn.kernel.org/doc/html/latest/core-api/kho/index.html" title="Kexec HandOver (KHO)"/>，支持在 kexec 过程中保存内存区域及部分系统状态。但它不是任意设备驱动状态的通用迁移机制。<Cite ref="turn871789search12"/>

**最大难点在 GPU。** NVIDIA 明确要求其 kernel-mode driver 运行并管理 GPU。假设 Linux 创建了 CUDA context，随后退出 Linux，不能指望 GPU context、设备页表和命令队列自动归新 runtime 使用。<Cite ref="turn926523search1"/>

你必须实现驱动接管、设备重新初始化，或者发明一种可靠的跨内核设备状态交接机制。后者本身就可能是研究课题。

相比之下，直接从 UEFI 启动专用内核，并在 `ExitBootServices()` 后接管平台，语义更干净。这也是 UEFI 规范定义的 OS 接管方式。<Cite ref="turn611996search0"/>

## 4. 真正的研究 novelty 应该是什么？

我会把贡献分成两个层次。

**系统层贡献：Whole-machine specialization**

不再让通用 OS 分别管理 CPU、GPU、内存和 I/O，而是把整个机器的资源管理与模型执行计划联合起来。

例如，一个视频推理 pipeline 可以让 NIC DMA 接收数据，CPU 做预处理，NPU/GPU 执行推理，NIC 直接发送结果。整个过程使用固定的 buffer 生命周期、预先安排的内存布局、必要的同步机制以及模型感知的优先级。

这不是简单绕开系统调用，而是**利用已知模型执行结构，减少通用资源管理机制的必要性**。

但这与 AEG 已有较大重合，所以还需要第二层贡献。

**机制层贡献：Model-aware machine control**

我更看好动态但具有可预测结构的推理 workload，包括实时多模型 pipeline、混合 CPU/NPU 执行，以及具有严格延迟约束的流式 inference。

与 AEG 这类面向编译后加速器控制序列的工作相比，你需要研究一种新的机制，例如：

- 将动态模型依赖、内存生命周期与异构设备调度联合优化。
- 根据模型执行阶段控制 CPU 核心唤醒、设备功耗状态与内存带宽分配。
- 在统一内存机器上，以模型对象及其生命周期而不是进程为中心组织资源。

这些方向并不能保证 novelty，但至少研究对象已经从“去掉 Linux”变成了“为什么特定推理 workload 值得拥有整个机器”。

## 5. 最少工程应该怎么做？

我建议第一个原型**完全不碰 GPU**，先验证真正的 whole-machine takeover。

<box gap={2}>
  <row align="center" gap={2}>
    <badge color="secondary">P0</badge>
    **x86-64 / QEMU：真正裸机执行**
  </row>
  UEFI 启动，退出 Boot Services，使用 IREE 的 bare-metal CPU runtime 或精简推理内核，完成模型推理；起初通过预加载输入和串口输出验证，不开发网络栈。

  <divider color="subtle"/>
  <row align="center" gap={2}>
    <badge color="secondary">P1</badge>
    **真实多核 CPU：接管资源**
  </row>
  增加 SMP、NUMA-aware memory arena、定时器和直接 NIC I/O。与 Linux 上经过 CPU pinning、预分配、优化调度的相同模型后端比较。

  <divider color="subtle"/>
  <row align="center" gap={2}>
    <badge color="secondary">P2</badge>
    **异构加速器：核心论文机制**
  </row>
  优先选择硬件接口相对开放、能够直接操作 DMA 和命令队列的 FPGA/AIE/NPU 平台，验证跨设备 model-aware scheduling。GPU 支持放在驱动和状态接管可行性明确以后。
</box>

这里最重要的 benchmark 不只是 tokens/s，而是端到端延迟、P99 jitter、每请求 CPU 时间、内存与 I/O 开销、能耗，以及 boot-to-first-inference。

必须使用相同模型、精度、算子实现和相当的硬件资源。否则容易重复 AEG 中“每 tile 效率改善很多，但模型延迟没有改善”的比较问题。

---

## 最终判断

我支持把项目叫 **Bare-Metal Inference**，因为它准确表达了你想实现的最终状态：**推理 runtime 就是这台机器的主控系统**，而不是 Linux 上的一个服务。

但我会把论文的研究问题写得更具体：

*Can an inference-specialized kernel replace general-purpose operating-system resource management and improve end-to-end efficiency across heterogeneous compute, memory, and I/O?*

这有一个必须先验证的前提：在 Linux 已经做了 CPU isolation、内存预分配、kernel bypass 和高效设备调度之后，通用 OS 抽象究竟还造成多少无法避免的损失？

如果损失很小，那么 bare-metal 可能只带来启动、资源占用和确定性方面的好处；如果存在跨 CPU、加速器和 I/O 的显著协调成本，就可能出现真正的系统级收益。

**我认为最有价值的路线是：先实现真正的 bare-metal inference，再研究模型专用的 whole-machine resource management。** 不要反过来把一个仍依赖 Linux 的 GPU persistent runtime 包装成 bare metal。


######## USER turn 6 [node 84] ########
做好是不是也可以变成一个很通用的 os 机制？很有影响力的项目？别人可以基于这个定制他们的 os？

(recap [node 86]: Worked for 10s)


######## USER turn 7 [node 87] ########
novelty 和相关工作的实现方式再看看

-------- ASSISTANT [node 88] (129 chars) --------
我会把相关工作分成三类核对：可定制 OS / unikernel 框架、绕过 OS 的高性能系统，以及真正面向 AI/推理的 bare-metal runtime。重点看它们的代码实现、设备所有权、扩展方式和实测边界，再判断还能做出什么可复用的 OS 机制。

-------- ASSISTANT [node 104] (170 chars) --------
目前最需要警惕的两篇是 AEG（2026）和 Wayfinder（EuroSys ’26）。前者已经把模型图编译成裸机设备控制序列；后者已经自动搜索和构建针对 workload 优化的 OS 配置。因此，“模型专用裸机 runtime”和“自动生成定制 OS”这两个宣传点都有直接先例。下一步要找的是它们没有解决的动态资源管理与跨设备机制。

(recap [node 123]: Worked for 2m 49s)


######## USER turn 8 [node 124] ########
我觉得对于 system 和 osdi 来说，将动态模型依赖、内存生命周期与异构设备调度联合优化。
根据模型执行阶段控制 CPU 核心唤醒、设备功耗状态与内存带宽分配。
在统一内存机器上，以模型对象及其生命周期而不是进程为中心组织资源。 都不是重点，重点是抽象层次不一样？现在的论文 argue 了吗

(recap [node 145]: Worked for 2m 26s)

-------- ASSISTANT [node 146] (10775 chars) --------
我重新查了相关工作。我的判断是：**这确实有机会从 Bare-Metal Inference 发展成一个通用的 OS 构建框架，甚至成为独立的开源基础设施项目。但“让别人组合组件，定制自己的 OS”本身已经不是新的研究贡献。**

真正有潜力的方向是：

**Workload-Defined Operating Systems：开发者描述工作负载、硬件资源和性能约束，系统自动生成或配置一个专用的执行环境，最终可以接管整台机器。**

Inference 可以是第一个应用，但框架不应该绑定 LLM、GPU 或 CUDA。它也可以用于实时机器人、网络数据处理、数据库、科学计算和其他长期独占硬件的服务。

这里要区分三个目标：

- **Bare-metal deployment**：最终产物能独立启动，不依赖 Linux。
- **OS construction framework**：开发者可以替换调度器、内存管理器、设备驱动和执行环境，构建自己的 OS。
- **Workload-driven OS specialization**：从程序的执行结构和资源需求出发，自动决定整个 OS 应该如何设计和运行。

前两个已有成熟先例；第三个如果能做到跨 CPU、GPU、NPU、NIC 的实际资源管理，而不只是选择编译配置，仍有值得研究的问题。

## 1. 最相关的已有系统：实现方式和与你的重叠程度

| 系统 | 实际怎么实现 | 对你的 novelty 威胁 |
|---|---|---|
| <Link url="https://unikraft.org/docs/internals/architecture" title="Unikraft"/> | 将调度器、allocator、网络栈等做成可替换 micro-libraries；Kconfig 选择组件，静态链接生成专用 OS image | **很高**：模块化定制 OS 已经实现 |
| <Link url="https://docs.sel4.systems/projects/microkit/" title="seL4 Microkit"/> | 用声明式系统描述定义 protection domains、共享内存、通信 channel；工具生成可启动的系统映像 | **很高**：从配置描述生成 OS 已经实现 |
| <Link url="https://asterinas.github.io/" title="Asterinas / OSTD"/> | Rust framekernel；底层框架封装特权和 unsafe 操作，上层用 safe Rust 实现 OS services | 高：可复用 OS 开发机制已有先例 |
| <Link url="https://arxiv.org/abs/2603.23425" title="Wayfinder (EuroSys '26)"/> | 输入 OS 参数空间和 benchmark，自动反复构建、启动、测量，通过 DeepTune 搜索配置 | **很高**：自动 workload-specific OS 优化已经实现 |
| <Link url="https://arxiv.org/abs/2604.09565" title="AEG (2026)"/> | 模型执行图 → Runtime Control Blocks → bare-metal executor → 硬件抽象层 | **极高**：专用裸机 AI 框架已覆盖 |
| <Link url="https://arxiv.org/abs/2604.07609" title="Blink (2026)"/> | SmartNIC 负责网络，GPU persistent scheduler 执行 CUDA Graph，host CPU 退出推理快路径 | 高：推理运行时自主接管快路径已覆盖 |

以上基于论文和官方实现说明，而不是仅凭项目名称判断。<Cite refs={["turn604386view4","turn431761search0","turn789618academia86","turn604386view1","turn604386view0","turn604386view2"]}/>

### 特别需要仔细看 AEG

它已经非常接近你最初的 Bare-Metal Inference 构想：

```text
ML / ADF Graph
      │
      ▼
RCB Toolchain
      │
      ▼
Runtime Control Blocks
      │
      ▼
Bare-Metal Runtime
 ├─ Executor
 ├─ Runtime Binding Layer
 ├─ In-Memory File System
 └─ Runtime Platform Management
      │
      ▼
Hardware Abstraction Layer
      │
      ▼
AMD Versal AI Engine
```

它的实现不是简单删除 Linux，而是明确替代了 OS 提供的部分服务。

RCB 内部是 `OP_REG_WRITE`、`OP_DMA_TRIGGER`、`OP_POLL_MASK` 等控制命令；RHAL 使用 C 函数指针表封装寄存器、DMA、同步和 cache 操作；RTPM 管理中断和轻量级 lwIP 网络服务。整个执行过程不需要 Linux 介入。<Cite refs={["turn911382view1","turn911382view2","turn911382view3"]}/>

这意味着：**“模型图转设备命令 + 硬件无关抽象层 + 没有 Linux 的推理执行”都不能再直接作为你的新颖性。**

但 AEG 仍然存在明确的边界：论文目前只在 AIE 平台验证了硬件抽象，主要运行单个静态计算图；动态多模型调度、资源隔离和多设备资源仲裁尚未实现。<Cite ref="turn911382view6"/>

还有一个重要的性能教训：AEG 报告 9.2× 的每计算 tile 吞吐效率，但 Linux/Vitis AI baseline 的原始模型推理延迟反而低约 15.3%（其速度约为 AEG 的 1.18×），因为两边使用了 304 和 28 个不同数量的 AIE tiles。这不能直接证明裸机让相同推理工作快了 9.2×。<Cite ref="turn911382view5"/>

## 2. 进一步搜索后，跨设备 DAG 调度和统一内存管理也不是空白

这里有三项之前遗漏的重要工作。

**<Link url="https://github.com/UA-RCL/CEDR" title="CEDR"/>（ACM TECS 2023）** 已经提供可扩展的 heterogeneous runtime。开发者提交 JSON DAG 和包含不同设备实现的 binary；Linux daemon 通过管理线程、各设备 worker 和可替换的调度算法，在 CPU、GPU、FPGA 之间分配动态任务。它在 Zynq、x86 和 Jetson 等平台有验证。<Cite refs={["turn992133search0","turn992133search3"]}/>

**<Link url="https://arxiv.org/abs/2507.20514" title="RIMMS"/>（2025）** 在 CEDR 基础上实现跨异构设备的内存抽象，跟踪数据最后由哪个设备更新，自动决定数据同步和传输，减少不必要的复制。它仍依赖宿主 OS 的资源管理和保护机制。<Cite refs={["turn201399academia12","turn201399search0"]}/>

**<Link url="https://pdos.lcs.mit.edu/papers/exo-sosp97/exo-sosp97.html" title="Exokernel / Xok / ExOS"/>（SOSP 1997）** 则是更早的基础先例：内核负责保护硬件资源，应用自己的 libOS 负责定义资源管理抽象。它已经明确提出让不同应用自行定制 OS 的思想。<Cite ref="turn413836search2"/>

这些工作使得下面几项都不能单独构成强 novelty：

- 开发者自己定制 scheduler、memory manager 和 I/O。
- 把应用转成跨 CPU/GPU 的任务 DAG。
- 自动跟踪异构设备的数据位置和生命周期。
- 静态构建专用 OS，或自动搜索最佳 OS 配置。

**真正没有被这些单项工作完整证明的，是能否将应用级资源需求直接转化为整台机器的管理与保护机制，在无通用 OS 的环境下同时支持动态工作负载。**

但这仍是一个候选研究空缺，而不是已经证明无人研究过的问题。

**我同意。前面把研究问题放在 KV cache、CPU 唤醒、内存带宽优化上，确实偏离了你真正想做的东西。**

对于 OSDI/SOSP，我觉得更有价值的切入点是：

> **为什么操作系统必须以 process、thread、virtual address space 和 device 为中心？如果一台机器只执行一种已知类型的 workload，为什么不能让 workload 本身决定 OS 的抽象？**

但重新核对论文后，我发现一个重要问题：**这个论点的几个版本已经被顶级系统论文明确提出过了。** 因此我们需要比“应用专用 OS”更进一步。

## 1. 现有论文是否已经这样 argue？

| 论文 | 核心 argument | 与你的重叠 |
|---|---|---|
| <Entity category="book" value="Exokernel" disambig="SOSP 1995 operating system architecture paper"/> (SOSP '95) | 传统 OS 强加的抽象限制应用；应该让应用自己决定资源管理抽象 | 很高 |
| <Entity category="book" value="PTask" disambig="SOSP 2011 GPU operating system abstractions paper"/> (SOSP '11) | GPU/加速器应该是 OS 的一等计算资源；以 dataflow graph 作为 OS 管理的对象 | **极高** |
| <Entity category="book" value="Arrakis" disambig="OSDI 2014 operating system control-plane architecture paper"/> (OSDI '14) | OS 只负责初始化、保护和控制平面，应用直接管理 I/O 快路径 | **极高** |
| <Entity category="book" value="Unikraft" disambig="EuroSys 2021 specialized unikernel paper"/> (EuroSys '21) | 应用可以组合不同 OS 组件，生成专用的可启动系统 | 很高 |
| <Entity category="book" value="AEG" disambig="2026 bare-metal AI accelerator runtime paper"/> (2026) | 不需要通用 OS，模型控制逻辑可以编译成裸机运行的硬件指令序列 | 很高 |
| <Entity category="book" value="Wayfinder" disambig="EuroSys 2026 operating system specialization paper"/> (EuroSys '26) | 不应该人工调节 OS，应该针对 workload 自动寻找专用配置 | 中高 |

依据各论文的摘要、设计论证及官方说明。<Cite refs={["turn841942search73","turn151061search8","turn151061search0","turn841942search76","turn841942search10","turn841942academia72"]}/>

尤其应该读 **PTask（SOSP '11）**，它可能比 AEG 更影响你的选题。

PTask 不是简单做一个 GPU scheduler。它明确提出让 **dataflow graph 成为 OS-managed object**，使内核能够看到计算依赖、管理不同设备、提供公平性和性能隔离，而不仅是分别调度 CPU threads 和 GPU commands。论文甚至报告特定应用中 5× 的吞吐改善。<Cite ref="turn151061search8"/>

所以“用模型计算图代替 process 作为 OS 资源管理中心”并不是全新的想法。

而 Arrakis 已经非常明确地提出：在普通执行过程中移除内核介入，只在初始化、资源重新分配等场景调用控制平面。<Cite ref="turn151061search10"/>

**这意味着 novelty 不能只来自改变抽象的名称，而必须来自新的抽象能够表达、保证或实现过去那些系统做不到的事情。**

## 2. 又找到三篇更直接的先例

之前的相关工作分析还低估了几个项目的重叠程度。

### EbbRT — OSDI 2016

<Link url="https://www.usenix.org/conference/osdi16/technical-sessions/presentation/schatzberg" title="EbbRT: A Framework for Building Per-Application Library Operating Systems"/>

这篇与你希望建立一个通用开源 OS 框架的目标几乎完全一致。

它提出：每个应用都应该能够构建自己的 OS，但传统做法需要太多内核工程。于是它设计了 Elastic Building Blocks (Ebbs)，让开发者替换、组合或移除 OS 组件，同时提供轻量级事件驱动 runtime。

它不仅是一个思想，还实现了运行 memcached 和 Node.js 的原型。<Cite ref="turn576319search0"/>

**因此，“让开发者低成本构建自己的专用 OS”已经是 OSDI 论文的明确贡献。**

### OmniX — HotOS 2017

<Link url="https://doi.org/10.1145/3102980.3102992" title="OmniX: An Accelerator-Centric OS for Omni-Programmable Systems"/>

这是一个尤其值得参考的 OS architecture argument。

OmniX 认为，未来机器中的 CPU、GPU、FPGA、SmartNIC 和存储侧计算设备都能执行程序，传统 CPU-centric OS 已经不适合。

它提出让加速器直接执行任务、访问 I/O 服务并协调其他加速器，而 CPU 主要负责设备配置、保护和监控。它是一篇架构探索论文，而不是已经完整实现的通用裸机 OS。<Cite refs={["turn378440search3","turn378440search8"]}/>

所以，“CPU 不应该是系统控制的中心”也早已有人明确 argue。

### Murakkab — OSDI 2026

<Link url="https://www.usenix.org/conference/osdi26/presentation/chaudhry" title="Murakkab: Resource-Efficient Agentic Workflow Orchestration in Cloud Platforms"/>

它已经把整个 agentic workflow 定义成一种声明式的系统抽象，能够统一考虑模型、工具、硬件和执行策略。

但它的实现位于云端 serving/orchestration 层，**并不替代底层 OS，更不接管物理机器**。<Cite ref="turn378440search1"/>

这恰好给出了我们需要区分的边界：

**应用级工作流抽象**和**机器级 OS 抽象**不是一回事，但它们也不能仅凭运行层级不同就被认定为新颖。

## 3. 我认为应该把论文主张改成什么？

不是：

> 我们为 LLM 设计了更好的 memory manager、scheduler 和 GPU runtime。

而是：

> **The operating system should be constructed around the execution semantics of a workload, rather than forcing workloads to execute within a predefined set of OS abstractions.**

但是，这句话本身仍然接近 Exokernel、MirageOS 和 EbbRT 的历史主张。

要真正推进一个抽象层次，我建议把系统设计区分为三代：

<box border radius="lg" padding={3} gap={3}>
  <box gap={1}>
    <text color="secondary" weight="medium" size="xs">传统 OS</text>
    **Application consumes OS abstractions**

    <text size="sm">应用调用预先定义好的进程、线程、文件、内存和设备接口；OS 决定如何执行</text>
  </box>
  <divider color="subtle"/>
  <box gap={1}>
    <text color="secondary" weight="medium" size="xs">Unikraft / EbbRT / MirageOS</text>
    **Application selects or composes OS implementations**

    <text size="sm">应用可以构建自己的 OS，选择组件，省去不必要的服务和抽象</text>
  </box>
  <divider color="subtle"/>
  <box gap={1}>
    <text color="secondary" weight="medium" size="xs">你可以探索的下一步</text>
    **Workload defines the machine's execution semantics**

    <text size="sm">开发者提供 workload execution contract；系统根据该契约构建可启动的执行环境，并让它获得所需的硬件控制权，而不要求它首先成为某个传统 OS 上的进程</text>
  </box>
</box>

这里第三代与第二代的边界仍需要证明。MirageOS 已经可以根据应用的模块依赖编译出独立 kernel，所以**仅仅将“组件选择”改成“编译 workload”仍然不够新**。<Cite ref="turn797637view2"/>

我认为更有希望的抽象是 **Machine Execution Domain**。

它并不只是 process 的另一个名字，而是一个可以表示整台机器执行语义的对象：它定义执行入口、硬件所有权、可调用服务、I/O 通路、保护边界及终止或恢复规则。这个对象不预设 CPU 必须是唯一的控制主体，也不预设 Linux 必须持续运行。

Inference 可以提供一种 domain，网络设备处理、数据库或者实时控制可以提供其他 domain。

真正值得研究的是：**同一套抽象能否生成多种具有不同资源管理语义、却共享一套可复用底层机制的 OS？**

## 4. 我更看好的 novelty：不仅构建专用 OS，还能交接整台机器

你最初提出的“Linux 启动后，整台机器由我们的 runtime 接管”，在这里可能成为区别于 EbbRT 和 Unikraft 的一个具体机制。

```text
Workload specification
          +
Hardware capabilities
          │
          ▼
     OS construction
          │
          ▼
  Specialized runtime image
          │
          ▼
    Bootstrap environment
          │
      Ownership handoff
          │
          ▼
  Workload-owned machine
  ├─ CPU
  ├─ Memory
  ├─ GPU / NPU
  ├─ NIC / Storage
  └─ Its own execution model
```

这不是单纯做一个 unikernel，也不是只让某个进程绕过内核，而是研究**如何把运行中机器的资源所有权从一个通用执行环境转移到另一个专用执行环境**。

现有 Linux 的 <Link url="https://www.kernel.org/doc/html/next/core-api/kho/index.html" title="Kexec HandOver"/> 已经提供内存状态交接基础；<Link url="https://kernel.org/doc/html/next/core-api/liveupdate.html" title="Live Update Orchestrator"/> 进一步讨论在内核更新时保留部分设备活动。因此，“handoff”也不是全新概念。<Cite refs={["turn904271search0","turn904271search3"]}/>

真正可能新的，是能否定义一套通用的、跨设备的 ownership contract，使开发者不需要为每种 workload 重新开发一整套初始化与设备接管逻辑。尤其是保持 GPU、NIC 的执行状态连续，这比单纯保留物理内存困难得多。

这条路线工程风险很高，特别是封闭的 GPU 驱动生态；但它至少对应一个具体、可验证的 OS 机制，而不是几个调度优化的集合。

## 5. OSDI/SOSP 级别，还需要回答什么？

我觉得评审最可能追问的不是“你比 Linux 快多少”，而是：

**What can a developer express or build with your system that cannot be expressed naturally with existing OS abstractions?**

如果答案只是“少写代码、性能更快、镜像更小”，EbbRT、Unikraft 已经做过。

如果答案是“开发者能够定义整台机器的 execution domain，并从同一种抽象构建出不同的、可独立启动和运行的专用 OS，包括受控的硬件所有权交接”，那么这才开始有一个区别于前作的研究问题。

但还必须证明它不是 EbbRT 的一层配置语言，或 PTask 的另一种 graph API。评价不能只拿 Linux 当 baseline，还应对比已有 OS construction frameworks，展示新的表达能力、可移植性、实现工作量以及可靠的 end-to-end 效益。

---

## 我的判断

**你的直觉是对的：研究重点应该是 OS abstraction，而不是把模型推理中的三个 subsystem 联合优化。** 但我也要修正之前的乐观判断：改变 OS 抽象、让应用定制 OS、让计算图成为一等系统对象，都已经有顶级论文明确提出。

我会暂时将项目定位为：

**Workload-Defined Operating Systems: From Application Semantics to Machine Ownership**

这个标题代表研究方向，不代表 novelty 已经成立。

接下来最值得投入的是明确一个很具体的问题：

**What is the minimal, reusable abstraction that allows a workload to become the operating system of a machine?**

如果你能给出一个与 Exokernel、EbbRT、MirageOS 和 PTask 都有实质区别的抽象，并通过真正的 machine takeover 实现它，我认为这才是有潜力冲击 OSDI/SOSP、同时发展成高影响力开源 OS 框架的核心贡献。


######## USER turn 9 [node 147] ########
The operating system should be constructed around the execution semantics of a workload, rather than forcing workloads to execute within a predefined set of OS abstractions. 不是，要模型特花，不是general 的，而且要支持真实 workload ，能上生产环境吧？可以是训推

-------- ASSISTANT [node 149] (198 chars) --------
明白，你要的是 **model-specialized OS**，不是通用的 workload-defined OS：以真实模型的训练或推理执行语义来设计整机 runtime，而且最终要能持续运行生产负载。我会重点核对现有 ML serving/training systems 与 bare-metal/unikernel 之间的边界，判断哪些部分已经有人做、哪些才可能成为 OS 级论文贡献。

(recap [node 165]: Worked for 1m 53s)

-------- ASSISTANT [node 166] (9102 chars) --------
你的意思应该是 **Model-Specialized Operating System**，而不是 Workload-Defined OS。

我觉得这个定位更准确，也更适合 OSDI/SOSP：

> **Modern AI models should not merely run as applications on a general-purpose OS. The model execution system should be able to specialize and take ownership of the machine itself.**

也就是说，目标不是让用户定制任意操作系统，而是为**真实 AI 模型的训练和推理**构建一个专用 OS：

- 模型执行是系统的核心职责，而不是普通用户进程。
- CPU、GPU、NPU、NIC、内存和存储由模型 runtime 统一管理。
- 可以启动后接管整台机器，不依赖 Linux 持续提供 OS 服务。
- 支持真实模型、真实数据、在线请求、分布式训练、故障恢复和长期运行。
- 最终能作为生产环境的 AI serving / training 基础设施，而不只是一个裸机 benchmark demo。

**这里真正值得研究的是：现有的 ML framework 已经逐渐承担了 OS 的职责，为什么还要在它下面保留完整的通用 OS？能否把两层系统合并，得到一种新的 AI-native machine architecture？**

但“AI 专用 OS”也已经有相关论文提出。你的贡献必须进一步明确：不仅设计 AI-centric resource scheduling，还要真正实现 whole-machine ownership，并能运行生产级工作负载。

## 1. 两篇最需要正面回应的现有工作

<box gap={3}>
  <row align="start" gap={3}>
    <box flex="1" gap={1}>
      **<Link url="https://arxiv.org/abs/2504.15465" title="LithOS: An Operating System for Efficient Machine Learning on GPUs"/>**

      <caption>SOSP 2025 · CMU / Meta</caption>

      通过 CUDA Driver API interposition、kernel slicing 和 GPU TPC 调度实现 GPU 资源管理，已经同时测试训练与推理模型，包括 TensorRT、TensorRT-LLM、PyTorch 等。

      它明确提出 GPU 需要 OS 级的资源管理，但**仍运行在 Linux、NVIDIA 驱动和 MPS 之上**。它是 GPU OS abstraction，并不是接管整个服务器的独立操作系统。<Cite refs={["turn533757search8","turn533757search1"]}/>
    </box>
  </row>
  <divider color="subtle"/>
  <row align="start" gap={3}>
    <box flex="1" gap={1}>
      **<Link url="https://arxiv.org/abs/2508.03676" title="MaLV-OS: Rethinking the Operating System Architecture for Machine Learning in Virtualized Clouds"/>**

      <caption>2025 · McGill University</caption>

      这篇甚至直接使用了 *ML-specialized OS* 的概念，提出 Micro-LAKE 微内核、内核空间 GPU 访问、MLaaS 模块及 GPU virtualization，明确针对 ML training 和 inference。

      但论文主要是系统架构愿景，尚未证明一个完整的生产级 OS。并且它仍面向虚拟机、hypervisor 和 ML-aware OS services，而不是让模型 runtime 替代整台物理机器的通用 OS。<Cite ref="turn980343view0"/>
    </box>
  </row>
</box>

这两篇工作意味着：

**“我们设计了一个专门运行 AI 模型的 OS”已经不是足够强的 novelty。**

不过，你的目标与它们仍有实质差别。你想把现有系统的两层：

```text
AI runtime
  ├─ vLLM / SGLang
  ├─ PyTorch / distributed training
  └─ CUDA / NCCL
           │
           ▼
General-purpose OS
  ├─ Processes and threads
  ├─ Memory and device management
  ├─ Network and storage
  └─ Fault management
           │
           ▼
         Hardware
```

变成一种直接拥有整机执行环境的专用系统：

```text
        Model / Training Job
                 │
                 ▼
       Model Execution Image
                 │
                 ▼
       Model-Specialized OS
       ├─ Model execution engine
       ├─ Native CPU/GPU control
       ├─ Network / collective I/O
       ├─ Persistent model state
       └─ Recovery and management
                 │
                 ▼
         Physical Machine
```

**这里的 OS 不只是管理模型，而是模型执行系统本身就是 OS。**

这会更接近你的原始想法，同时允许训练和推理使用同一套底层机制，但编译出不同的专用执行环境。

## 2. 更合适的核心抽象：Model Execution Image

我建议把 **Model Execution Image** 作为整个系统的核心，而不是传统的 process，也不是任意 workload DAG。

这个 image 不是一个 Docker image，也不只是编译后的模型权重，而是一个能够独立启动、运行模型，并管理其执行环境的系统映像。

<box border radius="lg" padding={3} gap={2}>
  <box background="surface-secondary" radius="md" padding={3} gap={1} align="center">
    **Model Definition**

    <text color="secondary" size="xs" textAlign="center">Architecture · Weights · Forward/Backward · Dynamic Shapes · Execution Constraints</text>
  </box>
  <box align="center"><icon name="arrow-down" color="secondary" size="lg"/></box>
  <box border={{size:1,color:"info"}} radius="md" padding={3} align="center" gap={1}>
    **Model OS Builder**

    <text color="secondary" size="xs" textAlign="center">Compiler + Specialized System Runtime + Hardware Backend</text>
  </box>
  <box align="center"><icon name="arrow-down" color="secondary" size="lg"/></box>
  <box background="surface-secondary" radius="md" padding={3} gap={2}>
    <box align="center" gap={1}>
      **Bootable Model Execution Image**
      <caption>Standalone machine runtime</caption>
    </box>
    <grid columns={2} gap={2}>
      <grid-item>
        <box background="surface" radius="md" padding={3} gap={1} height="100%">
          <text weight="medium" size="sm">Inference Mode</text>
          <text size="xs">Request serving</text>
          <text size="xs">Batching / Decoding</text>
          <text size="xs">KV state</text>
        </box>
      </grid-item>
      <grid-item>
        <box background="surface" radius="md" padding={3} gap={1} height="100%">
          <text weight="medium" size="sm">Training Mode</text>
          <text size="xs">Forward / Backward</text>
          <text size="xs">Optimizer / Gradients</text>
          <text size="xs">Checkpointing</text>
        </box>
      </grid-item>
    </grid>
    <divider color="subtle"/>
    <box align="center" gap={1}>
      **Minimal Machine Services**

      <text color="secondary" textAlign="center" size="xs">Memory · CPU/GPU Drivers · Network · Storage · Recovery</text>
    </box>
  </box>
  <box align="center"><icon name="arrow-down" color="secondary" size="lg"/></box>
  <box border radius="md" padding={3} align="center" gap={1}>
    **Physical Hardware**
    <caption>Runtime owns the machine after boot</caption>
  </box>
</box>

这样可以有一个很清晰的开发者体验：

开发者提供模型、执行模式和服务要求。系统通过已有 ML compiler、模型执行后端及专用 OS 组件生成可启动映像。模型权重和训练状态可以在启动或运行时加载，不必每次都重新编译进内核。

在稳态运行时，专用 OS 直接负责计算和 I/O。它不需要向模型暴露完整的 POSIX 进程环境。

**OS 的主要编程对象是 model execution，而不是通用应用程序。**

但底层仍可能实现线程、地址空间和设备队列；改变核心抽象不等于物理上删除这些机制。

## 3. 训练和推理为什么值得统一？

我认为可以共享 OS 底层，但不能假设它们能使用完全相同的 execution runtime。

| | 生产推理 | 模型训练 |
|---|---|---|
| 核心执行对象 | Request / Decode step | Training step |
| 长期状态 | Weights、KV cache | Weights、optimizer、gradients |
| 主要 I/O | 网络请求、token streaming | 数据读取、collectives、checkpoint |
| 关键要求 | 吞吐、P99、SLO | MFU、step time、恢复能力 |
| 需要的动态性 | Batching、序列长度、模型切换 | Shape、optimizer、分布式同步 |
| 故障处理 | 请求失败、重试、实例恢复 | Checkpoint、worker failure、restart |

如果希望它成为真实可用的 OS，我会把训练与推理作为**两个 execution profiles**，底下共享硬件管理、模型状态、网络与容错基础设施。

这也意味着不能只支持固定计算图。真实 LLM inference 至少要支持 continuous batching 和动态请求；训练需要支持权重更新、反向传播、优化器与跨设备通信。

已有 <Link url="https://iree.dev/guides/deployment-configurations/bare-metal/" title="IREE Bare-Metal"/> 可以在没有 OS 的 CPU 平台执行编译模型，但文档中的基础配置侧重单线程同步执行。这离生产级在线服务或分布式训练还有明显距离。<Cite ref="turn260826search0"/>

## 4. 真正的 OSDI/SOSP novelty 在哪里？

我会把核心问题定义为：

**Can we turn a real ML model into a self-hosting machine execution environment, eliminating the general-purpose OS boundary without sacrificing the capabilities required for production ML?**

注意，这里有三个必须同时实现的性质：

| 性质 | 现有相关工作 | 需要证明的新能力 |
|---|---|---|
| Model-native execution | vLLM、PyTorch、LithOS | 模型执行系统本身成为机器的主 runtime |
| Independent bare-metal execution | AEG、IREE bare-metal | 支持完整、动态、真实的大规模 ML workload |
| Production ML capabilities | Clockwork、Aegaeon、成熟训练框架 | 在没有通用 OS 的情况下保留可靠性、服务能力、恢复能力 |

AEG 已经实现裸机加速器模型执行，但验证范围主要是 ResNet-18。Clockwork 已经展示生产 trace 驱动的高可靠服务；Aegaeon 在实际模型市场完成了 beta 部署。它们分别覆盖了不同部分，并不能直接证明整套方案的可行性。<Cite refs={["turn980343view2","turn843848search13","turn416523search4"]}/>

所以最有说服力的贡献不是“实现另一个 bare-metal 推理引擎”，而是：

**定义并实现一个 model-native OS interface，使完整的模型服务或训练任务能够独立管理整台机器，同时保持真实生产系统所需的动态执行和可靠性。**

但仍要强调：实现难度更大不自动等于 novelty。论文还得证明这种 OS 边界带来了已有 ML runtime + Linux 无法轻易复制的能力或显著系统收益。

## 5. 工程上最难的部分仍然是 GPU

这里不能回避现实。

NVIDIA 官方软件栈仍由 CUDA 用户态组件和 GPU kernel-mode driver 共同构成。现有驱动依赖 Linux 及其设备、内存管理接口。<Cite ref="turn980343view5"/>

如果严格要求 Linux 完全退出，直接跑 CUDA 模型就不现实地简单。要么移植驱动所需的内核环境，要么自己实现设备管理接口，还需要处理固件与闭源组件的兼容性。

因此可以区分两种部署形态：

**Production-compatible ModelOS**：模型 runtime 是整机的主要控制平面，但暂时通过隔离的驱动域使用 Linux 驱动。可以较早兼容真实 CUDA 模型，但不能宣传为完全没有 Linux。

**True Bare-Metal ModelOS**：从 firmware 或 bootloader 进入专用 OS，由它直接拥有设备和资源，没有继续运行的 Linux 驱动域。这才满足你最初提出的严格定义，但需要可用的原生加速器后端。

我建议同时保留两种后端，共享上层的 model execution abstraction。这是工程实施策略，不应把两个部署形态混称为同一种 bare-metal 实现。

## 6. 能上生产，意味着最低验证标准也要改变

我不会用一个 QEMU 上的 toy Transformer 或单次 ResNet 推理作为主要实验。

比较合理的目标是：

| 阶段 | 真实 workload | 需要交付 |
|---|---|---|
| 第一阶段 | 7B–8B LLM 在线推理 | 真机启动、HTTP API、continuous batching、长时间运行 |
| 第二阶段 | 真实推理负载与流量 trace | P99、SLO、错误处理、模型重载、故障注入 |
| 第三阶段 | LoRA / full fine-tuning | Forward/backward、optimizer、checkpoint/resume |
| 第四阶段 | 多 GPU / 多节点训练 | Collectives、节点故障恢复、持续训练效率 |

第一、二阶段做到了，可以得到一个认真可用的推理专用 OS 原型；第三、四阶段才开始证明它可以作为通用 ML training/inference 平台。

对论文，重点不仅是和 Linux 做峰值性能比较，还要与经过优化的 vLLM、TensorRT-LLM 或成熟训练后端比较，证明系统的功能与可靠性没有因为移除 OS 而退化。

---

## 我建议的最终定位

<box gap={1}>
  <title size="xl">ModelOS</title>
  <text color="secondary" weight="medium">A Model-Specialized Operating System for Production AI</text>

  **核心论点：**

  *A machine dedicated to running AI models should not require a general-purpose operating system beneath its model execution runtime.*

  **核心研究问题：**

  *Can model execution itself serve as the operating-system abstraction, supporting real-world training and inference directly on physical hardware?*
</box>

我觉得这比之前的 *Workload-Defined OS* 明确得多，也比单纯的 *Bare-Metal Inference* 更有长期发展空间。

项目的通用性应该来自**支持不同模型、不同训练与推理任务、不同硬件后端**，而不是支持任意类型的应用程序。

**我的建议是：把 ModelOS 作为产品和开源平台愿景，把“生产级模型执行能否真正替代通用 OS”作为论文的主要研究假设。** 先证明这个假设，再从结果中提炼新的 OS abstraction 和机制。这样既保留了架构研究的高度，也不会让项目退化成只有 benchmark 的演示系统。


######## USER turn 10 [node 167] ########
工程上最难的部分仍然是 GPU
这里不能回避现实。应该是linux 是 bootloader，之后完全接管？这种场景下，比如 isolation / sched的单位也会变成 inference request 而不是进程

-------- ASSISTANT [node 168] (201 chars) --------
这个定义更明确了：Linux 只是 bootstrap 环境，真正运行时的调度、隔离和资源所有权都转给 ModelOS；`inference request` 而不是 process，成为主要的系统管理对象。我会核对两件事：Linux→专用内核的硬件交接能做到什么程度，以及 request-level isolation/scheduling 相比 vLLM、GPU OS 和已有微内核到底新在哪里。

(recap [node 185]: Worked for 1m 20s)

-------- ASSISTANT [node 186] (9112 chars) --------
**对，这才是我认为更有意思的 ModelOS 架构。** Linux 只负责 bootstrap，随后将机器控制权交给一个 model-native OS。它不再负责正常运行期间的调度、隔离、内存管理或设备访问。

你提出的第二点比“去掉 Linux”更重要：**操作系统的主要调度与资源管理对象，可以直接变成 inference request，而不是 process/thread。**

这不是把 vLLM 的 scheduler 搬到 kernel 里，而是重新设计整个系统的软件边界。

## 1. Linux 作为 bootloader，ModelOS 接管整台机器

<box border radius="lg" padding={3} gap={2}>
  <box background="surface-secondary" padding={3} radius="md" align="center" gap={1}>
    **Firmware → Linux Bootstrap**
    <caption>探测硬件 · 加载模型 · 准备内存 · 加载 ModelOS</caption>
  </box>
  <box align="center" gap={1}>
    <icon name="arrow-down" color="secondary" size="lg"/>
    <text color="secondary" size="xs">kexec / State handoff / Linux exits</text>
  </box>
  <box border={{size:2,color:"info"}} padding={3} radius="lg" gap={3}>
    <box align="center" gap={1}>
      <title size="lg">ModelOS</title>
      <caption>Owns the physical machine</caption>
    </box>
    <box background="surface-secondary" radius="md" padding={3} align="center" gap={1}>
      **Model-Native System Abstractions**
      <text size="xs" textAlign="center">Inference Request · Training Job · Model Instance · Execution State</text>
    </box>
    <grid columns={2} gap={2}>
      {#each ["Request Scheduler","Request Isolation","Model Memory","GPU / CPU Execution","Network & Storage","Recovery & Accounting"] as item}
        <grid-item>
          <box border radius="sm" padding={2} align="center" justify="center" height="100%">
            <text size="xs" textAlign="center">{item}</text>
          </box>
        </grid-item>
      {/each}
    </grid>
    <box background="surface-secondary" radius="md" padding={3} align="center">
      **CPU · GPU · NPU · NIC · Memory · SSD**
    </box>
  </box>
</box>

这条启动路径不是凭空设计的。<Link url="https://www.linuxboot.org/" title="LinuxBoot"/> 已经明确使用 Linux 作为 bootloader；Linux 的 <Link url="https://docs.kernel.org/admin-guide/mm/kho.html" title="Kexec HandOver"/> 也支持在内核切换期间保留指定物理内存和传递状态元数据。<Cite refs={["turn936306search9","turn936306search4"]}/>

不过需要精确定义接管语义：

- Linux 退出后，ModelOS 自己管理 CPU、中断、页表、IOMMU 和设备。
- 模型权重及部分数据可以通过预留物理内存交接。
- Linux 中的 CUDA context 不能假定直接继承；GPU 驱动状态交接需要额外机制，或者在 ModelOS 下重新初始化 GPU。
- 不需要保留 Linux 的 process、scheduler、VFS 等通用运行时抽象。

因此 **Linux-as-bootloader 是可行的设计路线，但任意 GPU 的无缝接管并不是现成能力**。

## 2. 更重要的改变：Request 成为 OS 的一等对象

传统 OS 的资源管理基本围绕进程和线程：

```text
Process
 ├─ Virtual address space
 ├─ Threads
 ├─ File descriptors
 ├─ CPU scheduling
 └─ Device access
```

而 ModelOS 可以直接围绕模型执行：

```text
Model Instance
 ├─ Shared read-only weights
 ├─ Request A
 │   ├─ Private KV / intermediate state
 │   ├─ CPU + GPU execution
 │   ├─ Network response stream
 │   ├─ Deadline / priority / quota
 │   └─ Cancellation / recovery
 │
 ├─ Request B
 │   └─ ...
 │
 └─ Request C
     └─ ...
```

其中 `Request` 不只是 serving framework 中的队列元素，而是 **OS-level execution and resource domain**。

| OS 能力 | 传统 OS | ModelOS |
|---|---|---|
| 调度 | Process / thread | Request、decode iteration、training step |
| 内存资源管理 | Process address space | Model instance + request-private state |
| 性能隔离 | Process / cgroup | Request / tenant SLO |
| 生命周期 | Process create / exit | Admit / suspend / resume / cancel / finish |
| I/O | File descriptor / socket | Request-bound input/output stream |
| 资源计费 | Process / cgroup | Per-request token、compute、memory、I/O |
| 故障恢复 | Process restart | Request retry、state rollback、job recovery |

这里需要区分**逻辑调度单位**和**物理执行单位**。LLM continuous batching 会让多个请求共享同一次 GPU kernel，不能简单地为每个 request 创建独立 GPU context。

ModelOS 可以把 request 作为逻辑资源所有者，将 decode iteration、kernel、CPU task 映射到硬件上。类似传统 OS 把多个线程映射到 CPU cores，但需要处理 GPU kernel 不一定支持细粒度抢占的问题。

## 3. 这对生产环境甚至有一个很强的 isolation argument

现在的 serving runtime 已经有 request-level scheduling，但通常不提供 request-level 的 OS 保护边界。

例如，vLLM 官方安全文档明确指出，同一 server process 内的不同租户共享缓存，不提供租户间的隔离保证。<Cite ref="turn308227search7"/>

而且刚刚发生了一个非常相关的真实事故。

<Link url="https://blog.cloudflare.com/kv-cache-exposure-remediation/" title="Cloudflare：2026 年 10 月 26 日的跨请求 KV cache 数据泄露报告"/>

Cloudflare 披露 GLM-5.3 的 SGLang 部署因长上下文场景下的 KV 管理和请求处理问题，在 2026 年 8 月 27 日至 9 月 9 日期间出现跨客户请求数据泄露，共影响 155 个响应。问题已经修复。<Cite ref="turn308227search6"/>

这恰好说明为什么 request-level isolation 不应只是一个方便的调度 API。

但需要避免过度宣称：给每个 request 一个独立的逻辑地址空间或 capability，并不会自动获得硬件级隔离。多个请求共享 GPU context 时，可信 GPU kernel 的越界访问仍可能破坏其他请求的数据。

我建议将 ModelOS 的保护机制分为两层：

**Request Domain**：隔离不同请求的 KV、intermediate buffers、生命周期及资源配额，确保取消一个请求不会错误地回收其他请求正在使用的状态。

**Tenant Protection Domain**：处理真正不互信的用户或模型代码。必要时使用硬件 GPU context、MIG 或更强的隔离手段，不能只依赖软件 allocator。

这两个抽象可以组合，但不能混为一谈。NVIDIA MPS 也明确指出，不同 GPU 地址空间不等于完全的 GPU 故障隔离。<Cite ref="turn892225search0"/>

## 4. Novelty：Request scheduling 已有，Request 作为 OS protection domain 才值得探索

这里必须直接回应现有工作。

- <Link url="https://www.usenix.org/conference/osdi22/presentation/yu" title="Orca (OSDI '22)"/> 已经提出 iteration-level scheduling。
- <Link url="https://www.microsoft.com/en-us/research/publication/serving-dnns-like-clockwork-performance-predictability-from-the-bottom-up/" title="Clockwork (OSDI '20)"/> 已经实现 request-level SLO 和性能隔离。
- <Link url="https://www.usenix.org/conference/osdi22/presentation/han" title="REEF (OSDI '22)"/> 已经研究推理任务的微秒级 GPU 抢占。
- <Link url="https://arxiv.org/abs/2504.15465" title="LithOS (SOSP '25)"/> 已经引入 GPU OS 资源管理、kernel atomization 和细粒度 GPU 调度。
- <Link url="https://arxiv.org/abs/2609.18112" title="FairInference (2026)"/> 甚至已经研究了多租户 LLM 的 token-level latency isolation。<Cite refs={["turn388634search0","turn388634search9","turn892225search1","turn936306academia52","turn308227academia57"]}/>

因此，单独做 request scheduler、请求资源隔离或者 model-aware memory management，都很难成为主要创新。

**潜在的差异是：整个 OS 都采用 model execution domain 作为核心抽象，而不是仅仅在 Linux 上方增加一个 model serving scheduler。**

这可以提出一个更有力度的研究问题：

> Can model invocations replace processes as the primary execution, scheduling, and protection abstraction of a machine specialized for AI workloads?

这比“我们把 Linux 换掉了”更像一篇 OS architecture paper。

但它还需要证明三件事：新的抽象确实改变了系统边界；能够提供跨 CPU、GPU、I/O 的一致资源语义；实际部署中，它比在 Linux 上增加一个服务层提供更好的隔离、故障边界或性能。

## 5. 如果还要支持训练，抽象可以再高一层

我不会强行把 training step 称为 request。更合理的是以 `Model Execution Domain` 为上层对象。

<box border radius="lg" padding={3} gap={2}>
  <box align="center" gap={1}>
    **Model Execution Domain**
    <caption>资源所有权 · 保护边界 · 生命周期 · 计费</caption>
  </box>
  <divider color="subtle"/>
  <grid columns={2} gap={2}>
    <grid-item>
      <box background="surface-secondary" radius="md" padding={3} gap={2} height="100%">
        **Inference Domain**

        <text size="xs">Request</text>
        <text size="xs">Token / iteration</text>
        <text size="xs">Private KV state</text>
        <text size="xs">Streaming output</text>
      </box>
    </grid-item>
    <grid-item>
      <box background="surface-secondary" radius="md" padding={3} gap={2} height="100%">
        **Training Domain**

        <text size="xs">Training job</text>
        <text size="xs">Step / microbatch</text>
        <text size="xs">Optimizer state</text>
        <text size="xs">Checkpoint / collective</text>
      </box>
    </grid-item>
  </grid>
  <box border radius="md" padding={3} align="center" gap={1}>
    **Shared ModelOS Mechanisms**
    <text size="xs" textAlign="center">Scheduler · Protection · Memory · Device Access · Recovery</text>
  </box>
</box>

这样 ModelOS 并不是一个通用 OS 框架，而是一个**允许开发者定制 AI model execution environment 的系统**。

## 6. 工程实现，我会把 Linux handoff 和 OS abstraction 分开

Linux handoff 是重要的部署机制，但不应该让它绑架整个项目。

最合理的工程路线是：

1. **先定义 Model Execution Domain**：模型、请求、训练任务各自拥有怎样的资源和保护边界。
2. **实现真正的 ModelOS kernel**：从 Linux 经 kexec 启动，Linux 退出；先验证 CPU、内存和 NIC 的独立资源管理。
3. **加入 accelerator backend**：ModelOS 必须拥有 GPU command queues、device memory mapping、interrupt/fault handling。可优先尝试移植已有驱动中相对 OS-independent 的组件，而不是自行实现所有 GPU 协议。
4. **运行真实 serving workload**：以连续 batching、KV reuse、请求取消、生产流量 trace 和故障注入验证 request domain。
5. **扩展 training domain**：支持模型权重更新、collective communication、checkpoint/recovery。

NVIDIA 开放 GPU 内核模块的代码中，确实区分了 OS-agnostic components 和 Linux-specific kernel interface layer，因此存在适配其他 OS 的结构基础。但这些组件仍依赖对应的 GSP firmware 和用户态驱动，并不意味着可以直接在新的内核上运行 CUDA。<Cite ref="turn388634search1"/>

对于生产环境，ModelOS 计算节点本身可以不运行 Linux；模型部署、集群控制、监控和故障替换仍可以由其他运行 Linux 的管理节点承担。**计算节点裸机运行与整个集群完全不使用 Linux，是不同的要求。**

---

## 我现在更认可的论文定位

<title size="lg">ModelOS: Rethinking Operating System Abstractions for AI Model Execution</title>

核心 argument 可以写成：

*General-purpose operating systems manage processes, threads, and devices, while modern AI systems manage model invocations, execution state, and accelerator resources. This mismatch forces AI runtimes to reimplement scheduling, memory management, and isolation above the OS.*

*We explore a model-native operating system in which model invocations become first-class execution and protection domains, and a specialized runtime takes direct ownership of the machine after boot.*

这才是你想要的抽象层次转变。

我认为这里还有一个很值得验证的深层假设：**AI runtime 之所以越来越像 OS，不只是因为 Linux 性能不够，而是因为 Linux 的资源所有权边界与 AI model execution 的实际边界不一致。**

如果能够通过设计和实验成立这个论点，ModelOS 就不只是 bare-metal inference optimization，而是一次 OS abstraction 的重新设计。这有 OSDI/SOSP 级研究的潜力，但目前还不能说 novelty 已被证明。


######## USER turn 11 [node 187] ########
然后也不需要用户态和内核态区分了理论上是把

(recap [node 195]: Worked for 29s)

-------- ASSISTANT [node 196] (4809 chars) --------
**对。沿着 ModelOS 的设计继续推导，甚至可以完全取消传统的用户态 / 内核态软件分层，把模型执行引擎和 OS 服务合并成一个单地址空间、单特权域的 runtime。**

这比之前的设计又前进了一步：

传统 Linux：

```text
User space
  ├─ PyTorch / vLLM
  ├─ CUDA Runtime
  └─ Model execution engine
          │
      System calls
          │
Kernel space
  ├─ Process scheduler
  ├─ Memory manager
  ├─ GPU / NIC drivers
  └─ Isolation mechanisms
          │
       Hardware
```

你想要的 ModelOS：

```text
Linux bootstrap → handoff → Linux exits

     ModelOS (single address space)
  ┌──────────────────────────────┐
  │ Model Execution Engine       │
  │ Request / Training Scheduler │
  │ Model State & Memory Manager │
  │ GPU / CPU / NPU Backend      │
  │ NIC / Storage Drivers        │
  │ Recovery & Isolation         │
  └──────────────────────────────┘
               │
     Direct Hardware Access
```

**不再有模型 runtime → syscall → kernel → driver 这条软件边界。**

模型执行代码、调度器、内存管理和驱动可以作为一个系统映像构建，并在同一特权级运行。

不过，有一个重要区别：

**取消 user/kernel separation，不等于取消 protection，更不等于取消资源隔离。**

对于真实生产模型服务，尤其是多租户环境，这会成为整个架构最值得研究的地方。

## 1. 这种架构已有先例，但不是针对 ML model execution

这点会直接影响 novelty。

<Link url="https://unikraft.org/docs/concepts/design-principles" title="Unikraft"/> 明确采用 single address space、single protection level，把应用和 OS 组件链接成一个系统。<Link url="https://www.usenix.org/conference/osdi20/presentation/boos" title="Theseus (OSDI '20)"/> 甚至让所有组件运行在同一个特权级，利用 Rust 的类型和内存安全保证隔离。<Link url="https://www.usenix.org/conference/osdi20/presentation/narayanan-vikram" title="RedLeaf (OSDI '20)"/> 则进一步研究不依赖传统硬件地址空间切换的轻量级 isolation domains。<Cite refs={["turn424082search1","turn424082search2","turn424082search6"]}/>

所以，**消除 kernel/user boundary 已经不是新颖性；真正的问题是模型执行需要什么新的系统边界。**

## 2. 我倾向于：Single Address Space + Model Execution Domains

例如，把一台专用模型服务器设计成：

```text
             ModelOS
       Single Privilege Level
       Single Address Space
                  │
    ┌─────────────┴─────────────┐
    │                           │
Model Instance A          Model Instance B
    │                           │
 ┌──┴──────┐                  Training
 │         │                   Job
Request  Request
   A        B
 │          │
KV A       KV B
 │          │
 └────┬─────┘
      │
  Shared Execution Engine
      │
  CPU / GPU / NIC
```

整个系统可以不使用传统进程，但不等于所有请求可以随意访问彼此的数据。

我会保留三种抽象：

| 抽象 | OS 语义 |
|---|---|
| Model Instance | 拥有模型权重、共享执行资源及长期状态 |
| Execution Domain | 一个 inference request，或者一个 training job |
| Execution Task | CPU task、GPU kernel、decode iteration、collective 等实际可调度工作 |

这里很重要的一点是：**Request 是逻辑上的调度和资源所有权单位，但不一定是硬件上的执行单位。**

例如 continuous batching 会将 32 个 request 融合进一次 GPU kernel。ModelOS 仍然可以独立记录每个 request 的配额、内存、deadline 和取消状态，但不能假设 GPU 能在同一个融合 kernel 内实现任意细粒度抢占。

## 3. Isolation 可以不用传统进程，但必须定义信任边界

如果运行的是固定且可信的模型代码，外部用户只能提交输入数据，我认为确实没有必要为每个 request 建立传统的进程或 CPU 地址空间。

可以采用 capability-based state ownership：

```rust
struct RequestDomain {
    id: RequestId,
    model: ModelHandle,
    state: RequestStateHandle,
    budget: ResourceBudget,
}

fn execute(req: &mut RequestDomain, engine: &mut ModelEngine);
```

模型执行函数只获取当前请求被授权使用的状态句柄，而不是任意物理地址。

但是要注意，**Rust 的安全类型本身不能约束任意 CUDA kernel 的设备内存访问**。如果多个请求共享 GPU context，可信推理 kernel 的错误仍可能发生跨请求内存破坏。NVIDIA 也明确区分了 GPU address-space isolation 与 fault containment。<Cite refs={["turn600172search0","turn600172search10"]}/>

因此可以采用分层方案：可信模型和可信 kernel 在单一执行环境中高效共享资源；对于不可信的用户模型、自定义算子或跨租户强隔离需求，则引入独立保护域，必要时使用 GPU context 或硬件分区。

这不需要恢复传统完整的用户态 / 内核态划分。

## 4. 对 OSDI/SOSP 更有价值的论点

我觉得我们现在可以把 argument 收敛为：

> **AI model runtimes have evolved into application-level operating systems, independently implementing execution scheduling, memory management, resource accounting, and isolation. We argue that dedicated AI machines should eliminate this duplicated OS structure and make model execution domains the fundamental abstraction of the system.**

核心不只是去掉 system call，而是消除两个相互独立的资源管理层：

```text
Before:
Model Scheduler → OS Scheduler
Model Memory Manager → OS Memory Manager
Model Isolation → Process / Device Isolation

After:
        ModelOS
  Model Execution Domains
  Unified Resource Ownership
  Direct Hardware Execution
```

这里的 *Unified Resource Ownership* 不要求取消所有硬件保护机制，而是取消模型 runtime 与底层 OS 之间不必要的管理边界。

不过，性能收益不能只从“没有 syscall”推导。一个优化充分的 vLLM 实例在稳态 decode 时本来就不需要每个 token 都通过系统调用进入内核。真正值得测量的是双层资源管理造成的冗余、GPU/CPU 执行路径中的控制成本，以及新抽象可以提供什么原先难以实现的隔离和生命周期语义。

## 5. 我认为最强的系统研究问题

**Can we replace the traditional process-centric OS with a single-address-space, model-native system where inference requests and training jobs are first-class execution and protection domains?**

这比单纯的 *Bare-Metal Inference* 更有 OS 研究价值。

但我还会增加一个必要条件：在不牺牲生产级可靠性的前提下，支持真实的多租户 serving，以及至少一种完整训练 workload。

这样你的主要贡献可以是新的 OS 抽象与架构，而不是某个模型跑快 20%。

**我认为最值得坚持的设计原则是：消除通用 OS 的软件抽象，不等于消除 OS 应当提供的保护、资源控制和故障恢复语义。** ModelOS 的创新应该是在没有传统 process/user/kernel 分层的情况下，以模型执行本身重新实现这些语义。


######## USER turn 12 [node 197] ########
怎么实现最 robost 和容易

-------- ASSISTANT [node 199] (104 chars) --------
我会按“最少工程量、真实模型可运行、最终 Linux 完全退出”来选实现路线。重点核对现成的 unikernel、模型执行库、kexec 交接机制，以及 GPU 驱动能否复用；这些决定了哪些设计真正容易落地。

(recap [node 219]: Worked for 1m 55s)

-------- ASSISTANT [node 220] (6772 chars) --------
我会选择一条路线：**不从零写 OS，不从零写模型推理引擎；把现有的裸机 OS 组件和模型执行引擎组合起来，只重新实现 ModelOS 特有的执行、调度和隔离抽象。**

而且，你之前的几个要求我建议保留：

- Linux 只负责 bootstrap，随后退出；ModelOS 获得整台机器的控制权。
- 单地址空间、单特权级，不再维持传统 user/kernel 软件分层。
- `InferenceRequest` 和 `TrainingJob` 是系统的一等执行对象。
- 支持真实模型、在线服务和长期运行，不能只在 QEMU 中做一个 demo。

**但有个工程现实：完整裸机接管、CUDA 兼容和生产可靠性，现在没有一套现成框架能让我们同时轻松获得。** 我建议先把 OS 架构和 model execution 做成可独立验证的两个模块，再处理 GPU 驱动。这不会改变最终目标。

## 1. 现成框架怎么选？

| 基础 | 有什么可以复用 | 主要问题 | 我的判断 |
|---|---|---|---|
| <Link url="https://github.com/theseus-os/Theseus" title="Theseus OS"/> | Rust 单地址空间、单特权级、内存管理、SMP、部分真实硬件支持 | 不是成熟生产 OS；C++ 模型引擎移植不直接 | 最贴合 OS 研究架构 |
| <Link url="https://github.com/hermit-os" title="Hermit OS"/> | Rust unikernel、C/C++ 支持、SMP、网络、引导器 | 主要依赖有限的设备驱动与运行环境 | 适合快速 unikernel 原型 |
| <Link url="https://unikraft.org/" title="Unikraft"/> | 模块化 OS、libc、POSIX 兼容性 | 官方仍将物理 bare-metal 支持列为开发工作 | 适合兼容性原型，不适合作为最终裸机基础 |
| <Link url="https://github.com/limine-bootloader/limine" title="Limine"/> + 自己的 Rust kernel | 直接控制 OS 架构，启动协议成熟 | SMP、NIC、内存管理、故障处理都需要集成 | 自主性最高，初期工程量较大 |

Theseus 已经在部分实际 x86 机器上启动过，不过官方仍认为它尚不成熟。Hermit 已具备 unikernel 运行所需的多项基础设施，但设备支持有限。Unikraft 官方则明确表示裸机支持仍在推进。<Cite refs={["turn475407search0","turn575705search7","turn665580search9","turn438501search0","turn438501search1"]}/>

**我会先用 Theseus 验证 OS 抽象，同时保持 ModelOS 的核心逻辑不依赖 Theseus。** 这样即使以后发现这些现成内核的兼容层太重，也不需要推倒 request scheduler、资源模型和执行引擎。

## 2. 最小可行架构：只新写 ModelOS Core

我建议将工程严格拆成三个独立层次。

```text
      Linux Bootstrap
             │
       kexec / handoff
             │
             ▼
    ┌─────────────────────┐
    │      ModelOS        │
    │                     │
    │  Model Instance     │
    │  Request Domain     │
    │  Training Domain    │
    │  Model Scheduler    │
    │  State Ownership    │
    │                     │
    │  Single address     │
    │  Single privilege   │
    ├─────────────────────┤
    │  Execution Backends │
    │  CPU / GPU / NPU    │
    ├─────────────────────┤
    │  Minimal OS Core    │
    │  Memory / SMP / I/O │
    │  NIC / Storage      │
    └─────────────────────┘
             │
        Hardware
```

这里有个工程原则：**ModelOS Core 不应该依赖 Linux，也不应该依赖某个具体 unikernel。**

可以在 Rust 中实现一套可复用的核心：

| 模块 | 需要自己实现吗？ | 策略 |
|---|---|---|
| Request / Job domains | 是 | ModelOS 的核心抽象 |
| Model-aware scheduler | 是 | 自主实现，与底层 CPU thread 调度分离 |
| Request-state ownership | 是 | Typed handles + arena allocator |
| CPU inference backend | 否 | 移植 IREE 或 GGML |
| SMP、页表、基础内存管理 | 否 | 先复用 Theseus |
| TCP/IP | 否 | 使用 smoltcp |
| NIC driver | 尽量不 | 最初限定一种硬件 |
| GPU driver | 最终需要适配 | 独立于 ModelOS Core |

<IreeBareMetalNote />

<text size="xs" color="secondary">IREE 的官方裸机 CPU 配置是单线程同步执行的起点，不是现成的生产 LLM 服务引擎；GGML/llama.cpp 则需要适配 C++ 运行时、线程、内存分配和文件加载。smoltcp 已经提供无需通用 OS 的 TCP/IP stack。<Cite refs={["turn870545search0","turn734023search0","turn734023search5"]}/></text>

## 3. Request Domain 怎么实现才 robust？

我不会一开始建立复杂的 capability kernel。先使用 **generational handles + ownership-checked memory arenas**。

例如：

```rust
struct RequestDomain {
    id: RequestId,
    model: ModelHandle,
    state: StateHandle,
    quota: ResourceQuota,
    status: RequestStatus,
}

trait ModelExecutor {
    fn execute_step(
        &mut self,
        request: &mut RequestDomain,
    ) -> ExecutionResult;
}
```

`ModelOS` 管理域和句柄的有效性，负责 admission、状态分配、配额、取消和资源回收。模型 executor 负责实际执行。

调度器可以在一个 kernel 中批处理多个 request，而无需给每个 request 创建独立线程或地址空间。

最初只支持**可信的模型 kernel 与模型代码**，请求输入可以不可信。这个边界很重要：软件 ownership checking 可以防止普通生命周期错误，但不能隔离任意恶意 GPU kernel 或 `unsafe` 代码。

所以我建议将强隔离的安全边界先放在 model instance / tenant 或物理节点级别，request 层实现状态与资源隔离。否则一开始就会陷入 GPU MMU 和细粒度抢占机制的研究。

## 4. Linux 交接：别从 GPU 状态迁移开始

最简单、可靠的版本应该是：

<box border radius="lg" padding={3} gap={2}>
  <row align="center" justify="between">
    **Linux bootstrap**
    <badge color="secondary">Temporary</badge>
  </row>
  <text size="sm">加载并验证 ModelOS、加载模型权重、准备保留内存、停止设备 DMA、完成交接</text>
  <box align="center" gap={1}>
    <icon name="arrow-down" color="secondary" size="lg"/>
    <caption>kexec + versioned handoff descriptor</caption>
  </box>
  <box background="surface-secondary" radius="md" padding={3} gap={1}>
    **ModelOS owns the machine**

    <text size="sm">重新建立页表、初始化中断和驱动，接管保留权重，开始处理请求</text>
  </box>
</box>

LinuxBoot 已经证明 Linux 可以作为 bootloader。`kexec-tools` 支持 x86 ELF、Multiboot 等目标格式；Linux KHO 则可以保留物理内存和携带状态描述，但自定义 ModelOS 必须实现对应的读取和恢复逻辑，不能直接假设状态自动继承。<Cite refs={["turn665580search0","turn320170search5","turn870545search1"]}/>

我会采用两个启动入口：先通过 Limine 直接启动 ModelOS 完成裸机调试；再加入 Linux → kexec 的启动路径。二者进入同一个 ModelOS 内核入口，使用适配后的统一 `BootInfo` 结构。

GPU 不应该在 Linux 阶段创建需要延续的 CUDA context。更安全的是让 Linux 只完成数据准备，交接时停止设备活动，随后由 ModelOS 自己初始化设备。

NVIDIA 开放驱动确实把部分逻辑分成 OS-independent 和 Linux-specific 层，但仍要求对应 GSP firmware 与用户态驱动组件。把它移植到新的 OS 是一个独立的大工程。<Cite ref="turn575705search0"/>

## 5. 真正生产可用，不意味着所有东西都要运行在 ModelOS 上

我会把外部管理和数据平面分离。

```text
  Conventional Linux control plane
  ├─ Model deployment / update
  ├─ API gateway / TLS / Auth
  ├─ Load balancing
  ├─ Monitoring
  └─ Failure recovery
                │
             Network
                │
       Bare-Metal ModelOS
       ├─ Request scheduling
       ├─ Model execution
       ├─ State management
       └─ Direct hardware I/O
```

ModelOS 计算节点完全不运行 Linux；外部管理节点仍可使用成熟的软件栈。

这不是架构妥协，而是可以大幅减小 ModelOS 必须实现的可信计算基础。节点崩溃时，外部控制平面通过 watchdog/BMC 重启到已知良好的启动映像，并把服务迁移到其他节点。

单特权级意味着一个驱动级错误可能导致整个节点失败，所以应将节点视为一个明确的故障域。生产化至少需要完整的请求超时、内存耗尽保护、故障注入、健康检查和远程恢复。

## 6. 我会怎样安排第一轮实现？

| 阶段 | 能力 | 验证标准 |
|---|---|---|
| P0 | Linux-hosted ModelOS Core | 请求生命周期、内存所有权、调度语义都可单元测试 |
| P1 | Bare-metal x86 ModelOS | 无 Linux 运行，CPU 多核推理成功 |
| P2 | Native NIC + 在线推理 | 真实 LLM、多请求并发、取消、状态回收 |
| P3 | Linux bootstrap → handoff | Linux 确实退出，ModelOS 独立管理设备 |
| P4 | 持续生产负载 | 长时间 soak test、故障恢复、服务 SLO |
| P5 | GPU / NPU backend | 原生驱动控制、真实异构模型执行 |
| P6 | Training domain | Forward/backward、checkpoint、恢复 |

我不会把 P5 作为 P0 的先决条件，否则 CUDA 驱动移植可能耗掉大部分研究时间，却还没有验证任何新的 OS 抽象。

同时，P2 的 CPU 推理可以是真实模型，但不能把它当成已经证明了现代 GPU LLM serving 的生产可行性。

## 7. 一个决定工程复杂度的选择

**不要重写 PyTorch，不要重写 vLLM，也不要企图兼容所有 Linux 程序。**

ModelOS 应该定义一套小型原生 API：

```rust
modelos::load_model(...)
modelos::admit_request(...)
modelos::execute(...)
modelos::suspend(...)
modelos::cancel(...)
modelos::release(...)
```

其中 `execute` 是可替换的模型后端，而不是硬编码到 OS 内核的具体模型实现。训练可以使用同样的资源和执行域接口，但具有独立的 job/step lifecycle。

这样可以将论文的主要工程集中在**模型执行对象如何替代传统进程抽象、由 OS 直接拥有资源**，而不是陷入 Linux ABI 兼容工作。

---

**最终建议：** 用 Rust 实现一个平台无关的 ModelOS Core，以 Theseus 为第一个裸机内核基础，先接 IREE/GGML CPU 后端与 smoltcp。Linux 仅负责 bootstrap，实际执行阶段完全退出。对外由普通 Linux 控制平面保证部署和故障恢复。

这条路线不是所有功能最快完成的路线，但在你的严格 bare-metal 目标下，它能把研究贡献与硬件驱动风险分离。

另外，**不要过早把单地址空间或无 syscall 当成主要性能贡献。** 最有价值的实验是证明 request/job-native OS 能够直接管理整机资源、提供可靠的请求生命周期和隔离语义，并且真实模型可以在这种系统上长期运行。相同 workload 在优化 Linux 基线下的表现，则决定这一架构是否真的值得替代现有系统。


######## USER turn 13 [node 221] ########
在linux 上面裁剪和写代码？

-------- ASSISTANT [node 223] (151 chars) --------
可以考虑直接基于 Linux 裁剪和改造，而且这可能是工程上更稳的起点。但要区分两种结果：**改造成模型专用 Linux**，还是 **Linux 启动后完全退出、由新内核接管**。前者能复用 GPU 驱动和训练框架；后者不能仅靠删掉 Linux 组件实现。我核对一下现有机制，再给你一条可执行的路线。

(recap [node 237]: Worked for 1m 1s)

-------- ASSISTANT [node 238] (3677 chars) --------
**对，而且我现在更倾向于直接从 Linux 裁剪、修改内核，而不是基于 Theseus 从头构建 ModelOS。** 这样可以最大限度复用成熟的内存管理、SMP、PCIe、网络、存储和 GPU 驱动。

我查到一个特别贴近你想法的项目：

**<Link url="https://github.com/unikernelLinux/ukl" title="Unikernel Linux (UKL)"/> — EuroSys 2023**

UKL 直接修改 Linux，让应用和内核链接进同一个 `vmlinuz`，应用运行在 Ring 0，能够跳过传统的系统调用边界。

论文报告基础改动约 **1,250 行代码**，支持物理服务器和虚拟机，也保留了 Linux 的大量设备驱动。<Cite refs={["turn629303search0","turn629303search1"]}/>

这基本证明了你设想中的一个关键工程路径是可行的：

```text
Firmware
   │
   ▼
Modified Linux Kernel
   │
   ├── Linux hardware initialization
   ├── CPU / Memory / PCIe / GPU drivers
   │
   ▼
ModelOS Runtime (Ring 0)
   ├── Model instance
   ├── Request / Training Job
   ├── Request-native scheduler
   ├── Request-native memory management
   └── Model execution backend
```

这里 **Linux 内核代码仍然存在，但传统 Linux 的应用执行抽象不再必须作为模型执行的主抽象**。

这和你先前提出的“Linux 只作为 bootloader，随后彻底退出”有区别：

- 如果要求 Linux 内核二进制和代码也彻底消失，就必须实现新内核并交接设备。
- 如果要求的是**不再有通用 OS 管理模型、不再经过传统 user/kernel 边界，由 ModelOS 主导整机运行**，那么修改 Linux 本身可能是更好的工程选择。

我认为第二种更容易做成可运行真实模型的系统，而且不必从一开始就承担全部驱动移植成本。

## 具体怎么做，我建议分三步

| 阶段 | 实现 | 工程难度 |
|---|---|---|
| 1. Minimal Linux | 裁剪 Linux，仅运行 ModelOS 服务，保留 CUDA/ROCm | 低 |
| 2. Linux-derived ModelOS | 参考 UKL，把模型 runtime 链接进内核，定义 request-native OS API | 中 |
| 3. 深度专用化 | 让 request/job 真正成为调度、资源所有权和生命周期管理单位 | 高，但也是主要研究贡献 |

第一步可用 <Link url="https://buildroot.org/" title="Buildroot"/> 生成极简 Linux 映像，保留必要的 GPU、NIC、NVMe 驱动以及模型执行依赖。它不需要完整的 Linux 发行版。<Cite ref="turn314387search0"/>

第二步我会研究 UKL 的代码，但不直接拿其旧版本作为生产基础。它的公开构建说明仍基于 Linux 6.3，尚不能假设现代 CUDA、PyTorch 或 vLLM 可以直接在 UKL 的 Ring 0 应用模型下运行。<Cite ref="turn138868view0"/>

值得注意的是，**已经有其他 unikernel 移植 NVIDIA CUDA 驱动的先例**。<Link url="https://nanovms.com/dev/tutorials/gpu-accelerated-computing-nanos-unikernels" title="Nanos GPU port"/> 把 NVIDIA core 和 UVM 驱动移植进 Nanos，能够使用 GPU。但它的公开实现主要围绕较旧的 NVIDIA 驱动及 Tesla T4，不能直接推断支持最新 GPU。<Cite ref="turn228189view0"/>

## 我会把 ModelOS 写成这样

```text
modelos/
├── kernel/
│   ├── linux/              # Linux-based kernel
│   ├── config/             # Model-specific Kconfig
│   └── patches/            # UKL-style integration
│
├── core/
│   ├── model.rs            # ModelInstance
│   ├── request.rs          # RequestDomain
│   ├── job.rs              # TrainingJob
│   ├── scheduler.rs        # Model-native scheduling
│   ├── isolation.rs        # Ownership / quotas
│   └── memory.rs           # Model state management
│
├── backends/
│   ├── cpu/
│   ├── cuda/
│   └── rocm/
│
└── image/
    └── builder/            # Generate bootable ModelOS
```

这里 Rust 的 `core` 可以先作为普通 Linux 库运行，测试 request lifecycle 和调度，然后通过适配层接入特权执行环境。不要一开始就把所有 runtime 代码移入内核。

### 论文 novelty 仍然要分清楚

UKL（EuroSys 2023）以及 <Link url="https://research.ibm.com/publications/a-linux-in-unikernel-clothing" title="Lupine（EuroSys 2020）"/> 已经研究了把 Linux 裁剪成 unikernel-like 系统，以及减少用户态和内核态切换。<Cite refs={["turn629303search2","turn228189search1"]}/>

所以你不能主要声称“我们让 Linux 和应用运行在同一个特权级”。

你真正可以提出的是：

**Linux 的底层硬件机制值得保留，但 process-centric execution model 不一定值得保留。**

具体而言，ModelOS 可以保留 Linux 的底层驱动、页表和中断机制，却把上层执行控制改成：

- `ModelInstance`：长期驻留的执行环境和共享资源。
- `InferenceRequest`：资源配额、调度决策、状态生命周期的单位。
- `TrainingJob`：训练状态、执行和恢复的单位。

底层仍可以使用 CPU threads 或 GPU command queues，但不再要求每个模型执行对象对应一个 Linux process。

这样才是对 OS abstraction 的实质改变，而非单纯删除 Linux 功能。

## 最终建议

**我会优先走 Linux-derived ModelOS，而不是重新写一个 OS。**

它有两个很大的优势：一是可以更早运行真正的 CUDA/ROCm 模型；二是能把研究工程量集中在 request/job-native OS 抽象，而非硬件初始化。

但要明确：这种方案保留 Linux 内核作为 ModelOS 的底座，**不是 Linux 退出后的独立新内核**。如果未来严格要求 Linux 代码也彻底退出，那仍需独立内核和驱动移植，无法靠裁剪完成。

更重要的是，我建议先回答一个实验问题：**当我们保留 Linux 驱动，但让整个模型执行系统运行在同一特权级，并按 request/job 而不是 process 管理资源时，能实现什么普通 Linux + vLLM 做不到的系统语义？**

这比马上把 Linux 删除到只剩几千行代码，更有机会形成 OSDI/SOSP 级的工作。


######## USER turn 14 [node 239] ########
也不需要 vllm？是不是可以考虑尽可能用 megakernel，在 load 期间完成？剩下用 rust for linux 写

-------- ASSISTANT [node 240] (147 chars) --------
可以考虑不依赖 vLLM，把模型在加载时编译成尽量融合的执行程序，运行期间只保留极小的请求管理和设备控制逻辑。不过我会重点核查两个风险：megakernel 能覆盖哪些动态推理行为，以及 Rust-for-Linux 能否承载 CUDA/ROCm 所需的部分，而不是把现有用户态驱动硬搬进内核。

(recap [node 254]: Worked for 1m 30s)

-------- ASSISTANT [node 255] (8188 chars) --------
**可以，而且我觉得这是目前最接近你目标的实现路线：ModelOS 不再依赖 vLLM，而是在模型加载阶段尽可能完成编译和执行规划，运行阶段只保留 model-native scheduler、状态管理与硬件执行。**

不过，我建议作一个重要调整：**使用 megakernel 作为模型执行后端，而不是强制整台系统或整个模型只能有一个 GPU kernel。**

这能兼顾高性能和生产环境所需的动态性。

## 1. 我建议的整体架构

<box border radius="lg" padding={3} gap={2}>
  <box background="surface-secondary" radius="md" padding={3} gap={1} align="center">
    **Model Load / Specialization**
    <text color="secondary" size="xs" textAlign="center">模型结构 · 权重 · 硬件能力 · Quantization · 执行模式</text>
    <divider color="subtle"/>
    **Model Compiler**
    <text color="secondary" size="xs" textAlign="center">Megakernel generation · Execution plan · Memory layout</text>
  </box>
  <box align="center"><icon name="arrow-down" color="secondary" size="lg"/></box>
  <box border={{size:2,color:"info"}} radius="lg" padding={3} gap={3}>
    <box align="center" gap={1}>
      <title size="lg">ModelOS</title>
      <caption>Linux-derived · Rust-based model-native control</caption>
    </box>
    <grid columns={2} gap={2}>
      {#each ["Request / Job Domains","Native Scheduler","State & KV Ownership","Admission / Isolation"] as item}
        <grid-item>
          <box background="surface-secondary" padding={3} radius="md" justify="center">
            <text size="xs" weight="medium" textAlign="center">{item}</text>
          </box>
        </grid-item>
      {/each}
    </grid>
    <divider color="subtle"/>
    <box background="surface-secondary" radius="md" padding={3} gap={2} align="center">
      **Specialized Execution Images**
      <row gap={2} width="100%">
        <box background="surface" flex="1" padding={2} radius="sm">
          <text size="xs" textAlign="center">Prefill kernels</text>
        </box>
        <box background="surface" flex="1" padding={2} radius="sm">
          <text size="xs" textAlign="center">Decode megakernel</text>
        </box>
      </row>
      <text color="secondary" size="xs">GPU / CPU / NPU backends</text>
    </box>
    <box align="center" gap={1}>
      **Linux hardware mechanisms**
      <caption>PCIe · MMU · DMA · NIC · GPU drivers</caption>
    </box>
  </box>
</box>

其核心是把过去散落在模型 serving framework 与通用 OS 中的控制职责，重构成一个专门管理模型执行的系统。

但这张图属于 **Linux-derived ModelOS**：Linux 内核机制仍然保留。如果你的最终要求是 Linux 彻底退出，就必须再替换这些底层机制，而不是仅靠 Rust-for-Linux 实现。

## 2. Megakernel 在模型加载阶段编译，非常合理

这方面已经有强有力的相关工作。

<Link url="https://www.usenix.org/conference/osdi26/presentation/cheng" title="Mirage Persistent Kernel（OSDI 2026）"/> 已经能够把 LLM 推理转换成 GPU megakernel，通过 SM-level task graph 执行融合后的计算，在论文测试中最高降低 1.7× 端到端推理延迟。<Cite ref="turn396080search3"/>

更值得注意的是它在 2026 年 9 月公布的 <Link url="https://github.com/mirage-project/mirage/issues/773" title="MPK Roadmap"/>：项目正在推进每个模型片段对应一个 persistent megakernel，静态编译 SM task placement，并通过 CUDA Graph 和 PDL 接入已有 serving engine。<Cite ref="turn528791search0"/>

所以我建议 ModelOS 使用类似下面的流程：

```text
Load model
   │
   ├─ Parse model graph
   ├─ Inspect GPU / CPU / memory topology
   ├─ Determine prefill / decode execution plans
   ├─ Compile specialized kernels
   ├─ Cache compiled binaries
   ├─ Allocate model weights / KV arena
   └─ Activate model instance
              │
              ▼
          Runtime
   ├─ Admit request
   ├─ Assign request state
   ├─ Schedule execution
   ├─ Execute compiled kernels
   ├─ Stream outputs
   └─ Reclaim request resources
```

模型加载期间可以花时间进行 compilation、autotuning、shape specialization 和内存布局优化。生产部署时还应支持离线预编译和持久化缓存，避免每次重启都重新编译。

**编译期决定模型算子如何执行；运行期决定哪些请求、何时、以什么资源执行。** 两者分开，比将所有请求处理逻辑硬编码进一个 megakernel 更可靠。

## 3. 但我不建议把所有剩余代码直接塞进 Rust-for-Linux

这里存在一个很具体的工程障碍。

Rust-for-Linux 是 Linux 内核开发语言支持，并不是可以直接调用 CUDA Runtime 的 Rust 环境。

NVIDIA 驱动实际上仍分成：

```text
CUDA host runtime / libcuda.so
          │
       ioctl / mmap
          │
NVIDIA kernel driver / UVM
          │
       GPU firmware
          │
         GPU
```

NVIDIA 的开源 kernel modules 并没有同时开放 CUDA 用户态驱动实现；CUDA Driver API 也依赖 context、module loading 和 host-side launch 等机制。<Cite refs={["turn157263search1","turn160185search1"]}/>

所以不能直接写一个 Rust-for-Linux 模块，然后在里面调用 `cuLaunchKernel()`。

另外，Rust-for-Linux 使用 `no_std`，现成的 compiler、CUDA libraries、tokenizer 和完整模型加载库也不能直接链接进去。<Cite ref="turn396080search11"/>

我的具体建议是：

| 组件 | 推荐实现 |
|---|---|
| 模型编译与优化 | 复用 Mirage MPK、Triton、现有 CUDA 编译工具 |
| Model loader | 普通 Rust / C++，启动阶段执行 |
| Request / Job domain | 独立的 Rust `no_std` core |
| 模型专用调度器 | Rust，先用户态验证，之后可接入内核 |
| 内存所有权、quota、资源策略 | Rust-for-Linux 模块 |
| GPU megakernel | CUDA / Triton / MPK |
| GPU 驱动与 kernel launch | 第一阶段沿用 NVIDIA 用户态及内核态驱动 |
| HTTP / tokenizer / 模型管理 | 小型 Rust 服务，后续按需要裁剪 |

这不要求 vLLM，但**第一阶段仍需要一个最小的用户态 GPU launcher**。

否则，你就得自己把 CUDA 用户态驱动的一部分功能迁入内核，工程成本会急剧增加。

## 4. Megakernel 也不应该覆盖所有执行阶段

我会在 load 阶段针对硬件生成几个高度专用的 execution plans。

| 阶段 | 更合适的方案 |
|---|---|
| 大 batch prefill | 优化后的独立 GEMM / Attention kernels，必要时分组融合 |
| 小 batch decode | 整层或跨层 megakernel |
| MoE decode | 融合 routing、expert execution 和通信，视拓扑决定融合范围 |
| Token sampling | 优先融合到 GPU 执行路径 |
| Continuous batching | Rust scheduler + 设备侧执行队列 |
| 动态请求加入/取消 | ModelOS request domains |
| 权重和 KV 分配 | Load 时预留大池，运行时管理对象生命周期 |

所有计算都强制融合成一个 kernel，可能带来寄存器压力、SM 占用下降、同步困难和动态 workload 适应性变差。

Mirage 的 roadmap 也正在采用按模型片段构建 megakernel、与 CUDA Graph 组合的策略，而非强制所有场景都使用一个巨型 GPU kernel。<Cite ref="turn528791view1"/>

另外，模型加载期间可以提前决定算法和内存布局，但**不能预先知道真实的请求到达时间、batch 组成和生成长度**。因此 request scheduler 不能完全编译掉。

## 5. 如果真的想去掉 vLLM，最少自己要写什么？

我建议先专注 inference，做一个最小的 ModelOS serving engine：

```text
modelos/
├── compiler/
│   ├── model_import/
│   ├── mpk_backend/
│   └── execution_plan/
│
├── core/                  # Rust, no_std-compatible
│   ├── model.rs
│   ├── request.rs
│   ├── scheduler.rs
│   ├── kv_arena.rs
│   └── resource_domain.rs
│
├── kernel/                # Rust-for-Linux
│   ├── admission.rs
│   ├── accounting.rs
│   └── device_control.rs
│
├── executor/
│   ├── cuda_launcher/
│   ├── megakernel/
│   └── cpu_backend/
│
└── server/
    ├── request_ingress/
    ├── streaming/
    └── tokenizer/
```

这里不需要 PyTorch 或 vLLM 参与每次推理的执行，但它们可以作为离线模型导入或对照测试工具。

最初要完成的功能并不少：continuous batching、paged KV 或等效缓存管理、sampling、请求取消、输出 streaming、OOM handling、正确的状态回收和模型加载。其中任何一个做不好，都会影响真实服务的可靠性。

Mirage 在 2026 年仍将 online serving、prefix caching、mixed prefill/decode 等功能列为持续开发项，这也说明 megakernel compiler 并不能自动取代整个 serving runtime。<Cite ref="turn528791search6"/>

## 6. 我认为最合理的三个工程里程碑

<box gap={2}>
  <row align="start" gap={2}>
    <badge color="secondary">M1</badge>
    <box flex="1" gap={1}>
      **ModelOS-Linux：真实模型、无 vLLM**

      用 Rust 实现 request-native runtime，Mirage MPK 作为 GPU backend，保留成熟 CUDA 驱动。模型在加载时 specialization，支持 7B/8B 真实在线推理。

      验证新的 ModelOS 抽象，而不只是性能。
    </box>
  </row>
  <divider color="subtle"/>
  <row align="start" gap={2}>
    <badge color="secondary">M2</badge>
    <box flex="1" gap={1}>
      **ModelOS-Kernel：Linux-derived OS**

      将 resource domains、scheduler policy 和部分设备管理逻辑迁入 Rust-for-Linux。研究模型执行如何直接成为 OS 的资源管理单位。

      对照 Linux + standalone Rust runtime，证明内核集成确实带来了新的能力或收益。
    </box>
  </row>
  <divider color="subtle"/>
  <row align="start" gap={2}>
    <badge color="secondary">M3</badge>
    <box flex="1" gap={1}>
      **ModelOS-Baremetal：独立接管硬件**

      Linux 负责 bootstrap，随后真正退出，由专用 ModelOS 接管。这里必须解决 GPU driver、command submission、memory mapping 和故障恢复，不能再依赖 Linux 的 CUDA context。

      这一步才是严格意义上的无 Linux 运行环境。
    </box>
  </row>
</box>

## 7. 对 OSDI/SOSP，我认为可以形成一个更清楚的论文故事

你的主要贡献不应该是编译出更快的 megakernel——MPK 已经在做这个。

而可以是：

**ModelOS: Specializing the Operating System Around Compiled Model Execution**

核心设计是：

- **Load-time specialization**：模型在部署时转换为一组针对硬件专门化的可执行计划及资源契约。
- **Model-native OS abstractions**：request/job 而不是 process 成为资源生命周期、调度和管理的主要对象。
- **Unified execution boundary**：模型执行系统与 OS 的管理层逐步融合，不再需要两套独立调度与资源所有权机制。

真正的研究问题是：**当模型的执行结构在加载阶段已经大部分确定时，是否还有必要保留一个完整、通用且与模型 runtime 分离的 OS 执行环境？**

这比“Linux + MPK + Rust”几个技术的组合更有说服力。但 OS 层级的收益必须通过实验验证，尤其要与已经使用 CUDA Graph、预分配内存和高效批处理的成熟引擎比较。

---

**我的工程建议是先不修改 GPU driver，也不要把模型 compiler 放进内核。** 先做独立 Rust ModelOS Core + MPK backend，在 Linux 上跑真实服务，再通过 Rust-for-Linux 逐步把关键的系统语义下沉。

如果第一版就能证明 request-native execution 和 load-time specialization 之间存在一种现有 serving engine + Linux 难以表达的资源管理机制，那么后面彻底移除传统用户态/内核态边界才有足够的研究动机。


######## USER turn 15 [node 256] ########
Linux 彻底退出，虚拟内存和 scheduler 和进程啥的都不用？我说的是在 linux 上面裁剪

-------- ASSISTANT [node 258] (151 chars) --------
明白，你说的是以 Linux **内核源码为材料做减法**：保留硬件初始化、驱动等可复用部分，删除不需要的通用 OS 机制，最终运行的是 ModelOS，而不是 Linux 上的服务。我之前把“裁剪 Linux”误解成精简发行版了。这里需要判断哪些机制真能删，哪些是 GPU 驱动等基础设施的隐含依赖。

(recap [node 271]: Worked for 1m 12s)

-------- ASSISTANT [node 272] (4090 chars) --------
对，我理解了。你说的是 **直接 fork Linux kernel 源码，把它裁剪成一个模型专用 OS**，而不是在 Linux 上运行 ModelOS，也不是开发一个全新的 kernel 再把 Linux 驱动移植过去。

这个方案是可以研究的，而且我认为比从零写 OS 更合理。

但要区分两个目标：

1. **删除 Linux 的通用 OS 抽象**：进程、用户态、POSIX 接口、通用进程调度、按进程组织的虚拟内存。这些可以作为裁剪目标。
2. **保留必要的硬件机制**：CPU 初始化、页表、物理内存分配、PCIe、DMA、IOMMU、中断、驱动及必要的异步执行机制。这些不能因为不需要进程就全部删除。

理想架构可以是：

```text
Firmware
   │
   ▼
Bootstrap Linux
   │  load ModelOS image
   │  load model / compiled kernels
   ▼
kexec
   │
   └── Bootstrap Linux exits completely
              │
              ▼
     ModelOS (Linux source fork)
     ├─ Model Instance
     ├─ Inference Request
     ├─ Training Job
     ├─ Model-native Scheduler
     ├─ Model Memory / State
     ├─ Megakernel Executor
     └─ Minimal hardware substrate
        ├─ CPU / SMP / IRQ
        ├─ Page tables / DMA / IOMMU
        ├─ PCIe / NIC / GPU drivers
        └─ Firmware interfaces
```

这里初始的 Linux 确实退出了。ModelOS 是另一个独立启动的 kernel，虽然部分代码来自 Linux。

Linux 的 `kexec` 和 Kexec HandOver（KHO）可以用于内核切换与部分内存状态保留，但 KHO 并不自动继承所有设备驱动状态。<Cite refs={["turn686256search0","turn686256search1"]}/>

**最重要的是：ModelOS 不再向模型提供传统 process/thread 抽象，并不要求底层完全没有 CPU 执行调度或虚拟地址转换。**

## 具体裁剪哪些 Linux 组件？

| Linux 机制 | ModelOS 的处理方式 | 现实难度 |
|---|---|---|
| `fork/exec`、ELF 用户程序加载 | 可以删除，不再启动普通用户进程 | 低到中 |
| POSIX syscalls、VFS、cgroups、namespaces | 不再作为 ModelOS 执行接口；按驱动依赖逐步裁剪 | 中 |
| 用户态 / 内核态切换 | 模型 runtime 可以全部运行在特权态 | 中 |
| Process address spaces、swap、COW | 模型不需要这些语义；可用固定内存区域替代 | 中到高 |
| Linux CPU scheduler、`task_struct` | 可以作为长期替换目标，但现有驱动高度依赖它们 | **很高** |
| `workqueue`、`kthread`、wait queues | 保留或重实现最低限度的异步执行功能 | 高 |
| Page tables、MMU、DMA、IOMMU | 必须保留必要的地址转换和映射能力 | 不建议删除 |
| GPU / NIC 驱动 | 尽可能复用，但需要处理它们的内核依赖 | 高 |

为什么 scheduler 不能直接删？

Linux 的 `workqueue` 使用 kernel worker threads，并与 Linux scheduler 协作；驱动本身也大量使用 `kthread`、阻塞等待、定时器等机制。即使没有任何用户进程，这些执行机制仍可能被驱动需要。<Cite refs={["turn149776search3","turn149776search4"]}/>

虚拟内存也类似。你可以不需要进程独立的虚拟地址空间，但 CPU/GPU 仍需要 page tables、DMA mappings，GPU 还可能依赖 UVM/HMM 或 ATS。NVIDIA 的 Unified Memory 文档明确描述了这些地址转换关系。<Cite refs={["turn799707search0","turn799707search3"]}/>

所以我的判断是：**可以删除 process-centric OS 的对外抽象，但如果要继续使用 Linux 驱动，最初仍应保留部分 Linux 内部机制。** 后续再把它们替换成更小的 ModelOS 实现。

## 我会怎么改 Linux 源码？

从 `init/main.c` 入手，在硬件、调度器和必要驱动完成初始化之后，进入 ModelOS runtime，而不启动传统的 `/sbin/init`。

概念上：

```c
start_kernel()
    -> initialize_arch()
    -> initialize_memory()
    -> initialize_cpu_and_interrupts()
    -> initialize_minimal_scheduler()
    -> initialize_required_drivers()
    -> modelos_init()
    -> modelos_run()
```

这是目标流程，不是可以直接替换的 Linux 启动代码。当前 Linux 的 `rest_init()` 还负责创建初始化任务和 `kthreadd`；驱动初始化也依赖它们。因此要调整初始化顺序，而不能只删掉调用。<Cite ref="turn138082search0"/>

在 Rust 这侧实现：

```text
rust/modelos/
├── model.rs
├── request.rs
├── training.rs
├── scheduler.rs
├── memory.rs
├── executor.rs
└── isolation.rs
```

最初通过 Rust-for-Linux 接口接入底层 Linux 机制。以后替换 Linux scheduler 或内存管理时，再把这些接口改成 ModelOS 自己的实现。

Rust-for-Linux 本身不是独立 kernel framework。它的大量 abstraction 是对 Linux C 内核 API 的包装，因此删除对应 Linux 机制后，也必须替换这些 Rust API。<Cite ref="turn686256search10"/>

## GPU 是唯一不能靠裁剪自然解决的部分

如果 ModelOS 不存在用户态，就不能直接依赖现在的 `libcuda.so` 调用路径。

NVIDIA 开源 kernel modules 仍明确要求匹配版本的 GSP firmware 和用户态 GPU 驱动组件。<Cite ref="turn799707search1"/>

因此需要两个独立的工作：

- Linux bootstrap 阶段编译模型 megakernel，生成可加载的 GPU binary，并保留模型权重。
- ModelOS 启动后初始化 GPU，建立自己的执行上下文和 command submission 通路，加载编译结果，再运行模型。

**不能假设 Linux 退出后，它之前创建的 CUDA context 还能继续使用。**

如果连 GPU 用户态驱动的执行逻辑都要删除，就需要移植或重新实现所需的设备控制部分。这是实现完整 NVIDIA GPU ModelOS 的主要障碍。

## 最终我建议的工程策略

我会建立一个 **Linux-derived ModelOS kernel fork**，分两次完成裁剪。

第一版保留 Linux 底层 `mm/`、`kernel/sched/`、`drivers/` 中必要的内部机制，但不运行普通用户进程；模型执行完全由 Rust ModelOS 控制。这样最有可能较早跑通真实 workload。

第二版才逐渐替换 `task_struct`、通用 CPU scheduler 和按进程组织的内存机制，改成专用的 event execution、model state arena、request/job scheduler。每删除一个 Linux subsystem，都对照实际驱动依赖验证。

这可以避免一次性重写过多东西。

**但我会设置一条硬性工程边界：如果要求完全删除 Linux scheduler、内存管理和进程基础设施，同时还要求原封不动复用 Linux GPU 驱动，那三者目前不能兼得。**

你真正值得做的系统研究，是证明在一个保留最小硬件机制的 Linux-derived kernel 中，**model request / training job 可以成为唯一对外暴露的执行和资源管理抽象**。底层是否还保留少量 Linux 内部结构，是可以逐步优化的实现细节，而不是必须在第一天完成的目标。


######## USER turn 16 [node 273] ########
怎样设计 head number 场景？最好？

-------- ASSISTANT [node 275] (149 chars) --------
我按论文里的 **headline number** 理解：怎样选一个真实、可复现的 workload，让 ModelOS 的架构优势形成最有说服力的核心实验数字。我会重点区分“去掉 Linux 本身的收益”和“模型专用执行系统的收益”，避免选出一个只是因为 baseline 太弱才显得快的场景。

(recap [node 290]: Worked for 1m 37s)

-------- ASSISTANT [node 291] (5761 chars) --------
如果你说的 *head number* 是论文里最醒目的 **headline performance number**，我建议不要把它设计成“ModelOS 比 Linux 推理快 10×”，而是：

**ModelOS 在相同硬件、相同模型和相同 P99 延迟约束下，能够处理多少倍的有效推理请求。**

最适合的指标是 **SLO-goodput**，即满足延迟目标的请求吞吐量。对于你这个 Linux-derived、模型专用、尽可能使用 megakernel 的 OS，它比纯 tokens/s 更能体现系统价值。

但想得到很大的 headline number，必须挑选 ModelOS 真正有优势的 workload，而不是计算和内存带宽已经饱和的 70B dense LLM。

## 1. 哪些场景最有希望？

| 场景 | 大幅改善的可能性 | 论文价值 | 竞争工作 |
|---|---|---|---|
| 短请求、高频、小模型或小型 MoE 推理 | 高 | 高 | Blink、MPK |
| 突发在线推理 + 后台训练共存 | 高 | 很高 | LithOS |
| 高频多模型推理流水线 | 高，但依赖实现 | 高 | GPUOS、MPK |
| 模型冷启动 / 切换 | 高，但容易产生不公平比较 | 中高 | Medusa、serverless 研究 |
| CPU-only 的微秒级模型推理 | 高，但模型代表性要论证 | 中 | UKL、Clockwork |
| 单用户大模型 dense decode | 低 | 中 | MPK、主流推理引擎 |

这里已有研究说明，系统级优化确实能带来很大数字：

- Blink 报告最高 2.1× decode throughput，以及 8.47× 更低的 P99 TTFT。<Cite ref="turn131815academia60"/>
- LithOS 在 inference colocation 上报告最高约 13× 更低的 tail latency（相对 NVIDIA MPS），但相对更强的研究基线，增益明显缩小。<Cite ref="turn131815academia62"/>
- MPK 已经通过 megakernel 实现最高 1.7× 的端到端推理延迟改善。<Cite ref="turn224080search5"/>

这些都是**竞争工作已经测得的结果，不是 ModelOS 的预期性能**。

如果你直接拿 Linux + PyTorch eager execution 和 ModelOS megakernel 比较，可能产生非常漂亮的结果，但 OSDI 评审很容易指出：提升来自 megakernel，而不是 OS 架构。

因此我会把主实验放在 **真实生产型混合负载下的 SLO-goodput**，另用严格的消融实验识别 OS 专用化的独立贡献。

## 2. 我最推荐的主实验：短延迟推理 + 后台训练 + 真实突发流量

<box border radius="lg" padding={3} gap={2}>
  <row align="center" justify="between">
    <text weight="medium">实验配置</text>
    <badge color="secondary">建议主场景</badge>
  </row>
  <box background="surface-secondary" padding={3} radius="md" gap={1}>
    **在线推理：Llama 3.1 8B**

    <text size="sm">真实请求长度分布、continuous batching、短输出与长输出混合、请求取消和超时</text>
  </box>
  <box align="center"><icon name="plus" color="secondary"/></box>
  <box background="surface-secondary" padding={3} radius="md" gap={1}>
    **后台训练：1B–3B LoRA fine-tuning**

    <text size="sm">同一 GPU 上持续训练，具有真实 forward/backward、optimizer step 和 checkpoint</text>
  </box>
  <box align="center"><icon name="arrow-down" color="secondary"/></box>
  <box border={{size:1,color:"info"}} padding={3} radius="md" gap={1}>
    **同一台 H100 80GB 服务器**

    <text size="sm">比较原生 Linux serving 与 ModelOS 的资源管理、执行调度及硬件控制</text>
  </box>
</box>

为什么这样选？

第一，Llama 3.1 8B 有标准化 MLPerf 推理测试。可以使用 interactive 场景中的 500ms TTFT 和约 30ms/token 的目标作为参考，而不是自己随意选择一个非常宽松的 SLO。<Cite ref="turn306648search1"/>

第二，使用 <Link url="https://github.com/HPMLL/BurstGPT" title="BurstGPT 真实推理 trace"/> 重放请求到达时间和输入/输出长度。它公开了约 529 万条真实记录的早期数据集及后续扩展版本，能够覆盖 burstiness，而不是只使用稳定 Poisson 请求。<Cite ref="turn131815search3"/>

第三，训练和推理共享 GPU 时，资源管理与优先级问题会真正显现。尤其当你希望 `InferenceRequest` 与 `TrainingJob` 成为 OS 资源对象，而不是两个 Linux process 时，这是一种自然的验证场景。

需要强调：LithOS 已经研究 inference/training colocation，所以这个场景**有评价价值，但本身不是新的研究问题**。

## 3. Headline number 应该怎样定义？

我建议主指标写成：

\[
G_{\text{SLO}} =
\max_{\lambda}
\left\{
\lambda :
\begin{array}{l}
P99(\mathrm{TTFT})\leq L_1\\
P99(\mathrm{TPOT})\leq L_2\\
T_{\text{train}}\geq \alpha T_{\text{solo}}\\
\mathrm{error\ rate}\leq \epsilon
\end{array}
\right\}
\]

其中 \(\lambda\) 是每秒请求到达率，\(T_{\text{train}}\) 是训练吞吐量。训练吞吐保留比例 \(\alpha\) 应该在多个预先设定的值上测试，例如 70%、80%、90%，而不是只挑一个有利于 ModelOS 的值。

最后的 headline 形式可以是：

> ModelOS achieves **X× higher inference SLO-goodput** while preserving the same background training throughput.

这里的 X 必须实测，不能预设。

还有一个更能体现 isolation 的数字：

> **Y× lower P99 request latency under inference-training interference**, at matched inference throughput and training progress.

这比只报告没有资源竞争时的最高 tokens/s 更像系统论文的结果。

## 4. 必须有四组消融，否则很难证明 OS 的贡献

| 实现 | OS | 执行引擎 | 目的 |
|---|---|---|---|
| A. 生产基线 | Linux | 优化后的 vLLM / SGLang | 判断真实使用价值 |
| B. Megakernel baseline | Linux | MPK + 同一套 request runtime | 排除 megakernel 的收益 |
| C. ModelOS userspace | Linux | 与 D 相同 | 排除执行算法差异 |
| D. ModelOS kernel | Linux-derived ModelOS | 与 C 相同 | **测量 OS 架构本身的贡献** |

另外，针对混合训练/推理场景，应在可复现的配置下加入 LithOS 作为竞争基线；针对 CPU-free 推理路径，应比较 Blink 的公开结果或可运行实现。

这个消融非常重要：

- A → B 很大，只能说明 megakernel 有效。
- B → C 很大，说明 model-native runtime 有效。
- C → D 很大，才有证据说明将模型执行与 OS 合并带来了额外收益。

如果 C 和 D 几乎一样快，就不应该把 headline performance 归因于删除进程、用户态或内核态边界。

## 5. 我还会设计两个辅助场景

**场景二：高频短请求，验证单地址空间的收益。**

采用已经在实际服务中使用的分类、ranking 或小型模型，运行真实网络 RPC，确保每次模型计算非常短。比较 Linux/TensorRT、Linux/MPK、ModelOS 的端到端 P50、P99 和 QPS。

这最容易暴露 CPU、网络和 GPU dispatch overhead，但也最容易被指出只是已有 kernel-bypass 和 persistent-kernel 技术的重现。

**场景三：模型加载到首个成功响应。**

模型离线编译好 megakernel，机器启动后直接进入专用执行环境，测量从启动到模型 ready，以及从 ready 到首个 token 的时间。

2026 年微软的一个 Llama 3.1 8B 实验中，vLLM 初始化就用了约 176 秒；但这包括编译、CUDA Graph capture 等，不是 Linux 启动本身的成本。<Cite ref="turn344691search3"/>

因此要分别报告 Linux 启动、模型权重加载、编译、GPU 初始化和首次请求的成本。不能让 ModelOS 使用预编译权重和 warm cache，却要求 baseline 每次重新编译、下载模型。

这个场景可能得到很大的数字，但我不会把它作为唯一 headline，因为它太容易被更轻量的 Linux serving engine 改善。

## 6. 如何决定哪个场景真正值得做？

我建议第一轮先不 fork Linux，直接在相同 GPU kernel 下做一组 bottleneck profiling。

测量 GPU 实际计算时间、host orchestration 时间、CPU/GPU 同步、网络收发和请求等待。如果大部分延迟来自 GPU memory bandwidth，那么 ModelOS 的架构很难在这个场景取得显著加速。

如果主要损失来自跨层资源协调，而且在 Linux 上做 CPU pinning、CUDA Graph、kernel bypass 后仍然存在，那么才值得把相应机制真正移入 ModelOS。

一个有用的停止条件是：**假如完成了相同的 megakernel 和 request scheduler 后，Linux 用户态版本与内核版本端到端性能差距只有几个百分点，就不要继续为了追求性能数字删除 Linux 子系统。** 可以转而验证新的资源保护语义和生产可靠性，但必须调整论文的主要主张。

---

## 我的选择

我会这样组织最终论文的 evaluation：

<text weight="medium">Figure 1（主结果）</text>：真实 BurstGPT 流量下，随着 background training 强度变化，ModelOS 与强基线的 SLO-goodput 曲线。

<text weight="medium">Figure 2（机制验证）</text>：相同模型编译结果下，逐步消除 host orchestration、传统 OS 调度路径和 request 状态管理边界，分别带来多少改善。

<text weight="medium">Figure 3（系统通用性）</text>：在另一类真实模型（例如小模型在线推理或推荐模型）上验证，而不是只对 8B LLM 特化。

<text weight="medium">Figure 4（生产能力）</text>：长时间持续服务、请求取消、故障注入、checkpoint/recovery，以及不同租户的状态隔离。

**如果目标是 OSDI/SOSP，我认为最值得追求的是“相同 SLO 下，每台机器能承担更多真实模型工作”，而不是“去掉 Linux 后单次推理快多少”。** 前者既能产生有商业意义的 headline number，也能让你的模型专用 OS 抽象在真实生产条件下接受检验。


######## USER turn 17 [node 292] ########
竞争工作 bdaseline？

-------- ASSISTANT [node 293] (120 chars) --------
我会按“必须直接跑的 baseline”和“论文中必须讨论、但不一定能公平移植的竞争工作”来筛选，并核对公开代码及支持的硬件。特别要避免把 ModelOS + megakernel 对比普通 vLLM，然后把编译器的收益算成 OS 的贡献。

(recap [node 306]: Worked for 48s)


######## USER turn 18 [node 307] ########
这些工作是用的什么 baseline

(recap [node 326]: Worked for 43s)

-------- ASSISTANT [node 327] (5771 chars) --------
对于你的 **ModelOS（Linux 源码裁剪 + model-native OS + load-time megakernel + request/job 调度）**，我认为有 **6 类真正需要考虑的竞争 baseline**。

其中最危险的不是 vLLM，而是 **UKL、MPK、Blink 和 LithOS**。它们分别会挑战“为什么需要新的 OS”“为什么需要新的执行引擎”“为什么需要移除 CPU/OS 控制路径”和“为什么需要新的调度与隔离抽象”。

## 1. 竞争工作的优先级

| Baseline | 已经解决什么 | 与 ModelOS 的关系 | 优先级 |
|---|---|---|---|
| <Link url="https://github.com/unikernelLinux/ukl" title="Unikernel Linux (UKL)"/> · EuroSys '23 | 应用与 Linux kernel 链接，Ring 0 执行，移除部分用户/内核边界 | **最直接的 OS 架构竞争者** | P0 |
| <Link url="https://github.com/mirage-project/mirage" title="Mirage MPK"/> · OSDI '26 | 将模型编译成 GPU megakernel | **最直接的模型执行竞争者** | P0 |
| <Link url="https://arxiv.org/abs/2604.07609" title="Blink"/> · 2026 | SmartNIC + GPU persistent scheduler，CPU 不参与稳态推理 | 最接近 OS-free execution 的竞争者 | P1 |
| <Link url="https://arxiv.org/abs/2504.15465" title="LithOS"/> · SOSP '25 | GPU OS、TPC scheduling、kernel atomization、多任务隔离 | 调度与资源管理的直接竞争者 | P1 |
| <Link url="https://arxiv.org/abs/2604.09565" title="AEG"/> · 2026 | AI 模型转换为裸机设备控制程序，不依赖通用 OS | Bare-metal model execution 的直接先例 | P1 |
| <Link url="https://github.com/hckuo2/Lupine-Linux" title="Lupine"/> · EuroSys '20 | 利用 Linux 裁剪和消除系统调用开销实现 unikernel-like 系统 | 检验是否只靠 Linux 配置就足够 | P2 |

UKL 和 MPK 有公开仓库。LithOS、Blink 和 AEG 我找到了论文及实现描述，但尚未核实到能够直接复现完整实验的官方公开代码。因此不能默认这些系统都能在你的测试机器上直接运行。<Cite refs={["turn329355search0","turn886607search1","turn886607academia72","turn886607search5","turn223238search9","turn346780search9"]}/>

另外，主流生产推理系统不能省：

| 生产 baseline | 必须比较的原因 |
|---|---|
| <Link url="https://github.com/vllm-project/vllm" title="vLLM V1"/> | Continuous batching、KV cache、CUDA Graph 等成熟优化 |
| <Link url="https://github.com/sgl-project/sglang" title="SGLang"/> | 高性能调度、prefix cache、低延迟 serving |
| <Link url="https://github.com/NVIDIA/TensorRT-LLM" title="TensorRT-LLM"/> | NVIDIA 高度优化的推理引擎及 runtime |

这三个都是可部署的生产级竞争基线，不应该用 PyTorch eager 替代它们。<Cite refs={["turn329355search11","turn346780search3","turn223238search1"]}/>

这些工作的 **evaluation baseline** 差别很大。并不是都拿 Linux 或 vLLM 比较。

我核对了论文里的实验配置，先给你最重要的结果：

| 论文 | 作者实际使用的 baseline | 比较的核心指标 |
|---|---|---|
| **UKL（EuroSys '23）** | 普通 Linux，以及 UKL 的不同内核/应用优化配置 | Redis、Memcached 等应用吞吐和系统调用开销 |
| **MPK（OSDI '26）** | PyTorch、vLLM、SGLang | LLM decode latency、throughput、kernel fusion |
| **Blink（2026）** | TensorRT-LLM、vLLM、SGLang | TTFT、TPOT、吞吐、CPU interference、能耗 |
| **LithOS（SOSP '25）** | NVIDIA time slicing、MPS、MPS priority、MPS thread limits、MIG，以及 REEF、TGS、Orion | GPU sharing、P99 latency、SLO、colocation throughput |
| **AEG（2026）** | Linux + AMD Vitis AI，以及 Linux 下的控制/数据传输实验 | 模型推理、每 AIE tile 效率、DMA overhead、启动开销 |
| **Lupine（EuroSys '20）** | 普通/裁剪 Linux、OSv、HermiTux、Rumprun 等 | Boot time、内存占用、应用性能、兼容性 |

这里 MPK 和 Blink 主要挑战的是**模型执行性能**，UKL 和 Lupine 主要挑战的是**为什么需要新的 OS 架构**，LithOS 则是你要支持 inference/training 共存时最直接的系统级对照。<Cite refs={["turn593497search0","turn801638search1","turn593497academia69","turn593497search7","turn738313view3","turn738313view4"]}/>

## 2. 它们各自的 headline number 是怎么来的？

| 论文 | Headline result | 对照条件与需要注意的地方 |
|---|---|---|
| **UKL** | Redis 最高 +26% throughput | 相比普通 Linux；通过内核内部调用 shortcut，修改了部分应用代码 |
| **MPK** | 最高 1.7× | 相比最佳 vLLM/SGLang；超过 10× 的数字主要来自与 PyTorch 的比较 |
| **Blink** | 最高 8.47× 更低的 P99 TTFT | 最大改善来自 MoE；相比使用**相同 TensorRT engines** 的 TensorRT-LLM，MoE TTFT 改善为 3.45× |
| **LithOS** | 推理共存最高 13× 更低的 tail latency | 相比普通 MPS；论文对比更强的研究系统也报告了改善 |
| **AEG** | 9.2× 每 tile 效率 | 裸机只用 28 个 AIE tiles，Linux/Vitis AI 用 304 个；裸机原始推理延迟反而高 18% |
| **Lupine** | 接近或超过多种 unikernel 的性能 | 比较了 OSv、HermiTux、Rumprun、Linux microVM 及不同裁剪配置 |

这些数字不能横向比较，因为 workload、硬件、指标和 baseline 强度不同。<Cite refs={["turn329856view4","turn329856view3","turn329856view0","turn329856view1","turn329856view2","turn738313view4"]}/>

### MPK：比较的是充分优化后的推理引擎

MPK 的 Figure 9 在 A100、H100、B200 上运行五个模型，包括 Qwen3-0.6B、Llama-3.2-1B、Qwen3-1.7B、Qwen3-8B 和 Qwen3-30B-A3B。

实验使用 BF16、paged attention、continuous batching，采用离线 batched inference，每个请求 64 input tokens、1024 output tokens，batch size 为 1–16。

因此它的 1.7× 不是和一个未经优化的 PyTorch 服务比较，而是和 vLLM/SGLang 的专用 CUDA kernels 比较。<Cite ref="turn329856view3"/>

### Blink：我认为它的 baseline 设计最值得借鉴

Blink 特别设置了：

- TensorRT-LLM v1.1.0，使用与 Blink **相同的 TensorRT v10.14 inference engines**。
- vLLM v0.13.0。
- SGLang v0.5.8。

在 H100 上使用 ShareGPT v3 请求负载，还增加 `pbzip2` 和 LLVM build 作为 CPU interference。

这样可以较好地区分**执行引擎优化**和**移除 host orchestration 的收益**。但它同时改变了网络请求处理路径（使用 BlueField-3 DPU），因此相同 engine 并不能单独隔离出所有调度机制的贡献。<Cite ref="turn329856view0"/>

### LithOS：baseline 特别完整

LithOS 不仅与 NVIDIA 原生共享机制比较，还包含 REEF、TGS、Orion 等研究系统。实验使用 A100 40GB、Triton Inference Server，覆盖真实模型推理与后台训练共存。

一个需要注意的实现细节：作者直接使用了开源 TGS，但由于 CUDA 版本和软件栈兼容问题，**重新实现了 REEF 和 Orion 的相关机制**。因此这些是论文作者维护的对照实现，不完全等于直接运行原作者的原始代码。<Cite ref="turn329856view1"/>

## 3. 对 ModelOS，我认为最重要的启发

真正应该模仿的是 **Blink 的 same-execution-engine comparison**，再加上 **UKL 的 same-kernel-family comparison**。

可以设计如下实验矩阵：

| 系统 | OS 执行模型 | 模型执行引擎 | 能回答什么问题 |
|---|---|---|---|
| Linux + vLLM/SGLang | 普通 Linux | 成熟 serving engine | 实际生产竞争力 |
| Linux + MPK | 普通 Linux | Megakernel | 编译融合能带来多少收益 |
| Linux + ModelOS Runtime | 普通 Linux | 同一份 megakernel | Model-native runtime 的收益 |
| Linux + UKL-style ModelOS | 单特权级、Linux-derived | 同一份 megakernel | 去掉用户/内核软件边界的额外收益 |
| **Fully Specialized ModelOS** | Request/job-native OS | 同一份 megakernel | 替换通用 OS 管理抽象的净收益 |

最后两行还需要确保 GPU 驱动接口、执行计划及 batching policy 可比，否则不能把差异全部归因于 OS。

**对你的 OSDI/SOSP 论文，最关键的 baseline 实际上不是别人已经做过的 unikernel，而是你自己设计的 `Linux + exactly the same ModelOS runtime + exactly the same megakernel`。**

因为只有这个 baseline 能有力回答审稿人的核心质疑：

> Why does this need to be an operating system, rather than another optimized inference runtime running on Linux?

如果 ModelOS 能在这个严格对照下获得显著改善，再拿 UKL、Blink、LithOS 和主流 serving engine 验证优势，就会形成更可信的 OS architecture 论文论证。

-------- ASSISTANT [node 328] (2820 chars) --------
## 2. 它们各自的 headline number 是怎么来的？

| 论文 | Headline result | 对照条件与需要注意的地方 |
|---|---|---|
| **UKL** | Redis 最高 +26% throughput | 相比普通 Linux；通过内核内部调用 shortcut，修改了部分应用代码 |
| **MPK** | 最高 1.7× | 相比最佳 vLLM/SGLang；超过 10× 的数字主要来自与 PyTorch 的比较 |
| **Blink** | 最高 8.47× 更低的 P99 TTFT | 最大改善来自 MoE；相比使用**相同 TensorRT engines** 的 TensorRT-LLM，MoE TTFT 改善为 3.45× |
| **LithOS** | 推理共存最高 13× 更低的 tail latency | 相比普通 MPS；论文对比更强的研究系统也报告了改善 |
| **AEG** | 9.2× 每 tile 效率 | 裸机只用 28 个 AIE tiles，Linux/Vitis AI 用 304 个；裸机原始推理延迟反而高 18% |
| **Lupine** | 接近或超过多种 unikernel 的性能 | 比较了 OSv、HermiTux、Rumprun、Linux microVM 及不同裁剪配置 |

这些数字不能横向比较，因为 workload、硬件、指标和 baseline 强度不同。<Cite refs={["turn329856view4","turn329856view3","turn329856view0","turn329856view1","turn329856view2","turn738313view4"]}/>

### MPK：比较的是充分优化后的推理引擎

MPK 的 Figure 9 在 A100、H100、B200 上运行五个模型，包括 Qwen3-0.6B、Llama-3.2-1B、Qwen3-1.7B、Qwen3-8B 和 Qwen3-30B-A3B。

实验使用 BF16、paged attention、continuous batching，采用离线 batched inference，每个请求 64 input tokens、1024 output tokens，batch size 为 1–16。

因此它的 1.7× 不是和一个未经优化的 PyTorch 服务比较，而是和 vLLM/SGLang 的专用 CUDA kernels 比较。<Cite ref="turn329856view3"/>

### Blink：我认为它的 baseline 设计最值得借鉴

Blink 特别设置了：

- TensorRT-LLM v1.1.0，使用与 Blink **相同的 TensorRT v10.14 inference engines**。
- vLLM v0.13.0。
- SGLang v0.5.8。

在 H100 上使用 ShareGPT v3 请求负载，还增加 `pbzip2` 和 LLVM build 作为 CPU interference。

这样可以较好地区分**执行引擎优化**和**移除 host orchestration 的收益**。但它同时改变了网络请求处理路径（使用 BlueField-3 DPU），因此相同 engine 并不能单独隔离出所有调度机制的贡献。<Cite ref="turn329856view0"/>

### LithOS：baseline 特别完整

LithOS 不仅与 NVIDIA 原生共享机制比较，还包含 REEF、TGS、Orion 等研究系统。实验使用 A100 40GB、Triton Inference Server，覆盖真实模型推理与后台训练共存。

一个需要注意的实现细节：作者直接使用了开源 TGS，但由于 CUDA 版本和软件栈兼容问题，**重新实现了 REEF 和 Orion 的相关机制**。因此这些是论文作者维护的对照实现，不完全等于直接运行原作者的原始代码。<Cite ref="turn329856view1"/>

## 3. 对 ModelOS，我认为最重要的启发

真正应该模仿的是 **Blink 的 same-execution-engine comparison**，再加上 **UKL 的 same-kernel-family comparison**。

可以设计如下实验矩阵：

| 系统 | OS 执行模型 | 模型执行引擎 | 能回答什么问题 |
|---|---|---|---|
| Linux + vLLM/SGLang | 普通 Linux | 成熟 serving engine | 实际生产竞争力 |
| Linux + MPK | 普通 Linux | Megakernel | 编译融合能带来多少收益 |
| Linux + ModelOS Runtime | 普通 Linux | 同一份 megakernel | Model-native runtime 的收益 |
| Linux + UKL-style ModelOS | 单特权级、Linux-derived | 同一份 megakernel | 去掉用户/内核软件边界的额外收益 |
| **Fully Specialized ModelOS** | Request/job-native OS | 同一份 megakernel | 替换通用 OS 管理抽象的净收益 |

最后两行还需要确保 GPU 驱动接口、执行计划及 batching policy 可比，否则不能把差异全部归因于 OS。

**对你的 OSDI/SOSP 论文，最关键的 baseline 实际上不是别人已经做过的 unikernel，而是你自己设计的 `Linux + exactly the same ModelOS runtime + exactly the same megakernel`。**

因为只有这个 baseline 能有力回答审稿人的核心质疑：

> Why does this need to be an operating system, rather than another optimized inference runtime running on Linux?

如果 ModelOS 能在这个严格对照下获得显著改善，再拿 UKL、Blink、LithOS 和主流 serving engine 验证优势，就会形成更可信的 OS architecture 论文论证。