# ModelOS paper story

This file holds the paper's story. The thesis, framing and headline claims change only with the operator's consent (quotes 190 and 191). Sections 1 and 2 are the frozen story, copied from `docs/design.md` §3.2. Section 3 was added with the operator's words of 2026-11-14 (quotes 262 to 267); it keeps the operator's questions and the answers close to how they were given.

## 1. Thesis and story (from `docs/design.md` §3.2, frozen)

**Thesis.** Processes, pages, files, sockets and the driver stack beneath them were built to run arbitrary programs side by side. Large models run better when these abstractions are torn down and replaced by units that match how a model runs.

**Why they can be removed.** The boundary between user mode and kernel mode exists to contain arbitrary code. A model run is defined by a compute graph over a fixed set of compiled operators, and its weights and requests are data. The Image that carries the graph and its kernels is trusted once, when it is installed. Weights can be wrong or hostile and still only change the numbers those fixed operators compute, so a bad model costs output quality and stays out of the kernel's state. So the model runs in kernel mode, and the boundary loses its reason to exist.

**What removing the boundary gives.** The kernel now perceives what the model is doing: the graph, every Step, every tensor, KV block and expert, and data-dependent facts as they arise, such as the experts a router has just chosen for the next layer. Today this knowledge lives in user-space engines. Each engine rebuilds allocators, schedulers, memory tiers and polling threads inside a process, while the kernel beneath it manages pages, threads and file descriptors. Two resource managers do one job across narrow interfaces, and one of those interfaces is a closed driver.

**How far perception reaches.** The kernel sees what the graph and its running state reveal. Request arrivals, output lengths and the experts of later tokens stay uncertain, and policies still predict them. The gain is better information, available at the point of decision, for those policies.

**What replaces the old abstractions.** A model is an Image and its running form an Instance. Work is a Request or a Job moving through Steps of Ops. Memory is model objects: tensors, KV blocks, experts, gradients and programs, placed across VRAM, RAM and disk. One owner core posts and polls the GPU, CPU workers, disk and NIC under one mechanism, with TCP and HTTP in its loop. These units change with load: batches, Step programs, placement, core roles and resident models all follow the work.

**Why this needs a new OS.** For each capability the paper takes the strongest system built on top of Linux and the vendor stack, and records what it still pays and what stops it: a closed driver, the process lifetime, the page cache, or a graph captured for one fixed shape. Systems where building on top was easy are reported as such.

**Position against earlier work.** Exokernels, unikernels and UKL move the application closer to the hardware and keep it a general program. Kernel-bypass dataplanes free one device for one path. Here the graph-defined workload is the reason the boundary can go, and one owner holds every device, every model and the whole lifetime of each model.

## 2. What the evaluation must show

One result per abstraction removed, as in `docs/design.md` §3.2:
- the many-model host experiment;
- the "why an OS" controls;
- the single-model floor for every Qwen model under test.

## 3. Semantics and control: our policies against LLM servers on a traditional OS (operator, 2026-11-14)

### 3.1 The operator's questions

> 这个架构合理吗? sglang/strate 什么架构? 能不能支持复杂的模型和复杂的 policy? 我们的 policy 和传统 os 的 policy 比起来哪个复杂哪个简单? 这是不是 argument? 有没有一些机制我们能用上但是传统 os 用不上? 包括 pagefault 等? (quote 262)

> 我们的 policy 和传统 OS 上面的 llm server 的 policy (quote 264)

> 这个也要写 design 和论文 story 进去 … 这些都要支持 (quote 265)

> 写进论文, 几乎是原话的写进去, 包括 story.md. 也要附带我的问题 (quote 267)

### 3.2 The argument

- 传统 OS 有控制权，但不了解负载的语义，所以它的 policy 是盲的。
- 用户态引擎了解语义，但拿不到控制权：管不了物理内存、拷贝引擎和 GPU 页表，提交 kernel 还要经过驱动。
- ModelOS 两者都有，所以 policy 既能更丰富，也能更精确。

### 3.3 Our policy against the policy of an LLM server on Linux

对比对象应该是跑在 Linux 上的 LLM server（vLLM、SGLang、Strata）。它们同样知道模型的语义，所以真正的区别不在"懂不懂模型"，而在下面三点。

它们已有的 policy 并不简单：
- vLLM：按 token 预算调度，支持分块 prefill；KV 用分页块管理；抢占时选择重算或换出；多模型靠 sleep 模式。
- SGLang：按前缀匹配调度（LPM 等）；用 RadixCache 加 HiCache 做三层 KV；MoE 用 Paged Experts，每层 K 个槽位按 LRU 换入换出。
- Strata：在线拟合 PCIe 与内存带宽的竞争模型，决定未命中的 Expert 走 PCIe 还是交给 CPU；有自适应分层、推测窗口的 Commit，以及会话检查点。

单看决策算法，我们的 policy 不比它们复杂，很多是直接借鉴它们的。

**区别一：能执行的动作更多。** 它们只能通过 CUDA 和驱动做事：拷贝、stream、按尺寸捕获的 graph、显存池、向 Linux 申请锁页内存。物理放置、GPU 页表、拷贝引擎的调度、runlist 优先级与抢占、GPU 缺页和访问计数器都归驱动管，policy 想用也用不上。ModelOS 自己掌握这些，policy 可以直接指挥。

**区别二：执行一个决定的代价低得多，所以决定可以做得更细。** 在 server 里，很多 policy 被静态 graph 卡住：
- Strata 每种 token 数和行布局都要单独捕获一个 graph，所以一次只能接纳一个新请求、每个槽位只能放一个推测提案；
- SGLang 的设备侧 Expert 换入，只在路由到的 Expert 不超过 K 个时才能用；
- 改放置要和主机同步；改驻留表要另起 patch kernel；
- 换模型就得起停进程或唤醒，vLLM sleep 激活要 1.57 s。

在 ModelOS 里：
- 改放置是一个 Move Op 加一次页表写入，到 fence 时生效；
- 请求放在哪一行是数据，Program 模板不随形状重捕获，所以准入和分批不再受形状限制；
- 激活一个模型是一个 Step，实测 0.30 s。

**区别三：作用范围是全局的。** 每个 server 进程只看得到自己。多个模型共用一块 GPU 时，显存由驱动或 MPS/MIG 静态切开，彼此之间没有语义上的协调。ModelOS 看得到所有模型、所有请求和全部硬件状态，可以按边际收益统一分配显存，决定哪个模型常驻、哪个停放（设计里写的"one VRAM budget"）。

所以答案是：我们的 policy 写起来更简单，能做的事更多。
- **更简单**：策略只是在 Step 之间运行、输出表的函数，机制只读表。server 里的 policy 和各种变通手段缠在一起：Strata 有 760 个环境变量开关，分层逻辑散在 5 个文件里，还要用 patch kernel 和 graph LRU；SGLang 有 9 种 ForwardMode，调度策略是固定的枚举选项。
- **更强**：动作更多、执行代价更低、作用范围是全局的。

这是一个好 argument，也就是策略与机制分离这条经典 OS 原则在模型服务上的落地：
1. LLM server 有语义、缺控制。它们的 policy 只能做宿主 OS 和驱动机制允许的事：静态 graph、驱动管的内存、进程边界。
2. ModelOS 把这些机制收归 OS，同样的 policy 执行得起，还能做得更细、更全局。

审稿人一定会问："为什么不给 vLLM 加这些能力？" 现成的东西各有局限：
- CUDA graph 更新、条件节点、UVM 缺页、MPS 都存在，但 UVM 的缺页策略在驱动里，server 的语义 policy 驱动不了它；
- 页表布局和拷贝引擎调度，用户态根本碰不到；
- 跨进程的全局放置被进程边界挡住。

### 3.4 Mechanisms only the OS can use, and all are supported (quote 265: "这些都要支持")

| 机制 | 我们怎么用 |
|---|---|
| GPU 可重放页错误 | 访问到没放好的对象，进入放置路径：KV 首次访问、n-gram 行 |
| GPU 访问计数器 | KV 冷热 |
| 设备信号量 | 汇合点替代自旋 kernel，不占 launch、SM 和 PCIe 轮询 |
| runlist 优先级、计算抢占 | 延迟敏感的模型优先于批处理 |
| GPU 大页 | 权重的 TLB 未命中更少 |
| 整块显存映射到 BAR，NVMe 点对点直传 | 不经过驱动栈 |
| CPU 在内存地址上等待（UMWAIT/MWAIT） | 替代中断和忙等 |
| 直接写 GPFIFO 门铃 | 提交是显式的，不被驱动推迟 |
| 多个拷贝引擎，各自独立的 runlist | 拷贝和计算真正并行；实测一起跑 20.00 ms，分开跑合计 31.97 ms |
| 物理内存归 OS | Image 直接布局，省掉 118 s 的锁页拷贝 |
| 轮询的 NVMe 队列 | 不经过系统调用和页缓存 |

传统 OS 的缺页只针对 CPU 内存的页，也不知道里面是什么张量；GPU 的页错误、访问计数器和拷贝引擎都在厂商驱动手里。用户态引擎知道张量，但改不了 GPU 页表和物理布局。

### 3.5 What each difference needs as evidence
- **More actions.** Copy-engine overlap is measured: 20.00 ms together against 31.97 ms run separately. The other mechanisms in 3.4 each get one probe, then their use.
- **Cheaper decisions.** Already measured: activation 0.30 s against 1.57 s (vLLM sleep), and cold start 7.00 s against 28.54 s (CRIU) and 58.67 s (SGLang). Still to show: admission and batching freed from shapes, with rows as data.
- **Global scope.** The many-model host as a capacity search, under one VRAM budget.
