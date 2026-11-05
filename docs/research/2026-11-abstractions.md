# ModelOS 抽象新颖性审查：对象名字不是贡献

2026-11-05；research lane；初读基线 `origin/main@cbfb9ab`，提交前同步到 `40b9985` 并读取新增设计、账本及operator quotes 81–87。已重读 [design §3.2/4.1/4.2/16](../design.md)、[抽象与控制账本](../osdi/abstractions.md)、operator quote 80。本轮只读论文、官方程序、源码和文档，未运行GPU、guest、benchmark；未修改设计。本文的“新/不新”是有边界的研究判断，不是PC录用理由，也不是法律意义的先例检索结论。V=读过正文设计；P=官方程序/作者或出版者摘要，未核验全文设计；U=取不到全文，明确留缺口。数值的详细边界沿用[上一轮矩阵](2026-11-numbers.md)，当前资格优先以抽象账本为准，不在这里生成跨平台速度比。

**结论先行：五个对象名均不能当作新抽象。** Image的不可变工件身份、Instance的加载世代和生命周期、Request的状态/预算/KV、Job的训练状态、Task的异步工作/完成、device-owner的独占管理与能力分配，以及取消通用process/每应用address-space，都已有明确先例。把这些提升到ring 0是实现位置和集成边界的变化，尚不是新的外部可观察语义。最直接漏项是 **ProbeLogits/Anima OS §4已经提出KV作为OS状态的checkpoint/restore/fork**，而 **PTask §4明确允许GPU任务不依赖user-mode host process**。但它们都不等于已完成ModelOS的现代生产GPU服务。[PTask](https://baishakhir.github.io/uploads/sosp11rossbach-ptask.pdf)、[ProbeLogits](https://arxiv.org/html/2604.11943v1#S4)、[Theseus §3–4](https://www.yecl.org/publications/boos2020osdi.pdf)。

尚可研究的是“在先例限制之外，从异步生产GPU栈提取可复用、带生命周期约束的执行契约”，以及“GPU硬件对象跨host-kernel epoch的安全接管协议”。**两者都只是有条件候选，没有哪项已被现有证据证明足以支撑OSDI论文。** Conversation和semantic residency的宽泛叙事基本不剩新颖性；GPUReplay已经做参数化与CPU/GPU分段，Prism已有engine pool，Linux KHO/LUO已有跨内核持久状态接口。详见下文逐项反证。

**提交前新增operator方向的边界：** quotes 84–86要求比较完整TCP/软件栈、继续优化后再定叙事，且不以“engine跑一次当compiler”作为重点。下文A/B因此只是候选的反证测试，不是已采用thesis，也不要求把项目转向compiler研究。GPUReplay确实没有ModelOS的request admission、HTTP、多模型服务管理；本文比较其recording的对象语义，**不把一个机制等同于整个OS**。删掉旧抽象后的整体设计仍可能有贡献，但需给出跨组件的新约束、能力或收益，而不是由旧对象分别不新就推断整机必然不新。[operator记录](../user-instruction.md)、[更新后的设计](../design.md)、[GR §3–5](https://arxiv.org/html/2105.05085v4)。

## 1. OSDI/SOSP实际接受什么

[OSDI ’27 CFP](https://www.usenix.org/conference/osdi27/call-for-papers)的Overview/Review要求显著问题、引人关注的解决办法、实际可行性与收益，并明确超越近期及历史系统工作的进展；同时接收有洞见、量化的系统经验。范围包括ML系统、编译器/架构交界及Operational Systems。**它没有规定“只有新OS设计/抽象是主贡献，机制/洞见/收益只是附带”**，也没有给通用加速倍数门槛。新领域使用旧技术仍须说明新增系统挑战并与已有技术比较。下面的机制、洞见和部署论文正是反例；不能从录用倒推出“任何一个新名词都够”。

官方入选集合来自：[OSDI24程序](https://www.usenix.org/conference/osdi24/technical-sessions)、[OSDI25程序](https://www.usenix.org/conference/osdi25/technical-sessions)、[OSDI26程序](https://www.usenix.org/conference/osdi26/technical-sessions)、[SOSP24最终日程](https://sigops.org/s/conferences/sosp/2024/schedule.html)、[SOSP25最终日程](https://sigops.org/s/conferences/sosp/2025/schedule.html)。不使用第三方“awesome”清单判断录用。下列清单按LLM/GPU系统和明确的OS设计/资源接口筛选，并包括直接相关的DNN编译、训练及GPU I/O；不是所有系统论文的全集。A=作者主张新抽象/接口，M=新机制，I=新洞见，S=规模/部署经验；可重叠，均是本文分类。收益列是作者如何论证的概述，不是本轮重新审计的性能数值。OSDI的P行读官方program摘要，另外逐篇获取103个official presentation pages，标题均与program匹配，SOSP的P行补作者/出版者摘要；V仅在后文正文账本明确覆盖的系统使用。

### OSDI24：官方程序中的相关论文

| Paper / reading | 主张类型与具体新意 | 如何展示收益 |
| --- | --- | --- |
| [Sabre](https://www.usenix.org/conference/osdi24/presentation/lazarev) P | M：硬件压缩驱动snapshot预取 | Firecracker应用端到端启动与恢复成本 |
| [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) P | M/I：chunked prefill与不阻塞decode的batch调度 | 不同模型/SLO下serving capacity |
| [ServerlessLLM](https://www.usenix.org/conference/osdi24/presentation/fu) P | A/M：loading-optimized checkpoint、多tier loader与迁移调度 | loader微基准及真实trace启动/服务延迟 |
| [InfiniGen](https://www.usenix.org/conference/osdi24/presentation/lee) P | M/I：用小规模rehearsal预测下一层重要KV并预取 | offload性能与模型accuracy共同比较 |
| [Llumnix](https://www.usenix.org/conference/osdi24/presentation/sun-biao) P | A/M：可迁移request+KV及动态实例间重调度 | 迁移成本、tail/SLO、优先级与cost |
| [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) P | I/M：分离prefill/decode并分别配置并行度 | 满足TTFT/TPOT SLO的goodput |
| [TLM](https://www.usenix.org/conference/osdi24/presentation/zhai) P | A/M：适合语言模型决策的tensor language与搜索 | 编译搜索成本及生成kernel性能 |
| [Ladder](https://www.usenix.org/conference/osdi24/presentation/wang-lei) P | A/M：tType与tensor transformation使自定义精度成为一等表示 | 跨低bit格式/硬件的DNN性能 |
| [nnScaler](https://www.usenix.org/conference/osdi24/presentation/lin-zhiqi) P | A/M：op-trans/assign/order定义可扩展并行搜索空间 | 新模型计划相对DeepSpeed/Megatron/Alpa训练速度 |
| [ZeroNIC](https://www.usenix.org/conference/osdi24/presentation/skiadopoulos) P | A/M：把payload datapath与protocol control分开 | 硬件原型、NCCL/Redis带宽与CPU使用 |
| [IntOS](https://www.usenix.org/conference/osdi24/presentation/wu-yilun) P | A/M：thread+transaction与replay/bypass恢复volatile状态 | 真实断电频率下延迟/能耗/正确恢复 |
| [HongMeng](https://www.usenix.org/conference/osdi24/presentation/chen-haibo) P | A/M/S：Linux兼容microkernel，重新设计IPC/capability/paging路径 | 复杂系统兼容、性能及大规模产品部署 |
| [PCS](https://www.usenix.org/conference/osdi24/presentation/bin-faisal) P | I/M：将JCT可预测性与效率/公平作为显式调度tradeoff | GPU testbed和大规模trace模拟 |
| [MAST](https://www.usenix.org/conference/osdi24/presentation/choudhury) P | A/I/S：全局training/data placement接口及时间/范围解耦 | 生产geo-distributed GPU供需平衡 |
| [Epic](https://www.usenix.org/conference/osdi24/presentation/qian) P | M/I：GPU确定性batched多版本事务，避免version search | 不同争用强度下OLTP对照 |
| [Performance Interfaces](https://www.usenix.org/conference/osdi24/presentation/ma-jiacheng) P | A：性能IR独立于功能语义、自动生成可用性能接口 | 真实accelerator与性能建模/预测用例 |
| [dLoRA](https://www.usenix.org/conference/osdi24/presentation/wu-bingyang) P | M/I：动态merge/unmerge并共同迁移adapter和request | 多LoRA分布下吞吐/延迟 |
| [Parrot](https://www.usenix.org/conference/osdi24/presentation/lin-chaofan) P | A：Semantic Variable暴露应用请求间数据依赖 | 多调用LLM应用端到端性能 |
| [USHER](https://www.usenix.org/conference/osdi24/presentation/shubha) P | M：interference-aware placement/batch与operator graph merger | 生产workload goodput/cost及集群scale |
| [VTC / Fairness](https://www.usenix.org/conference/osdi24/presentation/sheng) P | A/M：token成本公平定义、virtual token counter及有界差异 | 理论service bound加负载对照 |
| [MonoNN](https://www.usenix.org/conference/osdi24/presentation/zhuang) P | A/M：整NN单GPU kernel的monolithic优化空间 | 对TVM/TensorRT/XLA等端到端推理 |

### OSDI25：官方程序中的相关论文

| Paper / reading | 主张类型与具体新意 | 如何展示收益 |
| --- | --- | --- |
| [FuseLink](https://www.usenix.org/conference/osdi25/presentation/ren) P | M：跨NIC流量经GPU relay动态汇聚 | 多NIC带宽、LLM TTFT及MoE训练 |
| [KPerfIR](https://www.usenix.org/conference/osdi25/presentation/guan) P | A/M：编译器内的多层可编程性能工具IR | profiling误差/开销与优化案例 |
| [Mirage](https://www.usenix.org/conference/osdi25/presentation/wu-mengdi) P | A/M：µGraphs统一kernel/block/thread与带验证搜索 | 与高优化tensor程序比较 |
| [QiMeng-Xpiler](https://www.usenix.org/conference/osdi25/presentation/dong) P | M：LLM辅助symbolic synthesis跨后端transcompile | 多硬件编程接口的转换正确性/性能 |
| [WaferLLM](https://www.usenix.org/conference/osdi25/presentation/he) P | A/M：PLMR硬件模型与mesh算子/并行映射 | wafer硬件LLM端到端及kernel对照 |
| [BlitzScale](https://www.usenix.org/conference/osdi25/presentation/zhang-dingyan) P | A/M：从instance级改成layer级live scaling、GPU multicast | 真实trace下tail、SLA与GPU时间 |
| [Bayesian Code Diffusion](https://www.usenix.org/conference/osdi25/presentation/jeong) P | M/I：Bayesian迭代缩小DL自动调优搜索空间 | 同执行性能下编译/搜索时间 |
| [TrainCheck](https://www.usenix.org/conference/osdi25/presentation/jiang) P | M：自动推断training invariants并主动检查 | 复现真实silent bugs、未知bug与检测时延 |
| [Neutrino](https://www.usenix.org/conference/osdi25/presentation/huang-songlin) P | A/M：assembly programmable probes与DMAT表示 | NVIDIA/AMD细粒度profiling能力/开销 |
| [HyperQ / Quantum VMs](https://www.usenix.org/conference/osdi25/presentation/tao) P | A：量子gates/qubits拓扑虚拟机与时空隔离 | IBM真实硬件运行吞吐/等待/fidelity |
| [QOS](https://www.usenix.org/conference/osdi25/presentation/giortamis) P | A/M：hardware-agnostic quantum job API与跨层管理 | 真实量子runs上的fidelity/利用率/等待 |
| [What-if Stragglers](https://www.usenix.org/conference/osdi25/presentation/lin-jinkun) P | I/S：生产训练慢worker的what-if归因方法 | 五个月ByteDance trace，非新OS原型 |
| [ZEN](https://www.usenix.org/conference/osdi25/presentation/wang-zhuang) P | I/M：由稀疏tensor通信特性选择同步机制 | communication及完整training吞吐 |
| [KRR](https://www.usenix.org/conference/osdi25/presentation/zhang-tianren) P | M：kernel-only split recorder缩小重放边界 | I/O/并发scale、录制开销与真实kernel bug重放 |
| [XSched](https://www.usenix.org/conference/osdi25/presentation/shen-weihang) P | A/M：preemptible XQueue+多层hardware model | 十种XPU/七平台及多任务policy案例 |
| [EMT](https://www.usenix.org/conference/osdi25/presentation/chai-siyuan) P | A/M：architecture-neutral翻译接口支持新MMU方案 | Linux port及两种翻译架构实现/开销 |
| [NanoFlow](https://www.usenix.org/conference/osdi25/presentation/zhu-kan) P | I/M：intra-device compute/memory/network重叠与nano-batch | 实际LLM workload吞吐及理论利用率界限 |
| [PipeThreader](https://www.usenix.org/conference/osdi25/presentation/cheng) P | A/M：sTask-graph与hardware-aware软件流水调度 | FlashAttention/Mamba2等手工kernel对照 |
| [WLB-LLM](https://www.usenix.org/conference/osdi25/presentation/wang-zheng) P | M：packing和per-document sharding平衡4D workload | 不同模型规模端到端训练 |
| [DecDEC](https://www.usenix.org/conference/osdi25/presentation/park-yeonhong) P | I/M：按动态salient channel取CPU residual修复低bit误差 | accuracy/PPL、VRAM和inference开销共同衡量 |
| [MettEagle](https://www.usenix.org/conference/osdi25/presentation/miemietz) P | A/I：以microkernel原生权限实现container语义 | CVE面分析加L4Re/Linux兼容和性能对照 |

### OSDI26：官方程序中的相关论文

| Paper / reading | 主张类型与具体新意 | 如何展示收益 |
| --- | --- | --- |
| [Strata（context caching，非本仓库MoE引擎）](https://www.usenix.org/conference/osdi26/presentation/xie-zhiqiang) P | M：GPU-assisted跨tier KV布局转换与cache-aware scheduler | SGLang真实长context服务及生产部署 |
| [ECHO](https://www.usenix.org/conference/osdi26/presentation/liu-guangda) P | M：native sparse attention的lossless prefetch及graph内cache管理 | 长context throughput及轻载latency |
| [DirectKV](https://www.usenix.org/conference/osdi26/presentation/luo) P | M：NVLink-C2C上让attention直接读CPU KV，无GPU staging | GH200数据量/显存与端到端性能 |
| [LMetric / Simple Is Better](https://www.usenix.org/conference/osdi26/presentation/zhang-dingyan) P | I/M：两个指标相乘免调参协调KV locality和load | 真实chat/agent workload、失效条件分析及canary |
| [Prism](https://www.usenix.org/conference/osdi26/presentation/yu-shan) V | A/I/M：elastic tensor ballooning统一space/time sharing | 生产trace/SLO、资源消耗及10K+GPU组件部署 |
| [RamRyder](https://www.usenix.org/conference/osdi26/presentation/zhou-yanbo) P | A/M：VM memory容量/带宽近独立分配和page-to-channel控制 | VM隔离及集群容量/带宽利用率 |
| [OBASE](https://www.usenix.org/conference/osdi26/presentation/banakar) P | A/M：object-aware address-space engineering辅助page-tier backend | 多data structures/backends与生产trace footprint |
| [MDK](https://www.usenix.org/conference/osdi26/presentation/patel) P | A/I：memory performance curves、离线最优与SLO约束下回收问题 | 最优界限、分析成本与新policy memory savings |
| [USEC](https://www.usenix.org/conference/osdi26/presentation/jiang-yu) P | A/S：resource-centric policy模板、按需缓存和兼容LSM接口 | policy复杂度、runtime开销及企业端点部署 |
| [Tessera](https://www.usenix.org/conference/osdi26/presentation/hu-weifang) P | M/S：异构MoE pipeline的overlap-aware partition/运行管理 | 生产超大training规模与效率 |
| [Hetu v2](https://www.usenix.org/conference/osdi26/presentation/li-haoyang) P | A/M：HSPMD不对称/分层annotation及dynamic graph switching | 异构、故障/不稳定设备和变长数据 |
| [Syncopate](https://www.usenix.org/conference/osdi26/presentation/qiang) P | A/M：communication chunk解耦kernel结构和通信backend | Triton multiGPU compute/comm overlap端到端 |
| [LLM Data Pipelines](https://www.usenix.org/conference/osdi26/presentation/chen-luofan) P | I/M/S：识别跨DC/checkpoint contention/transform瓶颈并复用存储资源 | 生产loading/wasted GPU hours/stalls |
| [Cocoon](https://www.usenix.org/conference/osdi26/presentation/kim-donghwan) P | M/I：跨CPU/GPU/NMP组织相关DP noise history | 真实FPGA-NMP原型与training速度 |
| [SPEX](https://www.usenix.org/conference/osdi26/presentation/zhong) P | M/I：speculative ToT路径、budget与early termination | SGLang多ToT算法/LLM与消融 |
| [Semisolates / try](https://www.usenix.org/conference/osdi26/presentation/lamprou) P | A：对opaque component effects可检查/选择应用/stack的隔离接口 | 真实兼容性case及可接受开销 |
| [SBB](https://www.usenix.org/conference/osdi26/presentation/hu-kang) P | M/I：用户interrupt+去中心化flow migration/task stealing | 扩核吞吐及相同tail目标 |
| [Rakaia](https://www.usenix.org/conference/osdi26/presentation/yang-rui) P | A/M：TCP之上kernel message API，早期解析/调度RPC | HOL消除、gRPC/真实服务throughput-under-SLO |
| [Xkernel](https://www.usenix.org/conference/osdi26/presentation/chen-zhongjie) P | A/M：perf-const动态tunable接口及side-effect-safe SIE | 不同OS subsystem的实际优化case |
| [Murakkab](https://www.usenix.org/conference/osdi26/presentation/chaudhry) P | A/M：把agent logic与模型/硬件选择解耦的workflow编排 | 多workflow accuracy/SLO下GPU、能耗和cost |
| [StriaTrace](https://www.usenix.org/conference/osdi26/presentation/wu-haonan) P | I/M/S：按同步点/critical path/异常细化的在线诊断 | 生产案例、root cause覆盖与tracing开销 |
| [Weave](https://www.usenix.org/conference/osdi26/presentation/wu-tianyuan) P | M/I：disaggregated RL rollout/training依赖感知co-scheduling | 大型H800集群的cost/SLO |
| [RLinf](https://www.usenix.org/conference/osdi26/presentation/yu-chao) P | A/M：macro-to-micro flow transformation重组RL时空执行 | reasoning/embodied RL训练吞吐 |
| [DynaRL](https://www.usenix.org/conference/osdi26/presentation/wang-yuanqing) P | A/M：dynamic hypergraph+统一resource migration的RL调度 | math/agent workloads端到端与online开销 |
| [RollArt](https://www.usenix.org/conference/osdi26/presentation/gao) P | A/M/S：trajectory级解耦与异构多任务agentic RL | 训练完成时间及3000+GPU生产模型 |
| [Seer](https://www.usenix.org/conference/osdi26/presentation/qin) P | I/M：共享prompt的输出相似性指导rollout调度/投机 | production-grade rollout吞吐/长尾 |
| [Cloud-Grade Local MoE](https://www.usenix.org/conference/osdi26/presentation/wang-wenxin) P | M：CPU/GPU stream-loading、split phases和native FP8 kernels | consumer GPU+server CPU上的prefill/decode/并发SLO |
| [UEP](https://www.usenix.org/conference/osdi26/presentation/mao-ziming-uep) P | A/M：portable expert-parallel communication接口 | 异构GPU/NIC平台serving和training |
| [BatchGen](https://www.usenix.org/conference/osdi26/presentation/xu-tairan) P | A/M：sequence coroutine作为event-driven batch inference单位 | 128GPU JCT及内存紧张offload对照 |
| [UCCL-Tran](https://www.usenix.org/conference/osdi26/presentation/zhou-yang) P | A/M：transport control可扩展而datapath仍在RDMA NIC | multi-path collective通信性能 |
| [Kareus](https://www.usenix.org/conference/osdi26/presentation/wu-ruofan) P | M/I：kernel调度和DVFS共同管理静态/动态训练能耗 | 同time能耗/同energy训练time两条曲线 |
| [Quota Marketplace](https://www.usenix.org/conference/osdi26/presentation/sivan) P | A/I/S：用户价值/动态价格进入ML chip分配机制 | 理论效率/公平保证与Google部署 |
| [SDCs in the Wild](https://www.usenix.org/conference/osdi26/presentation/zheng) P | I/M/S：真实训练触发条件重放定位defective GPU | 生产故障GPU表征和事件修复 |
| [AEGIS / Safeguarding](https://www.usenix.org/conference/osdi26/presentation/lei) P | A/M/S：cSensor/cVerifier分离轻量感知与确定验证 | 35M GPU hours部署的事故、开销与覆盖 |
| [OpGuard](https://www.usenix.org/conference/osdi26/presentation/zhou-ziming) P | A/M：bitwise alignment oracle与跨schedule稳定operator boundary | 生产bug定位及故障覆盖 |
| [RobustRL](https://www.usenix.org/conference/osdi26/presentation/chen-zhenqian) P | I/M：trainer/rollout角色隔离、分角色恢复并动态reconnect | 故障注入下ETTR及训练time |
| [Oxbow](https://www.usenix.org/conference/osdi26/presentation/kim-jongyul) P | A/M：kernel读/bypass写、shared metadata与Split Journaling | computational SSD offload下保护语义、性能和host CPU |
| [Declarative IO](https://www.usenix.org/conference/osdi26/presentation/athlur) P | A：声明data集合/deadline使maintenance task可共享IO | hyperscaler任务mix的IO量；非GPU OS |
| [CoPilotIO](https://www.usenix.org/conference/osdi26/presentation/chen-guanyi) P | A/M：split SQ/CQ，GPU发IO、CPU辅助polling | GPU存储微基准、GoFS/MoE/DLRM应用 |
| [FlowANN](https://www.usenix.org/conference/osdi26/presentation/zhao) P | M：拆graph dependency并动态协调GPU/CPU data transfer | billion-scale ANNS速度与accuracy |
| [POEGA](https://www.usenix.org/conference/osdi26/presentation/zhang-yunmo) P | A/M：proxy graph引导out-of-memory refinement | 真实evolving graph数据集与state compaction |
| [vBOIDs](https://www.usenix.org/conference/osdi26/presentation/manakkal) P | A/M：BOID coarse scheduling unit及两级balance | 高密度container microservice动态负载 |
| [EcoServe](https://www.usenix.org/conference/osdi26/presentation/du) P | M/I：commodity集群data-reduced跨instance orchestration | commodity与H100集群serving对照 |
| [Revisiting Pipeline Parallelism](https://www.usenix.org/conference/osdi26/presentation/hwang) P | I/M：为online workload消除pipeline不平衡 | 四A100 Qwen2.5与TP比较 |
| [OpenTela](https://www.usenix.org/conference/osdi26/presentation/yao) P | A/S：跨HPC/federated GPU的完整serving control plane | 真实sovereign inference服务与开放trace |
| [Kairox](https://www.usenix.org/conference/osdi26/presentation/jiang-yapeng) P | M/I：在线hot/cold neuron balance适应activation变化 | 两种PC、dense/sparse hybrid baselines |
| [ADAngel](https://www.usenix.org/conference/osdi26/presentation/liu-yao) P | M：arbitrary precision GEMM的adaptive compute mapping | decode吞吐、prefill TTFT与不同硬件 |
| [Twill](https://www.usenix.org/conference/osdi26/presentation/soi) P | A/M：联合SWP/warp specialization的constraint formulation | Hopper/Blackwell kernel性能及最优性 |
| [MPK](https://www.usenix.org/conference/osdi26/presentation/cheng) P | A/M：SM-level graph+decentralized persistent runtime | 多模型/多GPU推理latency与硬件极限 |
| [GraCE](https://www.usenix.org/conference/osdi26/presentation/ghosh) P | M：自动graph化、删parameter copy和收益驱动graph选择 | TorchBench/HF/TIMM workload对PyTorch2 |
| [VTC（virtual tensors，非OSDI24公平VTC）](https://www.usenix.org/conference/osdi26/presentation/hu-muyan) P | A/M：virtual tensor消除data movement的编译表示 | NVIDIA DNN性能与memory footprint |
| [Arca](https://www.usenix.org/conference/osdi26/presentation/srivatsan) V | A/M：可序列化continuation是OS服务，funclet+effect handler | continuation/隔离微基准与分布式工作流 |
| [Spice](https://www.usenix.org/conference/osdi26/presentation/holmes) V | A/M：SHELF+spliceVMA与bulk metadata restore | disk snapshot到函数执行、对Junction/VM路径 |
| [TrainMover](https://www.usenix.org/conference/osdi26/presentation/lao) P | M/S：delta通信组、sandboxed warmup与通用standby | 1024GPU interruption downtime；大fleet节省含预测 |
| [MoonBright](https://www.usenix.org/conference/osdi26/presentation/zhang-yangyu) V | A/M：device-side PTE materialization、fresh-VA deferred TLB | allocation、LLM和fragmentation；无需新GPU硬件 |
| [Nixie](https://www.usenix.org/conference/osdi26/presentation/xu-yechen) P | M：allocation/launch协调的consumer GPU temporal sharing | interactive+long LLM latency及pinned RAM |
| [μShell](https://www.usenix.org/conference/osdi26/presentation/chen-jiyang) P | A/M：可组合vFPGA modules+IPC/capabilities的microkernel shell | 真实FPGA应用性能/可组合性/资源 |
| [ASI Heterogeneity](https://www.usenix.org/conference/osdi26/presentation/li-suyi) P | I/M/S：跨vendor fleet碎片与CPU/locality约束的生产洞见 | 六个月155410GPU trace及已部署scheduler |
| [Sereno](https://www.usenix.org/conference/osdi26/presentation/xin) P | I/M：移动NPU bandwidth优先权造成不对称干扰；投机提供yield点 | 商用手机前台jank与LLM吞吐 |
| [SMARTTalk](https://www.usenix.org/conference/osdi26/presentation/akewar) P | A/M：把SSD trend变为可供LLM推理的表示层 | 生产SMART trace故障预测/解释质量 |
| [PeeR](https://www.usenix.org/conference/osdi26/presentation/carin) P | A/M：把eBPF任务作为可抢占/调度对象、helper处yield | Redis/Memcached/TPC-C等tail与公平性 |


### SOSP24：官方程序确认、作者/出版者材料补充

| Paper / reading | 主张类型与具体新意 | 如何展示收益 / primary补充 |
| --- | --- | --- |
| [Perseus / Energy Bloat](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final484-acmpaginated.pdf) P | I/M：非关键路径能耗可移除，graph-cut选time-energy frontier | GPT/Bloom training能耗与throughput；[primary](https://arxiv.org/abs/2312.06902) |
| [FractalTensor](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final227-acmpaginated.pdf) P | A/M：nested tensor ADT+ETDG显式暴露嵌套并行和reuse | whole-program GPU计算性能；[primary](https://www.microsoft.com/en-us/research/publication/uncovering-nested-data-parallelism-and-data-reuse-in-dnn-computation-with-fractaltensor/) |
| [HotSPa](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final480-acmpaginated.pdf) P | I/M：同mini-batch不同sequence组热切parallelism | 切换参数/grad成本与完整training；[primary](https://doi.org/10.1145/3694715.3695969) |
| [Tenplex](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final668-acmpaginated.pdf) V | A/M：PTC把training state外部化并重分片 | GPU增减/维护/故障下动态parallelism；[primary](https://arxiv.org/html/2312.05181v3) |
| [ReCycle](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final196-acmpaginated.pdf) P | M/I：利用data parallel冗余和pipeline bubbles绕过失败 | 故障下训练吞吐，不依赖spare机器；[primary](https://arxiv.org/abs/2405.14009) |
| [KFlex](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final92-acmpaginated.pdf) P | A/M：把kernel interface compliance和extension correctness分开验证 | eBPF扩展flexibility、安全及runtime开销；[primary](https://doi.org/10.1145/3694715.3695950) |
| [Skyloft](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final578-acmpaginated.pdf) P | A/M：Uintr timer让用户态可抢占并通用化scheduler policy | 多应用tail/CPU效率与RocksDB；[primary](https://madsys.cs.tsinghua.edu.cn/publication/skyloft-a-general-high-efficient-scheduling-framework-in-user-space/SOSP24-Jia.pdf) |
| [Vessel / uProcess](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final709-acmpaginated.pdf) P | A/M：Uintr+MPK构成pure-userspace process与快速换核 | LC/BE混部core-switch和tail；[primary](https://chenyoumin1993.github.io/papers/sosp24-vessel.pdf) |
| [LazyLog](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final1181-acmpaginated.pdf) P | A/I：shared-log append与ordering在时间上解耦 | 两个linearizable实现的低延迟对照；[primary](https://doi.org/10.1145/3694715.3695983) |
| [SigmaOS](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final60-acmpaginated.pdf) P | A/M：procs+σEP统一serverless/microservice与tenant通信 | 启动微基准、DeathStarBench/MapReduce等；[primary](https://pdos.csail.mit.edu/papers/sigmaos%3Asosp24.pdf) |
| [SilvanForge](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final168-acmpaginated.pdf) P | A/M：schedule language+retargetable决策树compiler | CPU/GPU、多batch下生成code性能；[primary](https://www.microsoft.com/en-us/research/publication/silvanforge-a-schedule-guided-retargetable-compiler-for-decision-tree-inference/) |
| [T10](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final145-acmpaginated.pdf) P | A/M：rTensor和compute-shift映射片上分布式memory | 真实Graphcore IPU的model性能/scale；[primary](https://arxiv.org/abs/2408.04808) |
| [PowerInfer](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final392-acmpaginated.pdf) P | M/I：activation locality指导hot GPU/cold CPU neurons | consumer GPU速度、accuracy及资源成本；[primary](https://arxiv.org/abs/2312.12456) |
| [Apparate](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final363-acmpaginated.pdf) P | M/I：early-exit反馈指导在线精度/latency adaptation | CV/NLP/generative服务的精度/延迟/吞吐；[primary](https://nexs.scs.gatech.edu/publications/2024-apparate.html) |
| [Per-input Compute Adaptation](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final738-acmpaginated.pdf) P | M/I：输入级压缩/选择配置而非统一静态模型 | accuracy约束下DNN serving throughput；[primary](https://doi.org/10.1145/3694715.3695978) |
| [LoongServe](https://sigops.org/s/conferences/sosp/2024/assets/papers/sosp24-final71-acmpaginated.pdf) P | A/M：elastic sequence parallelism重新分配长context实例资源 | 不同长度/到达trace下goodput；[primary](https://arxiv.org/abs/2404.09526) |

### SOSP25：官方程序确认、作者/出版者材料补充

| Paper / reading | 主张类型与具体新意 | 如何展示收益 / primary补充 |
| --- | --- | --- |
| [LithOS](https://dl.acm.org/doi/10.1145/3731569.3764818) V | A/M：TPC/atom成为可分配执行粒度，right-sizing与power管理 | A100多租户、SLO/throughput/capacity/energy与消融；[primary](https://www.pdl.cmu.edu/PDL-FTP/BigLearning/lithos_sosp25.pdf) |
| [μFork](https://dl.acm.org/doi/10.1145/3731569.3764809) V | A/M：单VA内CHERI重定位与μprocess隔离支持POSIX fork | Redis/Nginx/Zygote实用兼容与fork成本；[primary](https://owl.eu.com/papers/ufork-sosp25.pdf) |
| [Tock experience](https://dl.acm.org/doi/10.1145/3731569.3764828) P | I/S：Rust+硬件保护的真实采用经验，不是重发首版抽象 | root-of-trust/产品部署及维护经验；[primary](https://arxiv.org/abs/2603.22585) |
| [Proto](https://dl.acm.org/doi/10.1145/3731569.3764811) P | A/I：按应用逐步构造自包含OS prototypes的教学设计 | commodity硬件、丰富应用及构造过程；[primary](https://arxiv.org/abs/2504.17984) |
| [CHERIoT RTOS](https://dl.acm.org/doi/10.1145/3731569.3764844) P | A/M：低成本embedded memory-safe compartments的软硬件co-design | 隔离、安全和embedded开销；[primary](https://www.cl.cam.ac.uk/research/security/ctsrd/pdfs/202510-sosp-cheriot-rtos.pdf) |
| [Miralis / Virtual Firmware Monitor](https://dl.acm.org/doi/10.1145/3731569.3764826) P | A/M：vendor firmware降权并虚拟化最高CPU特权 | 两平台真实firmware运行与symbolic验证；[primary](https://charlycst.github.io/papers/virtual-firmware-monitor.pdf) |
| [ByteRobust](https://dl.acm.org/doi/10.1145/3731569.3764838) P | M/S：日常故障检测/定位/恢复作为training infrastructure主路径 | 超大生产fleet与长周期ETTR；[primary](https://arxiv.org/abs/2509.16293) |
| [Sailor](https://dl.acm.org/doi/10.1145/3731569.3764839) P | A/M：planner+simulator+动态异构/geo training framework | throughput/cost、变动资源上的parallel计划；[primary](https://anakli.inf.ethz.ch/papers/sailor_sosp25.pdf) |
| [DCP](https://dl.acm.org/doi/10.1145/3731569.3764849) P | A/M：data/computation block可灵活映射的context parallelism | attention微基准及完整变长训练；[primary](https://arxiv.org/abs/2510.10620) |
| [TrainVerify](https://dl.acm.org/doi/10.1145/3731569.3764850) P | M：shape reduction+分阶段证明parallel plan逻辑等价 | 大型LLM plan verification与真实error；[primary](https://arxiv.org/abs/2506.15961) |
| [Mycroft](https://dl.acm.org/doi/10.1145/3731569.3764848) P | I/M/S：把collective内部control/data dependency显式用于诊断 | 生产collective异常和故障注入；[primary](https://arxiv.org/abs/2509.03018) |
| [Atropos](https://dl.acm.org/doi/10.1145/3731569.3764835) P | M/I：按request资源使用取消造成overload的culprit，而非被阻塞victim | 六个应用、16个真实overload场景的SLO与drop；[primary](https://web.eecs.umich.edu/~ryanph/paper/atropos-sosp25.pdf) |
| [PHOENIX partial-state recovery](https://dl.acm.org/doi/10.1145/3731569.3764858) V | A/M：保留long-lived state，丢transient并重启执行 | 六个应用（含计算任务）的真实bug/故障注入；[primary](https://web.eecs.umich.edu/~ryanph/paper/phoenix-sosp25.pdf) |
| [HeteroInfer / Mobile SoC](https://dl.acm.org/doi/10.1145/3731569.3764808) P | I/M：共享带宽/processor特征驱动GPU/NPU协同 | 商用mobile SoC heterogeneous inference；[primary](https://ipads.se.sjtu.edu.cn/zh/publications/sosp25-chen.pdf) |
| [IC-Cache](https://dl.acm.org/doi/10.1145/3731569.3764829) P | I/M：用历史大模型回答给小模型in-context增强并路由 | 真实query质量、latency及throughput；[primary](https://arxiv.org/abs/2501.12689) |
| [PrefillOnly](https://dl.acm.org/doi/10.1145/3731569.3764834) P | I/M：固定单token输出意味着KV可丢、JCT可预测 | memory-lean prefilling与调度的SLO/QPS；[primary](https://arxiv.org/abs/2505.07203) |
| [Pie](https://dl.acm.org/doi/10.1145/3731569.3764814) V | A/M：inferlet+显式KV资源/command queue API，Wasm sandbox | agentic workflows及传统任务开销；[primary](https://arxiv.org/html/2510.24051v1) |
| [DiffKV](https://dl.acm.org/doi/10.1145/3731569.3764810) P | M/I：key/value、token、head三个层次差异化压缩 | 质量约束下KV compression与服务吞吐；[primary](https://ipads.se.sjtu.edu.cn/zh/publications/sosp25-zhang.pdf) |
| [Jenga](https://dl.acm.org/doi/10.1145/3731569.3764823) P | A/M：heterogeneous embedding两级allocator+layer cache policy API | 不同LLM/硬件上的显存利用与throughput；[primary](https://arxiv.org/abs/2503.18292) |
| [Tempo](https://dl.acm.org/doi/10.1145/3731569.3764840) P | A/M：recurrent tensor时间维与symbolic dependence graph | 动态DNN仍可whole-program编译优化；[primary](https://www.doc.ic.ac.uk/~pms20/publication/tempo/) |
| [SAND](https://dl.acm.org/doi/10.1145/3731569.3764847) P | A/M：video view虚拟对象隐藏preprocessing并共享reuse | 多VDL应用/并行环境的preprocess与GPU利用；[primary](https://ina.kaist.ac.kr/assets/bibliography/SAND.pdf) |
| [METIS](https://dl.acm.org/doi/10.1145/3731569.3764855) P | M/I：RAG配置质量与query调度联合适配 | 多RAG-QA数据集同quality下latency；[primary](https://www.microsoft.com/en-us/research/wp-content/uploads/2025/10/sosp25-final547.pdf) |
| [HedraRAG](https://dl.acm.org/doi/10.1145/3731569.3764806) P | A/M：graph/wavefront重写协调retrieval和generation | 多RAG workload的CPU/GPU执行latency；[primary](https://arxiv.org/abs/2507.09138) |
| [Coyote v2](https://dl.acm.org/doi/10.1145/3731569.3764845) P | A/M：提高FPGA shell/programming接口层次 | 系统原型与real FPGA workloads；[primary](https://doi.org/10.1145/3731569.3764845) |
| [Atmosphere](https://dl.acm.org/doi/10.1145/3731569.3764821) P | A/M：Rust/Verus实用verified microkernel与资源接口 | refinement proofs、验证工时/速度及系统实现；[primary](https://mars-research.github.io/doc/2025-sosp-atmo.pdf) |
| [TickTock](https://dl.acm.org/doi/10.1145/3731569.3764856) P | A/M：verification-guided granular process isolation | 真实Tock isolation bugs、形式保证及关键路径成本；[primary](https://css.csail.mit.edu/6.5660/2026/readings/ticktock.pdf) |
| [GoFS](https://dl.acm.org/doi/10.1145/3731569.3764857) P | A/M：filesystem/存储管理offload到GPU、per-SM管理 | GPU真实应用相对host/GDS路径；[primary](https://experts.illinois.edu/en/publications/managing-scalable-direct-storage-accesses-for-gpus-with-gofs/) |
| [PhoenixOS GPU checkpoint](https://dl.acm.org/doi/10.1145/3731569.3764813) P | M：validated speculation实现concurrent GPU snapshot | checkpoint/restore微基准与GPU应用；[primary](https://ipads.se.sjtu.edu.cn/zh/publications/sosp25-wei.pdf) |
| [KTransformers](https://dl.acm.org/doi/10.1145/3731569.3764843) P | A/M：CPU/GPU hybrid MoE operator placement与执行优化 | 大MoE本地inference/phase benchmark；[primary](https://github.com/kvcache-ai/ktransformers) |
| [Aegaeon](https://dl.acm.org/doi/10.1145/3731569.3764815) V | A/M/S：token级autoscaling及分离式prefill/decode pooling | marketplace生产GPU资源与SLO实验；[primary](https://ennanzhai.github.io/pub/sosp25-aegaeon.pdf) |
| [Mercury](https://dl.acm.org/doi/10.1145/3731569.3764798) P | A/M：CommIR把remote GPU memory作为可调度memory层 | 生成multiGPU算子对手工RingAttention/Ulysses；[primary](https://doi.org/10.1145/3731569.3764798) |
| [Copier](https://dl.acm.org/doi/10.1145/3731569.3764800) V | A/M：async copy/部分完成+csync成为跨client OS服务 | copy语义证明、Redis/proxy/library/手机应用；[primary](https://ipads.se.sjtu.edu.cn/zh/publications/sosp25-he.pdf) |
| [CortenMM](https://dl.acm.org/doi/10.1145/3731569.3764836) P | A/M：去软件VMA层的clean-slate memory manager | 正确性保证及memory-management成本/并发；[primary](https://web.cs.ucla.edu/~tamir/papers/sosp25.pdf) |
| [μTPS](https://doi.org/10.1145/3731569.3764794) P | A/M：分离cache-resident与memory-resident stages、专用线程池/资源 | 两个KVS实现对run-to-completion；[primary PDF](https://cgi.di.uoa.gr/~mema/courses/m131/papers/tps.pdf) |
| [Scalable Address Spaces](https://travis1829.github.io/assets/pdf/interval-vm.pdf) P | M：concurrent interval skiplist把mapping/locking合并，parallelize地址空间操作 | Linux6.8真实应用与mmap并发benchmark；[官方日程](https://sigops.org/s/conferences/sosp/2025/schedule.html) |

以上不是“新abstract名词排行榜”。如Parrot/Pie/BatchGen证明接口新增的优化空间；LithOS/XSched/MPK证明机制或执行粒度；Straggler/ByteRobust/Tock证明洞见或部署经验。每条仍需足够实证。MaLV-OS、ProbeLogits均是相关preprint，**没有因为本轮读到它们就列为OSDI/SOSP录用**；Mirage MPK是OSDI26，Medusa是ASPLOS25，Mooncake是FAST25，不混会议。


## 2. 七个边界逐一判定

比较标准是：对象能表示什么、允许哪些操作、谁拥有哪些状态、遇到异步完成/失败如何处理。名字或Rust类型的存在都不够。下列“扩展”只表示设计差分，**不表示扩展已经实现**；§4.1自己把这些API标为目标合约。[当前定义及状态机](../design.md#41-objects-ownership-and-operations)。

| ModelOS对象 | 最近抽象与一手设计证据 | 精确差分与裁定 |
| --- | --- | --- |
| Model Image | GPUReplay recording包含GPU代码、commands、映射和I/O绑定；Medusa materialized CUDA graphs；OCI内容寻址manifest/config及platform；CUDA/CRIU checkpoint包含运行状态。[GR §3–4](https://arxiv.org/html/2105.05085v4)、[Medusa §4–6](https://minhui-xie.github.io/papers/asplos25-medusa.pdf)、[OCI config](https://github.com/opencontainers/image-spec/blob/main/config.md)、[checkpoint](https://github.com/NVIDIA/cuda-checkpoint) | **扩展GPUReplay/物化工件：增加现代NVIDIA RM兼容、batch bucket及model-specific schema；异步footprint/依赖契约尚待证明。** 不可变、hash、validate/load不是新抽象；GR也已有峰值内存检查。OCI本身是rootfs+执行配置，不能误说已有GPU trace语义。去掉CPU进程镜像也是选择保存什么，不自动构成新对象。 |
| Model Instance | Prism engine pool把model/engine生命周期分开，保留VA/distributed contexts后可载另一模型；Aegaeon的token级服务实例有weight/KV切换；Gdev有GPU context/channel/address space。[Prism §5.3/6](https://arxiv.org/html/2505.04021v3)、[Aegaeon §4–6](https://ennanzhai.github.io/pub/sosp25-aegaeon.pdf)、[Gdev §2–5](https://www.usenix.org/system/files/conference/atc12/atc12-final319.pdf) | **已有，主要改名。** image generation、refcounts、ready/quiesce/retain/restore是熟悉的资源生命周期。潜在扩展只在“持有的GPU资源不随host runtime/kernel寿命消失”；需要具体adoption协议，不能以状态图证明。 |
| Request | vLLM sequence/block table及COW/swap；Llumnix可迁移request+KV、priority；Pie Inferlet/Context可保留并操作KV、IO；ProbeLogits KV进程状态。[vLLM §4](https://arxiv.org/html/2309.06180v1)、[Llumnix §4](https://arxiv.org/html/2406.03243v1)、[Pie §4–5](https://arxiv.org/html/2510.24051v1)、[Probe §4](https://arxiv.org/html/2604.11943v1) | **已有，主要改名。** tenant、deadline、budget、model version、cancellation都是扩充字段；kernel handle而非raw地址属于能力式资源接口。只有新增可执行隔离/回收保证及反例测试，才可能超越runtime Request；目前bounded prefix cache不是完整conversation object。 |
| Job | 训练runtime本来拥有dataset cursor/RNG/optimizer/gradients/checkpoint；Tenplex的PTC外部化并重分片job state；PHOENIX允许持久long-lived state与重建transient执行。[Tenplex作者版](https://arxiv.org/abs/2312.05181)、[PHOENIX §3–4](https://web.eecs.umich.edu/~ryanph/paper/phoenix-sosp25.pdf) | **已有，主要改名。** private adapter+immutable base和commit/pause/checkpoint不新。ModelOS还没有native training Engine，不能把LoRA API表列为已验证新OS抽象。[本仓库边界](../osdi/abstractions.md) |
| Task | PTask的GPU/CPU/dataflow vertex+ports+datablocks；Demikernel的queue descriptor/qtoken与DMA-buffer完成所有权；Theseus typed task生命周期；Linux dma_fence作为异步缓冲使用完成的先例。[PTask §3–4](https://baishakhir.github.io/uploads/sosp11rossbach-ptask.pdf)、[Demi §3–5](https://irenezhang.net/papers/demikernel-sosp21.pdf)、[Theseus §4.3.2](https://www.yecl.org/publications/boos2020osdi.pdf)、[dma-fence](https://docs.kernel.org/driver-api/dma-buf.html) | **已有，主要改名；跨device-epoch验证是候选扩展。** CPU返回≠DMA完成、buffer需活到fence后不是新语义。device epoch+buffer generation可以改善ABA/迟到完成，但必须说明reset/fence的新增保证，不能把几个generation字段当机制。 |
| device-owner | Exokernel安全绑定/可见撤销；Arrakis control-plane分配VNIC/filter capability；Barrelfish driver/monitor；Gdev统一GPU runtime；Linux设备驱动统一queues/reset。[Exo §3–5](https://pdos.csail.mit.edu/6.828/2008/readings/engler95exokernel.pdf)、[Arrakis §3](https://drkp.net/papers/arrakis-tr.pdf)、[Barrelfish §4](https://www.sigops.org/s/conferences/sosp/2009/papers/baumann-sosp09.pdf) | **已有，主要改名。** 持有整GPU的manager下发受检capabilities就是传统protection/management分层。差分是服务租户不对应host进程；须证明实际撤销/隔离/错误恢复比已有delegation强在哪里。 |
| 无通用process、无每应用address-space抽象 | Mirage unikernel单用途镜像；Theseus明确SAS/SPL、compiler ownership；PTask可无user-mode host；Anima bare-metal inference。[Unikernels §2](https://anil.recoil.org/papers/2013-asplos-mirage.pdf)、[Theseus §3/4.1](https://www.yecl.org/publications/boos2020osdi.pdf)、[PTask §4](https://baishakhir.github.io/uploads/sosp11rossbach-ptask.pdf)、[Anima §6](https://arxiv.org/html/2604.11943v1) | **已有的OS设计选择，不是新原则。** ModelOS保留CPU/GPU虚拟地址和硬件页表，删除的是租户看到的通用地址空间API，不是地址翻译；Theseus也用页表。与UKL的区别是UKL明确保留process/多进程Linux语义；与Barrelfish的区别是后者刻意保留多domain/monitor。 |

## 3. 必读设计的证据账本

这里补上上一轮“机制审查”缺失的抽象含义。除注明者，读的是链接全文的设计节；不是根据摘要推断。正文读取不等于运行artifact。

| 系统 / 阅读范围 | 设计实质、与ModelOS的关系、不能声称的东西 |
| --- | --- |
| [PTask §3–5](https://baishakhir.github.io/uploads/sosp11rossbach-ptask.pdf) V | ptask是类似process的加速器执行对象，可无user-mode host；port/channel/graph/datablock/template把依赖和多内存视图显式化，统一resource manager谈公平/隔离。原型仍用用户runtime/现有驱动，不能说已替换现代libcuda。对“GPU任务成为OS对象”是直接先例。 |
| [Gdev §3–5](https://www.usenix.org/system/files/conference/atc12/atc12-final319.pdf) V | 把runtime放内核，从API边界管理GPU，提供context、共享device memory、swap、独立compute/DMA队列。它认为无需额外编程抽象；保留GPU address spaces/OS processes，不是no-process OS。 |
| [GPUReplay §3–6/9](https://arxiv.org/html/2105.05085v4) V | recording本来就是一次运行产生的可复用执行工件；有参数化、分段、相同GPU VA、CPU stitching。不能把“完整engine先跑、以后仅回放”称为新抽象；异步限制和不同input发现方式的差分在§4逐节比较。 |
| [Exokernel §3–5](https://pdos.csail.mit.edu/6.828/2008/readings/engler95exokernel.pdf) V | 用secure binding把authorization与反复使用分开，visible revocation/abort可回收资源；libOS自定对象/策略。不是完全无context/addressing：Aegis仍有addressing context等底层执行状态。它直接反驳领域专用资源接口必须全放ring0。 |
| [Arrakis §3](https://drkp.net/papers/arrakis-tr.pdf) V（作者TR版本） | control plane配置virtual device、queue、filter/rate，应用library独占数据路径；filter ID就是capability。保留保护域及硬件隔离，不是把所有软件放内核。能直接访问queue不意味着必须删除process。 |
| [IX §3–4](https://csl.stanford.edu/~christos/publications/2014.ix.osdi.pdf) V | Linux control plane+Dune protected dataplane；每dataplane单地址空间但application与dataplane分特权，提供run-to-completion、bounded batch、elastic threads。说明“bypass而保留边界”是强替代，不是no-isolation方案。 |
| [Demikernel §3–5](https://irenezhang.net/papers/demikernel-sosp21.pdf) V | queue descriptor、buffer/异步操作与completion抽象形成library datapath OS，多个device backend复用接口，普通OS仍做control plane。§4.2明确push转移buffer所有权、completion后归还，提供UAF protection但不禁止应用中途写buffer。不是LLM对象，但对“Task管理异步IO且不暴露POSIX”是先例。 |
| [Unikernels §2–3](https://anil.recoil.org/papers/2013-asplos-mirage.pdf) V | 源码/配置/协议库编成sealed单用途kernel image，单地址空间、type safety，hypervisor作为隔离单位。与Model Image来源不同（源编译vs捕获闭源执行），工件专用化/无通用process并不新。 |
| [UKL §3–4](https://arxiv.org/pdf/2206.00789) V（所链preprint） | supervisor运行的UKL process直接链接Linux/glibc，可选择bypass入口；保留普通user processes和Linux API，fork/exec语义需特判。不能说UKL已删尽进程，也不能说ring0运行应用是新事物。 |
| [Junction §3–6](https://joshfried.io/assets/pdf/junction_nsdi24.pdf) V | kProc隔离instance，内部uProc共享VA但可运行多个binary；libOS截获Linux API，seccomp限制host接口。它维护兼容性与密度，反驳只有彻底取消process才能消除频繁kernel crossing。 |
| [Theseus §3–6](https://www.yecl.org/publications/boos2020osdi.pdf) V | runtime-persistent cells、SAS/SPL和Rust intralingual设计；MappedPages等由client持有资源的typed ownership减state spill，core组件可live evolution/fault recovery。并非只有“Rust内核”标签；它已经论证资源生命周期移交语言。没有现代CUDA异步device状态接管实验。 |
| [Barrelfish/Multikernel §3–4](https://www.sigops.org/s/conferences/sosp/2009/papers/baumann-sosp09.pdf) V | 把OS视为分布式系统，以显式message、hardware-neutral结构、复制状态管理多核；CPU driver+user monitor、dispatcher和进程地址空间仍存在。新设计不必以“删除process”定义；ModelOS目前单GPU不能继承其可扩展性贡献。 |
| [LithOS §4–6](https://www.pdl.cmu.edu/PDL-FTP/BigLearning/lithos_sosp25.pdf) V | 可调TPC资源、atom、scheduler及QMD Prelude修改让驱动控制和kernel执行分开；CUDA graph可拆subgraph；跨block同步/persistent特殊kernel关闭atomization/stealing。在Linux/interposer/MPS上实现GPU OS，不是必换host；也不只是抽象名称，收益来自四项机制的消融。 |
| [Medusa §4–6](https://minhui-xie.github.io/papers/asplos25-medusa.pdf) V | 物化KV profiling和graphs；按buffer allocation序列识别并恢复pointer；triggering-kernel处理闭源cuBLAS；依然运行CUDA且要warm/capture首层。与below-driver字节镜像不同，但“离线构造、在线恢复执行”的接口先例明确。 |
| [Prism §4–6](https://arxiv.org/html/2505.04021v3) V；[kvcached设计/README](https://github.com/ovg-project/kvcached) V文档 | 弹性tensor把KV虚拟/物理分开；model/engine pool生命周期分离，共享内存压力指标和队列。组件支持vLLM/SGLang；不能把组件代码称为完整生产Prism artifact。对Instance/residency两项直接重合。 |
| [Aegaeon §4–6](https://ennanzhai.github.io/pub/sosp25-aegaeon.pdf) V | prefill/decode分池，decode按token而非整个request分配GPU，轻量context/weight切换和KV同步；保留CUDA/userspace，不是model image OS，但Instance/Request不再绑定一个固定GPU进程的思想已在。 |
| [MaLV-OS §4](https://arxiv.org/html/2508.03676v1#S4) V | **vision而非已实现整机OS评估**：Micro-LAKE让kernel用vGPU，MLaaS将model有关系统代码做loadable modules，扩展syscall并保留可不修改的user app；para/full-vGPU，其中G-VMCS需要新硬件。不是ModelOS的捕获/无进程实现，却已提出ML专用OS与模型代码下沉的宽泛主张。其“此前无人做OS for ML”是作者主张，不能照抄为历史事实。 |
| [ProbeLogits/Anima §3–6/10](https://arxiv.org/html/2604.11943v1) V | kernel logit probe/治理；§4 KvCheckpoint带维度检查、32MB cap，fork当前只是checkpoint的alias、复制而非GPU PTE COW；CPU bare-metal Rust inference，GPU是明确未做的后续项。不能声称已完成GPU conversation persistence，却足以否定“KV作为OS进程状态+fork/checkpoint”是新提法；作者说这些能力需kernel也没有排除vLLM/Pie等强反例。 |
| [OCI config](https://github.com/opencontainers/image-spec/blob/main/config.md)/[manifest](https://github.com/opencontainers/image-spec/blob/main/manifest.md) V规范；[CUDA checkpoint说明](https://github.com/NVIDIA/cuda-checkpoint) V | OCI不可变内容摘要、平台与配置是工件身份先例，不是live CUDA镜像；checkpoint是另一对象，先锁API、完成in-flight work、将device memory转host再释放资源，restore重建GPU状态。不能把普通OCI image与CRIU checkpoint混为一物，也不能把保留全部CPU状态当所有checkpoint的定义。 |
| [Tenplex §3–5](https://arxiv.org/html/2312.05181v3) V | PTC把dataset及iterator、model/optimizer分片表示为tensor collection，以slicing/partitioning/allocation函数描述并行配置；State Transformer经checkpoint接口取得状态，改变分片并恢复训练。已把job state从执行runtime外部化，不能把“Job是状态而非进程”称为新意；并非证明任意GPU执行状态都可迁移。 |
| [PHOENIX §3](https://web.eecs.umich.edu/~ryanph/paper/phoenix-sosp25.pdf) V；[Linux KHO ABI/overview](https://github.com/torvalds/linux/blob/master/Documentation/core-api/kho/index.rst)/[LUO uAPI](https://github.com/torvalds/linux/blob/master/Documentation/userspace-api/liveupdate.rst) V规范 | PHOENIX用preserve_exec移动选定PTE至新地址空间、保留原VA；developer负责自包含状态、unsafe region、恢复逻辑，可后台cross-check及fallback。它只保留memory，默认关闭files/sockets，不保留GPU设备或更换host kernel。KHO通过FDT/保留物理内存传递子系统状态，定义前后kernel ABI；LUO允许service保存FD，兼容性仍在开发。[LPC2026 VFIO/IOMMU议程](https://lpc.events/event/20/sessions/256/)明确保留直通设备/DMA。数据寿命超越kernel不是空白，不能把live GPU接管的完整产品资格从议程推出来。 |

额外命名风险：[IPADS Model Native Operating System项目页](https://ipads.sjtu.edu.cn/pub/projects/mos)已经公开使用model-native OS、model作为first-class citizen、heterogeneous execution与task persistence的愿景。这里只将它作为命名/定位先例，不把项目页的所有成果、数字或under-submission工作当作一个已实现的替代OS。它进一步反对用“model-native”本身作论文创新点；具体机制仍须按原论文比较。

## 4. 候选贡献能否幸存

### 4.1 Engine as compiler + inferred contracts：有条件扩展，最值得验证

把production engine叫“compiler”并未改变输入输出：一次执行生成recording、以后换输入复用，本身就是GPUReplay。真正差分应是输出工件含有哪些可检查契约，以及原有GPU模型之外的异步执行是否仍正确。以下按[GPUReplay正文](https://arxiv.org/html/2105.05085v4)逐节比较。

| GPUReplay节 | 先例已经做什么 | ModelOS可能增加什么 / 什么证据会推翻新意 |
| --- | --- | --- |
| §3.1 Using GR | 一次录制固定job序列；每layer或整NN；允许CPU/GPU交错，按phase分别record，CPU选择分支 | 多bucket/CPU专家segment不是从无到有。只有不要求developer重写graph、仍覆盖动态routing/shape组合的通用契约生成才是扩展；若只是每形状一份trace+手写adapter，就接近专门化移植。 |
| §3.2 GPU model、其后correctness/nondeterminism讨论 | 故意关闭异步submission避免IRQ合并/重放分歧；独占GPU，固定序列；允许重映射GPU物理页、保留VA | **保留真实多stream、跨engine fence/alias和异步copy依赖**是实质候选。需展示捕获保留重叠，而非录制时serialize或运行时全局drain；若串行也同样快且正确，复杂新OS机制的必要性下降。 |
| §4.1–4.3 | 已捕获寄存器交互、shader/commands、页表，在原GPU VA恢复；注意只取与job binary相关内存，不覆盖中间buffer | below-libcuda/RM/GSP capture在现代dGPU上是覆盖面扩展；精确mutable-footprint/liveness推断若能支持安全共享/更小恢复，可成机制贡献。若仅diff压缩快照、不带读写/alias生命周期保证，旧snapshot优化已很近。 |
| §4.4 I/O discovery | harness注入高熵magic并在dump定位input/output；歧义时换magic重跑；by-value/by-address annotation；不处理CPU reshape的某些路径 | 两capture差分不是新“自动找I/O”思想。要说明diff如何区分token IDs、position、KV/block table、address relocation、计时字段和scratch，且覆盖非连续/别名/CPU改写；对照magic法和手工contract，测误识别/漏写。 |
| §4.5/§5 replayer | abstract actions、等待/timeout、state divergence检查、reset/re-execution；§5.1已按MapGpuMem检查峰值内存并拒绝过大recording，且用GPU MMU约束访问；§5.3已有checkpoint/preemption | 依赖DAG+device epoch的精细completion/取消/隔离可能是扩展；需要跨stream迟到完成、取消后复用内存、GPU reset的反例测试。现有普通generation/fence字段不是新的失败语义。 |
| §6/§7/§9 | 集成GPU上多环境实现，bare-metal是其中一种；正确性用新随机输入，讨论dGPU适配困难 | 5090+SGLang/Strata证明工程一般性，但不能只靠换硬件/LLM获得新抽象。需至少不同engine/architecture/driver版本范围，以及捕获/recapture成本、unsupported行为拒绝和tuned Linux/raw-user replay控制。 |

**两个capture无法推出普遍contract。** 两次未变化的字节可能在第三种输入、另一sequence length、随机分支或allocator布局下变化；两次变化的也可能只是无用噪声。保存observed mutable bytes甚至不是“immutable计划”的定义：模板不可变，而每次执行的输入/可写区域必须显式实例化。即使所有GPU code bytes都保存了，也只能覆盖shader内部路径；新job/stream/shape仍需额外trace或运行时动作。这是由GR固定job模型与ModelOS的diff方法得出的推论，不是已经发现本仓库错算的实验结果。[GR §3.1/4.3/4.4](https://arxiv.org/html/2105.05085v4)、[我们的capture定义](../design.md#osdi-level-work)。

可证伪的窄命题应是：**在明确的engine/driver/shape族和可信GPU代码范围内，捕获器生成输入槽、可写footprint、alias集合、依赖与completion契约；拒绝越界/不兼容的执行，并让多请求安全复用已捕获异步执行。** 若GPUReplay后续/Medusa等artifact已有这套合约，或手写小Linux replayer以相同信息就有同样能力/成本，OS首创或OS必要性须撤回。当前已有同VA/原始RM对象恢复和多bucket exact-token证据，但未有通用contract健全性、异步闭包/拒绝覆盖率、跨engine泛化的证明；参见[设计中已做与未做](../design.md)、[当前抽象账本](../osdi/abstractions.md)。

### 4.2 Conversation as OS object：宽泛命题已存在；GPU-PTE实现只是条件机制

| 最近先例 | 与candidate逐项差分 |
| --- | --- |
| [vLLM §4.2–4.5](https://arxiv.org/html/2309.06180v1) V | logical/physical KV block、refcount、parallel samples/beam的COW、prefix共享、CPU swap已经存在，且论文明确类比fork/process tree。是软件block table，不是GPU MMU PTE。不能说缺少“fork语义”。 |
| [SGLang §4–5](https://arxiv.org/html/2312.07104v1) V | language fork/并行分支，radix树存活于请求结束后、refcount/eviction和cache-aware scheduling；不等于持久session的故障恢复协议。把请求结束后KV保留称为新conversation对象不成立。 |
| [Mooncake §3.2/4](https://www.usenix.org/system/files/fast25-qin.pdf) V | 内容hash分块、object-based API/global cache pool、prefill/decode转移；对象先于固定GPU instance存在。主要cache/reuse不是任意agent rollback；可再计算cache不等于提交一致的conversation持久状态。 |
| [LMCache §3–6](https://arxiv.org/html/2510.09665v1) V | KV connector解耦engine，controller有pin/lookup/move/evict/compress，virtual namespace跨GPU/CPU/disk/network；已把KV变为存储/通信对象。无证据表明只是“每进程临时cache”；durable commit/version语义仍须单独检查。 |
| [ProbeLogits §4/6/10](https://arxiv.org/html/2604.11943v1) V | 明确OS checkpoint/restore/fork/agent branching；当前fork为深拷贝checkpoint alias、32MB cap，未做GPU。它抢先的是概念和API，未抢完GPU-PTE COW机制。 |
| [Pie §4.1–4.2/5/6.3](https://arxiv.org/html/2510.24051v1) V | KvPage/Embed有opaque资源handle和每inferlet虚拟资源空间；page可显式分配、复制、import/export；support library另有Context管理KvPage及fork-join。API支持分支、协作与继续执行，Wasm沙箱不要求重写host OS。是conversation资源能力的强替代。 |
| [vAttention §5–6](https://arxiv.org/html/2405.04437v1) V；[MoonBright §3](https://www.usenix.org/system/files/osdi26-zhang-yangyu.pdf) V | 前者保留连续VA、动态物理映射，并改UVM driver提供更细分配；**没有读到其正文实现GPU-PTE COW，不照搬二手“支持COW”叙述**。后者把page-table materialization移到GPU，fresh VA避免旧TLB，remap/权限改动仍要flush。足以反驳“修改页表就需要no-process OS”。 |

**裁定：已有；潜在扩展是硬件页表COW+完整持久事务语义，不是conversation名字。** 真正fork至少要保留tokens/position、model+adapter+tokenizer/layout版本、RNG/sampling和必要hybrid recurrent状态；不是所有模型只存KV就能恢复。须定义不可变前缀与可写tail，分支何时发布/丢弃、断电提交点、hash不兼容拒绝、tenant隔离、删除与迟到DMA。硬件页粒度/TLB flush/页内两branch写入的代价须与软件COW比较。若用户态CUDA VMM（或小driver patch）+LMCache/Pie取得同语义和代价，OS必要性被推翻；若没有比旧软件COW更好的能力/成本，PTE实现也未必有论文价值。当前账本只有bounded prefix复用，没有完整fork/checkpoint/swap/persistence或PTE COW验收。[本仓库](../osdi/abstractions.md)、[vLLM实现语义](https://arxiv.org/html/2309.06180v1)。

### 4.3 Semantic residency：作为策略已经存在，不能主打OS首创

[本项目Strata报告](../osdi/strata.md)已经确认experts在VRAM/RAM、冷n-gram rows在disk及路由后分段；[KTransformers expert scheduling](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/kt-kernel/experts-sched-Tutorial.md)有frequency mask和dynamic expert redistribution；[PowerInfer](https://arxiv.org/abs/2312.12456)以hot/cold neuron placement和activation-aware运行；[vLLM](https://arxiv.org/html/2309.06180v1)、[Mooncake](https://www.usenix.org/system/files/fast25-qin.pdf)、[Prism/kvcached](https://arxiv.org/html/2505.04021v3)分别按KV/模型语义分配或迁移，而非仅等待通用page fault。**“对象是expert/KV/ngram并用routing而非fault”不新。** 不同对象统一记账、共同预算可能扩展这些系统，但“把三张LRU表放一起”不足以形成新抽象。

[CUDA Unified Memory设计](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html)也不能被画成只能被动fault：应用可prefetch/advise，coherent平台支持路径不同；routing-aware runtime可主动调度。需与“fault-only UVM”、explicit-prefetch UVM、engine已有tiering分开对照。潜在新增必须是跨expert/KV/ngram依赖的可行性/资源承诺或一致性契约，并说明为什么需要物理页/driver改动；若相同policy放在Strata/KT/kvcached就同样有效，OS贡献被推翻。当前resident placement disk读为零、native offload路径优化尚不齐，现有结果不能证明joint placement或OS收益。[现有边界](../osdi/abstractions.md)。

### 4.4 额外候选：device epoch与模型寿命解耦，条件性第二名

**“数据跨kernel重启”已经有先例。** Theseus live evolution减少state spill；PHOENIX保留long-lived数据、重建transient执行；KHO的FDT+ABI保留物理页；LUO有service/FD生命周期；[LPC2026 VFIO/IOMMU Live Update](https://lpc.events/event/20/sessions/256/)明确面向直通GPU/NIC/SSD和持续DMA。CUDA checkpoint/CRIUgpu/PhoenixOS则保存GPU状态后重建执行。不能通过略去这些先例把retained-data恢复叫作新模型OS原则。[Theseus §5–6](https://www.yecl.org/publications/boos2020osdi.pdf)、[KHO](https://github.com/torvalds/linux/blob/master/Documentation/core-api/kho/index.rst)、[CUDA checkpoint](https://github.com/NVIDIA/cuda-checkpoint)、[PhoenixOS](https://ipads.se.sjtu.edu.cn/zh/publications/sosp25-wei.pdf)。

剩下可测试的窄差分是：**显式model state与device execution分别有generation；旧kernel退出时证明所有queue/映射/firmware引用闭包，新的kernel在不重建CUDA context、不重载全部weight/KV的条件下接管同一GPU执行epoch，迟到IRQ/DMA与cancel不会污染新请求；不兼容就拒绝或隔离。** 这是待证明的协议，不是已知空白的“第一”。如果Linux KHO/VFIO保留设备+对应driver reattach已给出同一闭包与failure semantics，那么这一 framing 只剩model-specific应用。现有设计也把retained bytes、reconstructed execution、live context adoption分开；当前没有端到端live adoption服务验收，不能以VRAM内容未丢当作接管成功。[设计 §9.2](../design.md#92-persistence-contract)、[抽象账本](../osdi/abstractions.md)。

另一个可能方向是**无CPU进程的请求级撤销/隔离证明**，但Exokernel能力撤销、Theseus ownership、PTask调度和Probe/Pie沙箱已给出大部分结构。只有覆盖不受Rust检查的GPU code、GSP、DMA和reset故障域，并在并发下证明资源界限，才是具体新挑战。当前可信image+不暴露raw地址只是威胁模型与接口约束，尚非memory isolation证明。[设计 §10](../design.md#10-c3-isolation-spatial-and-temporal-ownership)。

## 5. 最好两种framing：评审会如何写

以下是本lane拟写的评审意见，不是他人原话；“有”仅指仓库记录，不表示本lane独立复现。把abstract重新命名无法回答其中任何一条。

| Framing A：从production stack编译出可管理的异步执行契约 | 可回答的证据；现状 |
| --- | --- |
| “这就是GPUReplay移植NVIDIA，automatic I/O也已有。” | 逐项展示GR关闭async的限制如何解除，自动提取alias/read-write/dependency/fence契约，支持真实多stream重叠和多个shape；和GR式sync/magic发现对照。**有：**原VA/RM和exact-token、多bucket与分段组件；**缺：**通用contract完整性、异步并发保留证据、unsupported拒绝和误发现统计。[GR](https://arxiv.org/html/2105.05085v4)、[当前账本](../osdi/abstractions.md) |
| “有限diff只是观察，不能保证新输入正确。” | 明确可接受输入/shape族，训练集capture与held-out验证分开，adversarial values/offsets、unseen routing/length、alias与allocator扰动；补安全检查/保守fallback或可证界限。**有：**有限exact输出；**缺：**充分contract或实测覆盖率与拒绝机制。不得用已匹配tokens宣称普遍correctness。[capture定义](../design.md#osdi-level-work) |
| “做个Linux raw-driver replayer就一样；新OS是附带包装。” | 同image/同cubin/同HTTP、同预热/页cache，比较minimal C/libcuda、raw-user RM/QMD、checkpoint和ModelOS；列出每个胜出能力依赖的kernel/GSP/closed libcuda改动，测成本/限制。**有：**warm parity、单次same-cubin cold、Linux warm restart；**缺：**raw-user replay等价控制和必需OS增益。[账本](../osdi/abstractions.md)、[先例](2026-11-closest-work.md) |
| “只能一个tiny模型和固定driver，不可推广。” | 多engine/模型结构、buckets/chunks、CPU/GPU协同；recapture成本、跨版本失败边界和artifact复现。**有：**SGLang与Strata部分端到端/组件证据；**缺：**完整production优化等价、多版本适用范围和重复样本。[账本](../osdi/abstractions.md) |

| Framing B：模型状态/活设备执行独立于host-kernel epoch | 可回答的证据；现状 |
| --- | --- |
| “KHO/LUO/VFIO、Theseus、checkpoint早就把寿命解耦了。” | 明确区分retained bytes、execution reconstruction和live hardware adoption；与Linux Live Update同device状态比较，指出model-aware闭包/兼容检查增加什么。**有：**设计区分、普通capture restore；**缺：**live-adoption成功、相对于KHO/VFIO的新增协议/能力。[KHO](https://github.com/torvalds/linux/blob/master/Documentation/core-api/kho/index.rst)、[LPC](https://lpc.events/event/20/sessions/256/)、[设计](../design.md#92-persistence-contract) |
| “保留VRAM不是继续服务；旧DMA、GSP handles和TLB怎么办？” | 提交/完成/撤销状态图对应真实queue/fence；不同boot epoch注入迟到完成、stale handle、incompatible firmware、reset失败；drain/quarantine不得释放仍被访问的page。**有：**目标状态机；**缺：**完整实现、故障注入及持续HTTP exact输出。[目标state machine](../design.md#42-state-machines) |
| “只在计划内kexec时保留，不能声称容错或掉电持久。” | 分别报告planned update、CPU crash、GPU reset、power loss的恢复承诺及failure coverage。**有：**设计把域分开；**缺：**各域资格测试。GPU硬件state活着与disk durable commit必须分图。[设计 persistence](../design.md#92-persistence-contract) |
| “重建context已足够快，live adoption复杂而不值。” | 同模型大小/压力下重复对比CRIU/cuda-checkpoint、Linux retained loader、sleep及KHO路径，报告TTFT、停机、RAM/VRAM占用及恢复失败率。**有：**cold/restart和RAM sleep边界；**缺：**这个framing对应的matched measured win。[数值边界](2026-11-numbers.md)、[当前账本](../osdi/abstractions.md) |

## 6. 给协调者的一条thesis建议与反转条件

**建议现在不要定稿thesis；用“删除传统边界后，哪个具体执行/生命周期合约变得可行或更便宜”作为论文检验框架，待优化和完整路径归因后选主贡献。** 这遵循operator quote 86；engine-as-compiler是迁移手段，不把它本身提升为重点。A是当前最清楚的机制差分检查，B只有协议确有增量且实现后才可能成为OS能力；五个对象名字、ring0位置和“first-class model”都不能单独作新颖性。Conversation和semantic residency除非有前述机制增量，不列独立首创。新设计的单owner run-to-completion、布局前移和生命周期协同，应对照IX/Demikernel等已有结构，以全路径新收益/新洞见证明整体价值；不能由“旧组件”直接否定组合，也不能以“新OS”免除对照。如果最佳Linux小runtime同样实现全部能力且成本无差，不应声称换OS必要。[operator与当前方向](../user-instruction.md)、[CFP](https://www.usenix.org/conference/osdi27/call-for-papers)、[IX](https://csl.stanford.edu/~christos/publications/2014.ix.osdi.pdf)、[Demikernel](https://irenezhang.net/papers/demikernel-sosp21.pdf)、[我们的控制义务](../osdi/abstractions.md)。

**反转条件：** 若A的所谓契约仍只有capture diff+手工adapter，或已有artifact覆盖相同async/shape/lifetime约束，撤回其抽象新颖性；若KHO/VFIO reattach给出相同device epoch语义，撤回B的独立性；若完整安全契约/泛化/用户态强控制都无法建立，则本轮结论是“尚无足够的新抽象/新OS设计证据”，而不是继续堆新对象名。最终设计选择仍由协调者根据证据记录。

**读取限制：** 必选名单的设计部分均已读（UKL用作者preprint，Arrakis用作者TR，版本如上）；GPUReplay/Medusa/Prism/Aegaeon结合上一轮原文并复读关键节。MaLV-OS是vision，Probe是CPU原型，均不提升成会议录用或现代GPU服务证明。官方SOSP24某些PDF返回401、SOSP25 ACM全文多为403，另尝试Crossref出现空abstract/429；程序表的P/U明确区分作者摘要和未读内容，不从标题捏造评估。新增相关MoonBright/Arca/Spice、Tenplex与PHOENIX读设计正文；PHOENIX不与PhoenixOS GPU checkpoint混为一物。没有用二手笔记判定必选系统的抽象。
