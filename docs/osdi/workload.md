# 真实负载回放与优化建议（quote 115）

2026-11-06，workload lane。这里只增加实验输入和分析，不改设计与冻结计划。
**当前状态：公开数据及冻结文件已就绪；共享生成器的定时回放接口待 repo 接入，
GPU 烟测尚未完成。** 表中的负载统计来自文件，缓存与并发数字是明确假设下的离线分析，
不是 ModelOS、SGLang 或 MoE 的性能结果。

## 数据选择与公开性

| 数据 | 字段与缺失信息 | 规模；本次保留 | 许可、使用论文、适用场景 |
|---|---|---|---|
| Azure LLM 2023 code / conversation | TIMESTAMP、ContextTokens、GeneratedTokens；无文本、模型身份、prefix | 8819 / 19366 行，320117 / 719188 B；均完整取得 | CC BY 4.0；Splitwise，BlitzScale，Libra，FineMoE；小模型与 MoE 的到达和长度 |
| Azure LLM 2024 | 同上；描述采集于 2024-05-10 至 19，文件名为 1week | code 691989454 B、conv 1135195393 B；只读发布说明与 release 大小，未下载 | CC BY 4.0；DynamoLLM（HPCA’25）；长时间负载变化，后续可有界截取 |
| BurstGPT v2 | 实际下载的六列为 Timestamp、Model、Request tokens、Response tokens、Total tokens、Log Type；无文本或 prefix。当前 README 新增 Session ID、Elapsed time，但本文件没有 | 早期两文件约 529 万行，后续第三文件约 534 万行；第一个 release CSV 52283111 B；只流读前 20000 行、852262 B | CC BY 4.0；BurstGPT（KDD’25）、BlitzScale（OSDI’25）、Libra（NSDI’26）；突发、失败与长短请求混合 |
| Mooncake FAST’25 | timestamp（ms）、input_length、output_length、hash_ids；512-token 累积前缀哈希，无原文/原始 token | conversation 12031 行 / 3029533 B，toolagent 23608 / 4415857 B，synthetic 3993 / 1136313 B；三份完整取得 | 仓库 Apache 2.0，未发现独立 trace 许可证；Mooncake（FAST’25）；前缀缓存与成组到达 |
| ShareGPT Vicuna V3 cleaned split | id、conversations 中 from/value；真实文本、多轮顺序，无生产到达时间 | 发行说明约 5.3 万 cleaned conversations；现有冻结父文件 672837942 B，仅提取首 6000 条首轮文本、9097408 B，不复制父文件 | 发布卡标 Apache 2.0；DistServe（OSDI’24）、Pensieve（EuroSys’25）、Aegaeon（SOSP’25）、FineMoE（EuroSys’26）；文本补配与 MoE |
| LMSYS-Chat-1M | conversation_id、model、conversation、language、moderation、redacted；无服务端到达轨迹 | 100 万会话、25 模型；未下载、未取受限文件大小 | LMSYS-Chat-1M 自定义数据协议，需 HF 登录并接受条款；FineMoE 使用；可补充真实文本与模型选择，不能单凭它还原模型空闲时间 |
| Azure Functions 2019 | HashOwner/HashApp/HashFunction、trigger、1440 个每分钟调用数，另有执行时长/内存统计；无逐请求到达和 LLM 文本 | 14 天，tar.xz 142968140 B；未下载 | CC BY 4.0；ServerlessLLM（OSDI’24）使用这种 FaaS→模型代理，不是原生多 LLM 轨迹 |
| Azure Functions 2021 | app、func、end_timestamp、duration；到达=end−duration，模型身份必须由 app:func 联合映射；发布方已修改时间戳 | 14 天、1980951 行；RAR 18444269 B。只保留第 1 天选定 32 个函数的 1331 行；不保留完整解压 CSV | CC BY 4.0；Harvest VM（SOSP’21）；多模型空闲、偏斜与停车，真实 FaaS 时间而非 LLM 到达的声称 |

数据字段、许可和下载入口以 [Azure 2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md)、
[Azure 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)、
[BurstGPT](https://github.com/HPMLL/BurstGPT)、
[Mooncake FAST25 发布](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release)、
[ShareGPT 发布卡](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered)、
[LMSYS 数据卡及条款](https://huggingface.co/datasets/lmsys/lmsys-chat-1m)、
[Functions 2019](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md)、
[Functions 2021](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md)为准。
Azure 2023 文档称 11 月 11 日，CSV 实际日期为 11 月 16 日，转换按文件日期，不擅自修正。
所有实际输入 SHA-256、字节数及固定 Git revision 都在
[输入锁定文件](../../serve/eval/traces/sources.json)。原始数据、论文副本和临时分析均在
`/workspaces/datasets/traces/`，来源数据与研究材料约 56 MiB（验证构建产物另计）；没有下载 gated 数据或模型权重。

## 论文评估原文读到的方法

| 论文与评估节 | 实际用法与硬件缩放；对我们的启示 |
|---|---|
| [Splitwise ISCA’24 §V-B / VI](https://www.microsoft.com/en-us/research/uploads/prodnew/2023/12/Splitwise_ISCA24.pdf) | Azure 长度分布，重新生成并调 Poisson rate；A100/H100 先 profile 再建集群模型。不是生产到达时间回放 |
| [BlitzScale OSDI’25 §5](https://www.usenix.org/system/files/osdi25-zhang-dingyan.pdf) | BurstGPT、Azure-Code、Azure-Conv；用 TraceUpscaler 保留时间模式，平均负载设为本集群最大服务能力一半。硬件容量标定应按模型和形状进行 |
| [Libra NSDI’26 §6.1](https://www.usenix.org/system/files/nsdi26-ruan-libra.pdf) | Azure Code / BurstGPT 等长度，Poisson 到达，按 14B/32B/72B 分别用 2/4/8 A100，扫 QPS。不能说它保留原始 burst 时间 |
| [Pensieve EuroSys’25 §6.1](https://arxiv.org/html/2312.05516v3) | ShareGPT / UltraChat；1 或 4 A100；Poisson 新会话、指数 think time，后续轮等待上轮响应，最大上下文 16384。这是合成到达且有因果关系的多轮负载 |
| [Aegaeon SOSP’25 §7.1、7.2、7.5](https://ennanzhai.github.io/pub/sosp25-aegaeon.pdf) | 16 H800；ShareGPT 及输入/输出加倍变体，缩放 Poisson 与模型数量/RPS；生产部分是内部 Alibaba 负载。没有可下载的该生产 per-model 调用日志；不把合成实验说成公开生产回放 |
| [ServerlessLLM OSDI’24 §7.1](https://www.usenix.org/system/files/osdi24-fu.pdf) | Azure Serverless 函数映射为模型，依 AlpaServe 生成 Gamma CV=8 的突发并调 RPS；ShareGPT / GSM8K 内容、2048 上下文；16 A40。保留了流行度思路，但不是逐请求原时间回放 |
| [FineMoE EuroSys’26 §6.1、6.3](https://intellisys.haow.us/assets/pdf/Hanfei_FineMoE_EuroSys26.pdf) | 6×3090；ShareGPT / LMSYS 文本，Azure 长度与到达；在线随机 256 请求、2.91 rps，强制输入/输出长度；离线 expert map 7:3 分割，在线清空。与我们的 MoE 内容补配最接近，不能照搬其跨模型专家命中率 |
| [Mooncake FAST’25 §5.2、5.3](https://www.usenix.org/system/files/fast25-qin.pdf) | 16 个 8×A800 节点；两类真实 trace 按时间发请求，到记录输出长度结束；synthetic 从公开内容构造，Poisson 到达。§5.3 也明确静态缓存分析忽略计算完成时间 |

## 冻结文件与 5090 缩放

入口是 [serve/eval/traces/](../../serve/eval/traces/README.md)。每行包含纳秒到达、输入/输出数、
text、model_id、来源行及 references；输出预算固定，temperature=0、ignore_eos=true，
要求每 token SSE。`references={}` 不是成功门禁：必须先由各引擎独立 original worker
补入自己的输出 ID / 文本，再报告 exact 与非 exact goodput。失败或短流不计数。

| 文件（.jsonl） | 请求数 | 原长度均值：输入/输出 | 原窗口 s → 回放 s | 时间乘数；临时平均间隔速率 |
|---|---:|---:|---:|---:|
| azure-code | 256 | 2073.3 / 23.2 | 204.807 → 63.75 | 0.311268；4 rps |
| azure-conv | 256 | 902.4 / 245.0 | 73.189 → 63.75 | 0.871033；4 rps |
| burst | 256 | 611.8 / 297.7 | 35082 → 63.75 | 0.00181717；4 rps |
| mooncake-conversation | 256 | 3308.2 / 319.2 | 185.999 → 255 | 1.370975；1 rps |
| mooncake-toolagent | 256 | 4888.2 / 124.7 | 69 → 255 | 3.695652；1 rps |
| moe | 128 | 882.6 / 195.0 | 46.678 → 508 | 10.883038；0.25 rps |
| many-model | 1331 | 128 / 128（计划固定形状） | 86340.015 → 5320 | 0.0616169；0.25 rps |

转换 `t'=(t−t0)·((N−1)/(λ·(t_last−t0)))`，采用 N−1 个间隔约定；到达相同仍相同。
上述速率仅供工程烟测，**尚无这些混合形状在 RTX 5090 的容量测量，不能称为 50% 容量**。
正式回放必须先在冻结 setup 上用 stock 基线、相同场景/精度/文本找到可持续容量 C，
再用 [rescale.py](../../serve/eval/traces/rescale.py) 冻结 λ=0.5C，并扫 0.25/0.75/1/1.25C；
所有被比较系统共用这一 C 和到达文件。此处采用 BlitzScale 的容量相对目标，
但只做统一时间伸缩，**没有实现或冒称 TraceUpscaler 算法**，也不按 GPU 张数推测硬件等价。
时间伸缩会改变真实秒单位的空闲时间，因此停车结论同时保留 source_arrival_s 供原速率复算。

选择规则先于测量：按 source 时间稳定排序，保留输入/输出正数且总数≤8192，再取前 256 条
（MoE 128 条）。Azure code 8819/8819、conv 19365/19366、BurstGPT 18425/20000、
Mooncake conversation 6461/12031、toolagent 18326/23608 合格。BurstGPT 排除的 1575 行
均为零输出失败，不把这些当生成任务；仍保留原始有界文件，另行研究拒绝/故障率。
尤其 Mooncake 长上下文被大量排除，报告仅代表 **8K 内的首窗口**，不能替代完整生产长上下文。
小文件均不能报告延迟 P99.9；正式长回放需 repo 接口支持后扩窗，不能循环短文件制造样本量。

文本来自同一冻结 ShareGPT 来源的真实连续首轮前缀；只截取到记录长度，不重复、填充或
拼接无关文本凑长度。Qwen3、SmolLM2、MoE 分别使用本模型 tokenizer。MoE 的 128 条输入
已另用现有 Strata 生产 tokenizer 校验精确长度；这是公开文本补配，不是 Azure 用户原文，
也不代表 Azure 当时的专家选择。原始输出长度同样作为目标模型生成预算，不是原输出内容。
长度以无额外 chat template 的文本 completion 入口计数；若某 baseline 自动加模板/BOS，
必须先在其 tokenizer 边界重新核对，不能带着额外 token 沿用本文件的精确长度声称。

Mooncake 每条 hash 路径构成 trie，每个节点固定一个 512-token ShareGPT 文本块，
末块按原长度截取，并保留完整 hash 数组。节点含显式标记防止不同节点获得相同文本；
跨块连接后重新分词校验，不把单一 prefix_group 当整个共享关系。
这是一份结构回放，不是语义/路由回放。模型会看到真实共享的前缀字节，
但未观测到的原始块内共享不能还原；不足 512 token 的公共开头不算 hash 证据。

多模型池：Functions 第 1 天 80990 次、115 个身份；其中 65 个身份调用 2–128 次，
按 app:func 字典序取首 32 个，保留其整天所有 1331 个到达。它刻意覆盖低频模型池，
不是全平台流行度；全平台最热身份一天 49974 次（61.7%），不能抹掉这一差异。
每个身份映射到一个独立逻辑 SmolLM2 instance；同权重不等于不同真实业务模型。
后续 runner 必须实际路由/激活，不能把 model_id 全丢给一个常驻模型。

## 从这些窗口看到的优化顺序

以下数字可用 [analyze.py](../../serve/eval/traces/analyze.py) 从冻结文件重算。
1 秒计数 Fano 含空桶；CV 是全部相邻到达间隔，包含零间隔。

| 负载 | 输出≤16 token | 输入≤128 token | gap CV | 1 秒计数 Fano / 峰值 | 最长空档 s |
|---|---:|---:|---:|---:|---:|
| Azure code | 65.23% | 10.16% | 11.38 | 33.52 / 75 | 44.74 |
| Azure conv | 3.91% | 8.59% | 1.45 | 2.02 / 12 | 3.76 |
| BurstGPT | 5.08% | 30.08% | 3.84 | 9.62 / 28 | 12.09 |
| Mooncake conversation | 6.25% | 0% | 1.80 | 3.92 / 8 | 8.23 |
| Mooncake tool/agent | 31.25% | 0% | 3.18 | 10.48 / 16 | 11.09 |
| 多模型池 | 0%（固定128） | 100% | 2.62 | 4.64 / 42 | 110.93 |
| MoE | 7.03% | 12.5% | 1.01 | 1.01 / 4 | 34.04 |

1. **按共享 KV 对象保留前缀，先做容量敏感的缓存，避免重复 prefill。**
   Tool/agent 首窗口总输入 1251380 token；无限缓存顺序分析可复用 933376 token（74.59%）。
   4096、16384、65536 token 容量时分别为 4.21%、68.82%、74.42%；优先把预算从 4K 提到 16K，
   再看 64K 的边际收益。Qwen3-0.6B BF16 KV 每 token 是
   `2(K,V)×28层×8 KV heads×128×2 B=114688 B`，16K / 64K 对应 1.75 / 7 GiB。
   Conversation 同样容量仅 10.40%、15.42%、16.26%，不能统一假设收益很高。
   这些是**零计算延迟、按行立即发布 KV 的上界**，同时到达时后一个请求并不能立即命中
   前一个尚未算完的缓存；tool/agent 91.0% 间隔为零，实际还需合并在途同前缀 prefill，
   以依赖边等待一次计算完成，再让多个 Request 共享块。先量重复 prefill token，再量 TTFT。

2. **短输出的 chunked prefill 与解码保护优先于只盯 128/128。**
   Code 中 65.23% 输出≤16，输入中位 1468、P99 7436，98.44% 输出≤128；
   这不是“短输入”，应优化 512/1024/2048 到近 8K 的 prefill、tokenization 与发送路径，
   同时别让大 prefill 阻塞已运行 decode。严格 1-token 输出在 code/conv/Burst 三个窗口都是 0%，
   因而旧 64/1 诊断不能代表实际请求占比。建议先在同一 Step 调度中扫 256/512/1024-token
   prefill chunk，按实际 decode 数与 TPOT 限制决定预算；这里只给机制优先级，不预言速度比。

3. **根据模型空闲间隔停车与分层激活，按模型对象回收，而非固定每模型常驻。**
   选定池最热模型占 9.32%，前四占 33.96%；同模型间隔 P50=11.09 s、P99=1848.51 s、
   最大2403.06 s，66.74% 超过5 s。以“到达即保留5秒、运行时间为零”的简化规则，
   32模型全常驻为170240 model-seconds，保留5657.0、可省164583.0（96.68%）；
   保留30秒时上界仍省89.59%。这是**驻留时间上界模型**，不是显存字节或能耗实测，
   还缺激活耗时、推理持续时间、热权重共享/复制策略与传输成本。
   用源时间复算，同模型间隔 P50=180.0 s、P99=30000.0 s，93.46% 超过5 s；
   相同到达即保留5秒模型下省99.77%，再次说明缩放后的秒单位结论不可直接外推。
   先做按流行度常驻、冷模型 RAM 停车，再比较磁盘激活；用“省下的 model-seconds × 实测独占 footprint”
   才能变成容量账。保留相同源时间再跑原速率，防止压缩时间低估可停车机会。

4. **按突发改变 batch 与 CPU 核角色，保留 B1 与中等批量的高效路径。**
   到达时间不能单独决定真实活跃并发或 GPU batch，因为它们还取决于服务时间、排队、
   chunking 与128请求上限。固定每请求持续0.2 s 的无限服务器敏感性模型中，
   code 空闲86.36%、B1 0.93%、2–4为7.01%、5–16为5.03%、17–32为0.67%，峰值25；
   若持续1 s，峰值变82，不能据0.2s假设只实现B≤32。
   Conv 的0.2s模型为空闲48.51%、B1 34.14%、2–4为16.25%、5–16为1.10%，峰值8；
   tool/agent 同时到达形成5–16请求团，0.2s模型98.12%时间空闲但峰值16。
   因此应在 Step 边界动态合批、变更 worker 数，并在空档采用可唤醒等待，
   不能让低平均并发掩盖瞬间团簇。正式 batch 直方图需从实际 admit/Step/complete 事件获取，
   **这些 offered overlap 数字不等于已实现 batch 分布**。

5. **MoE 先收集跨请求路由与专家字节，再决定预取/驻留；不从文本相似度捏造命中率。**
   当前 MoE 窗口输入中位412、P99=4094、输出均值195.0；输入是真实连续文本，
   不是重复 token 或 Mooncake 节点标记，可驱动真实模型路由。以固定1s持续时间估计峰值4，
   5s时峰值8，均不含排队。没有执行目标模型或导出 router，
   所以**跨请求专家重用率尚不可知**，没有“多少专家能驻留”的测量。
   应在现有 Strata/ModelOS router 上按 `(request, phase, layer, expert, tokens, tier, bytes)`
   收集一次，计算每层热集、跨请求 reuse distance、RAM/VRAM 命中与 CPU/DMA 重叠；
   预取必须在独立 prompt 上验证，不能把本次待测请求的路由预先填入缓存。
   32 GiB offload 的优化目标是降低专家移动/CPU工作与关键路径等待，不能把 KV 前缀命中当专家命中。

## 运行状态与交接

[workload→repo](../handoff/workload.md) 已请求 `replay`、`arrival_ns`、逐请求预算/model_id，
以及不跑完整矩阵的 `replay_smoke`。当前主生成器只接受 Poisson 和四种固定形状，
因此不能用它假装已经执行任意长度定时回放。没有另建 Python 发压器或私有 launcher。
`smoke.jsonl` 固定为前四条 Azure code，保留原长短输出与到达；待接口接入后，
通过 `./modelos test perf`、单一 GPU runner 和 `guest.py` 跑 stock SGLang，
由已有 `flock /workspaces/gpu.lock` 保护，只验证路径，不作为结果。


本 lane 验证：2739 条冻结请求的哈希、时序、总上下文、输入计数与完整 prefix trie
检查通过；MoE 128 条另经生产 Strata tokenizer 校验；Functions 有界提取逐字节重建通过。
`./modelos test unit` 的32项 Rust测试和三种 HTTP/SSE 协议检查通过；
`./modelos test cpu` 在现有同一构建镜像上通过，包括六类坏镜像拒绝；Python lint/format 通过。
这些验证不占用 GPU，也不补足性能或专家路由测量。

运行阻塞交给 repo：未创建 GPU guest，也未写一个虚假的完成标记或悬挂 GPU 排队任务。
真正提交 replay smoke 后，才将其单一 runner 的 `done.json` 写入
`/workspaces/.agent-state/lanes/workload.wait`，由既有 waker 等待。**步骤5仍待完成**；
固定容量标定同样待定时回放入口接通后执行。
