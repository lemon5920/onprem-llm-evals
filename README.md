# onprem-llm-evals

量測地端 LLM、RAG 檢索與 agent 的實驗台。同一套測試可以對不同的硬體、推論引擎、模型與檢索設定重跑，再比較結果。

## 用途

- 比較推論引擎。vLLM 與 SGLang 跑同一個模型、同一份 workload。
- 比較模型。同一個引擎換上不同的地端模型。
- 比較硬體。同一份 workload 在 MacBook Pro M1 Pro、GCP G2、GCP G4 上執行。
- 量測效能。指標是 TTFT（time to first token，送出請求到收到第一個 token 的時間）與吞吐量（每秒輸出的 token 數），以及兩者在不同併發數下的消長。
- 量測 RAG。比較不同切塊方式與檢索策略的檢索準確率，知識庫是一批公開技術文件。
- 量測 agent。Agent 透過 MCP 呼叫工具（查文件、查 Linux 主機狀態、開工單），以一套固定任務計算成功率。工具呼叫受權限控管，指定的動作需要人工核准。
- 歸因。每次執行留下 log 與 trace，用來判斷回答慢或答錯的原因在檢索還是在生成。

## 架構

```
硬體      M1 Pro (MLX)     GCP G2 (L4, CUDA)     GCP G4 (RTX PRO 6000, CUDA)
            │                  │                     │
引擎      vLLM 或 SGLang，啟動為 HTTP server，載入一個模型
            │
介面      OpenAI 相容 API（/v1/chat/completions，含串流）
            │
上層      效能量測      RAG pipeline      Agent 與 MCP 工具
            │               │                 │
紀錄      run record 與 trace（每次執行都寫）
```

四條設計規則決定了上面的分層。

1. 上層只透過 OpenAI 相容 API 與引擎溝通。換引擎、模型或硬體時，只改 endpoint 與設定，上層程式不變。
2. 每次執行寫一筆 run record，內容是硬體、引擎與版本、模型與量化格式、引擎啟動參數、workload 與指標。兩個數字要比較，兩筆 run record 必須只差一個變因。
3. 效能評測與品質評測分開。效能評測量 TTFT 與吞吐量。品質評測量檢索準確率、答案正確性與任務成功率。
4. 核心流程直接實作，不依賴 LangChain、LlamaIndex 這類 orchestration framework。核心流程是指量測、切塊、檢索、評分與 agent loop。

### 執行環境

| 環境 | 加速器 | 記憶體 | 用途 |
| --- | --- | --- | --- |
| MacBook Pro M1 Pro | Apple GPU，經 MLX | 32 GB，CPU 與 GPU 共用 | 本機開發與小模型 |
| GCP G2 | NVIDIA L4 | 24 GB VRAM | 雲端預設 |
| GCP G4 | NVIDIA RTX PRO 6000 Blackwell | 96 GB VRAM | 放不進 G2 的模型 |

### 元件

| 元件 | 職責 | 狀態 |
| --- | --- | --- |
| 引擎啟動設定 | 以固定參數啟動 vLLM 或 SGLang 並載入指定模型 | 可用：M1 Pro 上的 vLLM-Metal 與 SGLang（MLX runtime），以及 GCP G2（L4）上的 vLLM 與 SGLang（CUDA） |
| run record 與 trace | 記錄每次執行的設定、各階段時間與結果 | 可用：`chat` 每次呼叫寫一次執行，`runs` 列出、比對兩次執行與並列兩次掃描；伺服器硬體偵測支援 macOS 與 Linux（含 NVIDIA GPU） |
| 效能量測 | 對 endpoint 送出 workload，計算 TTFT 與吞吐量 | 可用：`sweep` 以 closed loop 掃描併發數，並記錄 vLLM 與 SGLang 回報的 KV 快取容量；`scripts/bench-cuda.sh` 在 CUDA 上一次啟動、量測並停止一組引擎與模型；固定到達率未實作 |
| RAG pipeline | 切塊、embedding、寫入向量資料庫、檢索、組 prompt | 可用：`rag` 的基線（四份語料、M1 Pro 上的 bge-m3 與 Docker 中的 Qdrant 精確搜尋），三種切塊方式（固定長度、段落、標題，標題可設最小長度）；檢索策略 dense、BM25、hybrid（RRF）與以 bge-reranker-v2-m3 重排序（Infinity 伺服器） |
| 檢索評測 | 以固定題庫計算各切塊方式與檢索策略的準確率 | 可用：`rag eval-retrieval` 以 150 題的題庫評分，含依名次與依字元預算的命中；`eval-report`、`eval-misses`、`eval-compare` 與 `eval-paired` 離線重算與比較；五種檢索策略以 `--strategy` 與 `--rerank` 選擇 |
| 生成評測 | 以預設 pipeline 回答整個題庫，記錄評分所需的一切，並從 trace 分出各階段耗時 | 部分可用：參考答案（`questions/facts.jsonl` 的關鍵事實）、`rag eval-generation`、離線的確定性檢查、檢索命中表與階段耗時表（`eval-generation-report`）、依格列出題目與 trace（`eval-answers`）、以 LLM judge 逐一判斷關鍵事實（`eval-judge`）、judge 的標註集與校準、檢索命中與答案正確的交叉表（`eval-judge-report`）、段落標籤的兩種方式（`--source-label`）與標籤是否指到答案的離線分析（`eval-labels`） |
| Agent 與 MCP 工具 | Agent loop、工具 server、權限控管與人工核准 | 部分可用：手寫的 MCP server（MCP 2026-07-28，並接受 2025-11-25 的握手；Streamable HTTP，三個工具）與 client，`agent run` 的 agent loop 與紀錄，兩種 tool call 格式（引擎原生的 `native` 與由 client 解析文字的 `prompt`）與離線比較兩者的 `agent compare`；2026-12-02 在 G2 VM 上以 vLLM 與 Qwen2.5-7B-Instruct 跑過十個任務（`scripts/agent-tasks.sh`）；工具權限控管（`agent run --policy`，TOML 政策檔，`policies/` 附五份；規則可以要求呼叫單獨一輪）與人工核准（終端機，或一律核准、一律拒絕）；請求可帶 `parallel_tool_calls: false`（`--no-parallel-tool-calls`）；2026-12-03 在 G2 VM 上以同一個模型、六組政策設定跑過十個任務，另有五次終端機核准（見 [2026-12-03 在 VM 上比較工具政策](docs/results/agent-policies.md#2026-12-03-在-vm-上比較工具政策)）；同一天另以兩份單獨一輪的政策與 `parallel_tool_calls: false` 跑過五組十個任務（見 [2026-12-03 在 VM 上比較單獨一輪與 `parallel_tool_calls`](docs/results/agent-policies.md#2026-12-03-在-vm-上比較單獨一輪與-parallel_tool_calls)） |
| 任務評測 | 以固定任務集計算 agent 成功率 | 部分可用：`agent taskset run` 以 `tasks/agent.toml` 的 20 題（固定的主機 fixture、每次重設的工單檔、每題指定的核准者）每題執行 N 次，由工單檔與工具結果判定成功，回答與工單是否相符另列一欄；`report` 與 `failures` 從紀錄重印成功率表與列出失敗的執行，`classify` 把沒有通過的執行依規則分類並另列回答與工單檔不符的執行；被擋下的呼叫回給模型的文字有三個版本（`--feedback`，2026-12-05 起預設 `states-outcome-and-asks`），server 沒有解析的 tool call 文字可以請模型重送（`--on-tool-call-text retry`），另有被擋下情境的探測任務檔 `tasks/agent-blocked-probe.toml`（見 [Agent 任務集](docs/agent-tasks.md#agent-任務集)） |

## 用法

需求是 macOS 15 以上的 Apple Silicon Mac，並已安裝 [uv](https://docs.astral.sh/uv/)。

### 安裝

```bash
uv sync
scripts/install-vllm-metal.sh
scripts/install-sglang.sh
```

`uv sync` 在 `.venv` 建立 client 的環境（Python 3.12），執行期相依只有 `httpx`。

`install-vllm-metal.sh` 把引擎裝進 repo 內的 `.engines/vllm-metal`，與 client 的環境分開。vLLM-Metal、vLLM 與 Torch 的版本寫死在腳本裡，其餘相依以腳本中的日期為準解析。每次執行都會重建這個環境，重跑得到同樣的結果。腳本不使用 Homebrew，也不改動全域的 Python 或 shell 設定。

`install-sglang.sh` 依 SGLang 的 [Apple Metal 文件](https://docs.sglang.io/docs/hardware-platforms/apple_metal)從原始碼安裝：原始碼 clone 在 `.engines/sglang-src`，固定在腳本寫死的 commit（2026-11-26 的 `main`），換上 `python/pyproject_other.toml` 後以 editable 模式安裝 `all_mps` extra 到 `.engines/sglang`（Python 3.12）。`mlx` 與 `mlx-lm` 指定為與 `.engines/vllm-metal` 相同的版本，兩個引擎的 MLX runtime 一致；Torch 與 transformers 依 SGLang 的要求（`torch==2.13.0`、`transformers==5.19.0`），與 vLLM-Metal 環境不同。其餘相依以腳本中的日期為準解析。每次執行都會把 clone 重設到該 commit 並重建環境。腳本不建置 SGLang 選用的 sgl-kernel Metal kernel，也不建置只供部分多模態模型使用的 Rust 擴充，所以不需要 Xcode 或 Rust toolchain。

### 快速開始

```bash
uv sync
scripts/install-vllm-metal.sh
scripts/serve-vllm-metal.sh                       # 另一個終端機
uv run chat --prompt "What is unified memory?"
```

各指令的選項與輸出見下面的文件。

## 文件

用法與設計說明，每個元件一份：

| 文件 | 範圍 |
| --- | --- |
| [啟動、呼叫與停止](docs/serving.md) | 在 Mac 上啟動 vLLM-Metal 與 SGLang、以 `chat` 呼叫、停止 server |
| [執行紀錄](docs/runs.md) | run record 與 trace 的欄位、`runs` 指令、取樣參數的預設值 |
| [效能量測](docs/benchmark.md) | `sweep` 的負載模式、workload、指標與輸出，`runs compare`，在 VM 上量測與 `bench-cuda.sh` |
| [RAG 基線](docs/rag.md) | embedding、重排序伺服器與 Qdrant，語料、解析、切塊、索引、提問與紀錄 |
| [檢索評測](docs/retrieval-eval.md) | 題庫與關鍵事實、`rag eval-retrieval`、檢索策略、指標與紀錄 |
| [生成評測](docs/generation-eval.md) | `rag eval-generation`、確定性檢查（含用字檢查）、階段耗時、報告與比較、LLM judge |
| [Agent 與 MCP 工具](docs/agent.md) | MCP server 與 client 的設計、三個工具、`agent run`、tool call 格式、紀錄與互通性檢查 |
| [權限控管與人工核准](docs/agent-permissions.md) | 政策檔、核准者、終端機的提示、單獨一輪、回填文字的版本 |
| [Agent 任務集](docs/agent-tasks.md) | 任務檔、固定的初始狀態、成功的判定、溫度與 seed、輸出、紀錄、題目、失敗分類 |
| [GCP G2](docs/gcp.md) | 前置條件、VM 的規格、`scripts/gcp/` 的腳本、在 VM 上安裝引擎與執行 RAG 評測、計費與關機 |
| [測試](docs/testing.md) | `uv run pytest` 與各組測試涵蓋的範圍 |

量測結果，依主題分檔，檔內依日期排序：

| 文件 | 範圍 |
| --- | --- |
| [檢索評測的結果](docs/results/retrieval.md) | 2026-12-01 的基線、2026-12-02 的切塊與檢索策略比較、在 VM 上重現檢索 |
| [生成評測的結果](docs/results/generation.md) | 2026-12-02 在 Mac 與 VM 上的生成評測與 judge 評選，2026-12-05 的取樣預設值與 AWQ、寬鬆命中與歸因、用字檢查 |
| [Agent 的結果：tool call 與 MCP](docs/results/agent-tool-calls.md) | 2026-12-02 在 VM 上執行 agent 與兩種 tool call 格式、2026-12-03 的互通性檢查、2026-12-05 的 `--on-tool-call-text` |
| [Agent 的結果：權限控管](docs/results/agent-policies.md) | 2026-12-03 的工具政策與單獨一輪（`parallel_tool_calls`）、2026-12-04 的回填文字版本 |
| [Agent 的結果：任務集](docs/results/agent-tasks.md) | 2026-12-04 任務集的量測結果 |
| [引擎效能的結果](docs/results/engine-performance.md) | 2026-11-29 的 7B 與 2026-12-05 的 14B AWQ，vLLM 與 SGLang 在 L4 上的比較 |
| [GCP 操作的實測](docs/results/gcp-operations.md) | 2026-12-05 `start.sh` 搬移 zone 與缺貨後等待再試 |

[已決定、待決定與尚未完成](docs/status.md)：各項量測之後的決定與未決事項，集中在一處。
