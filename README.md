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
| 引擎啟動設定 | 以固定參數啟動 vLLM 或 SGLang 並載入指定模型 | 進行中：M1 Pro 上的 vLLM-Metal 與 SGLang（MLX runtime）可用，CUDA 未開始 |
| run record 與 trace | 記錄每次執行的設定、各階段時間與結果 | 可用：`chat` 每次呼叫寫一次執行，`runs` 列出、比對兩次執行與並列兩次掃描；伺服器硬體偵測只支援 macOS |
| 效能量測 | 對 endpoint 送出 workload，計算 TTFT 與吞吐量 | 可用：`sweep` 以 closed loop 掃描併發數；固定到達率未實作 |
| RAG pipeline | 切塊、embedding、寫入向量資料庫、檢索、組 prompt | 未開始 |
| 檢索評測 | 以固定題庫計算各切塊方式與檢索策略的準確率 | 未開始 |
| Agent 與 MCP 工具 | Agent loop、工具 server、權限控管與人工核准 | 未開始 |
| 任務評測 | 以固定任務集計算 agent 成功率 | 未開始 |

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

### 啟動

```bash
scripts/serve-vllm-metal.sh
```

Server 在前景執行，預設模型是 `mlx-community/Qwen2.5-7B-Instruct-4bit`，聽 `127.0.0.1:8000`，`--max-model-len` 為 8192。終端機出現 `Application startup complete` 即可呼叫。第一次啟動會從 Hugging Face 下載權重到 `~/.cache/huggingface/hub`，設定 `HF_HOME` 可改變位置。重裝引擎後的第一次啟動較慢，在 M1 Pro 上約兩分鐘才可呼叫。

可用旗標覆寫參數，`--` 之後的參數原樣交給 `vllm serve`：

```bash
scripts/serve-vllm-metal.sh --port 8001 --max-model-len 4096 -- --gpu-memory-utilization 0.8
```

腳本在啟動引擎前寫出 server manifest，預設位置是 `.server/manifest.json`，可用 `--manifest` 改變。Manifest 記錄 client 無法從 API 得知的事實，由引擎環境內的 Python 寫出，所以套件版本就是實際執行的版本。Server 在另一台機器時，把這個檔案複製到 client 端，以 `chat --server-manifest` 指定。

SGLang 以 MLX runtime 啟動：

```bash
scripts/serve-sglang.sh
scripts/serve-sglang.sh --port 8001 --context-length 4096 -- --disable-overlap-schedule
```

預設模型、host 與 port 與 `serve-vllm-metal.sh` 相同，`--context-length` 預設 8192，與 vLLM 的 `--max-model-len` 相同，所以兩個引擎的 `/v1/models` 回報同樣的 `max_model_len`。腳本設定 `SGLANG_USE_MLX=1`（未設定時 SGLang 改用 `torch.mps`），並依文件加上 `--disable-decode-cuda-graph` 與 `--disable-prefill-cuda-graph`，`--` 之後的參數原樣交給 `python -m sglang.launch_server`。終端機出現 `The server is fired up and ready to roll!` 即可呼叫；`/v1/models` 在 server 自己的暖機請求結束前就會回應，所以以 `/v1/models` 判斷就緒時，先送一個請求再開始量測。在 M1 Pro 上，安裝後第一次啟動約 85 秒，之後約 40 秒。

SGLang 文件說明 overlap scheduling 預設開啟，可用 `--disable-overlap-schedule` 關閉。以下是在這台 M1 Pro 上從啟動 log 觀察到、文件未說明的行為：KV cache pool 依啟動時的可用記憶體自動決定大小，所以每次啟動的 pool 大小不同；prefix cache（radix cache）預設開啟，`unique_prefix` 的 workload 每個請求仍會命中 chat template 的 24 到 26 個 token；併發請求合併成同一批 decode（log 中的 `#running-req` 等於併發數）。

`/v1/models` 的 `max_model_len` 在 vLLM 是 `--max-model-len`，在 SGLang 是 `--context-length`（未指定時取模型 `config.json` 的值）。SGLang 沒有 `GET /version`，所以 run record 的 `environment.server.endpoint.version` 記為未知，引擎版本見 manifest。

確認模型已載入：

```bash
curl -s http://127.0.0.1:8000/v1/models
```

### 呼叫

```bash
uv run chat --prompt "What is unified memory?"
uv run chat --stream --prompt "What is unified memory?"
```

非串流呼叫印出回答，以及 `usage` 的 prompt 與 completion token 數。串流呼叫逐段印出文字，結束時印出收到的 chunk 數。Client 以 `httpx` 直接送出 HTTP 請求並自行解析 SSE，不使用 `openai` SDK。

| 旗標 | 預設值 |
| --- | --- |
| `--base-url` | `http://127.0.0.1:8000/v1` |
| `--model` | `mlx-community/Qwen2.5-7B-Instruct-4bit` |
| `--prompt` | 一句英文問題 |
| `--max-tokens` | 256 |
| `--temperature` | 0.0 |
| `--stream` | 關閉 |
| `--runs-dir` | `runs` |
| `--server-manifest` | `.server/manifest.json` |

串流請求帶 `stream_options.include_usage`，所以串流時也會印出 token 數。

### 執行紀錄

每次 `chat` 呼叫是一次執行，結束時印出 `run_id` 與目錄。目錄是 `runs/<run_id>/`，裡面有 `run.json`（run record）與 `trace.jsonl`（一行一個 span）。`run_id` 的格式是 `20261115T134042864Z-3fa9c1`，前半是開始時間（UTC，到毫秒），後半是隨機字串，所以依名稱排序就是依時間排序。`runs/` 與 `.server/` 都不納入版控。

```bash
uv run runs list
uv run runs diff <run_id_a> <run_id_b>
uv run runs compare <sweep_id_a> <sweep_id_b>
```

`--runs-dir` 要放在子指令之前，例如 `uv run runs --runs-dir X diff a b`。

`runs list` 依時間列出每次執行的 `run_id`、開始時間、模型、引擎與是否串流。`runs diff` 只比對 `environment` 與 `workload`，不比對 `run_id`、時間戳與 `results`，每個不同的欄位印一行路徑與兩邊的值，兩次執行設定相同時印出 `identical`。一邊的整塊欄位是未知時，該塊只印一行。有差異時結束碼為 1。

`run.json` 的欄位：

| 欄位 | 內容 |
| --- | --- |
| `schema_version`、`run_id`、`command`、`started_at` | 格式版本、執行 ID、指令名稱、開始時間（UTC） |
| `environment.client` | 硬體（機型、晶片、核心數、GPU 核心數、記憶體）、作業系統、Python 版本、`onprem-llm-evals` 與 `httpx` 的版本、repo 的 git commit 與是否有未 commit 的修改、電源（`power_source`：`ac` 或 `battery`） |
| `environment.server.endpoint` | 從 endpoint 查到的事實：連線的 port、`GET /v1/models` 的模型 id 與 `max_model_len`、`GET /version` 的引擎版本 |
| `environment.server.manifest` | 原樣嵌入的 server manifest |
| `workload.request` | 請求參數：`model`、`max_tokens`、`temperature`、workload 的其他 sampling 欄位、`stream`、`stream_options` |
| `workload.prompt` | `chat` 的 prompt 來源與內容，來源只有 `inline`（`--prompt`） |
| `results.requests[]` | 每個請求的 `trace_id`、`error`、`finish_reason`、prompt 與 completion token 數、串流時的 chunk 數 |

查不到的值不填預設值。整塊查不到時記為 `{"unknown": "<原因>"}`，例如非 macOS 的硬體、無法連線時的 endpoint，或不可用的 manifest。紀錄不含主機名稱、使用者名稱、client 連線的 IP 與憑證。

Server manifest 的欄位：

| 欄位 | 內容 |
| --- | --- |
| `schema_version`、`started_at` | 格式版本、啟動時間（UTC） |
| `engine`、`backend`、`packages` | 引擎名稱與版本、運算後端名稱與版本、相關套件的版本 |
| `model.id`、`model.snapshot` | 模型 id，以及本機 Hugging Face 快取中的 revision、`quantization` 與 `torch_dtype` |
| `launch.argv` | 完整的啟動指令，執行檔記為 `vllm` 或 `python`，不含本機路徑 |
| `launch.env` | 選擇引擎 runtime 的環境變數：vLLM-Metal 的 `VLLM_METAL_*`，SGLang 的 `SGLANG_USE_MLX` 與 `SGLANG_MLX_*` |
| `hardware`、`os` | Server 所在機器的硬體與作業系統 |

Client 讀到 manifest 後，以 endpoint 檢查它是否描述正在連線的 server：`launch.argv` 的 `--port` 必須等於連線的 port，`model.id` 必須出現在 `/v1/models`，引擎的長度旗標（vLLM 的 `--max-model-len`、SGLang 的 `--context-length`）必須等於 `/v1/models` 回報的 `max_model_len`。`engine.name` 不是已知引擎時也視為不符。檔案不存在、無法解析或任一項不符時，manifest 記為未知並附上原因，終端機印出警告。

`trace.jsonl` 每行是一個 span，欄位是 `trace_id`、`span_id`、`parent_id`、`name`、`start_time`、`end_time`、`start_ns`、`end_ns`、`status`、`attributes` 與 `events`。一個請求是一棵 span 樹：

| Span | 範圍 |
| --- | --- |
| `chat.completions` | 整個請求，屬性有請求參數、HTTP 狀態碼、`finish_reason` 與 token 數 |
| `http.response_headers` | 送出請求到收到回應標頭 |
| `http.response_body` | 讀取回應內容。串流時每個 SSE 事件是一個 `chunk` event，記錄 `since_request_start_ns`（相對於請求開始的到達時間）、序號、文字長度與 `finish_reason` |
| `http.connect` | 只在這個請求新開 TCP 連線時出現，範圍是建立連線的時間 |

`sweep` 的請求在 `chat.completions` 上另有 `load.phase`（`warmup` 或 `measure`）、`load.worker`、`load.sequence` 與 `workload.prompt_index` 屬性。請求開始是指送出請求前一刻，也就是把請求交給連線池之前。

時間長度一律用單調時鐘量。`start_ns` 與 `end_ns` 是自執行開始起算的奈秒數，`start_time` 與 `end_time` 是執行開始時讀一次 UTC wall clock，再加上單調時鐘的位移換算而得。

### 效能量測

```bash
uv run sweep
uv run sweep --concurrency 1,2,4,8,16 --repeats 5 --requests-per-worker 8
```

`sweep` 對每個重複、每個併發數各做一次執行，每次執行寫一筆 run record 與 trace。重複是外層迴圈（第一輪跑完所有併發數，再跑第二輪），所以掃描期間的漂移（溫度、記憶體）會分攤到每個併發數，而不是集中在某一級。

| 旗標 | 預設值 |
| --- | --- |
| `--concurrency` | `1,2,4,8` |
| `--repeats` | 3 |
| `--requests-per-worker` | 4 |
| `--warmup-requests-per-worker` | 1 |
| `--workload` | `workloads/explain-128.toml` |
| `--model` | `mlx-community/Qwen2.5-7B-Instruct-4bit` |
| `--base-url` | `http://127.0.0.1:8000/v1` |
| `--runs-dir` | `runs` |
| `--server-manifest` | `.server/manifest.json` |
| `--min-free-memory` | 0（不檢查） |

`--min-free-memory` 大於 0 時，每次執行開始前讀取可用記憶體百分比（與 `memory_pressure` 印出的值相同），低於該值就停止掃描，結束碼為 3。vLLM-Metal 在第一個請求時就占用整個 KV cache pool，之後可用記憶體會一直維持在低檔，這是預期的現象，不代表執行無效。判斷執行期間是否發生換頁要看 `SWAP_MB`（swap 用量的增加）。有請求失敗時結束碼為 1。

#### 負載模式

Closed loop：併發數 N 代表 N 個 worker，每個 worker 收完一個串流回應才送出下一個請求。一次執行分兩段：

1. 暖機。每個 worker 送出 `--warmup-requests-per-worker` 個請求，全部結束後才進入量測。暖機的請求不計入統計，結果列在 `results.warmup`，trace 中標為 `load.phase=warmup`。暖機也預先建立 N 條連線，量測期間沿用。
2. 量測。N 個 worker 同時起跑，各送出 `--requests-per-worker` 個請求。

Closed loop 的送出速率取決於 server 回應的速度，所以看不到固定到達率下的排隊：server 變慢時，client 也跟著少送。

#### Workload 檔

Workload 是放在 `workloads/` 的 TOML 檔，內容是 prompts、`max_tokens` 與 sampling 參數：

```toml
max_tokens = 128
unique_prefix = true

[sampling]
temperature = 0.0
seed = 20261115
ignore_eos = true

[[prompts]]
text = "..."
```

`[sampling]` 中 `temperature` 以外的欄位原樣放進請求內容。`ignore_eos` 是 vLLM 與 SGLang 都接受的擴充欄位，讓每個請求都產生剛好 `max_tokens` 個 token。`unique_prefix = true` 時，每個請求的 user message 前面加上一段隨機標籤，兩個請求共用的前綴只剩 chat template，所以 TTFT 量到的是完整的 prefill，而不是 prefix cache 命中。Worker `w` 的第 `k` 個量測請求使用第 `(w × 每個 worker 的請求數 + k) mod prompts 數` 個 prompt。

Run record 以 `workload.file`（路徑與檔案內容的 SHA-256）與 `workload.content`（解析後的內容）記錄 workload，以 `workload.load` 記錄負載模式、併發數、每個 worker 的請求數與暖機請求數。

#### 每個請求的指標

時間一律從送出請求前一刻起算。結果在 `results.requests[]`。

| 欄位 | 定義 |
| --- | --- |
| `sent_at_ms` | 送出時間，相對於量測段開始。同一波的請求有相近的值 |
| `connect_ms` | 這個請求新開連線所花的時間，沿用既有連線時為 `null`。新開連線的時間包含在 TTFT 內 |
| `ttft_ms` | 到第一個含有文字的 chunk 到達為止。只帶 role 的 chunk 不算 |
| `inter_chunk_ms` | 相鄰兩個含文字 chunk 的到達間隔，記錄平均、p50 與最大值 |
| `total_ms` | 到回應內容讀完為止 |
| `completion_tokens` | `usage.completion_tokens` |
| `text_chunks` | 含文字的 chunk 數 |
| `decode_tokens_per_s` | decode 速率：`(completion_tokens − 1) ÷ (最後一個含文字 chunk − 第一個含文字 chunk)`。假設第一個含文字 chunk 只帶一個 token，`text_chunks` 等於 `completion_tokens` 時成立 |
| `e2e_tokens_per_s` | 端到端速率：`completion_tokens ÷ total_ms`，包含 TTFT |
| `error` | 失敗原因，以例外類型開頭。失敗的請求不納入任何延遲與速率統計 |

#### 每次執行的彙總

結果在 `results.summary`。

| 欄位 | 定義 |
| --- | --- |
| `requests`、`succeeded`、`failed` | 量測請求數、成功數、失敗數 |
| `new_connections` | 量測期間新開連線的請求數，預期為 0 |
| `finish_reasons` | 成功請求的 `finish_reason` 分布。提早結束（`stop`）的請求計入統計，但會出現在這裡與表格的 `FINISH` 欄 |
| `completion_tokens`、`prompt_tokens` | 成功請求的最小值與最大值 |
| `text_chunks_equal_completion_tokens` | 每個成功請求的 `text_chunks` 是否都等於 `completion_tokens` |
| `ttft_ms`、`inter_chunk_ms` | 樣本數 `n`、p50、p95。`inter_chunk_ms` 把所有成功請求的間隔放在一起計算 |
| `decode_tokens_per_s`、`e2e_tokens_per_s` | 樣本數與 p50 |
| `window_ms` | 第一個量測請求送出到最後一個量測請求結束 |
| `throughput_tokens_per_s` | 整體吞吐量：成功請求的 `completion_tokens` 總和 ÷ `window_ms` |

百分位數用 nearest-rank：把 n 個值排序，取第 `ceil(p/100 × n)` 個。n 小時 p95 等於最大值或第二大的值，所以表格會印出 n。

`observations` 記錄執行開始與結束時的可用記憶體百分比與 swap 用量（`vm.swapusage` 的 `total_mb` 與 `used_mb`），以及結束時的電源。可用記憶體低只代表記憶體被占用，swap 用量上升才代表執行期間發生了換頁，這樣的執行量到的不只是引擎。這些是觀察值，`runs diff` 不比對。`sweep` 記錄掃描識別碼 `id`、重複序號 `repeat`、重複次數與併發數清單，同一次掃描的執行有相同的 `id`。這些也不在 `environment` 或 `workload` 中，所以同一個併發數的兩次重複，`runs diff` 印出 `identical`；同一次掃描中兩個不同併發數的執行，`runs diff` 只印出 `workload.load.concurrency` 一行。

#### 輸出

每次執行結束印出一列：

| 欄 | 內容 |
| --- | --- |
| `RUN_ID`、`CONC`、`REP` | 執行 ID、併發數、重複序號 |
| `N`、`FAIL`、`CONN` | 有 TTFT 的成功請求數、失敗數、量測期間新開的連線數 |
| `TTFT_P50`、`TTFT_P95` | 毫秒 |
| `ITL_P50` | 含文字 chunk 間隔的 p50，毫秒 |
| `DEC_P50`、`E2E_P50` | decode 速率與端到端速率的 p50，tokens/s |
| `TPUT` | 整體吞吐量，tokens/s |
| `MEM%` | 執行開始與結束時的可用記憶體百分比 |
| `SWAP_MB` | 執行結束與開始時 swap 用量的差，MB |
| `OUT_TOK`、`FINISH` | `completion_tokens` 的範圍、`finish_reason` 分布 |

最後每個併發數印一行重複之間的差異：TTFT p50、TTFT p95、decode p50 與吞吐量各印出中位數、最小到最大，以及 `(最大 − 最小) ÷ 中位數` 的百分比，另外印出最低的可用記憶體百分比與最大的 swap 增加量。兩個併發數的差距小於這個範圍時，不能判定差距來自併發數。

#### 比較兩次掃描

```bash
uv run runs compare <sweep_id_a> <sweep_id_b>
```

`sweep_id` 是 `sweep` 開頭印出的 `sweep_id`。輸出分三段：

1. 兩邊各一段標頭：引擎與版本、運算後端與版本、模型、啟動指令（含 `launch.env`），取自嵌入的 manifest；以及執行數、失敗請求數與最大的 swap 增加量。
2. 每個併發數一組列：兩邊各有哪些重複，以及 TTFT p50、TTFT p95、decode p50 與吞吐量的中位數與最小到最大，最後一欄是 B 的中位數除以 A 的中位數。只有一邊有的併發數或重複標為 `missing`，不會略過。
3. 兩次掃描的 run record 差異：把併發數與重複序號相同的兩筆執行配對，以 `runs diff` 的規則比對 `environment` 與 `workload`，每個不同的欄位印一行；只在部分配對中不同的欄位附上 `(k of n pairs)`。看這一段即可確認兩次掃描除了 server 以外是否還有其他差異（workload 雜湊、負載設定、client 環境、電源）。

以下節錄 vLLM-Metal 與 SGLang 各一次預設掃描的比較（M1 Pro，2026-11-26）：

```
A: sweep 20261126T110221730Z-de7691
   engine: vllm 0.33.0+cpu  backend: mlx 0.32.4
   model: mlx-community/Qwen2.5-7B-Instruct-4bit
   launch: vllm serve mlx-community/Qwen2.5-7B-Instruct-4bit --host 127.0.0.1 --port 8000 --max-model-len 8192
   runs: 12  failed requests: 0  swap_growth_max: +0 MB
B: sweep 20261126T111406033Z-2fd6e6
   engine: sglang 0.5.24.dev2349+g870375452  backend: mlx 0.32.4
   model: mlx-community/Qwen2.5-7B-Instruct-4bit
   launch: SGLANG_USE_MLX=1 python -m sglang.launch_server --model-path mlx-community/Qwen2.5-7B-Instruct-4bit --host 127.0.0.1 --port 8000 --context-length 8192 --disable-decode-cuda-graph --disable-prefill-cuda-graph
   runs: 12  failed requests: 0  swap_growth_max: +2304 MB

Per concurrency level: median over repeats [min-max], B/A = ratio of medians
CONC  METRIC              A                       B                       B/A
1     repeats             1,2,3                   1,2,3
      ttft_p50 (ms)       607.4 [606.9-609.3]     635.0 [631.1-635.1]     1.05
      ttft_p95 (ms)       616.6 [613.4-618.5]     637.6 [637.5-641.0]     1.03
      decode_p50 (tok/s)  35.6 [35.6-35.6]        38.9 [38.6-39.0]        1.09
      throughput (tok/s)  30.7 [30.6-30.7]        33.1 [32.6-33.1]        1.08
...

Run record differences (environment and workload, runs paired by concurrency and repeat)
24 field(s) differ across 12 run pairs:
environment.server.endpoint.models[0].owned_by: "vllm" -> "sglang"
environment.server.endpoint.version: "0.33.0" -> {"unknown": "GET /version failed: ..."}
environment.server.manifest.engine.name: "vllm" -> "sglang"
...
```

路徑依字串排序，所以 `argv[10]` 排在 `argv[1]` 之前。

### 停止

在執行 server 的終端機按 Control-C。Server 若在背景執行，送出同樣的 SIGINT 給監聽 port 的程序，再確認 port 已釋放：

```bash
kill -INT $(lsof -nP -tiTCP:8000 -sTCP:LISTEN)
lsof -nP -iTCP:8000 -sTCP:LISTEN || echo "port 8000 free"
```

vLLM 的 API server 收到 SIGINT 後會一併結束 EngineCore 子程序；SGLang 的 server 也會一併結束 scheduler 與 detokenizer 子程序。

### 測試

```bash
uv run pytest
```

單元測試以 `httpx.MockTransport` 模擬 server，驗證 SSE 解析、run record 與 trace 的內容、manifest 缺少或過期時的行為、兩個引擎的 manifest 檢查、`runs list`、`runs diff` 與 `runs compare` 的輸出、workload 解析，以及指標與百分位數的算法，不需要啟動 server。

`tests/test_sweep_timing.py` 在同一個行程的另一個執行緒啟動一個 HTTP server，它在收到請求後 100 ms 送出第一個 token，之後每 20 ms 送一個。測試以併發數 1 與 8 各跑兩次 `sweep`，檢查併發數 8 時量到的 TTFT p50 在 100 到 115 ms 之間、decode 速率在每秒 50 個 token 的 5% 以內、量測期間沒有新開連線，並檢查上述兩項 `runs diff` 的輸出。
