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
| 引擎啟動設定 | 以固定參數啟動 vLLM 或 SGLang 並載入指定模型 | 進行中：M1 Pro 上的 vLLM-Metal 可用，SGLang 與 CUDA 未開始 |
| run record 與 trace | 記錄每次執行的設定、各階段時間與結果 | 可用：`chat` 每次呼叫寫一次執行，`runs` 列出與比對；伺服器硬體偵測只支援 macOS |
| 效能量測 | 對 endpoint 送出 workload，計算 TTFT 與吞吐量 | 未開始 |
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
```

`uv sync` 在 `.venv` 建立 client 的環境（Python 3.12），執行期相依只有 `httpx`。

`install-vllm-metal.sh` 把引擎裝進 repo 內的 `.engines/vllm-metal`，與 client 的環境分開。vLLM-Metal、vLLM 與 Torch 的版本寫死在腳本裡，其餘相依以腳本中的日期為準解析。每次執行都會重建這個環境，重跑得到同樣的結果。腳本不使用 Homebrew，也不改動全域的 Python 或 shell 設定。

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
```

`runs list` 依時間列出每次執行的 `run_id`、開始時間、模型、引擎與是否串流。`runs diff` 只比對 `environment` 與 `workload`，不比對 `run_id`、時間戳與 `results`，每個不同的欄位印一行路徑與兩邊的值，兩次執行設定相同時印出 `identical`。一邊的整塊欄位是未知時，該塊只印一行。有差異時結束碼為 1。

`run.json` 的欄位：

| 欄位 | 內容 |
| --- | --- |
| `schema_version`、`run_id`、`command`、`started_at` | 格式版本、執行 ID、指令名稱、開始時間（UTC） |
| `environment.client` | 硬體（機型、晶片、核心數、GPU 核心數、記憶體）、作業系統、Python 版本、`onprem-llm-evals` 與 `httpx` 的版本、repo 的 git commit 與是否有未 commit 的修改 |
| `environment.server.endpoint` | 從 endpoint 查到的事實：連線的 port、`GET /v1/models` 的模型 id 與 `max_model_len`、`GET /version` 的引擎版本 |
| `environment.server.manifest` | 原樣嵌入的 server manifest |
| `workload.request` | 請求參數：`model`、`max_tokens`、`temperature`、`stream`、`stream_options` |
| `workload.prompt` | prompt 的來源與內容，目前來源只有 `inline`（`--prompt`） |
| `results.requests[]` | 每個請求的 `trace_id`、`error`、`finish_reason`、prompt 與 completion token 數、串流時的 chunk 數 |

查不到的值不填預設值。整塊查不到時記為 `{"unknown": "<原因>"}`，例如非 macOS 的硬體、無法連線時的 endpoint，或不可用的 manifest。紀錄不含主機名稱、使用者名稱、client 連線的 IP 與憑證。

Server manifest 的欄位：

| 欄位 | 內容 |
| --- | --- |
| `schema_version`、`started_at` | 格式版本、啟動時間（UTC） |
| `engine`、`backend`、`packages` | 引擎名稱與版本、運算後端名稱與版本、相關套件的版本 |
| `model.id`、`model.snapshot` | 模型 id，以及本機 Hugging Face 快取中的 revision、`quantization` 與 `torch_dtype` |
| `launch.argv` | 完整的啟動指令，執行檔記為 `vllm`，不含本機路徑 |
| `hardware`、`os` | Server 所在機器的硬體與作業系統 |

Client 讀到 manifest 後，以 endpoint 檢查它是否描述正在連線的 server：`launch.argv` 的 `--port` 必須等於連線的 port，`model.id` 必須出現在 `/v1/models`，`--max-model-len` 必須等於 `/v1/models` 回報的 `max_model_len`。檔案不存在、無法解析或任一項不符時，manifest 記為未知並附上原因，終端機印出警告。

`trace.jsonl` 每行是一個 span，欄位是 `trace_id`、`span_id`、`parent_id`、`name`、`start_time`、`end_time`、`start_ns`、`end_ns`、`status`、`attributes` 與 `events`。一個請求是一棵 span 樹：

| Span | 範圍 |
| --- | --- |
| `chat.completions` | 整個請求，屬性有請求參數、HTTP 狀態碼、`finish_reason` 與 token 數 |
| `http.response_headers` | 送出請求到收到回應標頭 |
| `http.response_body` | 讀取回應內容。串流時每個 SSE 事件是一個 `chunk` event，記錄 `since_request_start_ns`（相對於請求開始的到達時間）、序號、文字長度與 `finish_reason` |

時間長度一律用單調時鐘量。`start_ns` 與 `end_ns` 是自執行開始起算的奈秒數，`start_time` 與 `end_time` 是執行開始時讀一次 UTC wall clock，再加上單調時鐘的位移換算而得。

### 停止

在執行 server 的終端機按 Control-C。Server 若在背景執行，送出同樣的 SIGINT 給監聽 port 的程序，再確認 port 已釋放：

```bash
kill -INT $(lsof -nP -tiTCP:8000 -sTCP:LISTEN)
lsof -nP -iTCP:8000 -sTCP:LISTEN || echo "port 8000 free"
```

API server 收到 SIGINT 後會一併結束 EngineCore 子程序。

### 測試

```bash
uv run pytest
```

單元測試以 `httpx.MockTransport` 模擬 server，驗證 SSE 解析、run record 與 trace 的內容、manifest 缺少或過期時的行為，以及 `runs list` 與 `runs diff` 的輸出，不需要啟動 server。
