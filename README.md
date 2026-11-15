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
| run record 與 trace | 記錄每次執行的設定、各階段時間與結果 | 未開始 |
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

單元測試以固定的位元組序列驗證 SSE 解析，不需要啟動 server。
