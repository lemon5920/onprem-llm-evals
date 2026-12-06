# 執行紀錄

每次執行寫下的 run record 與 trace，以及 `runs` 指令與取樣參數的預設值。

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

查不到的值不填預設值。整塊查不到時記為 `{"unknown": "<原因>"}`，例如不是 macOS 或 Linux 的硬體、無法連線時的 endpoint，或不可用的 manifest。紀錄不含主機名稱、使用者名稱、client 連線的 IP 與憑證。

Server manifest 的欄位：

| 欄位 | 內容 |
| --- | --- |
| `schema_version`、`started_at` | 格式版本、啟動時間（UTC） |
| `engine`、`backend`、`packages` | 引擎名稱與版本、運算後端名稱與版本（`mlx` 與 MLX 版本，或 `cuda` 與 Torch 編譯時的 CUDA 版本）、相關套件的版本 |
| `model.id`、`model.snapshot` | 模型 id，以及本機 Hugging Face 快取中的 revision、`quantization` 與 `torch_dtype` |
| `model.generation_config` | 引擎啟動時讀的生成設定與它套用的取樣預設值，見下面的[取樣參數的預設值](#取樣參數的預設值)；只有含 `de24922`（rebase 之前是 `3388aaf`）的程式啟動 server 時寫的 manifest 有這個欄位，之前的程式寫的沒有 |
| `launch.argv` | 完整的啟動指令，執行檔記為 `vllm` 或 `python`，不含本機路徑 |
| `launch.env` | 選擇引擎 runtime 的環境變數：vLLM-Metal 的 `VLLM_METAL_*`，SGLang 的 `SGLANG_USE_MLX` 與 `SGLANG_MLX_*`；CUDA 上的 `CUDA_VISIBLE_DEVICES` 與 `VLLM_ATTENTION_BACKEND` 或 `SGLANG_ATTENTION_BACKEND` |
| `hardware`、`os` | Server 所在機器的硬體與作業系統。macOS 記晶片與統一記憶體；Linux 記 CPU、記憶體，以及 `nvidia-smi` 回報的驅動版本、CUDA 版本、GPU 型號與 VRAM |

Client 讀到 manifest 後，以 endpoint 檢查它是否描述正在連線的 server：`launch.argv` 的 `--port` 必須等於連線的 port，`model.id` 必須出現在 `/v1/models`，引擎的長度旗標（vLLM 的 `--max-model-len`、SGLang 的 `--context-length`）必須等於 `/v1/models` 回報的 `max_model_len`。`engine.name` 不是已知引擎時也視為不符。檔案不存在、無法解析或任一項不符時，manifest 記為未知並附上原因，終端機印出警告。

## 取樣參數的預設值

請求沒有帶的取樣欄位由 server 決定。vLLM 0.33.0 預設（`--generation-config auto`）讀模型自己的 `generation_config.json`，把其中與 transformers `GenerationConfig` 預設值不同的取樣欄位（`repetition_penalty`、`presence_penalty`、`frequency_penalty`、`temperature`、`top_k`、`top_p`、`min_p`、`max_new_tokens`、`skip_special_tokens`）當成每個請求的預設值。請求帶了的欄位以請求為準。依據是 vLLM 0.33.0 的原始碼：`vllm/config/model.py` 的 `ModelConfig.get_diff_sampling_param`，與 `chat_completion/protocol.py` 的 `to_sampling_params`（優先順序是請求、server 的預設、OpenAI 的預設）。

- `--generation-config vllm` 不讀這個檔，只用 vLLM 自己的預設；給一個資料夾時讀那個資料夾的檔。
- `--override-generation-config '{...}'` 蓋過檔中的值。
- 模型沒有這個檔時，vLLM 由 `config.json` 建一個（`GenerationConfig.from_model_config`）。
- 例如 `Qwen/Qwen2.5-7B-Instruct` 的檔有 `repetition_penalty` 1.05。temperature 0 時 `top_p`、`top_k` 不起作用，但 `repetition_penalty` 仍然套用。vLLM 啟動時在 log 印一行 `Default vLLM sampling parameters have been overridden by ...`，列出這些值。

沒有 API 回報這些預設值：`/v1/models` 不含它們；開發模式的 `/server_info` 回報的是設定本身（`generation_config` 與 `override_generation_config`），不是算出來的值。所以 server manifest 的 `model.generation_config` 由啟動腳本在啟動引擎之前，以引擎環境的 Python 記下：

| 欄位 | 內容 |
| --- | --- |
| `launch` | `--generation-config` 的值（沒給時是 `auto`）與 `--override-generation-config` 的原文（沒給時是 null） |
| `file` | 引擎會讀的 `generation_config.json` 的原文：`auto` 時是本機 Hugging Face 快取中這個 revision 的檔，資料夾時是那個資料夾的檔。`vllm`、或模型沒有這個檔時是 null |
| `server_defaults` | vLLM 套用到請求的預設值，照 `get_diff_sampling_param` 的算法，以引擎環境的 transformers 算出（`to_diff_dict`、只留取樣欄位、套用 override、`max_new_tokens` 改名為 `max_tokens`）。只對 vLLM 算；SGLang 記為 `unknown` |

`server_defaults` 是 client 端照 vLLM 原始碼重算的結果，不是引擎回報的值。要核對時，看 server log 中上面那一行。

**請求中明確送出（2026-12-05 起預設 1.05）**：`rag ask`、`rag eval-generation` 與 `rag eval-judge` 在每個請求帶 `repetition_penalty`，記在 `workload.request`。

- **預設**：1.05，與 vLLM 之前從 Qwen2.5 的 `generation_config.json` 套用的值相同。數字因此不再取決於模型檔的設定（#25 的決定）。
- **`--repetition-penalty <數字>`**：送出這個值，必須是有限的正數（`0`、`nan`、`inf` 都會被拒絕）。
- **`--repetition-penalty server`**：不送這個欄位，請求與預設改為 1.05 之前不給旗標時逐字相同，由 server 套用它的預設值。要重現舊紀錄的請求時用它；測試鎖住它送出的請求與預設只差這個欄位。
- **為什麼只有這個欄位**：各執行都以 temperature 0 生成，`top_p`、`top_k`、`min_p` 不起作用，`temperature` 本來就明確送出。
- **agent 不受影響**：`agent run` 與任務集沒有這個旗標，請求照舊不送 `repetition_penalty`。

**舊紀錄**：沒有 `model.generation_config` 的 manifest（由不含 `de24922` 的程式啟動的 server 所寫），以及 `workload.request` 沒有 `repetition_penalty` 的紀錄（預設改為 1.05 的 `10c50e3` 之前沒有給 `--repetition-penalty` 的執行，與之後以 `server` 執行的），代表套用 server 的預設，值沒有記錄。看的是產生紀錄的程式與旗標，不是日期。2026-12-05 當天的例子：在 `a305e11` 上的 #33 執行與在 `6f0b059` 上的 G6 的 manifest 沒有這個欄位；G1 與 G3 的 manifest 有，但請求沒有送 `repetition_penalty`。`de24922` 之前 VM 上的生成評測與 judge 兩者都沒有；依 vLLM 的行為，用的是各模型 `generation_config.json` 的值，但紀錄本身無法證明這一點。

**與舊紀錄比較**：

- 新紀錄（送 1.05）與舊紀錄（不送）的請求差一個欄位，`eval-generation-compare` 的 request 一行會顯示。
- 對 Qwen2.5 的模型（bf16 與 AWQ 的 `generation_config.json` 都是 1.05），vLLM 實際套用的值兩邊相同，所以可以直接比較。bf16 已量過：同一個 server 上送 1.05 與不送的回答 150/150 逐字相同，見[明確送 1.05 與不送](results/generation.md#明確送-105-與不送2026-12-05-量測)。AWQ 沒有量。
- 要確認時有兩種方式：看新紀錄 manifest 的 `server_defaults`，或以 `--repetition-penalty server` 在同一個 server 上重跑一次，與送 1.05 的執行比逐字是否相同（`eval-generation-compare`）。
- 對 `generation_config.json` 沒有 1.05 的模型，兩者不同，不能直接比較。

2026-12-05 在 VM 上的實測（manifest 與啟動訊息的值、1.05 對 1.0）見 [2026-12-05 在 VM 上比較取樣預設值與 AWQ](results/generation.md#2026-12-05-在-vm-上比較取樣預設值與-awq)。

`trace.jsonl` 每行是一個 span，欄位是 `trace_id`、`span_id`、`parent_id`、`name`、`start_time`、`end_time`、`start_ns`、`end_ns`、`status`、`attributes` 與 `events`。一個請求是一棵 span 樹：

| Span | 範圍 |
| --- | --- |
| `chat.completions` | 整個請求，屬性有請求參數、HTTP 狀態碼、`finish_reason` 與 token 數 |
| `http.response_headers` | 送出請求到收到回應標頭 |
| `http.response_body` | 讀取回應內容。串流時每個 SSE 事件是一個 `chunk` event，記錄 `since_request_start_ns`（相對於請求開始的到達時間）、序號、文字長度與 `finish_reason` |
| `http.connect` | 只在這個請求新開 TCP 連線時出現，範圍是建立連線的時間 |

`sweep` 的請求在 `chat.completions` 上另有 `load.phase`（`warmup` 或 `measure`）、`load.worker`、`load.sequence` 與 `workload.prompt_index` 屬性。請求開始是指送出請求前一刻，也就是把請求交給連線池之前。

時間長度一律用單調時鐘量。`start_ns` 與 `end_ns` 是自執行開始起算的奈秒數，`start_time` 與 `end_time` 是執行開始時讀一次 UTC wall clock，再加上單調時鐘的位移換算而得。
