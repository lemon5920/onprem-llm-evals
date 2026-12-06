# 效能量測

`sweep` 量測 TTFT 與吞吐量，`runs compare` 並列兩次掃描，`scripts/bench-cuda.sh` 在 GCP VM 上一次量一組引擎與模型。量測結果見[引擎效能的結果](results/engine-performance.md)。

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

`--min-free-memory` 大於 0 時，每次執行開始前讀取可用記憶體百分比（macOS 上與 `memory_pressure` 印出的值相同；Linux 上是 `MemAvailable` 佔 `MemTotal` 的百分比，2026-12-05 起才生效），低於該值就停止掃描，結束碼為 3。vLLM-Metal 在第一個請求時就占用整個 KV cache pool，之後可用記憶體會一直維持在低檔，這是預期的現象，不代表執行無效。判斷執行期間是否發生換頁要看 `SWAP_MB`（swap 用量的增加）。有請求失敗時結束碼為 1。

## 負載模式

Closed loop：併發數 N 代表 N 個 worker，每個 worker 收完一個串流回應才送出下一個請求。一次執行分兩段：

1. 暖機。每個 worker 送出 `--warmup-requests-per-worker` 個請求，全部結束後才進入量測。暖機的請求不計入統計，結果列在 `results.warmup`，trace 中標為 `load.phase=warmup`。暖機也預先建立 N 條連線，量測期間沿用。
2. 量測。N 個 worker 同時起跑，各送出 `--requests-per-worker` 個請求。

Closed loop 的送出速率取決於 server 回應的速度，所以看不到固定到達率下的排隊：server 變慢時，client 也跟著少送。

## Workload 檔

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

`[sampling]` 中 `temperature` 以外的欄位原樣放進請求內容。`ignore_eos` 是 vLLM 與 SGLang 都接受的擴充欄位，讓每個請求都產生剛好 `max_tokens` 個 token。`unique_prefix = true` 時，每個請求的 user message 前面加上一段隨機標籤，兩個請求共用的前綴只剩 chat template，所以題目文字不會命中 prefix cache；固定的 chat template 開頭仍會命中（實測見[引擎效能的結果](results/engine-performance.md#2026-12-05-的結果14b-awq)），TTFT 量的是其餘部分的 prefill。Worker `w` 的第 `k` 個量測請求使用第 `(w × 每個 worker 的請求數 + k) mod prompts 數` 個 prompt。

Run record 以 `workload.file`（路徑與檔案內容的 SHA-256）與 `workload.content`（解析後的內容）記錄 workload，以 `workload.load` 記錄負載模式、併發數、每個 worker 的請求數與暖機請求數。

## 每個請求的指標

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

## 每次執行的彙總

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

`environment.server.kv_cache` 記錄 server 啟動時配置的 KV 快取，`tokens` 是可容納的 token 數，每次執行查一次：

- **vLLM**：`GET /metrics` 中 `vllm:cache_config_info` 的標籤。`tokens` 取 `kv_cache_size_tokens`，另記 `kv_cache_max_concurrency`（以 `max_model_len` 計的最大併發）、`gpu_memory_utilization`、`block_size`、`num_gpu_blocks` 與 `enable_prefix_caching`。
- **SGLang**：`GET /server_info`。`tokens` 取 `max_total_num_tokens`，另記 `mem_fraction_static`、`disable_radix_cache` 與 `max_running_requests`。
- **其他 server**（例如 MLX 引擎）：兩者都查不到時記為 unknown，並寫明兩個查詢的結果。

掃描結束時，摘要之後印一行第一次執行查到的 KV 快取；`runs compare` 在每一邊的 `runs:` 那一行列出這一項（之前的紀錄是 not recorded）。只有 `sweep` 查這一項，`chat`、`rag` 與 `agent` 的紀錄沒有。

`observations` 記錄執行開始與結束時的可用記憶體百分比與 swap 用量（`total_mb` 與 `used_mb`，單位 MiB），以及結束時的電源。macOS 上可用記憶體是 `kern.memorystatus_level`（`memory_pressure` 最後印的值），swap 是 `vm.swapusage`。Linux 上兩者都讀 `/proc/meminfo`：可用記憶體是 `MemAvailable` 佔 `MemTotal` 的百分比（無條件捨去成整數），swap 是 `SwapTotal` 與 `SwapTotal` 減 `SwapFree`，從 kB 換成 MiB。兩種系統的可用記憶體定義不同，跨系統只能看各自的變化。2026-12-05 之前 Linux 上的紀錄（例如 VM 上的執行）這兩項是 `unknown`。電源只在 macOS 上記錄。可用記憶體低只代表記憶體被占用，swap 用量上升才代表執行期間發生了換頁，這樣的執行量到的不只是引擎。這些是觀察值，`runs diff` 不比對。`sweep` 記錄掃描識別碼 `id`、重複序號 `repeat`、重複次數與併發數清單，同一次掃描的執行有相同的 `id`。這些也不在 `environment` 或 `workload` 中，所以同一個併發數的兩次重複，`runs diff` 印出 `identical`；同一次掃描中兩個不同併發數的執行，`runs diff` 只印出 `workload.load.concurrency` 一行。

## 輸出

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

## 比較兩次掃描

```bash
uv run runs compare <sweep_id_a> <sweep_id_b>
```

`sweep_id` 是 `sweep` 開頭印出的 `sweep_id`。輸出分三段：

1. 兩邊各一段標頭：server 的硬體（晶片與記憶體，或 GPU 型號、VRAM、驅動與 CUDA 版本）、引擎與版本、運算後端與版本、模型、權重格式（量化方式與位元數，或未量化與 config 的 dtype）、啟動指令（含 `launch.env`），取自嵌入的 manifest；client 所在機器的硬體，取自 run record；以及執行數、失敗請求數與最大的 swap 增加量。舊的 run 沒有記錄的欄位印 `not recorded`。
2. 每個併發數一組列：兩邊各有哪些重複，以及 TTFT p50、TTFT p95、decode p50 與吞吐量的中位數與最小到最大，最後一欄是 B 的中位數除以 A 的中位數。只有一邊有的併發數或重複標為 `missing`，不會略過。
3. 兩次掃描的 run record 差異：把併發數與重複序號相同的兩筆執行配對，以 `runs diff` 的規則比對 `environment` 與 `workload`，每個不同的欄位印一行；只在部分配對中不同的欄位附上 `(k of n pairs)`。看這一段即可確認兩次掃描除了 server 以外是否還有其他差異（workload 雜湊、負載設定、client 環境、電源）。

以下節錄 vLLM-Metal 與 SGLang 各一次預設掃描的比較（M1 Pro，2026-11-26）：

```
A: sweep 20261126T110221730Z-de7691
   hardware: Apple M1 Pro, 32 GiB unified memory
   engine: vllm 0.33.0+cpu  backend: mlx 0.32.4
   model: mlx-community/Qwen2.5-7B-Instruct-4bit
   weights: mlx 4-bit (group size 64), config dtype bfloat16
   launch: vllm serve mlx-community/Qwen2.5-7B-Instruct-4bit --host 127.0.0.1 --port 8000 --max-model-len 8192
   client: Apple M1 Pro, 32 GiB unified memory
   runs: 12  failed requests: 0  swap_growth_max: +0 MB
B: sweep 20261126T111406033Z-2fd6e6
   hardware: Apple M1 Pro, 32 GiB unified memory
   engine: sglang 0.5.24.dev2349+g870375452  backend: mlx 0.32.4
   model: mlx-community/Qwen2.5-7B-Instruct-4bit
   weights: mlx 4-bit (group size 64), config dtype bfloat16
   launch: SGLANG_USE_MLX=1 python -m sglang.launch_server --model-path mlx-community/Qwen2.5-7B-Instruct-4bit --host 127.0.0.1 --port 8000 --context-length 8192 --disable-decode-cuda-graph --disable-prefill-cuda-graph
   client: Apple M1 Pro, 32 GiB unified memory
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

## 在 GCP VM 上量測

在 VM 內量測，排除網路延遲：

```bash
uv run sweep --model Qwen/Qwen2.5-7B-Instruct
```

從 Mac 經 SSH 通道量測，取得含網路的數字。VM 在 us-central1，從台灣量測時 TTFT 包含跨太平洋的來回時間，引用這些數字時要一併註明 VM 的區域。先拷回 manifest，再在另一個終端機開通道：

```bash
scripts/gcp/pull.sh
scripts/gcp/ssh.sh --tunnel
uv run sweep --model Qwen/Qwen2.5-7B-Instruct --server-manifest .server/gcp-manifest.json
```

量完以 `scripts/gcp/pull.sh` 拷回 VM 上的 run，再用 `runs compare` 比較。

`scripts/bench-cuda.sh` 在 VM 上一次量一組引擎與模型：啟動 server、等它回應、送一個暖機請求、以預設參數執行 `sweep`，最後停止 server。

```bash
scripts/bench-cuda.sh vllm Qwen/Qwen2.5-14B-Instruct-AWQ
scripts/bench-cuda.sh sglang Qwen/Qwen2.5-14B-Instruct-AWQ
scripts/bench-cuda.sh sglang Qwen/Qwen2.5-14B-Instruct-AWQ -- --mem-fraction-static 0.80
```

- **紀錄**：寫在 `.server/bench/<UTC 時間>-<引擎>-<模型名>/`。
  - `serve.log`：server 從下載到關閉的輸出。
  - `sweep.log`：`sweep` 的輸出。
  - `bench.txt`：每行一項 `key: value`，依序是指令、就緒時間與花了幾秒、暖機後、掃描後與停止後的 GPU 記憶體用量、server 自己記錄的權重、KV 快取與載入時間（`load` 行）、sweep id、`sweep` 的結束碼與 `outcome`。
- **啟動失敗**：server 在就緒前結束，或超過 `--ready-timeout`（預設 1200 秒）仍未回應時，`outcome` 寫明是哪一種，並從 `serve.log` 判斷原因（GPU 記憶體不足、沒有記憶體可給 KV 快取、找不到 C++ 編譯器，或引擎環境沒有安裝），紀錄保留，結束碼為 1。
- **其他行為**：
  - `--` 之後的參數原樣交給引擎。
  - port（環境變數 `BENCH_PORT`，預設 8000）已有 server 回應時不啟動。
  - 啟動前先檢查前置條件，不通過時立刻以結束碼 1 停止，不建立紀錄資料夾：引擎環境（`.engines/<引擎>-cuda`）要已安裝；SGLang 另外要通過 `check-cxx.sh`。重建後的 VM 兩者都沒有，不檢查時 SGLang 要到載入權重、編譯 JIT kernel 時才失敗。
  - 不論腳本怎麼結束都會停止 server：先送 SIGTERM，60 秒後送 SIGKILL。
- **拷回**：`pull.sh` 把 VM 的 `.server/bench/` 拷到本機的 `.server/gcp-bench/`，已有的不覆寫。表頭的 `hardware`、`backend`、`weights` 與 `client` 幾列標明兩邊的硬體、運算後端、權重的量化格式，以及從哪台機器量測。
