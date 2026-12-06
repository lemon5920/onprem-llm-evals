# 啟動、呼叫與停止

在 Mac 上啟動推論引擎（vLLM-Metal 或 SGLang）、以 `chat` 送出一次請求，以及停止 server。安裝見 [README](../README.md#安裝)；GCP VM 上的 CUDA 引擎見 [GCP G2](gcp.md#在-vm-上安裝與啟動引擎)。

## 啟動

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

## 呼叫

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

## 停止

在執行 server 的終端機按 Control-C。Server 若在背景執行，送出同樣的 SIGINT 給監聽 port 的程序，再確認 port 已釋放：

```bash
kill -INT $(lsof -nP -tiTCP:8000 -sTCP:LISTEN)
lsof -nP -iTCP:8000 -sTCP:LISTEN || echo "port 8000 free"
```

vLLM 的 API server 收到 SIGINT 後會一併結束 EngineCore 子程序；SGLang 的 server 也會一併結束 scheduler 與 detokenizer 子程序。
