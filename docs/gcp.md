# GCP G2

在 GCP 的 VM 上執行引擎與評測：前置條件、VM 的規格、`scripts/gcp/` 的腳本、安裝與啟動引擎、執行 RAG 評測、計費與關機。在 VM 上量效能見[效能量測](benchmark.md#在-gcp-vm-上量測)。

在 GCP G2（`g2-standard-8`，一顆 NVIDIA L4，24 GB VRAM）上以 CUDA 執行 vLLM 與 SGLang。腳本在 `scripts/gcp/`，在 Mac 上執行；引擎的安裝與啟動腳本在 VM 上執行。

## 前置條件

- 已安裝並登入 [gcloud CLI](https://cloud.google.com/sdk/docs/install)，帳號在目標專案有建立 VM 的權限，專案已啟用 Compute Engine API。
- 專案的 `GPUS_ALL_REGIONS` 與下面每個區域（us-central1、us-east1、us-west1、us-east4、us-west4、northamerica-northeast1、northamerica-northeast2）的 `NVIDIA_L4_GPUS` 配額至少 1。
- VM 需要外部 IP：下載套件與權重要連外，SSH 也經由外部 IP。組織政策 `constraints/compute.vmExternalIpAccess` 禁止外部 IP 時，建立會失敗並印出這條限制，需要先為這台執行個體（`llm-evals-g2`）在下面十七個 zone 開例外。
- 專案的防火牆允許 SSH（tcp:22）連入，例如 `default` 網路的 `default-allow-ssh`。腳本不開放其他 port。

專案與帳號只從環境變數讀取，每個 `gcloud` 呼叫都明確帶 `--project` 與 `--account`，不讀 `gcloud config` 的預設值。沒設定時腳本報錯結束，結束碼為 2：

```bash
export GCP_PROJECT=<project-id>
export GCP_ACCOUNT=<account-email>
```

## VM 的規格

固定在 `scripts/gcp/common.sh`：

| 項目 | 值 |
| --- | --- |
| 執行個體名稱 | `llm-evals-g2` |
| 機型 | `g2-standard-8`（8 vCPU、32 GB 記憶體、1 顆 L4），隨需（非 Spot） |
| Zone | 依 G2 隨需價由低到高嘗試，只有在缺貨時才換下一個：`us-east4-a`、`-c`（Virginia，每小時 US$0.850829188），`us-central1-a`、`-b`、`-c`（Iowa）、`us-east1-b`、`-c`、`-d`（South Carolina）、`us-west1-a`、`-b`、`-c`（Oregon）（這三區都是 US$0.853624312），`northamerica-northeast1-b`、`-c`（Montréal）、`northamerica-northeast2-a`、`-b`（Toronto）（US$0.939925708），`us-west4-a`、`-c`（Las Vegas，US$0.96143698）。價格來自 `src/onprem_llm_evals/gcp_usage.py` 的價格表；同價的區域維持原本的順序。`create.sh` 與 `start.sh` 都用這個順序 |
| 開機磁碟 | 100 GB `pd-balanced` |
| 映像檔 | Deep Learning VM `common-cu129-ubuntu-2204-nvidia-580-v20261125`（專案 `deeplearning-platform-release`），固定映像檔名稱而不是 family |
| 執行時間上限 | `--max-run-duration=6h`，到時自動停機（`STOP`，不刪除） |
| 服務帳號 | 無（`--no-service-account --no-scopes`） |
| SSH 金鑰 | `block-project-ssh-keys=TRUE`，`gcloud compute ssh` 把金鑰寫進這台執行個體的 metadata，不寫進專案的 metadata |

## 腳本

```bash
scripts/gcp/create.sh     # 建立並啟動，並設定 120 分鐘後自動關機；已存在時什麼都不做
scripts/gcp/push.sh       # 把 HEAD 送到 VM 的 ~/onprem-llm-evals，並安裝 uv
scripts/gcp/ssh.sh        # 互動式 SSH
scripts/gcp/ssh.sh -- nvidia-smi
scripts/gcp/ssh.sh --tunnel   # 本機 127.0.0.1:8000 轉到 VM 的 127.0.0.1:8000
scripts/gcp/pull.sh       # 把 VM 的 runs/ 與 server manifest 拷回本機
scripts/gcp/stop.sh       # 停機
scripts/gcp/start.sh      # 再次啟動，所在 zone 缺貨時搬到其他 zone；並設定 120 分鐘後自動關機
scripts/gcp/start.sh --here               # 只在目前的 zone 啟動，不搬
scripts/gcp/start.sh --max-minutes 60     # 最多試 60 分鐘；0 是每個 zone 只試一次
scripts/gcp/keepalive.sh 120  # 把自動關機改到 120 分鐘後；off 取消
scripts/gcp/job.sh start <名稱> [--keepalive 分鐘] -- <指令>  # 在 VM 上以 nohup 執行長時間的指令
scripts/gcp/job.sh wait <名稱>   # 從本機等它結束，結束碼與該指令相同
scripts/gcp/delete.sh     # 刪除 VM 與開機磁碟；已不存在時什麼都不做
```

`push.sh` 以 git bundle 經 SSH 傳送 HEAD，VM 不需要 GitHub 憑證，VM 上的 run record 記錄的 commit 與本機相同。未 commit 的修改不會送出。VM 上被忽略的目錄（`.engines`、`runs`、`.server`）保留。

`pull.sh` 把 VM 的 run 解到本機的 `runs/`，已存在的 run 不覆寫，`bench-cuda.sh` 的紀錄解到 `.server/gcp-bench/`；`runs/` 是 symlink 時解到它指向的資料夾，symlink 保留；VM 的 `.server/manifest.json` 存成本機的 `.server/gcp-manifest.json`，embedding 與重排序伺服器的 manifest 存成 `.server/gcp-embedding-manifest.json` 與 `.server/gcp-reranker-manifest.json`。每份 run record 已含它用到的伺服器的 manifest；`eval-misses`、`eval-answers` 等離線指令讀段落文字時讀本機的 `.rag/`，`pull.sh` 不寫入 `.rag/`。

`start.sh` 的開機規則（2026-12-05 起）：

1. **先在 VM 所在的 zone 啟動。**
2. **那個 zone 缺貨時，搬到其他 zone**：
   - 對開機磁碟拍一次快照（`--storage-location=us`），依上表的順序在其他 zone 以快照建立同名的 VM；
   - 機型、執行時間上限等旗標與 `create.sh` 相同，開機磁碟是 `--create-disk=...,source-snapshot=...`，大小與舊磁碟相同；
   - 權重、索引與安裝的引擎都在磁碟上，搬過去之後不用重裝。
3. **新的 VM 確認是 `RUNNING` 之後，才依序刪除舊的**：舊 VM（`--keep-disks=boot`）、舊的開機磁碟、這次的快照，每一步都讀回確認已不存在。
   - 刪除只在新 VM 執行之後才做，所以不會發生舊的已刪、新的沒建成。
   - 任一步刪除失敗時，`start.sh` 列出殘留的資源，結束碼為 1；新的 VM 照常執行，自動關機也已設定。再跑一次 `start.sh` 會接著刪。
4. **所有 zone 都缺貨時**：等十分鐘（環境變數 `GCP_STOCKOUT_WAIT_SECONDS`，預設 600），先試原本的 zone，仍缺貨就回到第 2 步，直到開機成功或超過 `--max-minutes`（預設不設上限）。
   - 同一次執行的各輪共用同一個快照。
   - 快照名稱帶著 VM 最後一次開機的時間（`llm-evals-g2-move-<UTC>`），所以被中斷後重跑時，若 VM 之後沒有開過機，會沿用已有的快照，不重拍。
   - 因時間上限結束時快照保留，供下一次使用。

其他行為：

- **三種失敗**（`common.sh` 的 `zone_failure`，`create.sh` 相同）：
  - **這個 zone 不提供這個機型與 GPU 的組合**：錯誤的 `errorInfo` 中 `reason` 是 `configuration_availability`，訊息是「is not supported in the … zone with your configuration」。錯誤代碼與上層訊息和缺貨相同（`ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS`、`does not have enough resources`），所以先看 `reason`。這個 zone 在本次執行之後的各輪不再試，結束時（成功或失敗）列出被跳過的 zone 與 GCP 的訊息；每個可試的 zone 都被跳過時以結束碼 1 停止（`--here` 時是 VM 所在的 zone）。
  - **缺貨**：`reason` 是 `resource_availability`，或訊息符合 `ZONE_RESOURCE_POOL_EXHAUSTED`、`does not have enough resources`、`stockout`（代碼有沒有 `_WITH_DETAILS` 都算）。換下一個 zone，之後的各輪照常再試。
  - **其他錯誤**：配額、組織政策、權限等立刻停止並印出訊息，不會當成缺貨繼續試；這時什麼都不刪，已拍的快照保留。
  - `us-east1-d` 在 2026-12-05 的兩次建立（兩次 `start.sh` 各一次）都回報不提供 `g2-standard-8` 加一顆 L4。它仍留在 `ZONES` 中：它在核准清單與組織政策的例外中，而且這可能不是長期的狀態。
- **`--here`**：只在目前的 zone 啟動，不拍快照也不搬，缺貨時同樣等十分鐘再試。
- **中斷後重跑**：同名的 VM 可能同時存在於兩個 zone（新的 `RUNNING`、舊的 `TERMINATED`）。`start.sh` 以 `RUNNING` 的為準，刪除另一台、它的磁碟與快照；兩台都不是 `RUNNING` 時報錯，不猜，要人處理。
- **其他腳本遇到兩台同名的 VM 時**（`stop.sh`、`ssh.sh`、`job.sh`、`keepalive.sh`、`push.sh`、`pull.sh`、`create.sh`）：用不是 `TERMINATED` 的那一台；不是剛好一台時報錯，請先跑 `start.sh` 收斂。`delete.sh` 刪除每一台。
- **限制**：
  - 搬移只認 VM 的第一顆磁碟（開機磁碟）。
  - 新的 zone 中若已有同名、沒有掛載的磁碟（例如在主控台留下的），建立會失敗並停止。

`start.sh` 的實測見 [GCP 操作的實測](results/gcp-operations.md)。

`keepalive.sh 分鐘` 在 VM 上執行 `sudo shutdown -h +分鐘`，取代之前排定的關機，印出 systemd 排定的時間（UTC）。這是防止忘記停機的保險，不依賴本機或任何人還在：時間到時 VM 從系統內關機，執行個體變成 `TERMINATED`，下一次 `start.sh` 或 `stop.sh` 會補記這次停機。`create.sh` 建立成功後與 `start.sh` 啟動後一律設定 120 分鐘，設定失敗時結束碼為 1（VM 仍在執行）。關機前 5 分鐘起 systemd 拒絕新的 SSH 登入。

`job.sh start` 在 VM 的 `~/onprem-llm-evals` 以 `nohup` 執行指令（`uv` 在 `PATH` 上），輸出寫到 `.server/jobs/<名稱>.log`，結束時把結束碼寫到 `.server/jobs/<名稱>.exit`；開始前先以 `--keepalive`（預設 120）重設自動關機，所以比這更久的工作要給更長的時間。同名的工作還在執行時拒絕再啟動。`job.sh wait` 每 60 秒經 SSH 查一次，結束時印出記錄的最後 40 行；VM 連續 5 次沒有回應時（例如已自動關機）結束碼為 3。

第一次執行 `gcloud compute ssh` 時，`gcloud` 會在本機產生 `~/.ssh/google_compute_engine` 金鑰。

## 在 VM 上安裝與啟動引擎

```bash
scripts/gcp/ssh.sh
cd onprem-llm-evals
export PATH="$HOME/.local/bin:$PATH"
scripts/install-cxx.sh
scripts/install-vllm-cuda.sh
scripts/install-sglang-cuda.sh
uv sync
```

`install-vllm-cuda.sh` 把 PyPI 上的 vLLM 0.33.0（與 Mac 的 vLLM-Metal 同版）裝進 `.engines/vllm-cuda`。`install-sglang-cuda.sh` 從原始碼安裝 SGLang，commit 與 `install-sglang.sh` 相同，但用 `python/pyproject.toml`（CUDA 的相依），裝進 `.engines/sglang-cuda`。兩者都是 Python 3.12，以腳本中的日期解析未固定版本的相依，每次執行都重建環境。兩者固定的 Torch 都是 CUDA 13.0 版，所以 NVIDIA 驅動要支援 CUDA 13.0。

兩個安裝腳本最後都執行 `install-flashinfer-kernels.sh`，從 FlashInfer 的 wheel 索引（`flashinfer.ai/whl`）安裝與 `flashinfer-python` 同版的預先編譯 kernel：`flashinfer-cubin`、`flashinfer-jit-cache`，以及本機 GPU 架構的 jit-cache wheel（L4 是 `sm89`）。這與 `vllm download-kernels` 裝的相同。少了它們，FlashInfer 會在第一次使用時編譯 kernel，vLLM 0.33.0 啟動時會因找不到 `ninja` 而失敗。

SGLang 啟動時另外以系統 CUDA toolkit 的 `nvcc`（`CUDA_HOME`，否則 `PATH` 上的 `nvcc`，否則 `/usr/local/cuda`）與環境內的 `ninja` 編譯部分 kernel（例如 RoPE），所以需要 C++ 編譯器：`nvcc` 呼叫 `g++` 編譯主機端的程式，`ninja` 呼叫 `c++` 連結 JIT kernel（例如 AWQ 權重的 `awq_marlin_repack`）。Deep Learning VM 映像檔只有 `gcc`，沒有 `g++` 也沒有 `c++`。`install-cxx.sh` 以 `apt-get` 安裝與 `gcc` 同版的 `g++-<主版本>`（安裝失敗時先 `apt-get update` 再試一次），這個套件只提供 `/usr/bin/g++-12` 這樣帶版本的指令，所以腳本在 `/usr/local/bin` 建立 `g++` 與 `c++` 兩個指向它的連結，最後執行 `check-cxx.sh`。不安裝 `g++` 這個套件，因為在 Ubuntu 22.04 上它裝的是 `g++-11`，並把 `gcc` 本身換成 11（2026-11-29 在 VM 上實測）。`check-cxx.sh` 照 SGLang 啟動時的用法檢查：`g++` 與 `c++` 都在 `PATH` 上；`c++ -std=c++20` 能編譯並連結一個小程式；找得到 `nvcc` 時（與 SGLang 相同的找法），`nvcc -std=c++20 -c` 編譯一個 `.cu` 檔，再由 `c++` 把這個目的檔連結成程式。失敗時印出原因並結束。找不到 `nvcc` 時只做前兩項；`install-sglang-cuda.sh` 開始時先執行 `check-cxx.sh`，再要求 `nvcc` 存在並能編譯一個小程式，任一個失敗就結束。映像檔的 CUDA toolkit 是 12.9，而 Torch 是 CUDA 13.0 版；SGLang 的這些 kernel 只連結 CUDA runtime，不連結 Torch。

```bash
scripts/serve-vllm-cuda.sh
scripts/serve-vllm-cuda.sh --model Qwen/Qwen2.5-7B-Instruct-AWQ
scripts/serve-sglang-cuda.sh
scripts/serve-sglang-cuda.sh --model Qwen/Qwen2.5-7B-Instruct-AWQ
```

預設模型是 `Qwen/Qwen2.5-7B-Instruct`（bf16），聽 `127.0.0.1:8000`，長度上限 8192，其餘用引擎的預設值。腳本先下載權重，再寫 server manifest，所以 manifest 記得到權重的 revision 與量化格式。一次只啟動一個 server。

Manifest 在 CUDA 上記錄：`backend` 是 `cuda` 與 Torch 編譯時的 CUDA 版本；`hardware` 是 CPU、記憶體，以及 `nvidia-smi` 回報的驅動版本、驅動支援的 CUDA 版本、每顆 GPU 的型號與 VRAM（MiB）；`launch.env` 只記 `CUDA_VISIBLE_DEVICES` 與選擇 attention backend 的變數。

## 在 VM 上執行 RAG 評測

整套 RAG 評測（LLM、embedding、重排序伺服器與 Qdrant）可以都在 VM 上執行，評測的 client 也在 VM 上，所以耗時不含網路。三個模型伺服器共用一顆 24 GB 的 L4，各自有明確的 GPU 記憶體份額：

| 伺服器 | 腳本 | 模型 | port | GPU 記憶體份額 |
| --- | --- | --- | --- | --- |
| LLM | `serve-vllm-cuda.sh`（vLLM 0.33.0） | `Qwen/Qwen2.5-7B-Instruct`（bf16） | 8000 | `--gpu-memory-utilization 0.75` |
| embedding | `serve-embedding-cuda.sh`（vLLM 0.33.0） | `BAAI/bge-m3`，revision 與 `serve-embedding.sh` 相同，float16 | 8001 | `--gpu-memory-utilization 0.10` |
| 重排序 | `serve-reranker-cuda.sh`（Infinity 0.0.80） | `BAAI/bge-reranker-v2-m3`，revision 與 `serve-reranker.sh` 相同，float16，batch 32 | 8002 | Torch 的 `set_per_process_memory_fraction(0.10)` |
| Qdrant | `qdrant.sh`（VM 的映像檔沒有 Docker，所以是固定 SHA-256 的 1.20.2 執行檔） | | 6333 | |

2026-12-02 在 L4（23,034 MiB）上量到的 `nvidia-smi` 每個行程的用量：LLM 16,176 到 17,396 MiB（權重 14.29 GiB，KV 快取 0.6 或 1.12 GiB，見[生成評測的結果](results/generation.md#2026-12-02-在-vm-上的生成評測)中的「2026-12-02 在 VM 上的生成評測」），embedding 1,612 到 1,756 MiB，重排序 2,450 到 2,460 MiB；四個一起時最多 21,631 MiB。份額可用環境變數 `CHAT_GPU_SHARE`、`EMBEDDING_GPU_SHARE`、`RERANKER_GPU_SHARE` 改變。Infinity 沒有限制記憶體的旗標，所以 `serve-reranker-cuda.sh` 設定 `TORCH_CUDA_MEMORY_FRACTION`，並把 `scripts/torch-memory-fraction/` 放上 `PYTHONPATH`：其中的 `sitecustomize.py` 在 Torch 初始化 CUDA 時呼叫 `torch.cuda.set_per_process_memory_fraction`，超過份額的配置會失敗，不會占用其他伺服器的記憶體；值不在 0 到 1 之間或無法匯入 Torch 時，伺服器不啟動。重排序伺服器的 manifest 記錄這個變數（引擎 `infinity-cuda`，backend `cuda`）。`install-infinity-cuda.sh` 以與 `install-infinity.sh` 相同的版本與解析日期把 Infinity 裝進 `.engines/infinity-cuda`。`qdrant.sh` 在使用者不能直接使用 Docker、但可以不輸入密碼執行 `sudo` 時改用 `sudo docker`。沒有安裝 Docker 的 Linux x86_64 主機（例如 VM 的映像檔）上，它改用 Qdrant 1.20.2 的官方執行檔：從 GitHub release 下載靜態連結的 `qdrant-x86_64-unknown-linux-musl.tar.gz`（glibc 版需要 glibc 2.38，Ubuntu 22.04 只有 2.35），比對 GitHub 列出的 SHA-256（`7c3e956b…`）後解到 `.engines/qdrant-v1.20.2-musl/`，資料、記錄與行程編號放在 `.qdrant/`（不納入版控）；同樣只聽 `127.0.0.1:6333`、關閉 telemetry，所有設定以環境變數指定。

`setup-rag-cuda.sh` 在 VM 上安裝缺少的部分，不假設 VM 上已有任何東西（例如重建 VM 之後）：`check-cxx.sh` 不通過時執行 `install-cxx.sh`、`uv sync`、引擎環境無法匯入 vLLM 或 Infinity 時執行 `install-vllm-cuda.sh` 或 `install-infinity-cuda.sh`，最後確認 Docker 可用（直接或經 `sudo`）並印出版本與 GPU。

```bash
scripts/gcp/start.sh        # 或第一次的 scripts/gcp/create.sh
scripts/gcp/push.sh
scripts/gcp/ssh.sh -- 'cd onprem-llm-evals && scripts/setup-rag-cuda.sh'
scripts/gcp/ssh.sh -- 'cd onprem-llm-evals && scripts/rag-stack-cuda.sh up'
scripts/gcp/job.sh start gen --keepalive 180 -- uv run rag eval-generation --model Qwen/Qwen2.5-7B-Instruct --no-rerank-cache
scripts/gcp/job.sh wait gen
scripts/gcp/pull.sh
scripts/gcp/ssh.sh -- 'cd onprem-llm-evals && scripts/rag-stack-cuda.sh down'
scripts/gcp/stop.sh
```

`rag-stack-cuda.sh` 在 VM 上執行：

```bash
scripts/rag-stack-cuda.sh up                 # 依序啟動 Qdrant、LLM、embedding、重排序，等到各自回應
scripts/rag-stack-cuda.sh status             # 各伺服器是否回應，以及 nvidia-smi 的每個行程的 GPU 記憶體
scripts/rag-stack-cuda.sh down chat          # 只停 LLM server
scripts/rag-stack-cuda.sh up chat -- --disable-prefix-caching   # `--` 之後的參數交給 vLLM
CHAT_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ scripts/rag-stack-cuda.sh up chat -- --disable-prefix-caching   # 換 LLM
scripts/rag-stack-cuda.sh down               # 全部停止
```

`CHAT_MODEL` 選擇 LLM server 的模型，預設是 `Qwen/Qwen2.5-7B-Instruct`（與 `serve-vllm-cuda.sh` 相同），會傳給 `serve-vllm-cuda.sh --model`。不能用 `up chat -- --model ...`：`--` 之後的參數交給 vLLM，與 `vllm serve` 的模型參數衝突。

`up` 跳過已經回應的伺服器，其餘以 `nohup setsid` 在背景啟動，記錄寫到 `.server/logs/<伺服器>.log`，行程編號寫到 `.server/<伺服器>.pid`，每 5 秒檢查一次 `/v1/models`（Qdrant 是 `/readyz`），最多等 1200 秒（第一次啟動要下載 15 GB 的權重；可用 `READY_TIMEOUT_S` 改變）；伺服器在回應前結束時印出記錄的最後 30 行。`down` 依反序停止：三個模型伺服器只停這個腳本啟動的（依 `.server/<伺服器>.pid`），對整個行程群組送 `SIGINT`，60 秒內沒結束再送 `SIGTERM`、`SIGKILL`；Qdrant 以 `qdrant.sh stop` 停止，保留資料。

## 計費與關機

- VM 在 `RUNNING` 時，機器（含 GPU）與磁碟都計費。2026-11-29 us-central1 隨需價格：`g2-standard-8` 每小時 US$0.853624312，`pd-balanced` 每 GiB 每小時 US$0.000136986（100 GB 約每小時 US$0.0137）。2026-12-02 從 [accelerator-optimized 價格頁](https://cloud.google.com/products/compute/pricing/accelerator-optimized) 讀到的 `g2-standard-8` 每小時價格：us-east1 與 us-west1 與 us-central1 相同（US$0.853624312），us-east4 是 US$0.850829188。這三個區域的 `pd-balanced` 價格沒有查，`gcp_usage` 暫用 us-central1 的價格，並在磁碟那一列註明是假設值。
- 停機的 VM 與開機磁碟綁在建立時的 zone。那個 zone 缺貨時，`start.sh` 以磁碟快照把 VM 搬到其他 zone，舊的 VM、磁碟與快照在新 VM 執行後刪除（見[腳本](#腳本)）。搬移期間短暫同時有兩顆磁碟與一個快照。
- 停機（`TERMINATED`）後機器不計費，**開機磁碟照常計費**，直到刪除。外部 IP 只在執行時配置。
- 不用時立即停機，並確認狀態是 `TERMINATED`：

```bash
scripts/gcp/stop.sh
gcloud compute instances list --project="$GCP_PROJECT" --account="$GCP_ACCOUNT"
```

- 不再需要時刪除，磁碟費用才會停止。刪除也會移除 VM 上安裝的引擎與下載的權重：

```bash
scripts/gcp/delete.sh
```

`create.sh`、`start.sh`、`stop.sh` 與 `delete.sh` 把 GCP 記錄的啟動與停機時間（UTC）寫進 `.gcp/usage.tsv`（不納入版控）。停機時間讀的是 GCP 的 `lastStopTimestamp`。因執行時間上限自動停機時沒有人執行 `stop.sh`，所以 `start.sh` 與 `delete.sh` 在動作前，若 VM 是 `TERMINATED`，會先補記這次停機；再跑一次 `stop.sh` 也會補記。已記過的停機不會重複寫入，停機期間不會算成執行時數。停機只在紀錄中 VM 最後一筆是同一個 zone 的啟動時才記：因缺貨而失敗的啟動會改動 GCP 的 `lastStopTimestamp`，2026-12-05 之前每次失敗都多記一行沒有對應啟動的停機（時數不受影響），之後不再寫。磁碟以每顆開機磁碟從建立到刪除的時數加總計費。每顆磁碟屬於一個 zone：那個 zone 在上次刪除之後的第一筆紀錄是建立，同一個 zone 的 `delete` 是刪除；尚未刪除的磁碟算到現在，每顆各印一行 `note`。所以以快照把 VM 搬到另一個 zone 時（2026-12-04 從 us-central1-c 搬到 northamerica-northeast2-a），舊 zone 的磁碟照算，直到記下它的刪除。`start.sh` 搬移 VM 時，新 zone 的啟動就是新磁碟的建立，舊磁碟確認刪除之後在舊的 zone 記一行 `delete`；舊 zone 的 `delete` 不會結束新 zone 的執行時數（`delete` 只結束同一個 zone 的執行）。不經腳本刪除的磁碟（例如在主控台刪除），要手動在 `.gcp/usage.tsv` 補一行 `<UTC 時間>	delete	<instance>	<zone>`，與 `delete.sh` 寫的格式相同。快照的費用不計入，包括 `start.sh` 搬移時短暫存在的快照。紀錄的 zone 決定區域，機器與磁碟各依區域的價格計費，每個區域一列；價格表在 `src/onprem_llm_evals/gcp_usage.py`，紀錄中出現不在表中的區域時報錯。累計時數與估算費用：

```bash
uv run python -m onprem_llm_evals.gcp_usage
```
