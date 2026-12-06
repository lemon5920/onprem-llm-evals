# 引擎效能的結果

以 [`sweep`](../benchmark.md) 與 `scripts/bench-cuda.sh` 量的 TTFT、decode 速度與吞吐量，依日期排序。M1 Pro 上的比較節錄在[比較兩次掃描](../benchmark.md#比較兩次掃描)。表中的 sweep id 以 `uv run runs compare <sweep_id_a> <sweep_id_b>` 並列；bench 紀錄在 `.server/gcp-bench/`（不納入版控）。

## 2026-11-29 的結果

`workloads/explain-128.toml` 的預設掃描，每格是三次重複的中位數。VM 在 us-central1-c（Iowa）；「Mac 經通道」一列從台灣的 M1 Pro 經 SSH 通道量測，TTFT 含跨太平洋的網路往返。六次掃描都沒有失敗的請求，每個請求都輸出 128 個 token，`finish_reason` 都是 `length`。

| 引擎 | 權重 | 量測位置 | sweep | TTFT p50 併發 1 / 8（ms） | decode p50 併發 1 / 8（tok/s） | 吞吐量 併發 1 / 8（tok/s） |
| --- | --- | --- | --- | --- | --- | --- |
| vLLM 0.33.0 | bf16 | VM 內 | `4f1f7d` | 81.9 / 371.6 | 17.7 / 17.1 | 17.6 / 130.7 |
| vLLM 0.33.0 | bf16 | Mac 經通道（VM 在 us-central1） | `7b4b7a` | 339.5 / 513.5 | 17.7 / 17.0 | 17.0 / 128.1 |
| vLLM 0.33.0 | AWQ 4-bit | VM 內 | `c9c348` | 56.5 / 359.8 | 53.0 / 51.2 | 52.2 / 360.0 |
| SGLang `870375452` | bf16 | VM 內 | `9759bd` | 92.1 / 363.7 | 17.8 / 17.1 | 17.7 / 131.4 |
| SGLang `870375452` | bf16 | Mac 經通道（VM 在 us-central1） | `32b15f` | 422.4 / 549.4 | 18.1 / 17.1 | 17.1 / 128.1 |
| SGLang `870375452` | AWQ 4-bit | VM 內 | `601146` | 60.2 / 355.4 | 53.5 / 51.1 | 52.6 / 357.2 |

同一種權重下兩個引擎的 decode 與吞吐量差距在 1% 以內；AWQ 的 decode 約為 bf16 的 3 倍。Mac（M1 Pro，MLX 4-bit）與 G2 的權重格式不同（MLX 4-bit group 64 對 AWQ 4-bit group 128），比較時要一併說明。在 VM 內量測時，`MEM%` 與 `SWAP_MB` 記為 `unknown`：client 的可用記憶體與 swap 目前只在 macOS 上量。

## 2026-12-05 的結果：14B AWQ

以 `scripts/bench-cuda.sh` 在 G2（L4）上量 `Qwen/Qwen2.5-14B-Instruct-AWQ`（AWQ 4-bit，group size 128），條件與 2026-11-29 相同：兩個引擎都只指定長度上限 8192，其餘用預設值（vLLM `--gpu-memory-utilization` 0.92；SGLang 自己選的 `mem_fraction_static` 0.684），`workloads/explain-128.toml` 的預設掃描，在 VM 內量測。每個引擎另以同一台主機量一次 7B AWQ 當對照。四次掃描各 12 次執行，都沒有失敗的請求。VM 上的程式是 `8f87043`。

| 引擎 | 模型 | sweep | VM 的 zone |
| --- | --- | --- | --- |
| vLLM 0.33.0 | 14B AWQ | `20261205T194916672Z-83ee37` | us-east4-a |
| vLLM 0.33.0 | 7B AWQ（對照） | `20261205T195609848Z-0300c1` | us-east4-a |
| SGLang `870375452` | 14B AWQ | `20261205T210447332Z-213691` | northamerica-northeast2-a |
| SGLang `870375452` | 7B AWQ（對照） | `20261205T211154703Z-4d17b2` | northamerica-northeast2-a |

兩個引擎不在同一台主機、也不在同一個 zone 量測：量完 vLLM 之後停機，us-east4-a 的 L4 缺貨，`start.sh` 把 VM 搬到 northamerica-northeast2-a（第 14 個嘗試的 zone，經過見 [GCP 操作的實測](gcp-operations.md)）。

**14B AWQ，兩個引擎**（`runs compare 83ee37 213691`，每格是三次重複的中位數，括號內是最小到最大）：

| 併發 | vLLM TTFT p50（ms） | SGLang TTFT p50（ms） | vLLM TTFT p95（ms） | SGLang TTFT p95（ms） | vLLM decode p50（tok/s） | SGLang decode p50（tok/s） | vLLM 吞吐量（tok/s） | SGLang 吞吐量（tok/s） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 106.9（106.0–108.0） | 111.9（102.1–115.3） | 111.9 | 116.3 | 28.3 | 28.6 | 27.9 | 28.1 |
| 2 | 145.9（144.8–146.3） | 195.7（193.6–197.5） | 223.4 | 205.5 | 27.7 | 28.1 | 54.2 | 54.3 |
| 4 | 382.3（381.0–385.2） | 347.7（345.8–349.6） | 394.6 | 380.3 | 27.8 | 27.7 | 103.3 | 103.8 |
| 8 | 709.8（692.7–719.9） | 670.3（664.4–671.7） | 726.9 | 771.3 | 27.2 | 27.0 | 190.2 | 188.9 |

- decode 與吞吐量：兩個引擎的差約 1%（SGLang／vLLM 0.99 到 1.01）；從 run record 的中位數算，最大的一格是併發 2 的 decode，SGLang 多 1.2%。
- TTFT p50：SGLang／vLLM 在併發 1、2、4、8 分別是 1.05、1.34、0.91、0.94。併發 2 時 SGLang 慢 34%，同一台主機上的 7B AWQ 也一樣（103.2 對 73.4 ms），2026-11-29 同一台 VM 上的 7B AWQ 也是（100.0 對 70.9 ms），所以這項差距隨引擎而非隨主機出現。

**與 2026-11-29 的 7B 並列**（併發 1 / 8，每格是三次重複的中位數）：

| 模型 | 參數量 | 量化格式 | 引擎 | sweep | 日期與 zone | TTFT p50（ms） | decode p50（tok/s） | 吞吐量（tok/s） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 7B | bf16 | vLLM | `4f1f7d` | 11-29 us-central1-c | 81.9 / 371.6 | 17.7 / 17.1 | 17.6 / 130.7 |
| Qwen2.5-7B-Instruct-AWQ | 7B | AWQ 4-bit | vLLM | `c9c348` | 11-29 us-central1-c | 56.5 / 359.8 | 53.0 / 51.2 | 52.2 / 360.0 |
| Qwen2.5-7B-Instruct-AWQ | 7B | AWQ 4-bit | vLLM | `0300c1` | 12-05 us-east4-a | 54.8 / 372.0 | 52.8 / 51.2 | 52.0 / 358.0 |
| Qwen2.5-14B-Instruct-AWQ | 14B | AWQ 4-bit | vLLM | `83ee37` | 12-05 us-east4-a | 106.9 / 709.8 | 28.3 / 27.2 | 27.9 / 190.2 |
| Qwen2.5-7B-Instruct | 7B | bf16 | SGLang | `9759bd` | 11-29 us-central1-c | 92.1 / 363.7 | 17.8 / 17.1 | 17.7 / 131.4 |
| Qwen2.5-7B-Instruct-AWQ | 7B | AWQ 4-bit | SGLang | `601146` | 11-29 us-central1-c | 60.2 / 355.4 | 53.5 / 51.1 | 52.6 / 357.2 |
| Qwen2.5-7B-Instruct-AWQ | 7B | AWQ 4-bit | SGLang | `4d17b2` | 12-05 northamerica-northeast2-a | 61.4 / 366.0 | 53.1 / 50.8 | 52.2 / 353.5 |
| Qwen2.5-14B-Instruct-AWQ | 14B | AWQ 4-bit | SGLang | `213691` | 12-05 northamerica-northeast2-a | 111.9 / 670.3 | 28.6 / 27.0 | 28.1 / 188.9 |

- **今天的主機與 11-29 的主機**：7B AWQ 對照與 11-29 的比值（12-05／11-29，四個併發等級的範圍）：

  | 引擎 | TTFT p50 | TTFT p95 | decode p50 | 吞吐量 |
  | --- | --- | --- | --- | --- |
  | vLLM（`0300c1`／`c9c348`） | 0.97 到 1.03 | 1.00 到 1.03 | 1.00 | 0.99 到 1.00 |
  | SGLang（`4d17b2`／`601146`） | 0.97 到 1.03 | 1.02 到 1.04 | 0.99 | 0.99 |

  差距在 4% 以內，decode 與吞吐量約 1%（最大的一格是 SGLang 併發 8 的吞吐量，12-05 是 11-29 的 0.989，差 1.1%），所以今天的 14B 可以與 11-29 的 7B 並列，比較時以約 4% 為主機造成的差距。兩台今天的主機都與 11-29 同一台主機相差 4% 以內，這只間接說明它們彼此相近。
- **14B AWQ 對 7B AWQ**（同一引擎、同一台主機）：decode 與吞吐量是 7B 的 0.53 到 0.54 倍，TTFT p50 是 1.8 到 2.0 倍，兩個引擎相同。
- **14B AWQ 對 7B bf16**（同一引擎，主機與日期不同）：decode 是 7B bf16 的 1.58 到 1.62 倍，吞吐量 1.44 到 1.59 倍（併發越高倍數越小），TTFT p50 1.08 到 1.91 倍。14B AWQ 的權重（9.38 GiB）比 7B bf16（14.29 GiB）小，decode 也比較快；它同時差了模型大小與量化格式。

**記憶體與 KV 快取**（權重、KV 快取與載入時間來自 server 自己的記錄，即 `bench.txt` 的 `load` 行；12-05 的 KV 快取 token 數也記在 run record 的 `environment.server.kv_cache`，兩者相同；就緒時間是 `bench.txt` 的 `ready_seconds`，從腳本開始到 `/v1/models` 回應，權重已在快取中，不含下載；GPU 用量是暖機請求之後 `nvidia-smi` 的整張卡）：

| 日期 | 引擎 | 模型 | 權重 | KV 快取 | 載入權重 | 其他啟動時間 | 就緒 | 暖機後 GPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11-29 | vLLM | 7B bf16 | 14.29 GiB | 91,056 token（4.86 GiB） | 55.5 秒 | | | |
| 11-29 | vLLM | 7B AWQ | 5.29 GiB | 248,560 token（13.27 GiB） | 36.8 秒 | | | |
| 12-05 | vLLM | 7B AWQ | 5.29 GiB | 258,016 token（13.78 GiB） | 36.2 秒 | engine 初始化 21.9 秒 | 105 秒 | 20,554 MiB |
| 12-05 | vLLM | 14B AWQ | 9.38 GiB | 47,120 token（8.63 GiB） | 63.7 秒 | engine 初始化 73.8 秒，其中編譯 32.0 秒 | 190 秒 | 19,668 MiB |
| 11-29 | SGLang | 7B bf16 | 14.30 GB | 11,305 token | 4.6 秒 | prefill CUDA graph 60.9 秒 | | |
| 11-29 | SGLang | 7B AWQ | 5.38 GB | 178,217 token | 12.2 秒 | prefill CUDA graph 358.0 秒 | | |
| 12-05 | SGLang | 14B AWQ | 9.43 GB | 29,878 token（K、V 各 2.74 GB） | 68.8 秒 | prefill CUDA graph 398.6 秒 | 521 秒 | 17,497 MiB |
| 12-05 | SGLang | 7B AWQ | 5.38 GB | 178,217 token（K、V 各 4.76 GB） | 32.4 秒 | prefill CUDA graph 44.3 秒 | 120 秒 | 17,365 MiB |

- 單位照引擎的記錄：vLLM 印 GiB，SGLang 印 GB。
- 14B 每個 token 的 KV 快取是 7B 的 3.4 倍（48 層、8 個 KV head，對 28 層、4 個 KV head），權重又多約 4 GiB（vLLM 的 `bench.txt`：權重與非 Torch 記憶體 9.58 對 5.53 GiB），peak activation 也多約 1.1 GiB（2.06 對 0.96 GiB），可給 KV 快取的記憶體因此是 8.63 對 13.78 GiB，所以同樣的記憶體份額下 KV 快取容量約是 7B 的五分之一（vLLM）到六分之一（SGLang）。SGLang 的份額（0.684）比 vLLM（0.92）小，KV 快取也較少。
- 暖機後的 GPU 用量主要由份額決定（vLLM 約 19,700 到 20,600 MiB，SGLang 約 17,400 MiB），不能用來比較模型大小。
- 12-05 vLLM 7B AWQ 的 KV 快取比 11-29 多 9,456 token：vLLM 在啟動時量到的 peak activation 是 0.96 GiB，11-29 是 1.47 GiB，可給 KV 快取的記憶體因此多 0.51 GiB。原因沒有查。
- SGLang 的 prefill CUDA graph 擷取時間差很多：當天第一次以 AWQ 啟動時是 358.0 與 398.6 秒，同一台 VM 上第二次（12-05 的 7B AWQ，在 14B 之後）只要 44.3 秒。推測是第一次編譯的 kernel 留在快取中，沒有查證。這只影響就緒時間，不影響量測。
- 每次停止 server 之後 GPU 用量都回到 0 MiB（`gpu_memory_after_stop`）。

**失敗的嘗試**（紀錄在 `.server/gcp-bench/`）：

| 開始（UTC） | 引擎與模型 | 結果 | 原因 |
| --- | --- | --- | --- |
| 19:54:17、19:58:51 | SGLang 14B AWQ、7B AWQ | 立刻結束（結束碼 1） | 這台 VM 的磁碟在 2026-12-03（UTC；`usage.tsv` 記 16:40:08 刪除 us-central1-b、18:19:31 在 us-central1-c 建立）重建後沒有安裝 SGLang：`.engines/sglang-cuda/bin/python not found` |
| 20:47:52、20:50:04 | SGLang 14B AWQ、7B AWQ | 約 2 分鐘與 1 分 17 秒後結束（結束碼 137） | 載入 AWQ 權重時以 JIT 編譯 `sgl_kernel_jit_awq_marlin_repack`，`ninja` 連結時 `c++: not found` |

- 第一組之後在 northamerica-northeast2-a 安裝 SGLang：VM 上有 `gcc` 12.3.0 與 `/usr/bin/g++-12`，沒有 `g++` 也沒有 `c++`，`apt-get install g++-12` 回報已是最新版，`install-sglang-cuda.sh` 的 `nvcc` 檢查因 `g++: not found` 失敗；手動把 `g++` 連到 `g++-12` 後安裝成功（98 秒），但伺服器啟動時仍因沒有 `c++` 失敗（第二組）；再把 `c++` 連到 `g++` 後兩組都量測成功。現在由 `install-cxx.sh` 建立這兩個連結，`install-sglang-cuda.sh` 與 `bench-cuda.sh` 在開始前以 `check-cxx.sh` 檢查（見[在 VM 上安裝與啟動引擎](../gcp.md#在-vm-上安裝與啟動引擎)）。
- 11-29 沒有遇到：當時在 VM 上安裝的是 `g++` 套件（帶進 `g++-11`、`/usr/bin/g++` 與 `c++`，並把 `gcc` 換成 11.4），之後才另裝 `g++-12`；README 當時寫的 `apt-get install g++-<主版本>` 沒有在全新的映像檔上執行過。
- 這幾次失敗時 `bench.txt` 的 `outcome` 只寫 `see serve.log`：當時 `bench-cuda.sh` 只認得兩種記憶體不足。現在會寫出這兩種原因。

**VM 使用時間與費用**（`.gcp/usage.tsv`，`gcp_usage` 的價格）：

| 開機（UTC） | 停機（UTC） | zone | 分鐘 | 機器費用 |
| --- | --- | --- | --- | --- |
| 19:44:07 | 20:01:47 | us-east4-a | 17.7 | US$0.25 |
| 20:40:41 | 20:44:19 | northamerica-northeast2-a | 3.6 | US$0.06 |
| 20:45:08 | 20:53:34 | northamerica-northeast2-a | 8.4 | US$0.13 |
| 20:54:19 | 21:17:04 | northamerica-northeast2-a | 22.8 | US$0.36 |
| 合計 | | | 52.5 | US$0.80 |

- 機器價格：us-east4 每小時 US$0.850829188，northamerica-northeast2 US$0.939925708。
- 磁碟：19:44:07 到 21:17:04 之間存在的開機磁碟（us-central1-c 的舊磁碟到 19:45:00 刪除、us-east4-a 的到 20:41:41 刪除、northamerica-northeast2-a 的從 20:40:41 起）合計約 US$0.02，用 us-central1 的磁碟價格（另兩個區域的沒有查）。快照不計。northamerica-northeast2-a 的磁碟在停機後仍每天約 US$0.33，直到刪除。
- 合計約 US$0.82，預算上限 US$6。開機前 `start.sh` 從 18:28:41 起等 L4 有貨，這段時間沒有 VM 在執行，不計機器費用。

**限制**：

- 兩個引擎在不同的主機與 zone 量測。各自的 7B AWQ 對照與 11-29 相差 4% 以內，可說明主機差異的大小，但「兩個引擎在 14B 上的差距」仍混有主機的差異。
- 與 7B 並列時同時差了模型大小；與 7B bf16 並列時還差了量化格式。
- 每種組合只有一次掃描（內含 3 次重複）。
- workload 很小：最多 8 個併發，每個請求約 300 個 token（輸入 146 到 167 個：四次掃描的 run record 中，每次掃描最短的請求是 146 到 148 個、最長的都是 167 個；輸出 128 個），最多約 2,400 個 token 在 KV 快取中，遠低於兩個引擎的容量（最少 29,878），所以 KV 快取容量的差異在這個 workload 上不影響速度。長 context 或高併發時的行為沒有量。
- SGLang 的版本字串在 12-05 的 manifest 是 `1.0.1.dev549+g870375452`，11-29 是 `0.5.24.dev2349+g870375452`，commit 相同。SGLang 的版本由 `scripts/release/get_version_tag.py` 決定：取所有分支上版本最高的 tag，從它與 `HEAD` 的 merge-base 算距離。上游在 2026-12-01 於 release 分支打了 `v1.0.0`，它與 `870375452` 的 merge-base 距離是 549（GitHub 的 compare API：`v1.0.0...870375452` 的 `ahead_by` 是 549）；11-29 時最高的是 `v0.5.23`，距離 2349。2026-12-03（UTC）重建 VM 後重新 clone，取到了新的 tag。manifest 的 `packages` 除了 `sglang` 本身的版本字串之外都相同（`sglang-kernel` 0.4.11、`torch` 2.14.1、`flashinfer-python`、`flashinfer-cubin` 0.7.4、`flashinfer-jit-cache` 0.7.4+cu130、`transformers` 5.19.0）。
- 12-05 的 run record 比 11-29 多記了 `kv_cache` 與模型的 `generation_config`，兩次的 `runs compare` 的差異只有這些新欄位、client 的 commit、記憶體容量少 8 KiB 與 SGLang 的版本字串。
- `workloads/explain-128.toml` 的註解寫「149-166 prompt tokens」，與上面 run record 的 146 到 167 不同。註解沒有改：`sweep` 以整個檔案的位元組算 workload 的 SHA-256 並寫進 run record，改註解會讓之後的掃描與這幾次的 workload 雜湊不同。
- prefix cache：workload 在每個請求前加一段隨機標籤，題目文字不會命中，但每個請求開頭固定的 chat template 會。vLLM 的 `serve.log` 印出的命中率是 8.9% 到 10.3%；SGLang 的 `serve.log` 中，只有一個請求的 prefill 批次有 24 到 28 個 token 來自快取（第一個請求是 0，多個請求的批次是它們的合計）。所以 TTFT 量的是扣掉這段開頭之後的 prefill。
