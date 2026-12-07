# 生成評測的結果

[生成評測](../generation-eval.md)與 LLM judge 的量測結果，依日期排序。硬體、模型、commit 與 server 設定寫在各節開頭。表中的 run id 是 `runs/<run_id>/` 的目錄名稱（`runs/` 不納入版控）；以 `uv run rag eval-generation-report <run_id>` 與 `eval-judge-report` 可從紀錄重算。

## 2026-12-02 在 Mac 上的生成評測

在 Apple M1 Pro（32 GB 記憶體）上，三個模型伺服器與 Qdrant 同時執行，以預設 pipeline 跑完整個題庫（150 題）。耗時的執行是 `20261202T111919459Z-b2abc2`（`--no-rerank-cache`）。答案與檢查的數字不受記憶體狀況影響：較早一次在不同的記憶體狀況下執行，150 個回答逐字相同（見下面的確定性）。

確定性檢查（通過數／適用題數）：

| 語料 | 語言 | 題數 | `answered` | `abstained` | `citations_in_range` | `cites_direct_gold` | `chinese` | `no_simplified` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lodash | en | 35 | 35 | 2 | 35 | 19 | - | - |
| lodash | zh-TW | 10 | 10 | 0 | 10 | 6 | 10 | 8 |
| react | en | 35 | 35 | 1 | 35 | 30 | - | - |
| react | zh-TW | 10 | 10 | 0 | 10 | 5 | 10 | 8 |
| react-hook-form | en | 35 | 35 | 5 | 35 | 26 | - | - |
| react-hook-form | zh-TW | 10 | 10 | 0 | 10 | 7 | 10 | 7 |
| kubernetes | en | 15 | 15 | 2 | 15 | 11 | - | - |
| 全部 | | 150 | 150 | 10 | 150 | 104 | 30 | 23 |

交給模型的 5 個段落是否含有 `direct` 答案，以及回答的情況：

| 語料 | 題數 | 命中 | 命中但放棄 | 命中且引用答案段落 | 未命中 | 未命中而放棄 | 未命中仍回答 | 命中（全部段落） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lodash | 45 | 42 | 1 | 25 | 3 | 1 | 2 | 42 |
| react | 45 | 40 | 0 | 35 | 5 | 1 | 4 | 42 |
| react-hook-form | 45 | 36 | 2 | 33 | 9 | 3 | 6 | 39 |
| kubernetes | 15 | 13 | 0 | 11 | 2 | 2 | 0 | 13 |
| 全部 | 150 | 131 | 3 | 104 | 19 | 7 | 12 | 136 |

各列的意思與限制：

- 沒有回答因 `max_tokens` 被截斷（150 題都是 `stop`，輸出最多 417 個 token）。
- 命中卻放棄的 3 題：`lodash-013`、`react-hook-form-009`、`react-hook-form-026`。其中 `react-hook-form-009` 先正確回答再接上放棄的句子；`kubernetes-008`（未命中）在放棄的句子前列出引用編號。`abstained` 只看是否含有那句話，所以這兩題都算放棄。
- 7 題繁體中文題用了簡體字：`lodash-006-zh`、`lodash-030-zh`、`react-006-zh`、`react-011-zh`、`react-hook-form-010-zh`、`react-hook-form-015-zh`、`react-hook-form-022-zh`。多半是一句中途轉成簡體，或把「資料來源」寫成簡體。字表只看字形，以繁體字寫的大陸用語（數據、組件、用戶、字段）沒有算進去，所以 23/30 是上限，不是「用台灣的繁體中文回答」的題數。
- `cites_direct_gold` 不是正確性：沒有引用的回答（`lodash-015`、`lodash-020`）與引用了相鄰段落的正確回答都不通過。回答是否正確見下面的[2026-12-02 在 VM 上評選 judge 與歸因](#2026-12-02-在-vm-上評選-judge-與歸因)（VM 上的生成執行）。

階段耗時（每題平均；佔比是各列總和除以總時間總和）：

| 階段 | 這次的平均 ms | 這次的佔比 | 較早一次的佔比 |
| --- | --- | --- | --- |
| embedding | 5699 | 20.1% | 3.4% |
| Qdrant 搜尋 | 227 | 0.8% | 0.7% |
| BM25 | 17 | 0.1% | 0.1% |
| 重排序（50 對） | 7149 | 25.2% | 33.6% |
| prefill | 12514 | 44.2% | 42.6% |
| decode | 2676 | 9.4% | 19.3% |
| 其餘 | 46 | 0.2% | 0.3% |
| 總計 | 28327 | 100% | 100% |

這張表要小心讀；沒有記憶體壓力的耗時見下面的[2026-12-02 在 VM 上的生成評測](#2026-12-02-在-vm-上的生成評測)，那是新的參考執行。兩次執行的程式、題目與回答都相同，每題的總時間卻差一倍：這次平均 28.3 秒，較早一次（`20261202T053748357Z-86c0f6`）14.7 秒。兩次都在記憶體不足下執行：三個模型伺服器約佔 14 GB，執行後量到 Docker Desktop 的 VM（Qdrant 在其中）約 17 GB。swap 總量約 15 GB。較早一次的 swap 從 11.2 GB 增加到 15.5 GB；這次在 10.2 到 14.3 GB 之間，開始與結束都約 14 GB，沒有再增加，但可用記憶體在 5% 與 80% 之間來回。decode 兩次差不多（2.7 與 2.8 秒）。變慢的是每個階段的開頭：embedding 從 0.5 秒變成 5.7 秒，prefill 從 6.3 秒變成 12.5 秒。推論是每個伺服器的權重在其他伺服器執行時被換出，下次使用時要先換入，這沒有量測證實。所以這些毫秒數不是各階段在這台機器上的延遲，連佔比也隨記憶體狀況改變（embedding 3.4% 對 20.1%）。可以確定的只有：生成（prefill + decode）與重排序加起來佔每題時間的大部分，兩次都超過 75%；檢索本身（Qdrant、BM25、合併）不到 1%。

確定性（temperature 0，三次執行，程式、題庫、索引與模型都相同；每次的前 5 個段落與分數完全相同，也與票 7 的檢索執行 `20261202T003802081Z-9f007e` 相同）：

| 比較 | 逐字相同的回答 | `runs diff` |
| --- | --- | --- |
| `20261202T053748357Z-86c0f6` 對 `20261202T111919459Z-b2abc2`（兩次之間重新啟動了伺服器） | 150/150 | 較早一次的紀錄還沒有 `rerank_cache` 欄位 |
| `20261202T111919459Z-b2abc2` 對 `20261202T123049110Z-378ff4`（同一組伺服器，第二次使用重排序快取） | 122/150 | 只有 `workload.retrieval.rerank_cache`：`off` → `on` |

第二次的 28 題不同，送出的 prompt 卻逐字相同（段落、分數與 prompt token 數都一樣）。LLM server（vLLM-Metal）預設開啟 prefix caching：第二次執行時每題的 prompt 已在快取中，prefill 平均從 12.5 秒降到 0.67 秒，server 記錄的 prefix cache 命中率累計 53%。推論是從快取讀出的 KV 與重新計算的在數值上略有不同，使 greedy decoding 在某個 token 選了另一個字；這沒有以關閉 prefix caching 的 server 驗證。不同多半是用字或句子長短，只有 3 題的檢查結果改變（`lodash-004` 的 `cites_direct_gold`、`react-003-zh` 的 `cites_direct_gold`、`lodash-016-zh` 的 `no_simplified`）。所以同一個 server 上重跑同一份題庫，回答不保證逐字相同；要比較兩次執行的回答，兩次都應在剛啟動的 LLM server 上執行。第二次執行的階段耗時不能代表重排序（全部來自快取）或 prefill（全部命中 prefix cache）。

## 2026-12-02 在 VM 上的生成評測

以預設 pipeline 在 VM 上回答整個題庫（`rag eval-generation --model Qwen/Qwen2.5-7B-Instruct --no-rerank-cache`，client 也在 VM 上）。這是生成評測新的參考執行：`20261202T143425134Z-9196c6`，LLM 是 bf16 的 `Qwen/Qwen2.5-7B-Instruct`（vLLM 0.33.0），其餘設定與 Mac 相同。執行期間 GPU 記憶體最多用到 20,967 MiB（共 23,034 MiB），GPU 使用率平均 94%；主機沒有 swap，`vmstat` 每 30 秒一次、182 次取樣中 swap 進出都是 0，可用記憶體約 22 GB。

階段耗時（每題，150 題）：

| 階段 | 平均 ms | 中位數 ms | p90 ms | 佔比 |
| --- | --- | --- | --- | --- |
| embedding | 17.7 | 17.0 | 19.0 | 0.3% |
| Qdrant 搜尋 | 64.8 | 59.0 | 73.2 | 0.9% |
| BM25 | 9.9 | 2.3 | 26.1 | 0.1% |
| 重排序（50 對） | 363.8 | 324.9 | 483.4 | 5.3% |
| prefill | 355.5 | 344.9 | 444.9 | 5.1% |
| decode | 6,048.9 | 4,486.4 | 11,362.9 | 87.4% |
| 其餘 | 59.2 | - | - | 0.9% |
| 總計 | 6,919.6 | 5,308.9 | 12,369.1 | 100% |

沒有記憶體壓力時，每題的時間幾乎都在 decode：bf16 的 7B 模型在 L4 上每秒約 17 個 token，平均每題輸出 108 個 token。檢索（embedding、Qdrant、BM25）合計不到 100 ms，重排序與 prefill 各約 0.35 秒。Mac 上的耗時表（見[「生成評測」的量測結果](#2026-12-02-在-mac-上的生成評測)）受記憶體不足影響，不能與這張表比較毫秒數。

確定性檢查與檢索命中，VM 的五次執行與 Mac 的執行並列（Mac 與 VM 的權重不同：MLX 4-bit 對 bf16，所以只比較總數，不逐題比較回答）：

| 執行 | `answered` | 停在 `max_tokens` | `abstained` | `citations_in_range` | `cites_direct_gold` | `chinese` | `no_simplified` | 5 個段落含 `direct` 答案 | 命中但放棄 | 未命中仍回答 | 平均輸出 token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mac（MLX 4-bit） (`b2abc2`) | 150/150 | 0 | 10 | 150 | 104 | 30/30 | 23/30 | 131 | 3 | 12 | 88.4 |
| VM 參考執行 (`9196c6`) | 149/150 | 1 | 6 | 150 | 105 | 30/30 | 21/30 | 132 | 3 | 15 | 108.5 |
| VM 同一個 server 第二次 (`e912e5`) | 149/150 | 1 | 6 | 150 | 105 | 30/30 | 21/30 | 132 | 3 | 15 | 108.4 |
| VM 關閉 prefix caching 第一次 (`912050`) | 149/150 | 1 | 6 | 150 | 104 | 30/30 | 21/30 | 132 | 3 | 15 | 107.2 |
| VM 關閉 prefix caching 第二次 (`c1e05f`) | 149/150 | 1 | 6 | 150 | 104 | 30/30 | 21/30 | 132 | 3 | 15 | 107.2 |
| VM 重新啟動的預設 server (`d4c47d`) | 149/150 | 1 | 6 | 150 | 107 | 30/30 | 21/30 | 132 | 3 | 15 | 111.2 |

- 5 個段落與 Mac 的執行在 144 題順序相同、147 題內容相同；命中情況只有 `react-007` 不同（Mac 沒命中，VM 命中）。
- 每次執行都有 1 題停在 512 個 token（`react-033`）；Mac 沒有。VM 的回答平均較長（約 108 對 88 個 token），放棄回答較少（6 對 10）。
- 繁體中文題用了簡體字的題數 VM 是 9 題，Mac 7 題；命中卻放棄的都是 3 題。

確定性（temperature 0，同一份程式、題庫、索引與模型；每一對的 5 個段落與 prompt token 數都相同）：

| 比較 | 逐字相同的回答 |
| --- | --- |
| 關閉 prefix caching，同一個 server 的兩次執行 | 150/150 |
| 開啟 prefix caching（預設），同一個 server 的兩次執行 | 135/150 |
| 開啟 prefix caching，兩個分別啟動的 server（參考執行對重新啟動的 server） | 110/150 |
| 關閉對開啟 prefix caching | 73 到 80/150 |

關閉 prefix caching 時兩次執行逐字相同；開啟時同一個 server 上的兩次執行就有 15 題不同，而每一對送出的 prompt 都相同。所以在這套環境中，回答在兩次執行之間不同的原因是 prefix caching：命中快取的 KV 區塊與重新計算的結果在數值上略有不同（推論，沒有讀 vLLM 的實作確認）。開啟時 server 記錄的 prefix cache 命中率累計約 7%，因為 KV 快取只有 11,312 到 20,928 個 token，裝不下上一次執行的 150 個 prompt，命中的主要是相同的 system message。所以要逐題比較兩次執行的回答時，LLM server 要以 `rag-stack-cuda.sh up chat -- --disable-prefix-caching` 啟動。兩個預設 server 的 KV 快取大小不同（第一次在 GPU 上只有 LLM 時啟動是 11,312 個 token，其他兩個伺服器已載入後重新啟動是 20,928 個 token，份額都是 0.75），這沒有解釋；不同大小的快取淘汰的區塊不同，可能是兩個預設 server 之間只有 110 題相同的原因之一。關閉 prefix caching 時，VM 重新開機後另外啟動的 server 執行（`20261202T162432361Z-acede8`）與上表兩次關閉 prefix caching 的執行 150/150 逐字相同。

## 2026-12-02 在 VM 上評選 judge 與歸因

判斷的對象是 `20261202T162432361Z-acede8`（關閉 prefix caching 的生成執行，150 個回答，其中 6 個只有放棄句子，由程式判斷，judge 實際被問 182 對）。每個候選以 `scripts/serve-vllm-cuda.sh --max-model-len 4096 -- --gpu-memory-utilization 0.92 --disable-prefix-caching` 單獨啟動（GPU 上沒有其他伺服器），以 `eval-judge --control questions/judge-control.jsonl` 判斷兩次。

| 候選 | 權重佔 GPU | KV 快取 | 第一次啟動（下載與載入） | 每次判斷 | `malformed` | 兩次的判斷 |
| --- | --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen2.5-7B-Instruct`（bf16） | 14.29 GiB | 81,456 token | 185 秒（權重已在磁碟上） | 2.35 秒 | 0/182（對照組 2/40） | 182/182 相同 |
| `Qwen/Qwen2.5-32B-Instruct-AWQ` | 18.14 GiB | 無法配置 | 約 315 秒後失敗 | - | - | - |
| `Qwen/Qwen2.5-14B-Instruct-AWQ` | 9.38 GiB | 47,120 token | 190 秒 | 1.57 秒 | 0/182 | 182/182 相同 |
| `ibm-granite/granite-3.3-8b-instruct`（bf16） | 15.27 GiB | 26,480 token | 約 205 秒 | 2.90 秒 | 0/182 | 182/182 相同 |

32B 的權重載入後，在 `--gpu-memory-utilization 0.92` 下沒有剩餘的記憶體給 KV 快取，server 啟動失敗（`No available memory for the cache blocks`），所以改用 14B。granite 第一次啟動時 VM 的磁碟（100 GB）已滿，下載失敗；從 Hugging Face 快取刪掉無法使用的 32B 權重（19 GB）後再啟動，表中是第二次的時間（從工作開始到 server 就緒，由時間戳推得）。每個 server 的 GPU 記憶體最多約 19.8 到 20.8 GB，主要由 `--gpu-memory-utilization` 決定，不能用來比較模型大小；權重的大小見上表。兩次判斷的原始回覆也逐字相同，回答結果 150/150 相同。

以標註集評分（182 對；「永遠 STATED」是永遠回答 `STATED` 的基準）：

| 量測 | 7B | 14B AWQ | granite 8B | 永遠 STATED |
| --- | --- | --- | --- | --- |
| 三種判斷的一致率 | 0.841 | 0.907 | 0.890 | 0.923 |
| 三種判斷的 kappa | 0.329 | 0.420 | 0.316 | 0 |
| 說出與否（二元）的一致率 | 0.863 | 0.940 | 0.929 | 0.923 |
| 說出與否的 kappa | 0.404 | 0.612 | 0.542 | 0 |
| `not_stated`（二元）precision | 11/33 | 10/17 | 9/17 | - |
| `not_stated`（二元）recall | 11/14 | 10/14 | 9/14 | 0/14 |
| `contradicted` recall | 5/10 | 1/10 | 0/10 | 0/10 |
| 回答結果的一致率（144 題） | 0.861 | 0.938 | 0.917 | 0.910 |
| 回答結果的 kappa | 0.431 | 0.632 | 0.526 | 0 |
| `wrong` 的 precision | 10/27 | 9/14 | 8/15 | - |
| `wrong` 的 recall | 10/13 | 9/13 | 8/13 | 0/13 |
| 繁體中文題的一致率與 kappa（37 對） | 0.838、0.439 | 0.919、0.592 | 0.838、0.392 | - |
| 對照組判為 `STATED` 或 `CONTRADICTED` | 13/40 | 0/40 | 12/40 | 40/40 |

三種判斷的一致率三個候選都低於永遠回答 `STATED` 的基準，所以不能單獨看它。選用 `Qwen/Qwen2.5-14B-Instruct-AWQ`：它是唯一在二元判斷與回答結果上都高於基準的候選，kappa 最高，對照組沒有誤判，也最快。它的限制：幾乎不判 `CONTRADICTED`（標註為 `contradicted` 的 10 對中 6 對判為 `NOT_STATED`、3 對判為 `STATED`），所以 `wrong` 的兩種原因（`contradicted` 與 `incomplete`）不能以它區分，只有回答是否正確可用。繁體中文題以英文事實判斷，一致率與 kappa 不低於英文題（0.919 對 0.903，kappa 0.592 對 0.360），但只有 37 對。7B 與 granite 在對照組上有約三成判為說出或矛盾，表示它們會把不相關的回答判為說出了事實。

以 14B AWQ（`20261202T200838521Z-bd63f2`）判斷的結果與檢索的交叉表，與以標註決定的參考並列（「命中」是 5 個段落含有 `direct` 答案）：

| 語料 | 語言 | 題數 | 命中且正確 | 命中但錯 | 未命中且錯 | 未命中但正確 | 命中而放棄 | 未命中而放棄 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lodash | en | 35 | 28 | 2 | 0 | 1 | 3 | 1 |
| lodash | zh-TW | 10 | 9 | 0 | 0 | 1 | 0 | 0 |
| react | en | 35 | 30 | 4 | 0 | 1 | 0 | 0 |
| react | zh-TW | 10 | 6 | 1 | 2 | 1 | 0 | 0 |
| react-hook-form | en | 35 | 25 | 3 | 1 | 4 | 0 | 2 |
| react-hook-form | zh-TW | 10 | 8 | 0 | 0 | 2 | 0 | 0 |
| kubernetes | en | 15 | 12 | 1 | 0 | 2 | 0 | 0 |
| 全部（judge） | | 150 | 118 | 11 | 3 | 12 | 3 | 3 |
| 全部（標註） | | 150 | 120 | 9 | 4 | 11 | 3 | 3 |

- 沒有正確回答的題目，judge 判為 20 題、標註 19 題。檢索未命中的（未命中且錯或放棄）judge 6 題、標註 7 題；命中卻沒有正確回答的（生成的問題）judge 14 題、標註 12 題。兩種判斷都是生成的失敗多於檢索。
- judge 與標註把 141 題放在同一格。不同的 9 題：`lodash-003`、`react-015`、`react-hook-form-013` 標註為錯、judge 判為正確；`lodash-018`、`react-002`、`react-013`、`react-002-zh`、`react-hook-form-026` 標註為正確、judge 判為錯；`react-hook-form-017-zh`（未命中）標註為錯、judge 判為正確。
- 未命中但正確（標註）：`lodash-019`、`lodash-019-zh`、`react-004`、`react-021-zh`、`react-hook-form-001`、`react-hook-form-003`、`react-hook-form-007`、`react-hook-form-017`、`react-hook-form-001-zh`、`kubernetes-008`、`kubernetes-015`。其中 3 題的段落含有 `indirect` 答案，`react-004` 的段落與 `direct` 答案部分重疊（段落切在答案中間，不算命中），其餘的段落來自答案所在的文件但不含答案，或完全來自其他文件；這些回答是從相鄰的內容推得，還是來自模型本身的知識，沒有逐題確認。`lodash-019-zh` 的回答明說資料來源中沒有 `_.pull`，由 `_.remove` 的描述類推。
- 命中而放棄的 3 題是 `lodash-012`、`lodash-013`、`lodash-025`；沒有回答接上放棄的句子。停在 `max_tokens` 的 `react-033` 照原樣判斷，judge 與標註都判為正確。
- judge 對繁體中文回答寫的理由是簡體中文；判斷的格式不受影響。

## 2026-12-05 在 VM 上比較取樣預設值與 AWQ

**條件**：

- **硬體與位置**：2026-12-05（UTC 06:28 起，最後一次 G6 在 08:49 開始）在 GCP G2（`g2-standard-8`，一顆 NVIDIA L4）上，VM 在 `us-east4-c`。
- **引擎與程式**：vLLM 0.33.0，commit `485b0ba`（每筆紀錄的 `environment.client.git`，`dirty: false`），用戶端也在 VM 上。
- **評測設定**：`rag-paragraph` 索引（`20261203T183018671Z-11230e`），hybrid 加重排序，前 5 段，限定語料，150 題，temperature 0，`max_tokens` 512。
- **LLM server**：以 `rag-stack-cuda.sh` 啟動，`--max-model-len 8192 --gpu-memory-utilization 0.75 --disable-prefix-caching`。
- **judge**：`Qwen/Qwen2.5-14B-Instruct-AWQ`，單獨啟動（`--max-model-len 4096 --gpu-memory-utilization 0.92 --disable-prefix-caching`），不帶 `--control`（對照組只適用於它對應的那次生成執行，見[判斷答案是否正確](../generation-eval.md#判斷答案是否正確llm-judge)）。
- **次數**：每種設定只跑一次。

| 代號 | 設定 | 生成執行 | judge 執行 |
| --- | --- | --- | --- |
| G1 | `Qwen/Qwen2.5-7B-Instruct`（bf16，revision `a09a354`），請求不帶 `repetition_penalty` | `20261205T062834714Z-b52f0f` | `20261205T073429475Z-93df28` |
| G2 | 同 G1 的 server，`--repetition-penalty 1.0` | `20261205T064559543Z-e7d6f3` | `20261205T073918704Z-dc978b` |
| G3 | `Qwen/Qwen2.5-7B-Instruct-AWQ`（4-bit，group size 128，revision `b250375`），`CHAT_MODEL` 換掉 LLM，其他伺服器不變 | `20261205T070432493Z-1cf9b1` | `20261205T074404764Z-b41655` |
| G4 | 同 G1 的設定，整個 stack 重新啟動（LLM 最後啟動） | `20261205T075326202Z-0b1cad` | 無 |
| G5 | 同 G4 的 server 再跑一次 | `20261205T081051364Z-0ede9c` | 無 |
| G6 | 基準的 commit `6f0b059`，LLM 最後啟動，其他同 G1（`git.dirty` 是 true） | `20261205T084921497Z-ac8044` | 無 |

### 取樣預設值的實測

- **各 server 的 manifest**：三個 LLM server（G1/G2、G3、G4/G5）與 judge 的 manifest，`model.generation_config.server_defaults` 都是 `repetition_penalty 1.05, temperature 0.7, top_k 20, top_p 0.8`。
- **與啟動訊息一致**：vLLM 啟動時印出的 `Default vLLM sampling parameters have been overridden by ...` 是同一組值。
- **兩份 `generation_config.json`**：bf16 與 AWQ 只差 `transformers_version`（4.37.0 對 4.41.1）。
- **請求實際生效的值**：請求都送 `temperature`（0），所以 `temperature`、`top_k`、`top_p` 的預設值不起作用。沒送 `repetition_penalty` 的請求套用 1.05。
- **judge 也套用 1.05**：judge 的請求同樣沒有送 `repetition_penalty`。
- **不含 `de24922` 的程式產生的紀錄**（例如 2026-12-02 的基準與 G6）：生成與 judge 的 manifest 都沒有這個欄位，見[取樣參數的預設值](../runs.md#取樣參數的預設值)的舊紀錄讀法。

### 1.05 對 1.0，bf16 對 AWQ

| | G1 bf16（預設 1.05） | G2 bf16，1.0 | G3 AWQ（預設 1.05） |
| --- | --- | --- | --- |
| judge：`correct`／`wrong`／`abstained` | 130／14／6 | 124／19／7 | 127／21／2 |
| `wrong` 中與事實矛盾／沒說出事實 | 2／12 | 0／19 | 4／17 |
| 命中且正確／命中但錯／未命中且錯／未命中但正確 | 118／11／3／12 | 115／14／5／9 | 120／11／10／7 |
| 命中而放棄／未命中而放棄 | 3／3 | 3／4 | 1／1 |
| `answered`／停在 `max_tokens` | 149／1 | 150／0 | 150／0 |
| `abstained`（確定性檢查） | 6 | 7 | 3 |
| `cites_direct_gold` | 104 | 104 | 105 |
| 繁體中文題 `no_simplified` | 22/30 | 22/30 | 17/30 |
| 平均輸出 token | 107 | 99 | 118 |
| 每個 token 的 decode 毫秒（中位數） | 56.2 | 56.0 | 19.0 |
| 每題 decode 毫秒（平均／中位數） | 5,959／4,433 | 5,503／4,152 | 2,222／1,789 |
| 每題總時間毫秒（平均） | 6,883 | 6,426 | 3,158 |

**怎麼讀這張表**：

- 「命中」是 5 個段落含有 `direct` 答案。三次執行的 5 個段落與 prompt token 數 150 題都相同（`eval-generation-compare`），所以命中都是 132 題，差別只在生成。
- 交叉表與 `wrong` 的兩種原因來自 `eval-judge-report`。這個 judge 幾乎不判 `CONTRADICTED`，所以兩種原因不能以它區分（見[2026-12-02 的評選](#2026-12-02-在-vm-上評選-judge-與歸因)）。

**逐題比較**（`eval-generation-compare`，給了兩邊的 judge 執行）：

- **G1 對 G2**：
  - 逐字相同 28/150。
  - judge 結果改變 6 題：`correct` → `wrong` 5 題（`lodash-010`、`lodash-017`、`lodash-019-zh`、`react-035`、`kubernetes-015`），`correct` → `abstained` 1 題（`kubernetes-008`）。沒有一題反方向改變。
- **G1 對 G3**：
  - 逐字相同 2/150。
  - judge 結果改變 14 題，其中由對變錯 7 題、由錯或放棄變對 4 題：
    - `correct` → `wrong` 7 題（`lodash-019`、`lodash-033`、`react-035`、`react-021-zh`、`react-hook-form-007`、`react-hook-form-017-zh`、`kubernetes-015`）；
    - `abstained` → `wrong` 3 題（`lodash-025`、`react-hook-form-004`、`react-hook-form-035`）；
    - `wrong` → `correct` 3 題（`lodash-018`、`react-013`、`react-032`）；
    - `abstained` → `correct` 1 題（`lodash-012`）。

**各階段耗時**（每題平均毫秒，`eval-generation-report`）：

| 階段 | G1 | G2 | G3 |
| --- | --- | --- | --- |
| 檢索（embedding、Qdrant、BM25、融合） | 94.8 | 93.6 | 93.4 |
| 重排序（50 對） | 375.1 | 375.6 | 373.0 |
| prefill | 394.9 | 394.8 | 447.6 |
| decode | 5,959.1 | 5,503.3 | 2,222.2 |
| 其餘 | 58.7 | 59.0 | 21.4 |
| 總計 | 6,882.6 | 6,426.3 | 3,157.5 |

AWQ 的 decode 每個 token 約為 bf16 的三分之一，prefill 反而多約 53 毫秒。decode 佔總時間的比例由 87% 降到 70%，重排序與 prefill 的比例相對變大（12% 與 14%）。

### 跨主機的可重現性

**拿 2026-12-02 的基準與 G1 比**：

- **兩次執行**：#8 的基準 `20261202T162432361Z-acede8`（2026-12-02，VM 在 `us-central1-b`，commit `6f0b059`，關閉 prefix caching，judge `20261202T200838521Z-bd63f2`）對 G1。
- **輸入相同**：5 個段落 150/150 相同，prompt token 數 150/150 相同。
- **回答不同**：逐字相同的回答只有 82/150。
- **judge 結果相同**：兩邊都是 130／14／6，交叉表每一格都相同，0 題改變。

**兩筆紀錄的差異**：

- `environment` 的差異：commit、三個伺服器的啟動時間，以及這一版新增的 `generation_config` 欄位（舊紀錄沒有）。
- `workload` 的差異：只有索引。G1 用的是 2026-12-03 重建的 `rag-paragraph`（`20261203T183018671Z-11230e`），基準用的是 `20261202T135719687Z-7fec52`。設定相同，取出的段落 150 題相同。
- 引擎版本、套件、驅動、權重 revision 與 `--disable-prefix-caching` 都相同。

**同一天在這台 VM 上的重跑**：

| 比較 | 逐字相同的回答 |
| --- | --- |
| G1 對 G4（整個 stack 重新啟動，LLM 最後啟動） | 150/150 |
| G4 對 G5（同一個 server 再跑一次） | 150/150 |
| 基準 `acede8` 對 G1（不同天、不同 VM） | 82/150 |

**歷次的 zone**：2026-12-02 時，在同一台 VM 上重新開機後另外啟動的 server 也 150/150 相同（見[2026-12-02 的生成評測](#2026-12-02-在-vm-上的生成評測)）。之後 VM 依 `.gcp/usage.tsv` 換過 zone：2026-12-03 在 `us-central1-c`，2026-12-04 在 `northamerica-northeast2-a`，2026-12-05 在 `us-east4-c`，同日 16:10（UTC）起由 `start.sh` 搬到 `us-central1-c`。換 zone 是以磁碟快照搬過去，權重、索引與服務是同一份，但實體主機不同。紀錄中沒有能分辨實體主機的欄位。

**以基準的 commit 重跑（G6）**：

- **設定**：在今天的 VM 上 checkout 基準的 commit `6f0b059`，LLM 最後啟動，其他條件與 G1 相同。生成執行 `20261205T084921497Z-ac8044`，沒有 judge。
- **對基準 `acede8`**：段落 150/150、prompt token 150/150 相同，回答逐字相同 82/150。
- **對 G1**：段落 150/150、prompt token 150/150 相同，回答逐字相同 150/150。
- 同一份程式在今天的 VM 上得到的是今天的回答，不是 12-02 的回答。

| 比較 | 逐字相同的回答 |
| --- | --- |
| G6（commit `6f0b059`，今天）對基準 `acede8`（同一個 commit，12-02） | 82/150 |
| G6 對 G1（commit `485b0ba`，今天） | 150/150 |

**目前能說的**：

- **已排除**：與 12-02 的差異不是啟動順序造成的，不是同一個 server 的連跑造成的，也不是 12-02 到今天之間的程式改動造成的。
- **沒有排除**：實體主機，以及磁碟映像上沒有被紀錄記下的東西。兩個例子：
  - G6 用的是今天的索引 `11230e`，但段落與 prompt token 與基準相同；
  - 紀錄沒有記下的系統檔案或設定。

  這次的資料不能證實差異來自主機。
- **G6 的紀錄 `git.dirty` 是 true**：VM 上 checkout 舊 commit 時，工作目錄有未追蹤或被 `uv sync` 改動的檔案，沒有查是哪些。所以 G6 的程式不能確定與 `6f0b059` 完全相同。
- **G6 的 manifest 沒有 `generation_config`**：這是舊程式寫的 manifest。server 是同一個引擎與模型，依 vLLM 的行為套用的也是 1.05，但紀錄本身沒有記下。
- **之後的紀錄**：2026-12-07 在 `northamerica-northeast2-a` 的 A（commit `ee354cb`）對 D1（2026-12-05，`us-central1-c`）回答也是 150/150 逐字相同（見[比較段落的標籤](#2026-12-07-在-vm-上比較段落的標籤)）。12-05 以後換日期、換 zone 都重現了；12-02 的基準對 12-05 的 82/150 仍未查明。

**限制**：

- 每種設定只跑一次，只有一個 judge（14B AWQ）；judge 本身與標註的差異見 [2026-12-02 的評選](#2026-12-02-在-vm-上評選-judge-與歸因)。上表正確數的差（例如 130 對 124 對 127）在這個誤差之內與否，這次沒有估計。
- AWQ 與 bf16 只比了一組權重（Qwen 官方的 AWQ），在一張 L4 上，vLLM 選用的 AWQ kernel 沒有記錄。
- 1.0 只比了 `repetition_penalty` 一個欄位；judge 在三組中都套用 1.05。

### 明確送 1.05 與不送（2026-12-05 量測）

#25 第二批時，「請求明確送 `repetition_penalty` 1.05」與「不送、由 server 套用 `generation_config.json` 的 1.05」結果相同，是從 vLLM 的行為推論的。這裡在同一個 server 上量過。

- **硬體與位置**：GCP G2（一顆 NVIDIA L4），VM 在 `us-central1-c`（`start.sh` 在 2026-12-05 16:10 UTC 從 `us-east4-c` 搬過去的，見[腳本](../gcp.md#腳本)的實測）。
- **程式**：commit `46385d6`（三筆紀錄的 `environment.client.git`，`dirty: false`），用戶端在 VM 上。
- **server**：vLLM 0.33.0，`Qwen/Qwen2.5-7B-Instruct` bf16（revision `a09a354`），`--max-model-len 8192 --gpu-memory-utilization 0.75 --disable-prefix-caching`。
  - 三筆紀錄是同一個 LLM server（manifest 的 `started_at` 都是 16:13:44）。
  - 啟動順序是其他伺服器先、LLM 最後（embedding 16:11:44、重排序 16:13:14）。
  - vLLM 啟動時印出的 KV 快取是 20,928 個 token；這個值不在紀錄中。
- **評測設定**：與 G1 相同（`rag-paragraph` 索引 `20261203T183018671Z-11230e`，150 題，temperature 0，`max_tokens` 512），每次都加 `--no-rerank-cache`。
- **順序與次數**：依下表順序連續執行，每種設定一次。

| 代號 | 旗標 | 請求的 `repetition_penalty` | 生成執行 |
| --- | --- | --- | --- |
| S1 | `--repetition-penalty server` | 沒有這個欄位 | `20261205T161615392Z-b82d50` |
| D1 | 預設 | 1.05 | `20261205T163339228Z-bc359c` |
| S2 | `--repetition-penalty server` | 沒有這個欄位 | `20261205T165101369Z-16b129` |

D1 是第一筆在請求中帶 1.05 的評測紀錄（`workload.request.repetition_penalty`）。

`rag eval-generation-compare` 的結果（每一對的段落與 prompt token 數都是 150/150 相同）：

| 比較 | 逐字相同的回答 |
| --- | --- |
| S1 對 D1（不送對送 1.05） | 150/150 |
| S1 對 S2（同一個設定前後兩次） | 150/150 |
| D1 對 G1 `20261205T062834714Z-b52f0f`（`us-east4-c` 的主機，不送） | 150/150 |
| D1 對基準 `20261202T162432361Z-acede8`（12-02，`us-central1-b`） | 82/150 |

- **結論**：在這個 server 上，送 1.05 與不送的回答逐字相同。所以預設改為送 1.05 之後的 bf16 紀錄，可以與之前沒送的紀錄直接比較；之前的推論現在有量測支持。
- **附帶觀察**：D1 與 G1 在不同 zone 的主機上逐字相同，與 12-02 的基準則仍只有 82/150。所以 12-02 的基準與 12-05 的差異，不是「換了主機回答就不同」這麼簡單。原因仍未查明。
- **限制**：只量了 bf16 的 `Qwen2.5-7B-Instruct`，AWQ 與 judge 的請求沒有量；每種設定一次。

## 寬鬆命中與四類歸因（2026-12-05 重算）

[issue #25](https://github.com/lemon5920/onprem-llm-evals/issues/25) 的決定是保留嚴格命中，另外並列一欄寬鬆命中。這一節定義寬鬆命中，並以兩次生成執行重算四類歸因表。

**定義**：交給模型的 k 個段落中，有任一段落與任一段答案段落（`grade` 為 `direct` 或 `indirect`）至少重疊一個字元。

- **涵蓋的兩種情況**：
  - 題庫標為 `indirect` 的段落被取到；
  - 答案段落只有一部分在段落中，例如被 chunk 邊界切斷。
- **與既有定義的關係**：這是檢索評測既有的寬鬆命中（`loose`，至少一個字元）加上 `indirect` 段落，檢索評測中叫 `loose_any`。
- **嚴格命中不變**：嚴格命中一定也是寬鬆命中。嚴格命中的定義與數字不變，`eval-generation-report`、`eval-judge-report` 與 `eval-report` 原有的表逐字相同。我以兩次 judge 執行、一次生成執行與一次檢索執行，比對加入前後的輸出確認。
- **由程式判定**：只用紀錄中的答案段落（`doc_id`、`start`、`end`、`grade`）與段落位置，不看文字，之前的紀錄也能算。

**重疊多少才算：一個字元**。

- **為什麼**：
  - 與檢索評測既有的寬鬆命中一致，不另立一個門檻；
  - 規則簡單，不必解釋為什麼是某個百分比。
- **取捨**：段落只碰到答案段落的頭或尾幾個字元也算命中，而那幾個字元不一定足以回答。
- **在這兩次執行中門檻不影響結果**：
  - 由部分重疊而成為寬鬆命中的只有 `react-004`，段落蓋住答案段落 241 個字元中的 207 個（86%）；
  - 其他 4 題是 `indirect` 段落整段在段落內。

  所以門檻改成一半也是同樣的 5 題。換切塊方式或檢索策略時，這個數字要重看。

**兩次執行**：

- **`20261202T162432361Z-acede8`**：12-02，judge `20261202T200838521Z-bd63f2`。
- **`20261205T062834714Z-b52f0f`**：G1，2026-12-05，judge `20261205T073429475Z-93df28`。
- **兩次的表完全相同**：兩次的段落 150 題相同，judge 結果也逐題相同（見 [2026-12-05 的比較](#2026-12-05-在-vm-上比較取樣預設值與-awq)），所以下表同時是兩者的結果。

| 定義 | 命中 | 命中且正確 | 命中但錯 | 未命中且錯 | 未命中但正確 | 命中而放棄 | 未命中而放棄 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 嚴格（`direct` 段落完全在段落內） | 132 | 118 | 11 | 3 | 12 | 3 | 3 |
| 寬鬆（任一段答案段落重疊至少一個字元） | 137 | 122 | 12 | 2 | 8 | 3 | 3 |

**由未命中變成命中的 5 題**：

| 題目 | 原因 | judge 的結果 |
| --- | --- | --- |
| `react-004` | 答案段落 [3575:3816] 的開頭 34 個字元在前一個 chunk，取到的段落從 3609 開始 | 正確 |
| `react-hook-form-001` | 取到的段落含 `indirect` 段落 | 正確 |
| `react-hook-form-001-zh` | 同上 | 正確 |
| `react-hook-form-003` | 同上 | 正確 |
| `react-016-zh` | 同上 | 錯 |

- 「未命中但正確」由 12 題變成 8 題，「未命中且錯」由 3 題變成 2 題。生成的問題（命中卻沒有正確回答）由 14 題變成 15 題。
- **與逐題檢查對照**：2026-12-05 逐題檢查的 11 題「未命中但正確」中，寬鬆命中涵蓋了 4 題：chunk 邊界 1 題，以及題庫已標 `indirect` 的 3 題。
- **寬鬆命中下仍是「未命中但正確」的 8 題**：
  - 逐題檢查的其餘 7 題：`lodash-019`、`lodash-019-zh`、`react-021-zh`、`react-hook-form-007`、`react-hook-form-017`、`kubernetes-008`、`kubernetes-015`；
  - `react-hook-form-017-zh`：judge 判為正確、標註判為錯，所以不在依標註選出的 11 題中。
  - 它們取到的段落與任何答案段落都沒有重疊，大多是題庫沒有標成答案的段落，依 #25 的決定不補進題庫。
- **檢索評測**：`eval-report` 的 `loose_any` 一節是同一個定義在每個 k 的 recall，例如 `20261203T184004285Z-5a8352`（`corpus` 範圍、英文原題）在 k=5 是 0.925，嚴格命中是 0.892、寬鬆命中（`loose`，只有 `direct`）是 0.900，後兩者與加入之前相同。

**限制**：

- 寬鬆命中只說答案段落的一部分或 `indirect` 段落到了模型手上，不保證那部分足以回答。
- 題庫沒有標的段落仍然不算，所以「未命中但正確」不會因此歸零。
- judge 的誤差見 [2026-12-02 的評選](#2026-12-02-在-vm-上評選-judge-與歸因)。

## 繁體中文用字檢查（2026-12-05 重算）

以 `eval-generation-report <run> --wording` 對兩次生成執行的 30 題繁體中文題重算（定義見[確定性檢查](../generation-eval.md#確定性檢查)），每格是抓到的題數：

| 執行 | 舊表（228 字） | 寬字表 | 明確用語 | 有爭議用語 |
| --- | --- | --- | --- | --- |
| `20261202T162432361Z-acede8`（12-02 基準） | 9 | 12 | 12 | 21 |
| `20261205T062834714Z-b52f0f`（G1） | 8 | 10 | 12 | 21 |

- **舊表的數字不變**：`eval-generation-report` 原有的表除了檢查定義那一行，逐格與加入之前相同（以兩筆紀錄比對加入前後的輸出）。
- **寬字表多抓到的**：G1 是 `lodash-009-zh`（径）與 `react-002-zh`（挂），也就是已知漏掉的兩字；另外在舊表已抓到的題中多抓到创、义、迟、边、适、则、较等字。
- **與一位讀者逐題閱讀 G1 的對照**：
  - **簡體字**：讀者列的 10 題與寬字表抓到的 10 題相同。
  - **用語**：讀者列的用語，工具都有抓到（分在明確或有爭議）。但其中 返回、獲取、實現、示例、自定義、依賴項、返回值、用戶體驗 是我讀過這份閱讀之後才加進用語表的詞；只靠 OpenCC 的表時，`lodash-030-zh`（返回）與 `react-hook-form-017-zh`（實現、示例）兩題抓不到。所以這一項的一致不是獨立的驗證。
  - **工具多抓到、讀者認為沒問題的**：都是有爭議的詞，在上下文中是台灣的正常用法：`react-hook-form-015-zh` 的連接、`react-hook-form-022-zh` 的參數（題目本身就用參數），以及 `lodash-021-zh` 與 `react-034-zh` 的項目（題目本身就用項目）。
- **有爭議一類的雜訊大**：題庫中由人寫的繁體中文題就有 4 題用了有爭議的詞（項目 3 題、參數 1 題），所以「有爭議用語 21 題」不能當成用語有問題的題數，只是要人讀的清單。

**限制**：

- 只比了兩次執行與一位讀者。
- 有爭議的清單與手動放回的字是我判斷的，沒有以台灣的標準字表或語料核對。
- 工具看不到用錯的詞（例如把「引數」用在不對的地方）、不通的句子，也看不到與資料來源不符的說法。

## 2026-12-07 在 VM 上比較段落的標籤

#25 的失敗分類發現，答案所在的小節從段落中間才開始時，標籤只寫段落開頭的標題，而模型較少引用那一段。這一節以 `--source-label start` 與 `covered`（定義見[段落的標籤](../generation-eval.md#段落的標籤)）各跑一次，看改標籤能不能提高那些題目的引用率。

**條件**：

- **硬體與位置**：2026-12-07（UTC），GCP G2（一顆 NVIDIA L4），VM 在 `northamerica-northeast2-a`。`.gcp/usage.tsv` 記 04:06:18 啟動、05:02:36 停止。
- **程式**：commit `ee354cb`（四筆紀錄的 `environment.client.git`，`dirty: false`），用戶端在 VM 上。
- **LLM server**：vLLM 0.33.0，`Qwen/Qwen2.5-7B-Instruct` bf16（revision `a09a354`），`--max-model-len 8192 --gpu-memory-utilization 0.75 --disable-prefix-caching`。
  - A 與 B 是同一個 server（manifest 的 `started_at` 都是 04:09:36）。
  - 啟動順序是其他伺服器先、LLM 最後（embedding 04:07:36、重排序 04:09:06）。
  - KV 快取 20,928 個 token 是執行者讀 vLLM 的啟動輸出記下的，不在紀錄中，這裡沒有核對。
- **評測設定**：`rag-paragraph` 索引（`20261203T183018671Z-11230e`），hybrid 加重排序，前 5 段，150 題，temperature 0，`max_tokens` 512，`repetition_penalty` 1.05，加 `--no-rerank-cache`。兩次只差 `--source-label`。
- **judge**：`Qwen/Qwen2.5-14B-Instruct-AWQ`（revision `5395358`），單獨啟動（`--max-model-len 4096 --gpu-memory-utilization 0.92 --disable-prefix-caching`），兩次 judge 是同一個 server，不帶 `--control`。
- **順序與次數**：依下表順序，每種設定一次。

| 代號 | 標籤 | 模板雜湊 | 生成執行 | judge 執行 |
| --- | --- | --- | --- | --- |
| A | `start`（預設） | `e7fafac03c8f` | `20261207T041207075Z-d0a42b` | `20261207T045036497Z-13bbd9` |
| B | `covered` | `aaf66b6cb874` | `20261207T042934787Z-9a46cb` | `20261207T045526720Z-a16f68` |

以下數字都可從紀錄重算：`rag eval-labels`（A、B 各一次）、`rag eval-generation-compare`（A 對 D1；A 對 B 加上兩次 judge）與 `rag eval-judge-report`。逐題的表是以 `source_labels.answer_passages` 讀兩筆紀錄算的。

### 量測前定義的讀法

執行之前定好：

- **主要指標**：`all` 規則下標籤不符的 33 題（2026-12-05 D1 與 G1 的分析），A 與 B 各有幾題引用了答案段落。
- **次要指標**：命中但錯、命中卻放棄、整體正確數，以及逐題的進出。
- **確認只改了一件事**：A 應與 D1 逐字相同；A 與 B 取到的段落應相同。標籤沒變的題目不能當對照，因為預覽時只有 2/150 題的 prompt 不變。

### 只改了一件事的檢查

| 比較 | 段落相同 | prompt token 數相同 | 回答逐字相同 |
| --- | --- | --- | --- |
| D1 `20261205T163339228Z-bc359c`（2026-12-05，`us-central1-c`）對 A | 150/150 | 150/150 | 150/150 |
| A 對 B | 150/150 | 2/150 | 21/150 |

- **A 重現了 D1**：不同日期、不同 zone 的主機，回答 150/150 逐字相同。
- **prompt 不變的 2 題**：`react-018` 與 `react-016-zh`，與離線預覽相同。這兩題的回答也逐字相同。
- **回答逐字相同的 21 題**：其餘 19 題的 prompt 都變了，回答沒變。

### 主要指標：不符的題目有沒有引用答案段落

`rag eval-labels` 對 A 與 B 的輸出（定義見[標籤是否指到答案](../generation-eval.md#標籤是否指到答案)）。每格是「有引用的題數／題數」：

| 規則 | 不符，A | 不符，B | 其餘，A | 其餘，B |
| --- | --- | --- | --- | --- |
| `all` | 15/33 | 16/33 | 88/95 | 85/94 |
| `top` | 24/43 | 25/43 | 79/85 | 76/84 |
| `any` | 39/58 | 39/58 | 64/70 | 62/69 |

- **對象不完全相同**：分析的對象是段落中有 `direct` 答案、有回答而且沒有放棄的題目，A 是 128 題、B 是 127 題。
  - B 少了 `react-hook-form-025`（放棄）與 `react-hook-form-009`（答完之後接上放棄的句子，算放棄）。
  - B 多了 `react-033`：A 停在 512 token 上限，B 正常結束。
  - `all` 與 `top` 的不符題目在 A 與 B 完全相同。`any` 的 58 題中，A 有 `react-hook-form-025`、B 有 `react-033`。

`all` 規則依語料：

| 語料 | 不符，A | 不符，B | 其餘，A | 其餘，B |
| --- | --- | --- | --- | --- |
| lodash | 5/21 | 7/21 | 18/18 | 17/18 |
| react | 3/4 | 4/4 | 34/36 | 34/37 |
| react-hook-form | 6/6 | 5/6 | 26/30 | 24/28 |
| kubernetes | 1/2 | 0/2 | 10/11 | 10/11 |

**不符的 33 題逐題**：

- 「標籤寫到答案的小節」：B 的 `covered` 標籤是否寫到答案本身所在的小節（離線預覽的 29/33 那個分類）。
- 「答案所在的小節」取第一個答案段落的。
- judge 欄是 A 與 B 的 judge 結果，不同時寫成「A→B」。

| 題目 | 答案所在的小節 | 標籤寫到答案的小節 | A 引用 | B 引用 | 變化 | judge |
| --- | --- | --- | --- | --- | --- | --- |
| `lodash-001` | _.chunk(array, [size=1]) | 否 | 是 | 是 |  | 正確 |
| `lodash-004` | _.defaults(object, [sources]) | 是 | 否 | 否 |  | 錯 |
| `lodash-005` | _.assignIn(object, [sources]) | 是 | 否 | 是 | **無→有** | 正確 |
| `lodash-006` | Arguments | 是 | 否 | 否 |  | 正確 |
| `lodash-008` | _.attempt(func, [args]) | 否 | 否 | 否 |  | 正確 |
| `lodash-009` | _.get(object, path, [defaultValue]) | 是 | 否 | 否 |  | 正確 |
| `lodash-010` | _.isEmpty(value) | 是 | 否 | 是 | **無→有** | 正確 |
| `lodash-011` | _.uniqBy(array, [iteratee=_.identity]) | 是 | 否 | 否 |  | 正確 |
| `lodash-014` | _.cloneDeep(value) | 是 | 是 | 是 |  | 正確 |
| `lodash-015` | _.flattenDepth(array, [depth=1]) | 是 | 否 | 否 |  | 正確→錯 |
| `lodash-017` | _.max(array) | 是 | 否 | 否 |  | 正確 |
| `lodash-021` | _.sortBy(collection, [iteratees=[_.identity]]) | 是 | 否 | 否 |  | 正確 |
| `lodash-023` | _.memoize(func, [resolver]) | 是 | 否 | 否 |  | 正確 |
| `lodash-026` | _.isNaN(value) | 是 | 否 | 否 |  | 正確 |
| `lodash-031` | Arguments | 是 | 是 | 是 |  | 正確 |
| `lodash-032` | _.escape([string='']) | 是 | 否 | 否 |  | 正確 |
| `lodash-033` | _.inRange(number, [start=0], end) | 是 | 否 | 否 |  | 正確 |
| `lodash-001-zh` | _.chunk(array, [size=1]) | 否 | 是 | 是 |  | 正確 |
| `lodash-006-zh` | Arguments | 是 | 否 | 是 | **無→有** | 正確 |
| `lodash-009-zh` | _.get(object, path, [defaultValue]) | 是 | 否 | 否 |  | 正確 |
| `lodash-021-zh` | _.sortBy(collection, [iteratees=[_.identity]]) | 是 | 是 | 否 | **有→無** | 正確 |
| `react-015` | Returns | 是 | 是 | 是 |  | 正確 |
| `react-021` | My `lazy` component's state gets reset unexpectedly | 否 | 是 | 是 |  | 正確 |
| `react-026` | Caveats | 是 | 是 | 是 |  | 正確 |
| `react-032` | Storing information from previous renders | 是 | 否 | 是 | **無→有** | 錯→正確 |
| `react-hook-form-013` | `control:`（標題原文含一個連結，這裡省略） | 是 | 是 | 是 |  | 正確 |
| `react-hook-form-014` | How do I use Zod, Yup, or another schema library? | 是 | 是 | 是 |  | 正確 |
| `react-hook-form-020` | Show every failed rule | 是 | 是 | 否 | **有→無** | 正確 |
| `react-hook-form-021` | Why are my validation errors not showing? | 是 | 是 | 是 |  | 正確 |
| `react-hook-form-024` | Hidden fields: keep, remove, or skip | 是 | 是 | 是 |  | 正確 |
| `react-hook-form-021-zh` | Why are my validation errors not showing? | 是 | 是 | 是 |  | 正確 |
| `kubernetes-002` | Protect slow starting containers with startup probes | 是 | 是 | 否 | **有→無** | 正確 |
| `kubernetes-006` | SSH authentication Secrets | 是 | 否 | 否 |  | 正確 |

- **進出**：兩次都有引用 12 題，兩次都沒有 14 題，由沒有變有 4 題（`lodash-005`、`lodash-010`、`lodash-006-zh`、`react-032`），由有變沒有 3 題（`lodash-021-zh`、`react-hook-form-020`、`kubernetes-002`）。
- **與標籤是否寫到答案的小節對照**：
  - 進的 4 題與出的 3 題，`covered` 標籤都寫到了答案的小節。
  - 寫到答案小節的 29 題，引用由 12 題變成 13 題；仍有 13 題兩次都沒有引用，雖然 B 的標籤已經寫出答案所在的函式或小節。
  - 沒寫到的 4 題（`lodash-001`、`lodash-001-zh`、`lodash-008`、`react-021`），兩次的引用都相同（3 題有、`lodash-008` 沒有）。
- **沒有引用不等於答錯**：A 沒有引用的 18 題中 16 題 judge 判正確，B 沒有引用的 17 題中 15 題判正確。這些題的回答多半是對的，只是引用標在別的段落。

### judge 的結果

| 執行 | 正確 | 錯 | 放棄 |
| --- | --- | --- | --- |
| A | 130 | 14 | 6 |
| B | 130 | 11 | 9 |

嚴格命中的四類歸因（`eval-judge-report`）：

| 執行 | 命中且正確 | 命中但錯 | 未命中且錯 | 未命中但正確 | 命中而放棄 | 未命中而放棄 | 答完之後接上放棄 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 118 | 11 | 3 | 12 | 3 | 3 | 0 |
| B | 121 | 7 | 4 | 9 | 4 | 5 | 1 |

錯的回答中，與事實矛盾的 A 2 題、B 1 題，漏說事實的 A 12 題、B 10 題。

**結果改變的 10 題**：

- 「組」：`eval-labels` 在 A 的分組。「未命中」是段落中沒有 `direct` 答案，不在分析的對象內。
- 「一位讀者的分類」：取自 2026-12-05 一位讀者逐題閱讀 G1 的失敗分類，是那位讀者的判讀，不是工具算的。G1、D1 與 A 的回答 150/150 逐字相同，所以那份分類適用於 A 的回答。那份分類只看「命中但錯」與「命中卻放棄」，A 判正確的題目不在其中。

| 題目 | A→B | 組 | 引用 A／B | 一位讀者的分類（A 的回答） | B 的回答有什麼不同 |
| --- | --- | --- | --- | --- | --- |
| `react-013` | 錯→正確 | `any` 不符 | 有／有 | judge 誤判：回答其實是對的 | 明說不能把 `use` 包在 try/catch 中，judge 這次判兩項事實都說到了 |
| `lodash-018` | 錯→正確 | 其餘 | 有／有 | 讀錯來源、自相矛盾 | 結論改為會倒數，不再說回傳空陣列 |
| `react-022` | 錯→正確 | 其餘 | 無／無 | 選了相鄰的 API 或段落 | |
| `react-032` | 錯→正確 | `all` 不符 | 無／有 | 選了相鄰的 API 或段落 | |
| `react-hook-form-034` | 錯→正確 | 其餘 | 有／有 | 結論對、機制錯 | |
| `lodash-015` | 正確→錯 | `all` 不符 | 無／無 | （A 判正確，不在分類中） | 改用 `_.flatMapDepth`，A 用的是 `_.flattenDepth` |
| `react-hook-form-025` | 正確→放棄 | `any` 不符 | 有／無 | （同上） | 只回答來源中沒有答案 |
| `kubernetes-015` | 正確→錯 | 未命中 | — | （同上） | 沒有說到網路外掛必須支援 NetworkPolicy |
| `kubernetes-008` | 正確→放棄 | 未命中 | — | （同上） | 只回答來源中沒有答案 |
| `lodash-019-zh` | 正確→放棄 | 未命中 | — | （同上）；那份分類另外記下 A 是從 `_.remove` 推測的 | 只回答來源中沒有答案 |

- **依組分**：`all` 不符 2 題（1 進 1 出），只在 `any` 不符 2 題（1 進 1 出），其餘 3 題（都是進），未命中 3 題（都是出）。
- **改善的 5 題**：
  - 只有 `react-032` 屬於 `all` 不符，而且引用由沒有變有。
  - 3 題在其餘組，標籤本來就寫到答案所在的小節。
  - `react-013` 依那位讀者的判讀，A 的回答已經是對的；B 變成正確是 judge 對新措辭的判斷不同，不是回答由錯變對。
- **變差的 5 題**：3 題是未命中的題目，A 原本從其他段落答對，B 有 2 題改成放棄。

### 長度與時間

| 每題平均 | A | B |
| --- | --- | --- |
| prompt token | 1374.1 | 1418.6 |
| completion token | 106.8 | 113.0 |
| 總時間（ms） | 6901 | 7273 |

- **prompt**：每題多 44.5 個 token（中位數 31，最多 134）。離線預覽以字元估計的是 40 到 45 個 token。
- **停在 `length`**：各 1 題，A 是 `react-033`，B 是 `react-hook-form-017`。

### 結論

- **主要指標幾乎沒有動**：`all` 規則下不符的 33 題，有引用的由 15 題變成 16 題；`top` 多 1 題，`any` 相同。其餘組反而少了 3 題（88/95 對 85/94）。
- **整體正確數相同**（130 對 130）。換來的是：
  - 10 題的結果有進有出（5 進 5 出），其中 1 題的「進」依一位讀者的判讀是 judge 誤判的修正；
  - 放棄由 6 題變成 9 題，並出現 1 題答完之後接上放棄的句子；
  - prompt 與回答都變長，每題總時間多約 5%。
- **標籤寫錯小節不是不符組引用率低的主因**，至少這種改法沒有改善它：B 的標籤已寫到答案小節的 29 題中，仍有 13 題兩次都沒有引用答案段落。
- **預設不改**：量測結果不支持把預設改為 `covered`（列在[待決定](../status.md#待決定25)）。

### 限制

- **各一次執行**。
- **分不出標籤的效果與擾動**：改標籤同時改了 148 題的 prompt，回答只有 21 題逐字相同。逐題的進出有多少是標籤造成的、多少是 prompt 措辭改變之後 temperature 0 的回答跟著變動，這次的設計分不出來。結果改變的 10 題中有 6 題不在 `all` 不符的組（其餘 3 題、未命中 3 題），這些題的答案段落標籤本來就寫對，或者根本沒有答案段落，比較像是擾動。
- **只有一個 judge**（14B AWQ），judge 的誤差見 [2026-12-02 的評選](#2026-12-02-在-vm-上評選-judge-與歸因)。`react-013` 就是一例。
- **「引用」只看標號**：回答標了答案段落的編號就算有引用，不看那一句是否真的出自那一段。

### 能分辨的下一步（提案，沒有做）

- **只對不符的段落換標籤**：其餘段落維持 `start`。
  - 沒有不符段落的題目 prompt 逐位元組不變，回答應與 A 逐字相同，可以直接當對照；不符的題目的變化才歸給標籤。
  - 這需要知道答案段落在哪裡，只能當診斷，不能當預設。
- **標籤改動但資訊量不變的對照**：在 `start` 的標籤後面加上與 `covered` 長度相近、但不帶任何新資訊的文字（例如重複段落開頭的標題路徑）。
  - 這個對照與 A 之間的進出題數，是「prompt 改了」本身造成的擾動。
  - `covered` 的進出要明顯多於這個擾動，才能說是標籤的效果。
  - 用兩三種不同的中性文字各跑一次，可以看出擾動的範圍。
