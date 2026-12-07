# RAG 基線

RAG 基線的元件（embedding、重排序伺服器、Qdrant）、語料、解析、切塊、索引與提問。以題庫評分見[檢索評測](retrieval-eval.md)與[生成評測](generation-eval.md)。

最簡單的 RAG pipeline，作為比較切塊方式與檢索策略的對照組。流程是：把四份公開文件解析成純文字，切成 chunk（基線是固定長度），用 `BAAI/bge-m3` 轉成向量寫入 Qdrant；提問時把問題轉成向量，以檢索策略取 top-k，組成編號的 prompt 交給 LLM，回答以編號引用來源。每個階段都是可替換的模組，設定都寫進 run record。

預設 pipeline 是 ticket #7 量到最好的組合：`rag-paragraph` 索引（段落切塊），`hybrid`（dense 與 BM25 以 RRF 合併）加重排序，第一階段每個排名取 200 個段落，重排序前 50 名。`rag ask` 與 `rag eval-generation` 預設用它；`rag eval-retrieval` 保留原本的預設（`rag-baseline`、`dense`、深度 20），所以舊的檢索評測照樣可以重跑比較。

```
rag fetch    語料 → .corpora/<語料>/（固定 commit）
rag index    解析 → 切塊 → embedding（:8001）→ 寫入 Qdrant（:6333）
rag ask      問題 → embedding → 檢索策略（預設 hybrid + 重排序，:8002）→ top-k → prompt → LLM（:8000）→ 回答與引用
```

## 啟動 embedding server 與 Qdrant

```bash
scripts/serve-embedding.sh
scripts/qdrant.sh start
```

`serve-embedding.sh` 用 `install-vllm-metal.sh` 裝好的 vLLM-Metal，以 pooling 模式提供 `/v1/embeddings`，不需要另外安裝。預設模型是 `BAAI/bge-m3`，固定在 revision `5617a9f61b028005a4858fdac845db406aefb181`，聽 `127.0.0.1:8001`，`--max-model-len` 8192（模型的輸入上限），`--dtype float16`。腳本先下載權重（略過 repo 內 2.3 GB 的 ONNX 檔），再寫 server manifest 到 `.server/embedding-manifest.json`，最後在前景啟動。終端機出現 `Application startup complete` 即可呼叫，在 M1 Pro 上約 25 秒。

vLLM-Metal 以 CLS pooling 並正規化產生 1024 維向量（取自模型的 sentence-transformers 設定）。輸入超過 8192 個 token 時回傳 HTTP 400，不會靜默截斷。以 transformers 在 CPU 上以 float32 計算同一個模型作為對照，三段文字的 cosine 相似度都在 0.99999 以上。

`--cache-limit-mb`（預設 1024）限制 MLX 的 buffer cache。vLLM-Metal 只在 decoder 模型啟動時設定這個上限，encoder 模型沒有設定，cache 會隨每個新的輸入長度增加：在 M1 Pro 上 embed 242 個 chunk 後，engine 的記憶體從 2 GB 增加到 18 GB，之後與 LLM server 同時執行時大量換頁。腳本把 `scripts/mlx-cache-limit` 加到 `PYTHONPATH`，其中的 `sitecustomize.py` 在每個 engine 程序啟動時讀 `MLX_CACHE_LIMIT_MB` 並呼叫 `mlx.core.set_cache_limit`。設為 1024 後，同樣 242 個 chunk 結束時是 3.1 GB，embedding 吞吐量少約 6%。Manifest 的 `launch.env` 記錄 `MLX_CACHE_LIMIT_MB`。

`qdrant.sh` 以 Docker 執行 Qdrant 1.20.2（沒有 Docker 的 Linux 主機見[「在 VM 上執行 RAG 評測」](gcp.md#在-vm-上執行-rag-評測)），映像檔以 digest 固定，REST port 只綁定 `127.0.0.1:6333`，資料放在 Docker volume `onprem-llm-evals-qdrant`，並關閉 telemetry。Container 與 volume 都叫 `onprem-llm-evals-qdrant`，腳本不動其他 container、映像檔或 volume。

```bash
scripts/qdrant.sh status
scripts/qdrant.sh stop      # 停止 container，保留資料
scripts/qdrant.sh delete    # 刪除 container 與 volume
```

停止 embedding server 的方式與 LLM server 相同，送 SIGINT 給聽 8001 的程序：

```bash
kill -INT $(lsof -nP -tiTCP:8001 -sTCP:LISTEN)
lsof -nP -iTCP:8001 -sTCP:LISTEN || echo "port 8001 free"
```

## 重排序伺服器

`rerank` 策略（見[「檢索策略」](retrieval-eval.md#檢索策略)）用一個 cross-encoder 重新排序，模型是 `BAAI/bge-reranker-v2-m3`，固定在 revision `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`，以 HTTP 在 port 8002 提供 `POST /v1/rerank`：

```bash
scripts/install-infinity.sh      # 一次即可：建立 .engines/infinity
scripts/serve-reranker.sh        # 前景執行，127.0.0.1:8002
kill -INT $(lsof -nP -tiTCP:8002 -sTCP:LISTEN)
```

vLLM-Metal 0.33.0 不能提供這個模型：它的 encoder pooling 只支援 `XLMRobertaModel` 與 bge-m3，不支援 `XLMRobertaForSequenceClassification`（啟動時在 `mlx_lm.models.xlm-roberta` 失敗）。所以重排序伺服器是 Infinity（`infinity-emb` 0.0.80，Torch 2.15.0 在 Apple GPU 上的 MPS，transformers 4.57.6），裝在自己的環境 `.engines/infinity`，以 `--exclude-newer` 固定相依套件的解析日期。`serve-reranker.sh` 先下載固定 revision 的權重，再寫 server manifest 到 `.server/reranker-manifest.json`（引擎 `infinity-emb`、backend `mps`），之後以 `--dtype float16`、`--batch-size 32`、`--url-prefix /v1` 啟動。Infinity 預設回報匿名使用統計，腳本以 `DO_NOT_TRACK=1` 與 `INFINITY_ANONYMOUS_USAGE_STATS=0` 關閉。

模型的輸入上限是 8,192 個 token（tokenizer 的 `model_max_length` 與 `max_position_embeddings` 8194 取小）。重排序的輸入是 `<s> 問題 </s></s> 段落 </s>`，長度等於問題與段落各自的 token 數（各含兩個特殊 token）之和；模型與 bge-m3 用同一個 tokenizer，題庫中最長的問題是 50 個 token，最長的 chunk 是 754 個 token，所以每一對最多 804 個 token，不會被截斷。Infinity 在送入模型前去掉問題與段落頭尾的空白。在 M1 Pro 上同樣的 600 對分數重算兩次逐位元相同；以相反順序送出時分數差最多 4.8e-7，排名不變；float16 與 float32 都約每秒 9 對（lodash 的 1000 字元 chunk）。這些時間只是建立評測的事實，不是效能評測的結果。

建立索引時不需要 LLM server。MLX 引擎在啟動時依可用記憶體決定 KV cache 大小，所以 LLM server 最好在建完索引後才啟動；embedding server、Qdrant 與 LLM server 可以同時執行。

## 語料

語料列在 `corpora.toml`，每份固定在一個 commit（2026-11-30 預設分支的最新 commit）：

| 語料 | 來源 | 路徑 | Commit | 授權 | 格式 |
| --- | --- | --- | --- | --- | --- |
| `lodash` | `lodash/lodash` | `doc/README.md` | `2b5e6f7399a7` | MIT，範例程式碼 CC0 | `lodash` |
| `react` | `reactjs/react.dev` | `src/content/learn`、`src/content/reference` | `15653c0f9b95` | CC BY 4.0 | `mdx` |
| `react-hook-form` | `react-hook-form/documentation` | `src/content` | `bc31d6f96237` | MIT | `mdx` |
| `kubernetes` | `kubernetes/website` | `content/en/docs` | `108bdbd0aa63` | CC BY 4.0 | `hugo` |

```bash
uv run rag fetch
uv run rag fetch --corpus react
```

`rag fetch` 以 blobless 的 partial clone 與 sparse checkout 只取出 `paths`，放在 `.corpora/<語料>/`（不納入版控）。已經在正確 commit 的語料不會重抓；commit 或路徑不同時移到 `corpora.toml` 的狀態，訊息寫出哪一項不同。路徑是否相同，比對的是 `fetch` 上次取出後寫下的 `.git/onprem-llm-evals-fetched.json`（commit 與 `paths`）；沒有這個檔的舊 checkout 才讀 `.git/info/sparse-checkout`。

`fetch` 不用 `git sparse-checkout` 指令，而是 git 一直支援的寫法（`git read-tree` 文件的 SPARSE CHECKOUT 一節）：設定 `core.sparseCheckout=true` 與 `core.sparseCheckoutCone=false`，把 `paths` 寫進 `.git/info/sparse-checkout`，再 checkout 並以 `git read-tree -mu HEAD` 套用。原因是 git 2.34 的 `sparse-checkout set` 沒有 `--no-cone` 選項，會把它當成一個 pattern 寫進檔案，之前的 `fetch` 因此在 git 2.34 上永遠不會判為 up to date。這個寫法在 git 2.54.0（Mac）與 git 2.34.1（2026-12-05，GCP VM `us-east4-c`，Ubuntu）上都跑過：VM 上全套測試通過，包括 `fetch` 的測試。`--filter=blob:none` 與以 SHA 取單一 commit 也需要 remote 允許（GitHub 允許）。

**既有的 checkout**（沒有 `.git/onprem-llm-evals-fetched.json`，也就是由加入這個檔之前的 `fetch` 建立的）：

- **怎麼比對**：讀 `.git/info/sparse-checkout`，略過空行、註解，以及多出來的 `--no-cone` 那一行，再與 `paths` 比對。不再用 `git sparse-checkout list`。
- **那一行從哪來**：在 git 2.34 上建立的 checkout，pattern 檔第一行是多出來的 `--no-cone`。依 gitignore 的規則，它只符合名稱剛好是 `--no-cone` 的路徑。`corpora.toml` 四個語料的固定 commit 中都沒有這種路徑（`git ls-tree -r -t` 確認），所以取出的檔案與沒有這一行時相同。
- **結果**：commit 與路徑相同時判為 up to date，什麼都不改：pattern 檔中那一行留著，也不寫紀錄檔。只有 commit 或 `paths` 真的不同時，才照上面的寫法重寫 pattern 檔並取出。
- **VM 上的實測**（2026-12-05，git 2.34.1）：
  - 四份語料的 `git sparse-checkout list` 第一行都是 `--no-cone`；
  - `rag fetch` 跑兩次都印 `up to date`；
  - `.corpora/` 下（不含 `.git`）2,043 個檔案的 sha256 在執行前後都相同。

語料的檔案是路徑下所有 `.md` 與 `.mdx`。

## 解析

每份文件解析成一份 canonical text：保留 Markdown 結構的純文字。之後所有位置都以它為準。文件的 ID 是 `<語料>/<repo 內的路徑>`，例如 `react/src/content/reference/react/useState.md`。

所有格式共同的規則：

- 程式碼區塊（```` ``` ```` 或 `~~~` 圍住的區塊）原樣保留，包含語言標記。
- 標題保留為 `#` 開頭的行，並記錄位置與層級；標題後設定錨點的 `{#title-id}`（Hugo 與 MDX 的寫法）丟棄。
- Front matter 只取 `title`，以 `# <title>` 放在第一行，其餘欄位丟棄。沒有 front matter 時，以第一個一級標題為文件標題。
- HTML 註解丟棄；行內 HTML 標籤（`<a>`、`<br>`、`<code>`、表格標籤等固定清單）丟棄，保留其中的文字；HTML entity 轉成字元。行內程式碼（`` `<div>` ``）內的內容不動。
- HTML `<pre>` 區塊內的文字保留（去掉標籤、轉換 entity），但其中以 `#` 開頭的行（例如 YAML 註解）不算標題。
- 程式碼區塊以外連續的空行合併成一行。

各格式的規則：

| 格式 | 丟棄 | 轉換 |
| --- | --- | --- |
| `lodash` | 目錄（TOC）、每個函式下的原始碼與 npm 連結圖示、`---` 分隔線、回到目錄的連結定義 | `<h3><code>_.chunk(array, [size=1])</code></h3>` 轉成 `### _.chunk(array, [size=1])` |
| `mdx` | `import`、`export` 行、`{/* */}` 註解（包含標題後的 `{/*id*/}`）、JSX 元件的標籤（`<Sandpack>`、`<Note>`、`<Diagram ...>` 等，含跨行的開始標籤） | 元件內的文字與程式碼保留；元件的 `title` 屬性保留成一行文字；MDX 的跳脫字元（`\<`、`\{`）換成字元本身；React Hook Form 的 `<CodeArea>` 換成 `rawData` 中的程式碼：標籤獨占幾行時成為程式碼區塊（縮排與標籤相同），在一行中間（表格儲存格）時成為一段行內程式碼，其中的換行與連續空白合併成一個空格；`rawData` 是另一個檔案定義的變數時丟棄，計為 `mdx_code_reference` |
| `hugo` | `comment` shortcode 及其內容；取外部內容的 shortcode（`include`、`code_sample`、`glossary_definition`）；網站參數（`param`、`skew`、`latest-version` 等）；其他未列出的 shortcode | 帶文字的 shortcode 換成文字（`glossary_tooltip`、`link`、`api-reference` 的 `text`，沒有 `text` 時用 `glossary_tooltip` 的 `term_id` 與 `api-reference` 的 `page`；`tab` 的 `name`，`details` 的 `summary`，`figure` 的 `title`）；文件中示範 shortcode 語法的跳脫寫法 `{{</* note */>}}` 保留成 `{{< note >}}`；`ref`、`relref` 換成路徑；`heading "whatsnext"` 換成網站顯示的標題（`What's next`）；`note`、`caution`、`warning` 換成 `Note:` 等標籤，保留內容；`feature-state` 換成 `FEATURE STATE: Kubernetes v1.25 [stable]`；`highlight`、`mermaid` 換成程式碼區塊，但行內的 `highlight`（`hl_inline=true` 或從一行中間開始）換成一段行內程式碼，換行與連續空白合併成一個空格 |

Hugo 的 shortcode 在程式碼區塊內也會展開，所以 `hugo` 的規則在程式碼區塊內也套用：`` curl https://dl.k8s.io/v{{< skew currentVersion >}}/... `` 解析成 `curl https://dl.k8s.io/v/...`。

每份文件記錄丟棄了哪些東西與次數（例如 `front_matter`、`jsx:Sandpack`、`shortcode:include`），`rag index` 的 run record 依語料加總。

## 切塊

三種切塊方式都以 canonical text 的字元計，每個 chunk 帶 `(doc_id, start, end)`，`canonical_text[start:end]` 就是 chunk 的文字，所以以文件與字元範圍標示的答案位置不受切塊方式影響。Chunk 另外記錄它第一個字元所在的標題階層（例如 `useState > Reference > useState(initialState)`）。Embedding 的輸入只有 chunk 的文字，不加標題或文件名稱。

| `--chunker` | 規則 | 預設設定 |
| --- | --- | --- |
| `fixed`（基線） | 固定長度加重疊：每塊 `--chunk-size` 個字元，相鄰兩塊重疊 `--chunk-overlap` 個字元，最後一塊結束在文件結尾 | 1000、200 |
| `paragraph` | 把文字切成區塊，依序把相鄰的區塊裝進同一個 chunk，直到再加下一個區塊會超過上限 | 上限 1000，不重疊 |
| `heading` | 依標題樹由上而下：一節連同所有子節不超過上限時是一個 chunk；否則這一節第一個子節之前的文字以 `paragraph` 的規則裝箱，再對每個子節做同樣的事 | 上限 1000，不重疊，`--min-chunk-size` 0 |

區塊的規則：

- 區塊在空行處分開。圍起來的程式碼區塊（含其中的空行）是一個區塊，連續的表格列（以 `|` 開頭的行）是一個區塊，解析器記錄的每個標題行各是一個區塊。其餘的行組成段落區塊，在空行或另一種區塊開始處結束。
- 區塊之後的空行屬於這個區塊，所以區塊首尾相接、涵蓋整份文件。
- 長於上限的區塊先切開，切出的片段再像區塊一樣裝箱：表格在列與列之間切，程式碼在行與行之間切，段落在句子之間切（句尾是 `.`、`!`、`?`、`。`、`！`、`？` 加上其後的空白）。一個句子仍然超過上限時在行與行之間切，一行仍然超過上限時才在第 1000 個字元處切。

`paragraph` 不看標題的層級，標題行只是一般的區塊。`heading` 的一節是從標題行到下一個同級或更高級的標題之前；第一個標題之前的文字自成一節。一個 chunk 不會跨出它所屬的節，相鄰的小節也不合併，所以 `heading` 會產生只有一行標題或幾行文字的小 chunk。

`--min-chunk-size`（`heading` 的 `min_size`，預設 0）大於 0 時，切完之後把短於它的 chunk 併入相鄰的 chunk，規則如下：

- 每個 chunk 屬於產生它的那一節：整節放得下時是那一節，否則是那一節自己的文字（第一個子節之前）。文件本身是根節，第一個標題之前的文字是根節自己的文字，最上層的標題是根節的子節。
- 相鄰的兩個 chunk 只有三種情況可以合併：同一節自己的文字切出的兩段；一節自己的文字與它第一個子節的第一個 chunk；同一個父節底下相鄰的兩個兄弟節（前一個 chunk 屬於前一個兄弟節本身，後一個 chunk 是後一個兄弟節的開頭）。其他情況都不合併，特別是一節最後一個子節的結尾不會與後面較高層級的節合併，例如 Lodash 一個函式的最後一個子節（`#### Example`）不會併入下一個函式的標題。
- 依文件順序處理每個短 chunk：先試著併入後一個 chunk（所以標題行會跟著它後面的文字），不行時再併入前一個；合併後不能超過上限。合併後仍然太短時繼續合併。沒有可以合併的鄰居、或合併會超過上限時保持原樣。
- 同一節自己的文字切出的兩段實際上不會合併：裝箱時已經裝到再加下一個區塊就會超過上限，所以兩段合起來一定超過上限。

`min_size` 為 0 時切出的範圍與記錄的設定都與原本的 `heading` 相同；大於 0 時設定另記 `min_size` 與合併規則（`merge`）。

`paragraph` 與 `heading` 的 chunk 首尾相接、互不重疊，合起來正好是 `[0, len(text))`。這對評分是必要的：嚴格命中要求取到的 chunk 合起來涵蓋答案，如果 chunk 之間有空隙，跨過空隙的答案永遠不會命中。

限制：被切開的表格只有第一段帶表頭，之後的段落不重複表頭，因為 chunk 必須等於 canonical text 的一段。沒有開頭 `|` 的表格（`a | b`）視為段落。沒有空行分隔的清單是一個段落區塊，過長時在句子之間切。

## 建立索引

```bash
uv run rag index
uv run rag index --chunker paragraph
uv run rag index --chunker heading
uv run rag index --chunker heading --min-chunk-size 200
uv run rag index --corpus lodash --corpus react --chunk-size 800 --chunk-overlap 100
```

沒有指定 `--collection` 時，collection 以切塊方式命名，所以建立新切塊方式的索引不會覆寫基線。`rag index` 每次都從空的 collection 開始：刪除同名的 collection，以 cosine distance 重建，向量維度取自 embedding server 的回傳。之後依語料依序解析、切塊、embedding、寫入，最後印出每份語料與總計的文件數、chunk 數與每個階段的耗時，以及 embedding 的吞吐量與最大 chunk 的 token 數。

| 旗標 | 預設值 |
| --- | --- |
| `--corpus` | 全部（可重複） |
| `--chunker` | `fixed` |
| `--chunk-size` | 1000（`fixed` 的長度，`paragraph` 與 `heading` 的上限） |
| `--chunk-overlap` | 200，只有 `fixed` 可用 |
| `--min-chunk-size` | 0，只有 `heading` 可用 |
| `--collection` | 依 `--chunker`：`rag-baseline`、`rag-paragraph`、`rag-heading`；`heading` 的 `--min-chunk-size` 為 N 時是 `rag-heading-minN` |
| `--embedding-base-url` | `http://127.0.0.1:8001/v1` |
| `--embedding-model` | `BAAI/bge-m3` |
| `--embedding-manifest` | `.server/embedding-manifest.json` |
| `--embedding-concurrency` | 8 |
| `--qdrant-url` | `http://127.0.0.1:6333` |
| `--corpora-file`、`--corpora-dir` | `corpora.toml`、`.corpora` |
| `--rag-dir` | `.rag` |
| `--runs-dir` | `runs` |

每個 embedding 請求只送一段文字，所以回應的 `usage.prompt_tokens` 就是那個 chunk 的 token 數（含開頭與結尾的特殊 token），寫在 Qdrant 的 payload 與 run record 的分布中，用來確認沒有 chunk 超過模型的輸入上限。同時送出的請求數是 `--embedding-concurrency`。在 M1 Pro 上，一次送 64 段與 8 個請求各送一段的吞吐量相同（約每秒 4,700 個 token）。

Qdrant 中每個 point 的 payload 是 `corpus`、`doc_id`、`path`、`title`、`chunk_index`、`start`、`end`、`headings`、`tokens` 與 `text`，point ID 是建立時的流水號。

`rag index` 另外寫出兩種檔案（不納入版控）：

- `.rag/<collection>/index.json`：索引的描述，內容是建立這個索引的 `run_id`、語料與 commit、解析與切塊設定（切塊方式與它的規則、上限或長度、重疊）、embedding 模型與設定、embedding server 的 manifest、Qdrant 版本、distance 與向量維度，以及總數。`rag ask` 讀它，並嵌入自己的 run record。
- `.rag/<collection>/documents/<語料>.jsonl`：每份文件一行，內容是 `doc_id`、`title`、canonical text、標題（位置、層級、文字）與丟棄的項目。Chunk 的位置以這裡的文字為準。

## 檢查切塊

```bash
uv run rag chunk-stats
uv run rag chunk-stats --collection rag-heading
```

`rag chunk-stats` 從 Qdrant 讀回一個索引全部 point 的 `corpus`、`doc_id`、`start`、`end` 與 `tokens`（不讀向量），依語料印出：chunk 數、字元數與 token 數的分布（最小、p10、p50、p90、最大）、短於 100 個字元的 chunk 數、只有一行標題（其後只有空白）的 chunk 數、因長於上限而切開的區塊數（依表格、程式碼、段落分類，`character` 是在字元處切開的片段數），`min_size` 大於 0 時短 chunk 的去向（`merged` 是合併的次數，`kept_no_allowed_neighbour` 與 `kept_over_cap` 是最後仍然太短的 chunk：沒有可以合併的鄰居，或可以合併的鄰居都會使它超過上限），以及每份文件中沒有被任何 chunk 涵蓋的字元數（`gap`）與被涵蓋不只一次的字元數（`overlap`）。它也以 `index.json` 記錄的切塊設定重新切一次 `.rag/<collection>/documents/` 的文件，比對切出的範圍與 Qdrant 中的範圍。

有下列任一情況時結束碼為 1：重新切出的範圍與 Qdrant 中的不同、有字元不在任何 chunk 中、不重疊的切塊方式有重疊、某個 chunk 的 token 數超過 embedding 模型的輸入上限。需要 Qdrant，不需要 embedding server。

## 提問

```bash
uv run rag ask "How do I split an array into groups of a given size?"
uv run rag ask "如何限制容器可以使用的 CPU 與記憶體？" --corpus kubernetes -k 8
```

`rag ask` 印出檢索到的段落（編號、分數、`doc_id [start:end]`、標題階層與全文），接著串流印出回答，最後列出每個編號是否被引用，以及各階段的耗時。`--corpus` 只從一份語料檢索，不指定時從全部語料檢索；結果只列出 chunk 各自的語料，不跨語料平均。

| 旗標 | 預設值 |
| --- | --- |
| `--collection` | `rag-paragraph` |
| `--corpus` | 不限 |
| `-k` | 5 |
| `--strategy` | `hybrid` |
| `--rerank`／`--no-rerank` | 重排序開啟 |
| `--depth` | 200（第一階段每個排名取的段落數，`hybrid` 的兩個排名各取這麼多再合併） |
| `--base-url` | `http://127.0.0.1:8000/v1` |
| `--model` | `mlx-community/Qwen2.5-7B-Instruct-4bit` |
| `--max-tokens` | 512 |
| `--temperature` | 0.0 |
| `--repetition-penalty` | 1.05（2026-12-05 起；之前不送）；給了數字就在每個請求帶這個值，`server` 不送（套用 server 的預設，與之前相同），見[取樣參數的預設值](runs.md#取樣參數的預設值) |
| `--source-label` | `start`：每個來源的標籤是段落開頭所在的標題階層，與加入這個選項之前相同；`covered` 另列出段落內開始的小節，見[段落的標籤](generation-eval.md#段落的標籤) |
| `--server-manifest` | `.server/manifest.json` |

檢索與 `rag eval-retrieval` 共用同一個 `Retriever`，策略旗標（`--rerank-top`、`--rrf-k`、`--bm25-k1`、`--bm25-b`、`--reranker-base-url`、`--reranker-model`、`--reranker-manifest`、`--rerank-cache`、`--no-rerank-cache`）的意思見[「檢索策略」](retrieval-eval.md#檢索策略)。重排序開啟時需要重排序伺服器（port 8002）；`--strategy dense --no-rerank` 是原本的行為（Qdrant 精確搜尋）。其餘的 `--embedding-*`、`--qdrant-url`、`--rag-dir`、`--runs-dir` 與 `rag index` 相同。LLM 是 `scripts/serve-vllm-metal.sh` 或 `scripts/serve-sglang.sh` 以預設值在 port 8000 啟動的 server，`rag ask` 只用 OpenAI 相容 API，不在意是哪個引擎。

Dense 的搜尋是精確搜尋（`"params": {"exact": true}`），以 cosine 相似度掃過全部向量，不經過 HNSW 索引。問題原樣送去 embedding：bge-m3 的模型卡說明 dense 檢索的問題與段落都不需要加指令前綴。

Prompt 是 `src/onprem_llm_evals/rag/prompt.py` 中手寫的模板，system message 依問題的語言二選一：問題含任何中日韓文字時用繁體中文寫的那一則，否則用英文那一則。兩則都要求只根據編號的來源回答、在每個論點後以 `[1]`、`[2][3]` 引用；英文那一則要求以英文回答，中文那一則要求以台灣使用的繁體中文回答、不要用簡體中文。來源沒有答案時，兩則都要求只回一句固定的話，英文是 `The sources do not contain the answer.`，中文是 `資料來源中沒有答案。`，程式以完全相同的字串判斷模型是否放棄回答。只用一則英文 system message、在其中寫出中文規則時，Qwen2.5-7B 連英文問題也以中文回答，所以分成兩則。User message 依序列出 `[n] <語料>: <路徑> > <標題階層>` 與段落文字，最後是問題；`--source-label covered` 時標籤另有段落內開始的小節（見[段落的標籤](generation-eval.md#段落的標籤)）。回答中的 `[n]`、`[n][m]`、`[n, m]` 都算引用，但程式碼區塊、行內程式碼，以及緊接在英文字母、底線、`]` 或 `)` 之後的方括號（例如 `deep[0]`、`a[0][1]`、`fn()[0]`）不算；緊接在數字之後的算（`預設是 5[1]`）。引用了不存在的編號時另外列出。兩則 system message、來源與 user message 的模板合起來計算 SHA-256，寫進 run record。

開始前，`rag ask` 確認三件事，不符合時結束碼為 2：embedding server 提供的模型與建立索引時相同，兩邊 manifest 的模型 revision 相同，Qdrant 的 point 數等於 `index.json` 記錄的數目。使用 BM25 時另外確認從 Qdrant 讀回的 point 數相同；重排序時確認重排序伺服器提供該模型。

## 驗證搜尋

```bash
uv run rag verify-search
uv run rag verify-search -k 20 --question "react=What is a ref?" --question "What is a Pod?"
```

`rag verify-search` 從 Qdrant 讀回全部的向量，對每個問題以純 Python 計算 cosine 相似度的 top-k，與 Qdrant 精確搜尋的結果比較，限定問題的語料與不限語料各比一次。兩邊的分數要逐名次相同（差在 1e-5 以內），point ID 也要逐名次相同，但分數差在 1e-5 以內的並列可以互換。一組並列的 point 可能跨過第 k 名（例如 Kubernetes 參考頁中文字相同的 chunk），這時 Qdrant 取哪幾個都對，所以純 Python 那邊也列出第 k 名之後、與第 k 名分數差在 1e-5 以內的 point，Qdrant 回傳其中任何一個都算相符；不是並列的 ID 或分數不同仍算不符。全部相符時結束碼為 0，否則為 1。預設的 8 個問題涵蓋四份語料，其中 3 個是繁體中文；`--question` 可以寫成 `<語料>=<問題>`。

## 紀錄

`rag index` 與 `rag ask` 每次執行都寫一筆 run record 與 trace，`runs list` 與 `runs diff` 照常可用。`runs diff` 不比對 manifest 的 `started_at`。

`rag index` 的 `run.json`：

| 欄位 | 內容 |
| --- | --- |
| `environment.client` | 與 `chat` 相同 |
| `environment.embedding_server` | embedding endpoint 的事實與 manifest，格式與 `environment.server` 相同 |
| `environment.vector_db` | Qdrant 的 port、版本與 commit（`GET /`） |
| `workload.index` | 語料（名稱、repo、commit、路徑、格式、授權）、解析器、切塊設定、embedding 設定（模型、問題與段落的前綴、模型的輸入上限、輸入內容、向量維度）、distance |
| `workload.embedding_concurrency` | 同時送出的 embedding 請求數 |
| `results.corpora[]` | 每份語料的文件數、chunk 數、原始與 canonical text 的字元數、丟棄的項目與次數、chunk 的字元數與 token 數分布（最小、p50、p95、最大）、四個階段的耗時 |
| `results.totals` | 文件數、chunk 數、Qdrant 的 point 數、四個階段的總耗時、全部 chunk 的 token 數分布 |
| `results.embedding_*_per_s` | embedding 階段的 chunk 與 token 吞吐量 |

Trace 的根是 `rag.index`，每份語料一個 `rag.corpus`，底下是 `rag.parse`、`rag.chunk`，以及每 256 個 chunk 一組的 `rag.embed` 與 `rag.write`。

`rag ask` 的 `run.json`：

| 欄位 | 內容 |
| --- | --- |
| `environment.server` | LLM endpoint 的事實與 manifest，與 `chat` 相同 |
| `environment.embedding_server`、`environment.vector_db` | 同上；`vector_db` 另有 collection 的 point 數 |
| `environment.reranker_server` | 重排序時：重排序伺服器的事實與 manifest |
| `workload.question` | 問題 |
| `workload.index` | `index.json` 中會影響結果的部分：建立索引的 `index_run_id`、語料與 commit、解析器、切塊設定、embedding 設定、distance 與維度、文件數、chunk 數與 point 數（`counts`，不含建立索引的耗時），以及建立索引時的 embedding server manifest |
| `workload.retrieval` | `k`、`corpus`、`depth`、distance、搜尋參數（`exact: true`）、問題的前綴、策略與它全部的設定（`strategy`，與 `eval-retrieval` 相同）；重排序時另有 `rerank_cache`（`on` 或 `off`），因為快取命中會改變記錄的耗時 |
| `workload.prompt` | 模板全文與 SHA-256、兩句放棄回答的句子（`abstention`）、選擇 system message 的規則，以及標籤的方式（`source_label`：名稱與意思；沒有這個欄位的舊紀錄是 `start`） |
| `workload.request` | LLM 請求的參數，與 `chat` 相同 |
| `results.retrieved[]` | 每個來源的名次（`rank`，即 prompt 中的編號）、point ID、分數、語料、`doc_id`、`start`、`end`、標題階層與 token 數；重排序時另有 `first_stage_rank` 與 `first_stage_score` |
| `results.answer`、`results.cited`、`results.cited_unknown` | 回答、引用的編號、引用了但不存在的編號 |
| `results.durations` | 各階段的毫秒數，從 trace 讀出，定義見[「生成評測」的階段耗時](generation-eval.md#階段耗時) |
| `results.requests[]` | LLM 請求的結果，與 `chat` 相同 |
| `results.rerank_cache` | 使用重排序快取時：路徑與命中、未命中的數目 |

Trace 的根是 `rag.ask`，底下依序是 `rag.embed_query`（屬性有問題的 token 數）、`rag.retrieve`（範圍、語料、深度、策略、取回的數目，其下依策略有 `rag.dense`、`rag.bm25` 與 `rag.fuse`）、重排序時的 `rag.rerank`，以及 `chat.completions`（與 `chat` 的 span 樹相同）。BM25 讀 point 的 `rag.read_points` 是另一棵樹。
