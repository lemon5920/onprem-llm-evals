# 生成評測

生成評測的指令、紀錄、確定性檢查（含繁體中文用字檢查）、階段耗時、報告與比較，以及 LLM judge。量測結果見[生成評測的結果](results/generation.md)。

以預設 pipeline 回答題庫的每一題，把之後評分（以關鍵事實與 LLM judge）所需的一切寫進 run record，並從 trace 分出每個階段的耗時。這是品質評測與耗時歸因，不是效能評測：一次只問一題，不量吞吐量。

```
rag eval-generation         每題：embedding → 檢索策略 → 一種範圍的 top-k → prompt → LLM（:8000）→ run record
rag eval-generation-report  確定性檢查、檢索命中表與階段耗時表（離線）
rag eval-answers            列出某一格的題目、回答、段落與 trace（離線）
rag eval-generation-compare 並列同一題庫的兩次生成執行：回答、judge 的結果、decode 耗時（離線）
rag eval-labels             每個答案段落的標籤是否指到答案所在的小節，與 covered 標籤的預覽（離線）
```

## 執行

```bash
uv run rag eval-generation --no-rerank-cache
uv run rag eval-generation --scope all -k 8
```

需要 LLM server、embedding server、重排序伺服器（預設策略）與 Qdrant。開始前的檢查與 `eval-retrieval` 相同（題庫以 `check` 的規則驗證，embedding 模型、revision 與 point 數要與索引相符），另外檢查 LLM server 的 manifest。之後依題庫順序一次一題：問題原樣 embedding，以策略在一種範圍檢索，取前 k 個段落組成 prompt（system message 依問題的語言選擇，見[「提問」](rag.md#提問)），以串流送出生成請求。

| 旗標 | 預設值 |
| --- | --- |
| `--collection` | `rag-paragraph` |
| `--strategy`、`--rerank`／`--no-rerank` | `hybrid`，重排序開啟 |
| `--depth` | 200 |
| `-k` | 5，交給模型的段落數 |
| `--scope` | `corpus`（只從題目的語料檢索）；`all` 不限語料 |
| `--max-tokens` | 512 |
| `--temperature` | 0.0 |
| `--repetition-penalty` | 1.05（2026-12-05 起；之前不送）；給了數字就在每個請求帶這個值，`server` 不送（套用 server 的預設，與之前相同），見[取樣參數的預設值](runs.md#取樣參數的預設值) |
| `--source-label` | `start`：每個來源的標籤是段落開頭所在的標題階層，與加入這個選項之前相同；`covered` 另列出段落內開始的小節，見[段落的標籤](#段落的標籤) |
| `--bank` | `questions/retrieval.jsonl` |

其餘旗標與 `rag ask` 相同。`--no-rerank-cache` 讓每一對都送給重排序伺服器；量耗時的執行要用它，因為快取命中的時間不是重排序的時間。

## 紀錄

`rag eval-generation` 的 `run.json`：

| 欄位 | 內容 |
| --- | --- |
| `environment` | `client`、`server`（LLM）、`embedding_server`、`vector_db`，重排序時另有 `reranker_server`，與 `rag ask` 相同 |
| `workload.questions`、`workload.index` | 與 `eval-retrieval` 相同 |
| `workload.retrieval` | `depth`、distance、搜尋參數、問題的前綴、策略與設定、`k`、範圍（`scope`：名稱與意思）；重排序時另有 `rerank_cache`（`on` 或 `off`）。檢索結果不受快取影響，但 `rerank_ms` 受影響，所以與 `eval-retrieval` 不同，這裡把它當成 workload 的設定，`runs diff` 會顯示 |
| `workload.prompt` | 與 `rag ask` 相同 |
| `workload.request` | 生成請求的參數（模型、`max_tokens`、`temperature`、串流，以及送出的 `repetition_penalty`：預設 1.05，`--repetition-penalty server` 時沒有） |
| `workload.concurrency` | 1：一次一題 |
| `workload.scoring` | 「段落含有答案」的定義、答案集合的定義、每項確定性檢查的定義、簡體字表的字數；2026-12-05 起另有 `zh_tables`：寬字表、字形對照與大陸用語表各自的檔案、筆數、SHA-256 與來源，用語表另記三類的筆數 |
| `observations.memory` | 開始時、每 25 題與結束時的可用記憶體百分比與 swap 用量；是觀察值，`runs diff` 不比對 |
| `results.questions[]` | 每題的 ID、語料、語言、題型、`names_api`、`variant_of`、問題與答案段落，以及下表的欄位 |
| `results.rerank_cache` | 使用重排序快取時：路徑與命中、未命中的數目 |

每題的欄位：

| 欄位 | 內容 |
| --- | --- |
| `trace_id` | 這一題的 trace：每題是一棵獨立的樹，根是 `rag.question` |
| `query_tokens` | 問題的 token 數 |
| `passages[]` | 交給模型的 k 個段落，依 prompt 中的編號（`rank`）：point ID、分數、`doc_id`、`start`、`end`、token 數，重排序時另有第一階段的名次與分數 |
| `gold_in_passages` | 這 k 個段落是否含有答案段落，以嚴格命中的標準（`score.py`）判斷：`direct` 只看 `direct` 段落，`all` 看全部段落 |
| `answer`、`cited` | 完整的回答、引用的編號（規則與 `rag ask` 相同） |
| `finish_reason`、`prompt_tokens`、`completion_tokens`、`chunks`、`error` | 生成請求的結果 |
| `durations` | 各階段的毫秒數，見下面的階段耗時 |
| `rerank` | 重排序時：這一題要評分的段落數（`pairs`）與實際送給伺服器的數目（`scored`），其餘來自快取 |

embedding、Qdrant 或重排序伺服器在某一題失敗時（HTTP 錯誤、逾時），那一題的 `error` 記為 `retrieval: <例外類型>: <訊息>`，`passages` 是空的，不送生成請求，其餘的題目照常執行，最後照樣寫出 run record，結束碼為 1；生成請求失敗時也一樣只記在那一題。

段落的文字不寫進紀錄：以 `doc_id`、`start`、`end` 從 `.rag/rag-paragraph/documents/` 取得，與 `eval-misses` 相同；`workload.index.index_run_id` 指出是哪一個索引。

## 確定性檢查

`eval-generation-report` 與 `eval-answers` 從紀錄計算以下檢查，不用任何模型：

| 檢查 | 通過的條件 |
| --- | --- |
| `answered` | 請求成功、回答不是空的，且沒有因為 `max_tokens` 而停止（`finish_reason` 不是 `length`） |
| `abstained` | 回答含有兩句放棄回答的句子之一 |
| `citations_in_range` | 每個引用的編號都在 1 到 k 之間（沒有引用時算通過） |
| `cites_direct_gold` | 被引用的段落（只算 1 到 k 的編號）以嚴格命中的標準含有一段 `direct` 答案 |
| `chinese` | 只對繁體中文題：程式碼以外至少有一個中日韓文字，且中日韓文字數不少於拉丁字母組成的詞數（沒有反引號的 API 名稱算一個詞） |
| `no_simplified` | 只對繁體中文題：程式碼以外沒有用到簡體字表中的字 |
| `no_simplified_wide` | 只對繁體中文題：程式碼以外沒有用到寬字表中的字（2026-12-05 起） |
| `no_mainland_clear` | 只對繁體中文題：程式碼以外沒有標為「明確」的大陸用語（2026-12-05 起） |
| `no_mainland_disputed` | 只對繁體中文題：程式碼以外沒有標為「有爭議」的大陸用語（2026-12-05 起） |

只對繁體中文題的檢查不計回答是空的題目（請求失敗），所以那幾欄的適用題數可能少於繁體中文題數。後三項與 `no_simplified` 並列，不取代它；它們也從紀錄中的回答計算，所以之前的紀錄也能算。

簡體字表在 `src/onprem_llm_evals/rag/language.py`，是手寫的 228 個常用簡體字與其繁體字（例如 这／這、组／組），只收台灣書寫時一律寫成繁體的字；台灣也會單獨使用的字（后、里、并、么、着、干、只、台）不收。表遠不完整，所以 `no_simplified` 不通過的題數是用了簡體字的回答數的下限，通過不代表回答一定是繁體字。表只看字形，不看用語：以繁體字寫的中國大陸用語（例如「組件」而不是「元件」）不會被抓到。這張表與 `no_simplified` 的定義和數字維持不變。

**寬字表**（`no_simplified_wide`）：`src/onprem_llm_evals/rag/zh/simplified.tsv`，3,820 字，由 `scripts/build-zh-tables.py` 從 [OpenCC](https://github.com/BYVoid/OpenCC) ver.1.4.2（commit `025f371`，Apache-2.0，授權全文在同一資料夾的 `OPENCC-LICENSE`）的字典產生，檔頭記著規則與來源版本。

- **來源**：`STCharacters.txt`（簡體字對繁體字）的 4,012 個字。選 OpenCC 而不是 Unicode Unihan 的 `kTraditionalVariant`，原因是 Unihan 對許多常用簡體字（例如这、过、会）把字本身也列為繁體異體，以「繁體形與自己不同」為準會漏掉它們（舊表的 228 字中漏 75 字）；Unihan 在 GitHub 上的檔案也是審議中的草稿，不是發行版。
- **規則**：OpenCC 沒有把它本身也列為繁體字的字，才算只在簡體使用。這條規則排除 203 字（例如后、里、台、只、干）。
- **再排除**：`TWVariants.txt` 中台灣的標準字形 8 字（么峰床灶痴秘粽群），以及手動排除的 2 字（并：台灣標準字體把它當並、併的異體並用於并州；苧：OpenCC 把它當苎的繁體，台灣寫苧麻）。着不在 `STCharacters.txt` 中，所以本來就不收。
- **手動放回**：被規則排除的 203 字中，有 21 字在台灣只有罕用或古義（部首、姓、地名），現代文字不用：万广据极确种挂价厂叶愿柜苹适筑帘蜡腊杠蚝党。前 6 字是舊表已收的字，挂是已知漏掉的字。每字的理由寫在產生腳本與檔頭。
- **與舊表的關係**：舊表的 228 字都在寬字表中。測試檢查題庫的 30 題繁體中文題與繁體中文 system message 都沒有用到寬字表的字。

**大陸用語**（`no_mainland_clear`、`no_mainland_disputed`）：`src/onprem_llm_evals/rag/zh/mainland_terms.tsv`，838 筆：722 筆明確、67 筆有爭議、49 筆阻擋詞。

- **來源**：OpenCC 的 `TWPhrases.txt`（大陸用語對台灣用語，例如 字段→欄位）805 筆，不收單字的 13 筆。另外手動加入 18 個詞（例如 返回、獲取、實現、示例、自定義、依賴項）與 15 個阻擋詞。
- **標記規則**：
  - **阻擋詞**：OpenCC 的台灣用語第一個就是這個詞本身（例如 數字、預設、海內存知己），即 OpenCC 預設不轉換。只用來佔住字元、讓詞中的子字串不被誤認，不列出。
  - **有爭議**：OpenCC 把這個詞也列在台灣用語中但不在第一位（例如 數據→資料 數據、對象→物件 對象），或在產生腳本的 `DISPUTED` 清單（43 個詞）中（台灣在某個意思上也常用，例如 文件、項目、參數、設置、添加），或是手動加入時就標為有爭議的詞（例如 返回、獲取、實現）。
  - **明確**：其餘的詞。
- **比對方式**：
  - 先把回答（程式碼區塊與行內程式碼除外）逐字換成台灣的繁體字形（`traditional.tsv`，由 OpenCC 的 `STCharacters.txt` 與 `TWVariants.txt` 產生），所以「数据」與「數據」都認；
  - 再從左到右、每個位置取最長的詞。所以「數字段落」中的「數字」是阻擋詞，「字段」不會被誤認；「強調用法」中的「強調」同理；「用戶體驗」整個算一個明確用語，不算有爭議的「用戶」。
  - 沒有斷詞，跨詞邊界的誤判仍可能發生。
- **兩類分開計**：有爭議的詞在台灣的某些用法是正確的，所以兩類分開計，不加成一個總數。測試檢查題庫的繁體中文題與 system message 沒有明確用語；有爭議的詞在其中出現（題目用了項目與參數，system message 用了文件與支持）。

表的產生不連網、不用任何轉換或斷詞的套件；`scripts/build-zh-tables.py` 讀下載的 OpenCC 字典資料夾，再執行一次應得到相同的檔案。

## 階段耗時

每題的 trace 是一棵樹：`rag.question` 底下是 `rag.embed_query`、`rag.retrieve`（其下 `rag.dense`、`rag.bm25`、`rag.fuse`）、`rag.rerank` 與 `chat.completions`（其下 `http.response_headers` 與 `http.response_body`，後者每個 SSE 事件是一個 `chunk` event）。`durations` 從這棵樹讀出：

| 欄位 | 定義 |
| --- | --- |
| `embed_ms` | `rag.embed_query` |
| `retrieve_ms` | `rag.retrieve`，第一階段檢索的全部 |
| `dense_ms`、`bm25_ms`、`fuse_ms` | Qdrant 搜尋、BM25 排名、RRF 合併；策略沒有的階段不記 |
| `rerank_ms` | `rag.rerank`：送出重排序請求到收到分數；讀寫快取不在其中，所以全部命中快取時接近 0 |
| `generate_ms` | `chat.completions`：送出生成請求到讀完回應 |
| `prefill_ms` | 送出生成請求到第一個含文字的 chunk 到達（即 TTFT，含 prompt 的 prefill；請求新開連線時也含連線時間） |
| `decode_ms` | 第一個到最後一個含文字的 chunk |
| `total_ms` | `rag.question` |

階段耗時表的每一列是一個階段，或一個階段扣掉其中已列出的部分：`retrieve, rest`（第一階段扣掉搜尋、BM25 與合併）、`generate, rest`（生成扣掉 prefill 與 decode，主要是最後一個 chunk 之後的 usage 與 `[DONE]`）、`other`（總時間扣掉 embedding、檢索、重排序與生成，即組 prompt 等）。所以每題各列相加等於總時間。每列印出題數、平均、中位數、p90（nearest-rank）與佔比；佔比是這一列在所有題目上的總和除以所有題目總時間的總和。

## 報告與列出題目

```bash
uv run rag eval-generation-report <run_id>
uv run rag eval-generation-report <run_id> --wording
uv run rag eval-answers <run_id> --language zh-TW --check no_simplified=false
uv run rag eval-answers <run_id> --hit yes --check cites_direct_gold=false --corpus react
uv run rag eval-answers <run_id> --hit no --check abstained=false --trace
```

`eval-generation-report` 先印出策略、k、範圍與模板雜湊，再印出三張表：確定性檢查（每份語料的每種語言、語料內合計、每種語言跨語料，以及全部；每格是通過數／適用題數）；交給模型的 k 個段落是否含有 `direct` 答案（`hit`）與回答的情況：命中時放棄回答的題數與引用了答案段落的題數，沒命中時放棄回答的題數與沒有放棄、照常回答的題數，接著是以全部段落計算的（嚴格）命中數，最後一欄 `loose hit` 是寬鬆命中的題數（2026-12-05 起，見下面 `eval-judge-report` 的說明）；以及階段耗時表。有任何重排序的段落來自快取時，表下另印一行說明，因為那時的重排序耗時不是伺服器的延遲。`--wording` 另外逐題列出繁體中文題的回答被舊表、寬字表抓到的字，以及明確與有爭議的用語（寫成「回答中的寫法→台灣用語」），並印出每一類抓到的題數。

`eval-answers` 列出某一格的題目，條件可以組合：`--corpus`、`--language`、`--hit yes|no`（以 `--gold`，預設 `direct`）、可重複的 `--check 名稱=true|false`。每題印出 ID、`trace_id`、命中情況、`finish_reason`、token 數、各項檢查、k 個段落（標出被引用的）、各階段耗時與完整的回答；`--trace` 另外從 `trace.jsonl` 印出這一題的 span 樹與每個 span 的耗時。

## 比較兩次生成執行

```bash
uv run rag eval-generation-compare <run_a> <run_b>
uv run rag eval-generation-compare <run_a> <run_b> --judge-a <run_a 的 judge_run> --judge-b <run_b 的 judge_run>
```

`rag eval-generation-compare` 並列同一題庫（SHA-256 相同）的兩次 `eval-generation`，用在只差一項設定的兩次執行，例如換了權重或送了不同的取樣欄位。它只讀紀錄，不呼叫模型。印出的內容依序是：

- 每次執行的模型與權重（manifest 的 `quantization` 與 `torch_dtype`；沒有 manifest 時記為 unknown）、請求送出的欄位（含 `repetition_penalty`）、prompt 模板的雜湊與標籤方式，以及 manifest 記下的 server 取樣預設值（沒有記錄時寫明）。
- 輸入模型的內容是否相同：前 k 段（每段的名次、文件、起訖位置）相同的題數，以及 prompt token 數相同的題數；不同時列出題目 ID。
- 回答逐字相同的題數，以及不同的題目 ID（前 30 個）。
- 兩邊都給了 judge 執行時：兩邊各類結果（`correct`、`wrong`、`abstained`、`unjudged`、`no_answer`）的題數，以及結果改變的題目，依「A 的結果 → B 的結果」分組。每個 judge 執行必須是判斷對應那次生成執行的；只給一邊時拒絕執行。
- 每題的 decode 毫秒（平均與中位數）、completion token 數的平均、每個 token 的 decode 毫秒的中位數（decode 時間除以 completion token 數減 1：decode 從第一個文字 chunk 算到最後一個），以及每題總時間的平均。

## 段落的標籤

每個交給模型的段落前有一行標籤，以 `rag ask` 與 `rag eval-generation` 的 `--source-label` 選擇：

| `--source-label` | 標籤 | 例子 |
| --- | --- | --- |
| `start`（預設） | `<語料>: <路徑> > <段落開頭所在的標題階層>`，與加入這個選項之前相同 | `lodash: doc/README.md > … > _.create(prototype, [properties]) > Example` |
| `covered` | `start` 的標籤，再加上 ` \| then: ` 與段落內開始的小節 | 上例再加 ` \| then: _.defaults(object, [sources]) \| _.defaultsDeep(object, [sources])` |

`covered` 的規則：

- **列哪些小節**：標題在段落內開始（在段落的第一個字之後），而且不在另一個這樣的小節之內。段落開頭就是一個標題時，那個標題已在開頭的標題階層中，不再列。在段落內進入上一層的小節時（例如從一個函式的 `Example` 進到下一個函式，或從 `Usage` 進到 `Troubleshooting`），列的是那個上層小節的標題，它底下的小節不列。
- **太多時**：最多列 4 個，其餘寫成 `+N more`。超過 4 個時留下層級最高（`#` 最少）的，同層級時留前面的，留下的依文件順序列出；所以一個函式自己的 `Since`、`Arguments`、`Returns` 不會把下一個函式擠掉。
- **雜湊**：`start` 的模板與雜湊與之前逐位元組相同。`covered` 的模板在原本的模板之後加上一段標籤規則的說明，所以雜湊不同，`eval-generation-compare` 看得出兩次執行的標籤不同。
- **紀錄**：`workload.prompt.source_label` 記名稱與意思；`eval-generation-report` 的第一行與 `eval-generation-compare` 都印出它。

段落文字本身含有段落內的標題行（canonical text 保留 Markdown 的標題），所以模型看得到段落中間開始的小節；`covered` 改的只是標籤那一行。

兩種標籤在 VM 上的比較見 [2026-12-07 在 VM 上比較段落的標籤](results/generation.md#2026-12-07-在-vm-上比較段落的標籤)：標籤不符的題目，引用率幾乎沒有改變。

### 標籤是否指到答案

```bash
uv run rag eval-labels <generation_run>
uv run rag eval-labels <generation_run> --examples 3 --list all
```

`rag eval-labels` 只讀一次 `eval-generation` 的紀錄與 `.rag/<collection>/documents/` 的標題，不呼叫模型：

- **對象**：交給模型的段落中有 `direct` 答案、有回答（`answered`）而且沒有放棄的題目。
- **答案段落**：與某個 `direct` 答案段落重疊的那幾段。答案的位置是答案段落在這一段內的第一個字。
- **不符**：答案所在的標題階層中，有標題是在這一段內才開始的，也就是 `start` 標籤沒有寫到答案所在的小節。一段含有多個 `direct` 答案時，只要有一個在標籤寫到的小節內就不算不符。
- **一題有多個答案段落時**，三種算法：`all`（每一段都不符）、`top`（名次最前的答案段落不符）、`any`（至少一段不符）。
- **引用**：回答引用了這一題的任一個答案段落。

印出每種算法下，不符與其餘兩組各自「有引用／題數」，全部與各語料；接著是 `covered` 標籤的離線預覽：多少段落的標籤會改變、prompt 增加多少字元（字元數，不是 token 數），以及不符的答案段落中，`covered` 標籤寫到「段落內開始的最外層小節」與「答案本身所在的小節」的各有幾段。`--examples N` 每個語料列出 N 個不符的段落與前後兩種標籤，`--list <算法>` 列出那種算法下不符的題目。

## 判斷答案是否正確（LLM judge）

```bash
uv run rag eval-judge <generation_run> --model Qwen/Qwen2.5-14B-Instruct-AWQ --control questions/judge-control.jsonl
uv run rag eval-judge-report <judge_run> --labels questions/judge-labels.jsonl
uv run rag eval-judge-report <judge_run> --against <另一次 judge_run>
uv run rag eval-answers <generation_run> --judge <judge_run> --outcome wrong --hit yes
```

`rag eval-judge` 讀一次 `eval-generation` 的紀錄與 `questions/facts.jsonl`，對每個回答的每個關鍵事實問 judge 模型一個問題（LLM server 在 port 8000，`--model` 必填）：回答是否說出這個事實。judge 只看到問題、事實與回答，看不到段落；繁體中文題以它所翻譯的原題的英文事實判斷。prompt 是手寫的，temperature 0，`--max-tokens` 預設 128，`--repetition-penalty` 預設 1.05（2026-12-05 起，見[取樣參數的預設值](runs.md#取樣參數的預設值)），回覆必須剛好是兩行：

```
VERDICT: STATED 或 NOT_STATED 或 CONTRADICTED
REASON: 一句話
```

`STATED` 是回答表達了事實的內容（任何措辭或語言，可以更詳細，明確示範它的程式碼也算，但要明確說出，含糊的提及不算）；`CONTRADICTED` 是回答說了與事實不相容的內容，包括對事實所回答的那一點給了另一個答案（另一個函式或選項、相反的是非、另一個值或行為），回答同時說出事實又說了不相容的內容時也是 `CONTRADICTED`；其餘是 `NOT_STATED`。回覆嚴格解析：多一行、少一行、大小寫不同、加了 markdown、或因 `max_tokens` 被截斷，都記為 `malformed`，不猜測。

每個回答的結果：

| 結果 | 條件 |
| --- | --- |
| `correct` | 每個事實都是 `STATED`，沒有 `CONTRADICTED` |
| `wrong` | 有事實是 `CONTRADICTED`（`contradicted`），或有事實不是 `STATED`（`incomplete`） |
| `abstained` | 回答只有放棄回答的那一句；由程式判斷，不問 judge |
| `unjudged` | 有事實的回覆是 `malformed` 或請求失敗 |
| `no_answer` | 生成請求失敗 |

回答了內容又接上放棄回答的句子時，以內容判斷，並標記 `abstention_appended`。run record 記錄 judge 的 server 與 manifest、生成執行的 run ID、事實檔的 SHA-256、prompt 全文與雜湊、請求參數，以及每個事實的判斷、理由、原始回覆、token 數與耗時。

`eval-judge-report` 印出結果與檢索的交叉表：每份語料的每種語言、語料內合計與全部，欄位是命中且正確、命中但錯、未命中且錯、未命中但正確、命中而放棄、未命中而放棄、`unjudged`（含 `no_answer`），以及接上放棄句子的題數；「命中」是交給模型的 k 個段落含有 `direct` 答案（嚴格命中）。2026-12-05 起，judge 紀錄對應的生成執行也在 `--runs-dir` 時，表下另印同一張表，以寬鬆命中代替嚴格命中，並列出由未命中變成命中的題目；生成執行不在時印一行說明。**寬鬆命中**是交給模型的 k 個段落中，有任一段落與任一段答案段落（`direct` 或 `indirect`）至少重疊一個字元，由紀錄中的答案段落與段落位置重算，所以之前的紀錄也能算。嚴格命中的表與數字不變。`--labels` 另外以標註集評分 judge：只計 judge 被問到的標註（只有放棄句子的回答由程式判斷，列為略過），印出一致率、Cohen's kappa、`malformed` 數、依標註類別與依語言的一致數、混淆表（列是標註、欄是 judge），以及依標註推得的回答結果與 judge 的結果相同的題數。標註的回答與 judge 判斷的回答 SHA-256 不同時拒絕計算。`--against` 比較同一批回答的另一次 judge 執行，印出相同的判斷數、相同的原始回覆數與相同的回答結果數。

`eval-answers --judge <judge_run>` 在每題下印出 judge 的結果與每個事實的判斷及理由，`--outcome` 只列出某種結果，可與 `--hit`、`--corpus`、`--language` 組合，列出交叉表任一格的題目（judge 執行必須是同一次生成執行的）。

標註集 `questions/judge-labels.jsonl`（納入版控）是評分 judge 的參考，涵蓋一次生成執行（`20261202T162432361Z-acede8`，關閉 prefix caching，可重現）的全部 150 個回答、190 個 (回答, 事實)。每一對由兩位互不知道對方結果、也看不到任何 judge 判斷的標註者獨立標註（標註者是模型，沒有人工逐條確認）（看到問題、事實、回答與事實的出處引文），不一致時由第三位判定。分兩批標註：先是分層抽出的 60 個回答（全部 18 題檢索未命中與全部放棄回答的題目，其餘依語料與語言以固定亂數種子抽樣），77 對中兩位一致 76 對（Cohen's kappa 0.964）；再是其餘 90 個回答，113 對中一致 112 對（kappa 0.913）。每批的兩位標註者不同，欄位 `labellers` 的 `A`、`B` 是該行的第一與第二位。合計 190 對中一致 188 對（kappa 0.951）；標註為 `stated` 168、`not_stated` 12、`contradicted` 10。每行記錄題目、事實、回答全文與其 SHA-256、標註與理由、兩位標註者的標註，以及 `resolution`（`agreed` 或 `third_pass`）。

標註高度不平衡，所以一致率本身不足以評分 judge：一個永遠回答 `STATED` 的 judge 在 judge 被問到的對上也有很高的一致率。`eval-judge-report --labels` 因此只計 judge 被問到的對（由程式判斷的只有放棄句子的回答另計並說明數目），並把每個數字與「永遠 STATED」的基準並列：三種判斷的一致率與 kappa、每一類的 precision（judge 判為這一類的對中，標註也是這一類的比例）與 recall（標註為這一類的對中，judge 也判為這一類的比例）、把 `not_stated` 與 `contradicted` 合併為「沒有說出」的二元判斷（這決定回答是否正確）的同樣數字，以及回答結果（`correct` 或 `wrong`）的一致率、precision 與 recall。標註涵蓋 judge 執行的全部回答時，另印出以標註決定每個回答的交叉表作為參考，以及 judge 與標註把同一題放在同一格的題數與不同的題目。

對照組 `questions/judge-control.jsonl`（納入版控，與標註分開）有 40 對刻意錯配的 (回答, 事實)：同一次生成執行中每份語料 10 個不是放棄句子的回答，各配上另一份語料的一個關鍵事實，所以正確的判斷必然是 `NOT_STATED`。`eval-judge --control questions/judge-control.jsonl` 另外判斷這 40 對，結果記在 run record 的 `results.control`，報告印出 judge 在對照組上判為 `STATED` 或 `CONTRADICTED` 的比例。`rag questions check` 也驗證對照組：欄位齊全、兩題都在題庫中且在不同語料、事實取自英文原題且文字相同、預期判斷是 `not_stated`、每個回答只出現一次。

對照組只適用於它所對應的那次生成執行：每一對記下回答所在的生成執行（`generation_run`，目前是 `20261202T162432361Z-acede8`）與回答的 sha256。同一個題庫的另一次生成執行，回答不同，對照組就不適用；判斷其他生成執行時不要加 `--control`。`eval-judge` 在送出任何判斷之前先比對：對照組的題目不在這次生成執行中，或回答的 sha256 不符時，立即以結束碼 2 停止，不寫紀錄，訊息寫出不符的對數與對照組是為哪一次生成執行做的。
