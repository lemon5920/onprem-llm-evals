# 檢索評測

題庫、關鍵事實、檢索評測的指令、策略、指標與紀錄。量測結果見[檢索評測的結果](results/retrieval.md)。

以固定的題庫量測檢索準確率。題庫的答案以文件與字元範圍標示，評分只看檢索到的段落的 `(doc_id, start, end)`，不看 chunk ID，也不假設切塊方式，所以任何切塊方式與檢索策略都以同一套題庫與同一套算法評分。這是品質評測：執行時間只記在 trace，不作為效能數字。

```
rag questions resolve   題庫中的引文 → 字元位置（離線）
rag questions check     題庫對照 .rag/<collection>/documents 驗證（離線）
rag eval-retrieval      每題 embedding 一次 → 兩種範圍各取 top-20 → 評分 → run record
rag eval-report         從 run record 的排名重算各表（離線）
rag eval-misses         列出某次執行在某個 k 沒有命中的題目（離線）
rag eval-compare        並列同一題庫的多次執行（離線）
rag eval-paired         逐題比較同一題庫的兩次執行，附符號檢定（離線）
rag eval-agree          逐個排名比較同一設定的兩次執行，例如在兩台機器上（離線）
```

## 題庫

題庫是 `questions/retrieval.jsonl`，一行一題。答案是文件 canonical text 中的一段，題庫同時保存字元位置與引文，解析器改變使文字移動時，`check` 會發現，不會悄悄以錯的段落評分。一題可以有多段答案，任一段單獨都足以回答。

| 欄位 | 內容 |
| --- | --- |
| `id` | 穩定的 ID：英文題是 `<語料>-NNN`，繁體中文題是 `<語料>-NNN-zh` |
| `corpus` | 題目所屬的語料，答案都在這份語料中 |
| `question` | 問題 |
| `language` | `en` 或 `zh-TW` |
| `type` | 題型，見下表 |
| `names_api` | 問題是否點名它問的 API 或頁面（例如 `_.debounce`、`isDirty`）；`false` 是只描述需求的問法 |
| `variant_of` | 繁體中文題所翻譯的英文題 ID，英文題為 `null`。翻譯題與原題的答案相同 |
| `answers[]` | 答案段落：`doc_id`、`start`、`end`、`source`、`grade`、`quote`（等於 canonical text 的 `[start:end]`） |

`source` 記錄段落的來源：

| `source` | 意思 |
| --- | --- |
| `authored` | 出題時寫下的段落，寫在任何檢索結果出現之前 |
| `pooled` | 某次執行的 top-10 中取到、能單獨回答問題的段落 |
| `review` | 審閱時補上的段落，不是從檢索結果的排名中取得 |

`grade` 記錄段落單獨讀時能不能回答問題：

| `grade` | 意思 |
| --- | --- |
| `direct` | 段落本身寫出答案，讀者不需要其他資訊 |
| `indirect` | 段落與題目相關，可以推出答案，但沒有直接寫出；或只回答兩部分問題中的一部分 |

`check` 要求每段都有 `grade`，且每題至少一段 `direct`。評分的主要答案集合是 `direct` 的段落。

2026-12-02 依官方文件網站（lodash.com、react.dev、react-hook-form.com、kubernetes.io）審閱了全部 120 題英文題與當時的 316 段答案：每段的文字都在官方網站上（一段 Kubernetes 詞彙表的段落在另一個網址），沒有題目不成立、沒有事實錯誤、沒有翻譯不忠實。審閱者把 76 段判為 `indirect`；其中 5 段唯一的理由是 API 名稱只出現在標題階層，或沒有列出程式碼寫法，題庫擁有者改判為 `direct`，最後是 245 段 `direct`、71 段 `indirect`（`pooled` 段落 137 段中 52 段 `indirect`，`authored` 177 段中 18 段）。`react-034` 與 `react-hook-form-023` 因此沒有 `direct` 段落，各補一段 `review`、`direct`：表格的表頭列到回答的那一列。之後補 `pooled` 段落時只加符合 `direct` 標準的段落。

題庫的建立順序如下。先寫好全部題目與 `authored` 段落並 commit，之後才對它跑檢索。同一件事常在文件的多個地方寫到，題庫沒列出的地方會被算成沒命中，所以在第一次執行後讀每題兩種範圍的 top-10，把能單獨回答問題的段落補成 `pooled`。補段落時只增加段落，不改題目文字、不刪題目、不刪 `authored` 段落；只有在 `authored` 段落本身是錯的時才修正。評測新的切塊方式或檢索策略時，第一次執行後也以同樣的標準讀它的 top-10 補一輪，否則只從基線結果補的段落會使比較偏向基線（見[「2026-12-02 的切塊比較」](results/retrieval.md#2026-12-02-的切塊比較)）。

每一輪補段落時讀過的段落都記在 `questions/judgements.jsonl`（納入版控），一行一個段落：`id`、`doc_id`、`start`、`end`（審閱者讀到的檢索段落範圍）、`round`、`standard`（`answers on its own` 或 `direct`）、`outcome`（`pooled` 或 `none`）、`spans`（從這個段落加入題庫的段落範圍）與 `reconstructed`。之後的一輪只讀不在帳上的段落：一題的候選段落若完全落在帳上同一題的某個段落之內就跳過，已含 `direct` 答案的段落也跳過。前三輪（基線、`paragraph` 與 `heading`、`heading` 的 `min_size` 200）是事後依各輪的候選規則、當時的 run 與題庫 commit 重建的，標為 `reconstructed: true`：後兩輪加入的 72 段都落在重建的段落內；第一輪（基線）加入的 70 段有 62 段落在重建的段落內，其餘 8 段當時審閱的範圍與重建的規則不同，所以基線那一輪的帳只是近似。之後每一輪直接記錄，包括沒有加入任何段落的候選段落。

看過結果之後，經題庫擁有者同意，做過兩項修改。第一項是表格列的答案：長於 400 字元的表格列段落（`authored` 與 `pooled` 都算）保留原本的起點（該列開頭的 `|`，所以名稱欄還在），終點提前到回答該題所需的最後一句，丟掉其後的附註、連結與程式碼；400 字元以內的列與不是表格列的段落不動。第二項是把審閱時在 top-10 以外找到的答案段落以 `review` 加入。兩項修改的清單與修改前後的分數記在 ticket #7 的報告中。

題型：

| `type` | 意思 |
| --- | --- |
| `definition` | 一個詞、選項、屬性或回傳值的意思，以段落文字寫出 |
| `table-row` | 定義寫在表格的一列中（props、選項、欄位），答案就是那一列 |
| `how-to` | 如何完成一件事，答案是步驟，或一段程式碼範例與它前面的說明 |
| `behavior` | 某個情況下會發生什麼：預設值、邊界情況、順序、副作用 |
| `caveat` | 文件提醒的限制、陷阱或規則 |

題庫有 150 題：`lodash`、`react`、`react-hook-form` 各 35 題英文與 10 題繁體中文翻譯，`kubernetes` 15 題英文（答案只取自手寫的 concepts 與 tasks 頁面，不取自自動產生的參考頁）。每份語料至少一半的英文題 `names_api` 為 `false`。

| 語料 | 英文 | 繁體中文 | `definition` | `table-row` | `how-to` | `behavior` | `caveat` | `names_api` 為 `false` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `lodash` | 35 | 10 | 3 | 0 | 12 | 14 | 6 | 20 |
| `react` | 35 | 10 | 3 | 3 | 9 | 9 | 11 | 21 |
| `react-hook-form` | 35 | 10 | 4 | 9 | 7 | 8 | 7 | 21 |
| `kubernetes` | 15 | 0 | 2 | 3 | 3 | 3 | 4 | 9 |

題型與 `names_api` 的欄位只計英文題；Lodash 的文件沒有表格，所以沒有 `table-row` 題。翻譯題與原題的答案相同，計入同一列會把那題算兩次，所以評測的主要數字只計英文原題（n 為 35、35、35、15，合計 120），翻譯題另以配對表與原題比較。

## 關鍵事實（參考答案）

`questions/facts.jsonl`（納入版控）是生成評測的參考答案，每題英文原題一行：`id` 與 1 到 3 個 `facts`。每個事實是一句簡短的英文，陳述正確的回答必須說到的一件事，並記錄支持它的 `direct` 答案段落（`support`：`doc_id`、`start`、`end`，以及一段 `quote`，必須是那段答案文字中的一段）。繁體中文題使用它所翻譯的原題的事實，不另外翻譯。

| 欄位 | 內容 |
| --- | --- |
| `id` | 英文原題的 ID |
| `facts[].fact` | 一句英文：一個論點（不以「和」連接兩件事），只包含問題問到的內容（換個說法的正確簡答不會因為少了細節而不符），保留問題所問的 API、選項名稱與值 |
| `facts[].support[]` | 支持這個事實的 `direct` 段落與其中的引文 |

寫法：事實只根據 `direct` 段落寫，不憑記憶；段落沒寫的事即使正確也不列。2026-12-02 寫好 120 題、154 個事實之後，由另一批審閱者逐題檢查每個事實是否被引文支持、是否是正確回答必要的、是否只有一個論點、換個說法的正確回答是否仍然符合，以及是否漏了必要的事實。120 題中 111 題不變，9 題修改（最後 153 個事實）：4 題的事實綁定文件的用字或某一種寫法（例如 `_.extend` 是 `_.assignIn` 的別名、`<React.Fragment key>` 與 `import { Fragment }`），3 題含有問題沒問的細節或例子，1 題漏了同樣正確的另一種做法（`<fieldset disabled>` 與 `readOnly`），1 題以 `failureThreshold * periodSeconds` 的公式要求只有一段段落寫出的說法。

| 語料 | 題數 | 事實數 | 1 個事實 | 2 個 | 3 個 |
| --- | --- | --- | --- | --- | --- |
| `lodash` | 35 | 40 | 30 | 5 | 0 |
| `react` | 35 | 47 | 23 | 12 | 0 |
| `react-hook-form` | 35 | 46 | 24 | 11 | 0 |
| `kubernetes` | 15 | 20 | 11 | 3 | 1 |

題庫引用四份語料的短句，來源與授權與語料相同：`lodash/lodash`（MIT）、`reactjs/react.dev`（CC BY 4.0）、`react-hook-form/documentation`（MIT）、`kubernetes/website`（CC BY 4.0），repo 與 commit 見 `corpora.toml`。

## 寫入與驗證題庫

```bash
uv run rag questions resolve
uv run rag questions check
```

寫題目時，答案只寫 `doc_id` 與 `quote`，不手打位置。`resolve` 在文件的 canonical text 中找引文，填上 `start` 與 `end`；引文不存在或出現不只一次時印出錯誤，該段保持未解析，引文要加長到唯一為止。已有位置的段落不動。`resolve` 也把每題英文題的答案複製到它的翻譯題。

`check` 離線驗證整份題庫與關鍵事實，有任何問題時結束碼為 1。題庫：ID 不重複、欄位齊全且值合法、文件存在於索引且屬於題目的語料、每段的 `quote` 等於 canonical text 的 `[start:end]`、同一題沒有重複的段落、`variant_of` 指向一題英文原題且兩題的語料、題型、`names_api` 與答案都相同。引文對不上時，訊息說明引文是否仍出現在該文件的其他位置（例如解析器改變使文字位移），可以據此重新定位。關鍵事實（`--facts`，預設是題庫旁的 `facts.jsonl`，不存在時印出一行說明、不檢查）：每題英文原題有 1 到 3 個事實、其他題目沒有、每個事實不是空的、每個 `support` 指向該題的一段答案且等級是 `direct`、`quote` 在那段答案的文字中。judge 的標註集（`--labels`，預設是題庫旁的 `judge-labels.jsonl`）：每行欄位齊全、題目在題庫中、`fact_index` 指向該題（翻譯題是其原題）的事實且文字相同、語言與題庫相同、`answer_sha256` 是回答的 SHA-256、標註是三種之一、兩位標註者的標註與 `resolution` 一致（`agreed` 時兩者相同且等於標註），同一個 (題目, 事實) 不重複。

兩個指令都讀 `.rag/<collection>/documents/`，`--collection`（預設 `rag-baseline`）、`--rag-dir`、`--bank` 可以覆寫。

## 執行評測

```bash
uv run rag eval-retrieval
uv run rag eval-retrieval --collection <其他索引> --rag-dir <其他目錄>
```

需要 embedding server 與 Qdrant，不需要 LLM server。開始前先以 `check` 的規則驗證題庫，不通過時不執行（結束碼 2）；embedding 模型、模型 revision 與 Qdrant 的 point 數也要與索引相符，檢查與 `rag ask` 相同。之後每題的問題原樣 embedding 一次，以同一個向量做兩次精確搜尋，各取 top-20：

- `corpus`：只從題目的語料檢索。
- `all`：不限語料，量測跨語料混淆。

最後印出各表並寫一筆 run record，`results` 中的指標以 `--gold`（預設 `direct`）計算。`--strategy` 選擇檢索策略（預設 `dense`，見下一節）。`--depth` 預設 20；比較 chunk 長度不同的切塊方式時要取得夠深（見下面的字元預算），例如 `--depth 100`。其餘的 `--collection`、`--embedding-*`、`--qdrant-url`、`--rag-dir`、`--runs-dir` 與 `rag index` 相同。

## 檢索策略

```bash
uv run rag eval-retrieval --depth 200                                   # dense
uv run rag eval-retrieval --depth 200 --strategy bm25
uv run rag eval-retrieval --depth 200 --strategy hybrid
uv run rag eval-retrieval --depth 200 --rerank                          # dense+rerank
uv run rag eval-retrieval --depth 200 --strategy hybrid --rerank        # hybrid+rerank
```

| 策略 | 做法 | 設定（旗標，預設值） |
| --- | --- | --- |
| `dense` | 問題的 embedding 以 Qdrant 精確搜尋（cosine），即原本的行為 | |
| `bm25` | 手寫的 Okapi BM25，對同一批 chunk 排名 | `--bm25-k1` 1.2、`--bm25-b` 0.75 |
| `hybrid` | `dense` 與 `bm25` 各取到 `--depth`，以 reciprocal rank fusion 合併：段落的分數是它所在的每個排名的 1/(k + 名次) 之和，不做分數正規化；同分時 point ID 小的在前 | `--rrf-k` 60 |
| `+rerank`（`--rerank`，只能接在 `dense` 或 `hybrid` 之後） | 重排序伺服器為第一階段的前 N 名評分，這 N 名依分數重排（同分時依第一階段的名次），其餘的照第一階段的順序接在後面，所以排名仍有 `--depth` 個段落，字元預算照常可算 | `--rerank-top` 50、`--reranker-base-url` `http://127.0.0.1:8002/v1`、`--reranker-model` `BAAI/bge-reranker-v2-m3`、`--reranker-manifest` `.server/reranker-manifest.json` |

BM25 的細節：

- 段落集合就是索引的 point：從 Qdrant 讀回全部 point 的 payload（含 chunk 文字），所以 BM25 與 `dense` 排名同一批段落。讀回的數目必須等於 `index.json` 記錄的 point 數。
- 分數是 Σ idf(t)·tf·(k1+1)/(tf + k1·(1 − b + b·|d|/avgdl))，加總問題中不重複的詞；idf(t) = ln(1 + (N − df + 0.5)/(df + 0.5))（Lucene 的形式，詞出現在超過一半的 chunk 時仍為正）。|d| 是 tokenizer 為該 chunk 產生的詞數。沒有任何詞相符的 chunk 不列入排名。同分時 point ID 小的在前。
- 統計量（N、df、avgdl）屬於搜尋的範圍：`corpus` 範圍是該語料的 chunk，`all` 範圍是整個 collection。
- Tokenizer：轉小寫；以字母、數字、底線以外的字元切開；camelCase 與 snake_case 的識別字另外產生各部分（`cloneDeep` 產生 `clonedeep`、`clone`、`deep`；`max_wait` 產生 `max_wait`、`max`、`wait`）；中日韓文字以兩個字一組（只有一個字時是那個字）；不做詞幹還原，不用停用詞。

每個策略都把問題 embedding 一次（記錄問題的 token 數），`environment.embedding_server` 與 `vector_db` 的檢查與 `dense` 相同；重排序另外記錄 `environment.reranker_server`（端點的事實與 server manifest，伺服器沒有提供該模型時不執行）。策略與它全部的設定記在 `workload.retrieval.strategy`。重排序的排名中每個段落另記 `first_stage_rank` 與 `first_stage_score`，`score` 是重排序的分數（前 N 名）或第一階段的分數（其餘）。Trace 中每題的 `rag.retrieve` 帶 `strategy` 屬性，重排序是 `rag.rerank`（屬性有成對的數目），BM25 讀 point 是 `rag.read_points`；每題的兩種範圍只送一次重排序請求，涵蓋兩種範圍前 N 名的聯集。

`eval-compare` 與 `eval-paired` 以 `<collection>/<策略>` 標示每次執行，例如 `rag-baseline/hybrid+rerank`。

重排序的分數會存進 `.cache/rerank-scores.sqlite`（不納入版控）：key 是模型、server manifest 記錄的 revision 與 dtype、問題與段落文字的 SHA-256，之後的執行遇到同一對就直接讀出，不再送給伺服器。同一個請求重算時分數逐位元相同；同一對放在不同的請求（批次的組成不同）裡時，float16 下偶爾差一個捨入單位（取樣 1,445 對中 2 對，最多 0.00098）。每次執行在 `results.rerank_cache` 記錄路徑與命中、未命中的數目；`--no-rerank-cache` 每一對都送給伺服器，`--rerank-cache` 指定其他路徑。快取的內容只影響要不要重算，不寫進 `workload`，所以 `runs diff` 不會因為快取而不同。

## 指標

- 答案集合（`--gold`）：預設 `direct`，只以 `grade` 為 `direct` 的段落評分；`all` 以全部段落評分，用來看結論對答案嚴格程度的敏感度。同一次執行的排名兩種都能算，各表的第一行印出所用的答案集合（`gold=direct` 或 `gold=all`），`eval-compare` 與 `eval-paired` 的每張表都以同一種答案集合計算。沒有 `grade` 的舊執行只能以 `--gold all` 重算。
- 嚴格命中（strict，主要指標）：在前 k 名中，與某段答案同一份文件的段落合起來完全涵蓋那段答案。答案跨過兩個相鄰 chunk 時，兩個都取到才算。
- 寬鬆命中（loose）：前 k 名中有任一段落與任一段答案至少重疊一個字元。
- 寬鬆命中，含 `indirect`（`loose_any`，2026-12-05 起）：同上，但答案不論 `--gold`，一律包括 `direct` 與 `indirect` 段落。嚴格命中的題目一定也是這種命中，所以嚴格命中的數字不變。定義與取捨見[寬鬆命中與四類歸因](results/generation.md#寬鬆命中與四類歸因2026-12-05-重算)。
- 一題的名次是它開始命中的最小 k；到第 20 名都沒命中時沒有名次。
- recall@k：名次小於等於 k 的題目比例，k 為 1、3、5、10、20。旁邊印出題數 n 與 95% Wilson 區間，寫成 `0.733 [0.59,0.84]`。
- MRR：每題 1/名次的平均，名次大於 20 或沒有名次的題目算 0。因此取得深度大於 20 時，依名次的各表（recall@k 與 MRR）與深度 20 時相同。
- 字元預算內的嚴格命中：取排名最前面、字元總數不超過預算 B 的那幾個段落，這幾個段落嚴格命中就算命中。B 為 1,000、3,000、5,000、10,000 個字元，旁邊印出 Wilson 區間與平均放得進預算的段落數。Chunk 長度不同時，同一個 k 放進 prompt 的文字量不同，所以比較切塊方式時以字元預算為準。整個排名都放得進預算時，限制命中的是取得深度而不是預算，這種題目的數目印在表下（`depth-limited`），比較時應為 0。
- 上下文成本：每題前 k 個段落的字元總數與 token 總數（取自 payload 的 `tokens`）的平均。比較不同切塊方式時，要在相同的上下文成本下比較 recall。

嚴格、寬鬆與 `loose_any` 各算一次（`loose_any` 是 2026-12-05 加的，之前的執行以 `eval-report` 重算時也會印出）。每種範圍各印：依語料的嚴格、寬鬆與 `loose_any` 命中表、字元預算內的嚴格命中表、上下文成本表、嚴格命中依 `type` 與 `names_api` 分組的表，以及英文原題與繁體中文翻譯題的配對表。前四種表只計英文原題；每張表都列出每份語料，「all」那一列是全部英文原題一起算，不是語料之間的平均。四份語料的題數不同，「all」主要反映三份熟悉的語料。

配對表對 30 組原題與翻譯題，依語料與合計、依範圍與 k，列出嚴格命中的四種情況的組數：兩題都命中、只有英文命中、只有繁體中文命中、兩題都沒命中，寫成 `兩者/只有英文/只有中文/都沒有`。

## 重算與列出沒命中的題目

```bash
uv run rag eval-report <run_id>
uv run rag eval-report <run_id> -k 2 -k 7
uv run rag eval-misses <run_id> --scope corpus -k 5
uv run rag eval-misses <run_id> --scope all -k 10 --criterion loose --corpus react
```

Run record 保存每題兩種範圍的完整排名與答案段落，所以這兩個指令與下一節的兩個指令都不需要 server：`eval-report` 從排名重算全部的表，`-k` 可以指定 1 到 20 之間任意的 k；`eval-misses` 列出在該範圍、k 與命中標準下沒命中的題目，每題印出問題、題型（翻譯題另標出它翻譯的原題）、名次、每段答案的位置、標題階層與引文，以及實際取到的前 k 個段落（名次、分數、`doc_id [start:end]`、標題階層與前 240 個字元，`--excerpt` 可改）。段落的文字與標題取自 `.rag/<collection>/documents/`，所以那個索引必須還是該次執行用的索引（`index_run_id` 相同），否則不執行。

## 比較執行

```bash
uv run rag eval-compare <baseline_run> <paragraph_run> <heading_run>
uv run rag eval-paired <run_a> <run_b>
uv run rag eval-paired <run_a> <run_b> -k 10 --budget 3000
uv run rag eval-agree <run_a> <run_b>
```

三個指令只接受以同一份題庫（SHA-256 相同）評分的執行，否則結束碼為 2：題庫不同時答案段落不同，數字不能比較。

`eval-compare` 對每種範圍印三張表，每份語料與 all 各列出每次執行一列：嚴格命中的 recall@k 與 MRR、字元預算內的嚴格命中與平均段落數、上下文成本。每次執行以 collection 名稱標示，同一個 collection 出現兩次時加上 run ID 的末六碼。

`eval-paired` 逐題比較兩次執行 A 與 B，只計英文原題。對每種範圍、每份語料與合計，在 `-k`（預設 5）與 `--budget`（預設 5,000 個字元）各列出四種情況的題數：兩者都嚴格命中、只有 A、只有 B、兩者都沒有，以及只有一方命中的題目上的精確雙尾符號檢定 p 值：在 n = 只有 A + 只有 B、成功機率 1/2 的二項分布下，出現至少這麼不平均的結果的機率（以二項係數直接計算）。之後列出每個方向翻轉的題目，附上兩邊的嚴格名次與放得進預算的段落數。

`eval-agree` 比較同一設定（collection 與策略相同，否則結束碼為 2）的兩次執行，例如在 Mac 與 GCP VM 上，看換了硬體或引擎之後排名是否相同。每題（含繁體中文題）在每種範圍各是一個排名，段落以 `doc_id`、`start`、`end` 比對（point ID 取決於寫入索引的順序）。每種範圍列出：前 5 名與前 10 名順序相同、內容相同（不計順序）的排名數，以及嚴格名次相同的排名數；兩邊排名前 50 名中都有的段落的分數差的絕對值（最大、p50、p90、p99，nearest-rank），重排序時另列第一階段分數的差；最後列出前 5 名不同的題目。

## 紀錄

`rag eval-retrieval` 的 `run.json`：

| 欄位 | 內容 |
| --- | --- |
| `environment.client` | 與 `chat` 相同 |
| `environment.embedding_server`、`environment.vector_db` | 與 `rag ask` 相同，含 collection 的 point 數 |
| `workload.questions` | 題庫的路徑、SHA-256 與題數 |
| `workload.index` | 與 `rag ask` 相同 |
| `workload.retrieval` | `depth`、兩種範圍與它們的意思、distance、搜尋參數（`exact: true`）、問題的前綴 |
| `workload.scoring` | 各個 k、主要數字計入的題目（`headline_population`：只計英文原題）、配對表的定義（`paired`）、兩種命中標準的定義、主要指標、答案集合（`gold`：`set` 與定義）、MRR 的定義（含名次上限 20）、字元預算（`budgets`）與它的定義（`budget`）、區間的算法（Wilson，95%，z） |
| `results.questions[]` | 每題的 ID、語料、語言、題型、`names_api`、`variant_of`、問題、答案段落、問題的 token 數，以及每種範圍的排名（`rank`、`point_id`、`score`、`doc_id`、`start`、`end`、`tokens`）與嚴格、寬鬆命中的名次 |
| `results.metrics[]` | 只計英文原題：每種範圍、命中標準與分組（語料，或語料加上 `type`、`names_api` 的值）的 n、各個 k 的命中數、recall 與 Wilson 區間，以及 MRR |
| `results.context[]` | 只計英文原題：每種範圍與語料的各個 k 的平均字元數與 token 數 |
| `results.budgets[]` | 只計英文原題：每種範圍、語料與預算的命中數、recall 與 Wilson 區間、平均段落數，以及受深度限制的題數（`depth_limited`） |
| `results.paired[]` | 每種範圍、語料（與合計）與 k 的配對組數，以及兩者、只有英文、只有中文、都沒有的組數 |

題目內容放在 `results`，不放在 `workload`，所以補上 `pooled` 段落前後的兩次執行，`runs diff` 只顯示題庫的 SHA-256 不同（題庫在 repo 中，所以 git commit 也不同）。

Trace 的根是 `rag.eval_retrieval`，每題一個 `rag.question`（屬性有 ID 與語料），底下是 `rag.embed_query` 與兩個 `rag.retrieve`（範圍、語料、深度、策略、取回的數目）；`rag.retrieve` 底下依策略有 `rag.dense`（Qdrant 搜尋）、`rag.bm25` 與 `rag.fuse`（RRF 合併）。
