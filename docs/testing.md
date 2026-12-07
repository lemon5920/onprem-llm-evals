# 測試

測試套件與每組測試涵蓋的範圍。

```bash
uv run pytest
```

一個測試超過 120 秒還沒結束時，pytest 會把每個 thread 的堆疊寫到 stderr（`pyproject.toml` 的 `faulthandler_timeout`；不會中止測試），用來看卡在哪裡。

測試不呼叫主機上的 `nvidia-smi`：`tests/conftest.py` 把記錄 client 硬體時的 GPU 查詢換成固定的 `unknown`。原因是：

- 在 Linux 上，每筆 run record 的 `environment.client.hardware` 由兩次 `nvidia-smi` 取得。
- GCP VM 上 GPU 沒有任何行程時，每次呼叫要好幾秒；而測試會寫幾百筆紀錄，所以會跑 agent 的測試每個約多 3.7 秒。
- 2026-12-05 全套因此要好幾分鐘，曾被誤認為卡住；GPU 上有 judge server 時，全套 69 秒跑完。

`tests/test_host_probe_timing.py` 以一個每次延遲 1 秒的假 `nvidia-smi`（放在 `PATH` 前面）檢查兩件事：

- 標記為 `real_host_probes` 的測試確實記下假的 GPU；
- 其他測試不會呼叫它。

單元測試以 `httpx.MockTransport` 模擬 server，驗證 SSE 解析、run record 與 trace 的內容、manifest 缺少或過期時的行為、兩個引擎的 manifest 檢查、`runs list`、`runs diff` 與 `runs compare` 的輸出、workload 解析、指標與百分位數的算法、`nvidia-smi` 輸出與 Torch CUDA 版本的解析、CUDA 引擎的 manifest，以及 G2 VM 的時數與費用計算，不需要啟動 server 或 GPU。

RAG 的測試不需要 server、Docker 或網路：`tests/test_rag_parse.py` 以三種格式的範例檢查保留與丟棄的內容、標題位置，以及每個 chunk 都等於文件 canonical text 在 `[start:end]` 的內容；`tests/test_rag_chunk.py` 檢查固定長度切塊的範圍與重疊，段落與標題切塊的區塊、裝箱、過長區塊的切法（表格不重複表頭）、節的邊界，以及三種格式的範例文件在多種上限下都首尾相接、互不重疊、涵蓋整份文件；`tests/test_rag_pipeline.py` 在暫存目錄建立兩個本機 git repo 當語料來源，以 `httpx.MockTransport` 模擬 LLM、embedding server 與記憶體中的 Qdrant，跑過 `rag fetch`、`rag index`、`rag ask` 與 `rag verify-search`，檢查 payload 的位置、run record 的欄位、trace 的 span 樹、語料過濾，以及 `verify-search` 能抓到 Qdrant 與讀回的向量不一致；同一組假 server 也以 `--chunker paragraph` 與 `heading` 建立各自的 collection（基線的 collection 不變），以 `chunk-stats` 檢查首尾相接並抓到被移動的 chunk，再跑過 `rag questions`、`eval-retrieval`、`eval-report`、`eval-misses`、`eval-compare` 與 `eval-paired`，檢查每題只 embedding 一次、排名只來自題目的語料、兩次執行的排名與指標相同、深度 20 與 40 的依名次指標相同、題庫或 point 數不符時拒絕執行、題庫不同的兩次執行不能比較。`tests/test_rag_score.py` 以手算的小例子檢查嚴格與寬鬆命中（包含答案跨過兩個相鄰 chunk）、recall、MRR 與它的名次上限、Wilson 區間、上下文成本、字元預算內的命中與受深度限制的題數、符號檢定的 p 值，以及兩次執行的逐題比較與逐個排名的一致性（前 k 名的順序與內容、嚴格名次、分數差）；`tests/test_rag_questions.py` 檢查引文定位（找不到或不唯一時失敗）與 `check` 的每一類錯誤訊息。`tests/test_rag_bm25.py` 以三份文件的小語料檢查 tokenizer（camelCase、snake_case、中文兩字一組）與手算的 BM25 分數、同分時的順序與各範圍各自的統計量；`tests/test_rag_strategies.py` 檢查 reciprocal rank fusion 與重排序後的順序；`tests/test_rag_pipeline.py` 另以假的重排序伺服器跑過 `bm25`、`hybrid` 與 `hybrid+rerank`，檢查 BM25 的排名與直接計算的相同、`hybrid` 等於兩個排名的融合、重排序只重排前 N 名且每題只送一次請求、第二次執行全部從快取讀出、兩種策略的 `runs diff` 只有策略設定不同，以及執行中途題庫被改寫時 run record 仍記錄評分用的那份題庫。

`tests/test_rag_generation.py` 以手寫的紀錄與 span 樹檢查確定性檢查（嚴格命中只算被引用且在 1 到 k 之間的段落、`indirect` 段落不算）、中文與簡體字的判斷（程式碼不算）、寬字表包含舊表與已知漏掉的字而不含台灣也寫的字、大陸用語兩種寫法都認且阻擋詞擋住跨詞的子字串、題庫的繁體中文題與 system message 沒有寬字表的字也沒有明確用語、system message 依問題語言的選擇、從 span 樹讀出的各階段耗時與階段表各列相加等於總時間，以及關鍵事實檔的每一種錯誤。`tests/test_rag_pipeline.py` 另外以假的 server 端到端跑 `eval-generation`、`eval-generation-report` 與 `eval-answers`：每題一棵 trace、紀錄的段落與回答、以快取重跑時 `runs diff` 沒有差異。

`tests/test_source_label.py` 檢查段落標籤：`covered` 列出的小節是段落內開始、而且不在另一個這樣的小節內的標題（段落開頭的標題不列，上一層的小節列它自己），超過 4 個時留下層級最高的；`start` 的模板與雜湊與之前的紀錄相同（`e7fafac0…`）；`eval-labels` 的不符、三種算法與表格以一份手寫的文件與紀錄檢查。`tests/test_rag_pipeline.py` 另外以假的伺服器檢查：不給 `--source-label` 與給 `start` 送出的請求逐字相同、模板雜湊與之前相同，`covered` 的紀錄記下標籤方式、雜湊不同、標籤中出現 `| then:`。

`tests/test_rag_judge.py` 檢查 judge 回覆的嚴格解析（只有剛好兩行的格式通過）、由各事實的判斷推得回答結果（含只有放棄句子、生成失敗與 `malformed`）、Cohen's kappa、標註集的每一類錯誤、以標註評分時略過程式判斷的放棄回答並拒絕回答不同的 judge 執行，並以假的 judge server 跑過 `eval-judge`：每個事實問一次、不問只有放棄句子的回答、繁體中文題用原題的英文事實、`malformed` 的原始回覆照樣記錄、以及 `--against` 比較同一次執行時判斷全部相同。

`tests/test_bench_cuda.py` 以假的引擎（`tests/fake_engine_server.py`，回應 OpenAI 相容的 API 與 vLLM 或 SGLang 回報 KV 快取的方式，並印出引擎啟動時的記錄行）、假的 serve 腳本、假的 `uv` 與假的 `nvidia-smi` 檢查 `scripts/bench-cuda.sh`：

- 啟動與量測的指令，以及 `--` 之後的參數交給引擎；
- `bench.txt` 的內容，以及 run record 中的 `kv_cache`；
- 載入時記憶體不足、沒有記憶體給 KV 快取與找不到 `c++` 時，記下的原因；
- 一直沒有回應的 server 在逾時後被停止；
- port 已被占用、引擎環境沒有安裝，或 SGLang 的 `c++` 無法連結時什麼都不啟動。

`tests/test_cxx_setup.py` 在沒有真正編譯器的 `PATH` 上，以假的 `gcc`、`sudo`、`apt-get` 與編譯器檢查 `install-cxx.sh` 與 `check-cxx.sh`：映像檔的狀態（只有 `gcc`）下安裝 `g++-12` 並建立 `g++` 與 `c++` 兩個連結、套件清單過期時先 `apt-get update` 再裝、已有 `g++-12` 時不呼叫 `apt-get`、已有 `g++` 與 `c++` 時什麼都不改、`apt-get` 一直失敗時結束碼不為 0，以及 `check-cxx.sh` 對兩個指令都缺少與 `c++` 無法連結的訊息；有假的 `nvcc` 時，`check-cxx.sh` 以 `-std=c++20` 探測 `c++`、以 `nvcc -std=c++20 -c` 編譯，再以 `c++` 連結那個目的檔，`c++` 連結不了時失敗，沒有 `nvcc` 時只探測 `c++`。

`tests/test_kv_cache.py` 檢查兩種引擎回報 KV 快取的解析，以及兩者都查不到時的 unknown。

`tests/test_torch_memory_fraction.py` 以假的 `torch` 套件在子行程中檢查 `scripts/torch-memory-fraction/sitecustomize.py`：設定 `TORCH_CUDA_MEMORY_FRACTION` 時，份額在 CUDA 初始化時才設定，而不是在匯入時；沒設定時不匯入 Torch；值不在 0 到 1 之間或無法匯入 Torch 時行程結束，不會在沒有上限的情況下啟動。`tests/test_run_record.py` 另檢查 `infinity-cuda` 的 manifest 記錄 backend `cuda` 與這個變數。

Agent 的測試不需要 server、網路或 Linux：`tests/test_mcp_server.py` 檢查 server 的兩個版本。2026-07-28：`server/discover` 的內容與快取提示、不需握手、每個結果的 `resultType` 與 `serverInfo`、缺少 `_meta` 欄位（`-32602`）、不支援的版本（`-32022`）、七種標頭缺少或不符（`-32020`，包括 Base64 的 `Mcp-Name`）、規格表中的標頭編碼例子、不在工具集合內的方法（404 與 `-32601`），以及每個請求依自己帶的內容選版本。2025-11-25：握手、`ping`、未知方法、通知與回應回 202、十種格式錯誤的訊息、協定錯誤與工具執行錯誤的區分、JSON Schema 的檢查。它也在本機的 loopback port 啟動 server，檢查 HTTP 層的每一種拒絕與 GET、DELETE。`tests/test_mcp_client.py` 檢查 client：預設用 2026-07-28 並帶齊 `_meta` 與標頭；`server/discover` 被以六種方式拒絕時改用握手；收到 2026-07-28 的錯誤碼時不改用握手；強制的模式；不支援的 `resultType`；`x-mcp-header` 的標頭與被排除的工具；以及真的 client 與 server 在 loopback 上以兩個版本端到端執行三個工具、逾時後只有 2025-11-25 送出 `notifications/cancelled`、SSE 回應與握手版本不符。`tests/test_agent_tools.py` 以假的文件檢索、假的主機與暫存的工單檔檢查三個工具（每個檢查的 argv 與逾時、截斷、指令不存在與逾時、工單的 id 與 `run_id`），並以 Python 子行程檢查預設的指令執行不經 shell 且會逾時；`tests/test_agent_loop.py` 以照腳本回應的假 chat endpoint 跑 `agent run`：直接回答、一個工具呼叫、一次多個呼叫、不合法的 JSON 與不符 schema 的參數、不存在的工具、工具錯誤、逾時、步數上限、模型呼叫失敗、檢查點拒絕呼叫、印出的每一步與回答跳脫控制字元、只會握手的 MCP server，並檢查送給模型的訊息、run record、trace 的 span 樹與 `runs diff`。`tests/test_agent_prompt_format.py` 以同一個假 chat endpoint 跑 `--tool-format prompt`：直接回答（請求沒有 `tools` 與 `tool_choice`，system message 列出三個工具）、一個呼叫、一則回覆中多個呼叫、呼叫前後的文字、標籤內不合法的 JSON、不存在的工具、因 `max_tokens` 沒有關上的標籤、步數上限、兩種格式的 `runs diff` 只有格式不同，以及 `parse_calls` 對各種寫法的讀法；也以兩種格式的紀錄檢查 `agent compare` 的配對、工單內容與合計，以及以 `--against` 比較同一種格式的兩組。`tests/test_agent_policy.py` 檢查政策檔：第一條符合的規則生效、預設動作、`equals` 與 `in` 條件、多個條件同時成立、沒有帶的參數、布林與數字不相等，讀檔的每一種拒絕（訊息指出規則與欄位），對照 `tools/list` 的拒絕（不存在的工具、參數與列舉值），單獨一輪（唯一的呼叫、兩個呼叫、兩個都要求單獨、後面還有其他也符合的規則、三種動作、`false` 與省略相同），以及附的五份政策（前三份的 sha256 不變）。`tests/test_agent_gate.py` 檢查檢查點的決定與四段回給模型的文字、單獨一輪時不問核准者也不記住、只在 `ask` 時呼叫核准者並把要送出的參數交給它、重送被拒絕的呼叫、三種腳本核准者（一律核准、一律拒絕、附理由拒絕），並以標準函式庫的 `pty` 驅動終端機核准者：核准、附理由的拒絕、其他輸入重新提示、逾時、EOF、不是終端機、逾時之後與兩次提示之間打的字不被當成答案，以及含換行、ANSI 控制序列、C1 控制字元與雙向覆寫的參數在提示中以跳脫的 JSON 顯示、解析回來與原本相同。`tests/test_agent_gated_run.py` 以假的 chat endpoint 跑 `agent run --policy`：唯讀查詢直接執行、核准的工單寫入、被拒絕與政策拒絕的呼叫沒有送到假的 MCP server 也沒有寫入工單檔、沒有終端機時不等待、依嚴重度分級、重送被拒絕的呼叫、經 pty 的人工核准與拒絕與逾時（顯示的參數等於 server 收到的參數）、trace 的屬性與子 span、run record 的欄位與時間的拆分、`runs diff` 的 `identical` 與只換政策檔時只有 `workload.gate` 不同、旗標與政策檔的錯誤以結束碼 2 停止，以及 `agent compare` 讀新的紀錄與這個版本之前的紀錄；單獨一輪：重現 `host-ticket` 的兩輪（第一輪查詢與佔位字工單、第二輪單獨的工單），檢查假的 MCP server 只收到查詢與第二輪的工單、工單檔只有那一張、核准者被呼叫的次數、trace 與紀錄的欄位，以及兩張工單同一輪、與不存在的工具同一輪、再次與其他呼叫一起送、步數上限 2、單獨時被拒絕之後的記憶、`agent compare` 與 `runs diff` 讀新舊紀錄。`tests/test_agent_loop.py` 另檢查 `--no-parallel-tool-calls`：預設的請求欄位與之前相同、有旗標時每個請求都帶 `parallel_tool_calls: false`、引擎仍回兩個呼叫時兩個都執行、與 `prompt` 格式一起給時停止；以及 `--seed`：每個請求都帶 `seed` 並寫入 `workload.request`，沒給時不帶。`tests/test_rag_pipeline.py` 另以假的 RAG server 檢查 `search_docs` 回傳的段落與 `rag ask` 檢索到的相同。

任務集的測試也不需要模型：`tests/test_agent_taskset.py` 檢查任務檔的讀取（fixture 經 `base` 的繼承、facts 必須出現在輸出中、每一種拒絕的訊息都寫出檔名、題目與欄位、`--only` 的選取），以及 fixture 的指令執行只從 fixture 回答，把真的 `subprocess.run` 換成會失敗的版本也不受影響，fixture 沒有答案時拋出錯誤並記錄；`tests/test_agent_taskcheck.py` 以手寫的 run record 檢查每一種條件成立與不成立的情形、回答不影響成功、`search_docs` 失敗時不算引用了來源、模型呼叫失敗與 fixture 沒有答案記為 `error`，以及回答一欄的規則（含已知看不到的寫法）。`tests/test_agent_taskrun.py` 以 `tests/taskset_fakes.py` 的照腳本回應的模型（讀指令與工具結果決定下一步，依 seed 的奇偶犯固定的錯）跑整個 `tasks/agent.toml` 兩輪：40 次執行各有自己的紀錄與 trace、每個請求帶這一輪的 seed、工單檔每次從 `initial_tickets` 開始、成功與失敗依工單檔與工具結果、成功率表與 `spread` 的數字、`report` 重印同一張表、`failures` 列出的 trace 存在；另檢查 fixture 沒有答案時記為 `error`、結束碼 1 且沒有碰到實際的主機，旗標錯誤或需要 `search_docs` 的題目遇到無法使用的檢索服務時以結束碼 2 停止且不建立紀錄，以及 `--only` 與 `--no-parallel-tool-calls`。`tests/test_agent_taskfail.py` 以 2026-12-04 G2 紀錄中的執行片段檢查每一條分類規則、規則的順序（tool call 文字優先；`retry` 之後以一般回答結束的執行取自 2026-12-05 的紀錄，排在其他類別之後）、`error` 的兩類與分不出來的執行歸到 `unclassified`、排行與 seed 的計數、報告的代表案例與回答不符的一段、從 run record 讀回答，以及指令讀多筆紀錄與拒絕重複或不是任務集的紀錄；`tests/test_agent_taskrun.py` 另以假模型跑出的任務集執行 `classify`。`tests/test_agent_feedback.py` 檢查回填文字的版本：預設是 `states-outcome-and-asks`、`current` 逐字等於加入版本之前的文字且 `--feedback current` 送出的就是它、兩個新版本只改拒絕且不改 `own_turn_required`、理由與規則仍在文字中、未知的版本與沒有政策時的任何版本被拒絕、`agent run` 與任務集送給模型的文字與紀錄的版本與全文（預設時也寫版本）、沒有版本的舊紀錄（含 #10 時少 `own_turn_required` 樣板的）讀成 `current` 且樣板與 `current` 相符、成功率表與 `agent compare` 對舊紀錄印 `feedback current`，以及以假模型跑探測任務檔，每個被擋下的呼叫都收到所選版本的文字。`tests/test_agent_tool_call_text.py` 檢查 `--on-tool-call-text`：loop 與回答一欄用同一個判斷、重送的訊息只含反斜線加 n 而不含換行、預設時這種回覆是最終回答且不再送任何請求、沒有這種回覆時兩種設定送出的請求相同、`retry` 後模型送出合法的呼叫並完成（第二個請求以原樣的回覆與重送訊息結尾）、`retry` 後直接回答、`retry` 後一直是同樣的文字直到步數上限（最後一步不加訊息、停止原因是 `step_limit`）、每一步的旗標、次數、trace 的 span、紀錄的模式、未知的模式被拒絕、沒有新欄位的舊紀錄與舊任務集執行的解讀，以及以假模型跑任務集時兩種設定的成功率表、每次執行的那一行、`classify` 的類別與另列的一段，與 `agent compare` 的標籤、步驟與總計。

`tests/test_sweep_timing.py` 在同一個行程的另一個執行緒啟動一個 HTTP server，它在收到請求後 100 ms 送出第一個 token，之後每 20 ms 送一個。測試以併發數 1 與 8 各跑兩次 `sweep`，檢查併發數 8 時量到的 TTFT p50 在 100 到 115 ms 之間、decode 速率在每秒 50 個 token 的 5% 以內、量測期間沒有新開連線，並檢查上述兩項 `runs diff` 的輸出。

GCP 腳本的測試不呼叫 gcloud：`tests/test_gcp_start.py` 以 `tests/fake_gcloud.py` 代替 gcloud，它把 VM、磁碟與快照記在一個檔案中，並依情境讓某些 zone 缺貨、回報其他錯誤或刪除失敗（失敗的啟動會像 GCP 一樣改動 `lastStopTimestamp`）。測試涵蓋以下情境：目前的 zone 直接成功；缺貨時搬到下一個 zone，只拍一次快照，依序刪除舊 VM、舊磁碟與快照，`.gcp/usage.tsv` 的紀錄與 `gcp_usage` 的時數正確；整輪缺貨後等待，下一輪先試原本的 zone，沿用同一個快照；`--max-minutes` 結束時保留快照，重跑時沿用；非缺貨的錯誤立刻停止，什麼都不刪；不提供這個組合的 zone（以 2026-12-05 gcloud 實際印出的三種錯誤為 fixture，`tests/gcp_errors.py`）在同一次執行中只試一次、結束時列出，`--here` 時 VM 所在的 zone 不提供就停止，`create.sh` 也跳過它；中斷後兩台同名 VM 並存時收斂；刪除失敗時保留新 VM 並列出殘留，重跑後刪完；其他腳本選用執行中的那一台；`--here` 只試目前的 zone；zone 的順序與 `gcp_usage` 的價格表一致；`pull.sh` 在 `runs/` 是 symlink 時保留它，也不覆寫已有的 run（這一項讓假的 gcloud 在暫存資料夾中執行 `compute ssh` 的指令）。`tests/test_gcp_usage.py` 另外檢查另一個 zone 的 `delete` 不會結束執行時數。

文件的測試不需要網路：`tests/test_doc_links.py` 檢查 repo 內每份 Markdown（README、`AGENTS.md`、`docs/`）的相對連結都指向存在的檔案，帶 `#` 的連結都指向那份檔案中存在的標題。錨點照 GitHub 的規則由標題算出：小寫、去掉標點、空白換成連字號、中文保留，重複的標題依序加 `-1`、`-2`；程式碼區塊中的連結與標題不算。改了標題而沒改指向它的連結時，這組測試會失敗。
