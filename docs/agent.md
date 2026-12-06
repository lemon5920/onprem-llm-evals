# Agent 與 MCP 工具

MCP server 與 client 的設計、三個工具、`agent run` 的選項、tool call 格式、紀錄與互通性檢查。權限控管見[權限控管與人工核准](agent-permissions.md)，任務集見 [Agent 任務集](agent-tasks.md)，量測結果見 [Agent 的結果：tool call 與 MCP](results/agent-tool-calls.md)。

Agent 透過 MCP 呼叫三個工具完成一項任務：查文件、查 Linux 主機的狀態、開工單。每次模型呼叫與工具呼叫都寫進 trace，整個過程寫進 run record。MCP 的 server 與 client、agent loop 都是手寫的（`httpx` 與標準函式庫），不依賴 MCP SDK 或 agent framework。

```
agent serve        MCP server（127.0.0.1:8003/mcp）：search_docs、host_status、create_ticket
agent run "TASK"   agent loop：LLM（:8000）⇄ MCP client ⇄ MCP server → run record
agent taskset run  任務集：每題 N 次，每次有自己的 MCP server 與工單檔 → 每次的 run record、任務集的紀錄、成功率表
```

## 設計

- **兩個 MCP 版本：2026-07-28 為主，2025-11-25 為舊路徑。** 規格見 modelcontextprotocol.io 的 [2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28)（Versioning and Compatibility、Transports: Streamable HTTP、Discovery、Tools、Caching、Schema Reference）與 [2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25)（Lifecycle、Transports、Tools、Schema Reference）。2026-07-28 是目前的版本，沒有握手也沒有 session：每個請求在 `_meta` 帶自己的版本與 client 的能力，server 必須提供 `server/discover`。2025-11-25 以前的版本（規格稱為 legacy）以 `initialize` 與 `notifications/initialized` 握手開始；只會握手的 client 仍然存在，所以 server 兩種都接受，client 先用新的、server 拒絕時才改用握手（規格的 dual-era 作法）。
- **Server 依每個請求本身選版本**，不看之前的請求：`_meta` 有 `io.modelcontextprotocol/protocolVersion`、`MCP-Protocol-Version` 標頭是 `2026-07-28`，或方法是 `server/discover` 時，以 2026-07-28 處理；其餘以 2025-11-25 處理。
- **2026-07-28 的請求**必須帶 `_meta` 的 `io.modelcontextprotocol/protocolVersion` 與 `io.modelcontextprotocol/clientCapabilities`，缺少時 400 與 `-32602`；版本不是 `2026-07-28` 時 400 與 `-32022`，`data` 列出支援的版本（`["2026-07-28", "2025-11-25"]`）與請求的版本。HTTP 標頭 `MCP-Protocol-Version`、`Mcp-Method`（等於 `method`）與 `tools/call` 的 `Mcp-Name`（等於工具名稱，Base64 形式 `=?base64?…?=` 先解碼）缺少或與 body 不符時 400 與 `-32020`（`HeaderMismatch`）。方法是 `server/discover`、`tools/list`、`tools/call`，其他方法（包括 `ping`、`initialize`、`subscriptions/listen`）404 與 `-32601`。每個結果帶 `resultType: "complete"` 與 `_meta` 的 `io.modelcontextprotocol/serverInfo`；`server/discover` 與 `tools/list` 另帶快取提示 `ttlMs: 0`（工具在行程存在期間不變，但重新啟動後可能不同，所以不保證新鮮）與 `cacheScope: "public"`（內容與呼叫者無關）。
- **2025-11-25 的請求**：`initialize`（不論 client 要哪個版本都回 `2025-11-25`）、`ping`、`tools/list`、`tools/call`，其他方法 JSON-RPC `-32601`；結果是該版本的格式，沒有 `resultType`。`MCP-Protocol-Version` 標頭存在且不是 `2025-11-25` 時 400 與 `-32022`；沒帶時接受（規格允許 server 接受 2025-06-18 以前沒有這個標頭的 client）。Server 不發 `MCP-Session-Id`，也不要求先 `initialize`。
- **兩個版本共通**：只聽 `127.0.0.1`，單一端點 `/mcp`，每個 JSON-RPC 訊息是一個 POST，請求的回應一律是一個 `application/json` 物件，不開 SSE；GET 與 DELETE 回 405。通知（`notifications/initialized`、`notifications/cancelled` 等）以 202 接受。`tools/list` 一次回傳全部，順序固定，沒有分頁。
- **Client（`McpClient`）預設先送 2026-07-28 的 `server/discover`**（帶 `_meta` 與標頭）。成功且 `supportedVersions` 有 `2026-07-28` 時之後的請求都用 2026-07-28。被拒絕時依 2026-07-28 Streamable HTTP 一頁的 Backward Compatibility 一節：回應是 2026-07-28 定義的錯誤（`-32020`、`-32021`、`-32022`）表示 server 是新版，報錯不改用握手；其他情況（空的 400、404、405、其他 JSON-RPC 錯誤，或 `supportedVersions` 沒有 `2026-07-28`）改用 2025-11-25 的握手。2026-07-28 的工具定義若以 `x-mcp-header` 標示參數，呼叫時以 `Mcp-Param-<名稱>` 標頭帶上參數值（不安全的值用 Base64 形式），標示不合規則的工具從清單中排除並在 stderr 警告。逾時時 2026-07-28 以關閉回應取消請求，2025-11-25 另送 `notifications/cancelled`。`agent run` 的紀錄寫下實際使用的版本與開始的方式。
- **兩種錯誤**依規格區分。協定錯誤是 JSON-RPC error：未知的工具、`tools/call` 沒有名稱、`arguments` 或 `_meta` 不是物件（`-32602`），以及格式錯誤的訊息。工具執行錯誤是 `isError: true` 的結果，模型讀得到並可以改正：參數不符合工具的 JSON Schema、工具本身失敗（檢索服務無法使用、指令不存在、逾時）。
- **HTTP 層的檢查**：`Origin` 存在且不是本機時 403；`Content-Type` 不是 `application/json` 時 415；`Accept` 不接受 JSON 時 406；沒有 `Content-Length` 時 411，超過 1 MiB 時 413；body 無法解析時 400 與 `-32700`；JSON 陣列（batch）或不是請求、通知、回應的物件時 400 與 `-32600`。
- **只做工具**：沒有 resources、prompts、sampling、elicitation、logging、tasks、`subscriptions/listen` 與 multi round-trip requests，capabilities 只有 `tools`（`listChanged: false`）。
- **工具在 server 的一個 asyncio event loop 中執行**（背景執行緒），所以 `search_docs` 的 HTTP client 在所有呼叫間共用；HTTP 由標準函式庫的 `ThreadingHTTPServer` 處理。參數的 JSON Schema 檢查是手寫的，只支援工具用到的關鍵字（`type`、`properties`、`required`、`additionalProperties: false`、`enum`、長度與數值範圍、`items`），工具定義用到其他關鍵字時 server 不啟動。
- **Server 在 `server/discover` 與 `initialize` 結果的 `_meta` 回報設定**（`onprem-llm-evals/settings`）：`search_docs` 的索引與檢索設定、`host_status` 的檢查清單與限制、`create_ticket` 的工單檔。這些設定在 server 端，client 無法從工具定義得知，所以 agent 的 run record 從這裡記下來。
- **兩種 tool call 格式**，以 `agent run --tool-format` 選擇，其餘設定相同，用來比較同一個模型在兩種格式下的表現。格式是 agent loop 中可替換的一塊（`agent/loop.py` 的 `ToolCallFormat`）：決定 system message、請求多帶哪些欄位、怎麼從回應讀出呼叫，以及結果怎麼送回。
  - `native`（預設）：引擎原生的格式。請求帶 `tools`（每個 MCP 工具一個 function，`parameters` 就是工具的 `inputSchema`）與 `"tool_choice": "auto"`，由 chat template 把工具放進 prompt、由引擎的 parser 讀出呼叫；回應的 assistant message 帶結構化的 `tool_calls`，每個結果以一則 `tool` message（帶 `tool_call_id`）送回。LLM server 要能回傳 `tool_calls`（vLLM 要以 `--enable-auto-tool-choice --tool-call-parser hermes` 啟動）。
  - `prompt`：請求不帶 `tools` 也不帶 `tool_choice`。System message 在原本的內容之後列出工具與一種呼叫的寫法，client 自己從模型的文字讀出呼叫，結果以一般的 `user` message 送回，所以 LLM server 不需要任何 tool call 的設定。寫法與讀法見下面的 [prompt 格式](#prompt-格式)。
- **每次工具呼叫前有一個檢查點**（`ToolGate`），在參數驗證之後、送出之前，看得到工具名稱、解析後的參數與工具定義（包括 annotations）。目前的 `allow_all` 全部允許；票 #10 的政策檢查放在這裡。被拒絕的呼叫以錯誤結果回給模型。

## 工具

| 工具 | 參數 | 回傳 | annotations |
| --- | --- | --- | --- |
| `search_docs` | `query`（1 到 1000 字元）、`corpus`（索引中的語料之一，可省略）、`k`（1 到 8，預設 3） | 每個段落的名次、來源（`語料: 路徑 > 標題階層`）、`doc_id`、`start`、`end`、分數與全文 | `readOnlyHint: true` |
| `host_status` | `check`（下表之一） | 檢查名稱、指令、exit code、stdout、stderr、是否截斷 | `readOnlyHint: true` |
| `create_ticket` | `title`（1 到 200 字元）、`body`（1 到 4000 字元）、`severity`（`low`、`medium`、`high`、`critical`） | 工單 id 與建立時間 | `readOnlyHint: false`、`destructiveHint: false`、`idempotentHint: false` |

三個工具的 `inputSchema` 都是 `additionalProperties: false`，`openWorldHint` 都是 `false`。`create_ticket` 是唯一有副作用的工具，政策檢查以 `readOnlyHint` 分辨。成功的結果放在 `structuredContent`，同一份資料的 JSON 也放在一個 text block（規格建議的作法，給只讀文字的 client）；模型讀到的是 text block。

`search_docs` 用 `rag ask` 的預設 pipeline：`rag-paragraph` 索引、`hybrid` 加重排序、第一階段深度 200，經 HTTP 呼叫 embedding server、Qdrant 與重排序伺服器。`agent serve` 啟動時做與 `rag ask` 相同的檢查（embedding 模型與 revision、point 數、重排序伺服器提供的模型）並建好 BM25 索引。開不起來時（例如沒有索引或伺服器沒有啟動）server 照樣啟動，印出警告，`search_docs` 每次以錯誤結果回報原因，`_meta` 中記為未知；檢索服務在 server 之後才啟動時要重新啟動 `agent serve`。檢索的旗標與 `rag ask` 相同（`--collection`、`--strategy`、`--rerank`、`--depth`、`--rerank-cache` 等）。

`host_status` 查的是 MCP server 所在的機器（在 VM 上就是 VM）。它不接受指令，只接受下表中的檢查名稱，每個名稱在程式中對應固定的 argv：

| 檢查 | argv |
| --- | --- |
| `uptime` | `uptime` |
| `kernel` | `uname -srm` |
| `memory` | `free -m` |
| `disk` | `df -h` |
| `gpu` | `nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv` |
| `top_processes` | `ps -eo pid,user,%cpu,%mem,etime,comm --sort=-%cpu`，只留前 11 行（標頭與 CPU 用量最高的 10 個行程） |

指令不經 shell 執行，stdin 關閉，環境只有 `PATH` 與 `LC_ALL=C`。逾時預設 10 秒（`--host-timeout`），stdout 保留前 4,000 字元（`--host-output-cap`），stderr 保留前 1,000 字元，超過時 `truncated` 為 true；`top_processes` 只留前 11 行是檢查本身的定義，不算截斷。Exit code 不是 0 時照實回報，不算工具錯誤；指令不存在或逾時是工具錯誤。`free` 與 `ps --sort` 是 Linux（procps）的寫法，在 macOS 上 `memory` 與 `top_processes` 會失敗，沒有 NVIDIA GPU 時 `gpu` 會失敗。執行指令的函式可以替換，測試以假的主機代替。

`create_ticket` 把工單附加到 `.agent/tickets.jsonl`（`--ticket-store`，`.agent/` 不納入版控），一行一張，欄位是 `id`（依檔案中的順序，`TKT-0001` 起）、`created_at`（UTC）、`title`、`body`、`severity` 與 `run_id`。`run_id` 是建立這張工單的 agent 執行：`agent run` 在每個 `tools/call` 的 `_meta` 帶 `onprem-llm-evals/run_id`，其他 client 沒帶時是 `null`。檔案只附加、不修改；要從空的工單開始，給另一個檔案或刪除這個檔案。每一行是一個以 `json.dumps(ensure_ascii=False)` 寫的 JSON 物件，以 `\n` 結束；標題或內容中的 U+0085、U+2028、U+2029 原樣寫入，所以讀取只在 `\n` 切行（`onprem_llm_evals/jsonl.py`，專案中讀 JSONL 的地方都用它），不用 `str.splitlines`。

## 執行

```bash
uv run agent serve
uv run agent run "Is the root filesystem more than 80% full? If it is, open a ticket."
```

`agent serve` 在前景執行，每個訊息在 stderr 印一行（方法、工具、結果、毫秒數）。`agent run` 依序：取得 LLM server 的事實與 manifest（與 `chat` 相同）、連上 MCP server（`server/discover`，被拒絕時改用 `initialize` 與 `notifications/initialized`）、`tools/list`，再進入 loop。

Loop 的一步是一次模型呼叫與它要求的工具呼叫。模型回傳 tool call 時，每個呼叫依序：名稱不在工具清單中、參數不是合法的 JSON、不是 JSON 物件、不符合工具的 schema 時都不送出；通過後經過檢查點（見[權限控管與人工核准](agent-permissions.md#權限控管與人工核准)；沒有政策時全部允許），再以 MCP client 呼叫（逾時預設 60 秒）。被檢查點擋下的呼叫不送出。每種失敗都以 `Error: ` 開頭的文字當作這個呼叫的結果回給模型，並依種類計數，loop 繼續。模型不呼叫工具時以它的文字作為最終回答結束（`answer`）。第 8 步（`--max-steps`）的模型仍要求工具時，這些呼叫不執行（沒有下一次模型呼叫會讀到結果），以 `step_limit` 結束；模型呼叫失敗時以 `model_error` 結束。每一步印出模型要求的呼叫數與 token 數，每個呼叫印出工具名稱、模型寫的參數，以及結果的長度與前 200 個字元（失敗時是種類）；因步數上限不執行的呼叫也印出名稱與參數，標為 `(not run)`。最後印出回答與停止原因。結束碼：`answer` 為 0，`step_limit` 與 `model_error` 為 1，MCP server 無法連線或連線失敗時為 2（不寫 run record）。

System message 是 `src/onprem_llm_evals/agent/loop.py` 的 `SYSTEM_PROMPT`，請求不串流，temperature 預設 0。`native` 格式時 LLM server 要回傳結構化的 `tool_calls`，vLLM 的作法是以 `--enable-auto-tool-choice --tool-call-parser hermes`（Qwen2.5 的 tool call 格式）啟動，2026-12-02 在 VM 上的結果見 [2026-12-02 在 VM 上執行 agent](results/agent-tool-calls.md#2026-12-02-在-vm-上執行-agent)。請求只帶 `temperature`（與 `--seed` 給的 `seed`），vLLM 其餘的取樣參數取自模型的 `generation_config.json`，run record 看不到，見該節。

| `agent serve` 的旗標 | 預設值 |
| --- | --- |
| `--port` | 8003 |
| `--ticket-store` | `.agent/tickets.jsonl` |
| `--host-timeout` | 10 秒 |
| `--host-output-cap` | 4000 字元 |
| `--collection`、`--strategy`、`--rerank`、`--depth` 與其他檢索旗標 | 與 `rag ask` 相同 |

| `agent run` 的旗標 | 預設值 |
| --- | --- |
| `--mcp-url` | `http://127.0.0.1:8003/mcp` |
| `--base-url` | `http://127.0.0.1:8000/v1` |
| `--model` | `mlx-community/Qwen2.5-7B-Instruct-4bit` |
| `--max-tokens` | 1024（每次模型呼叫） |
| `--temperature` | 0.0 |
| `--seed` | 不帶（請求沒有 `seed` 欄位）；給了就在每個請求帶這個 `seed` |
| `--max-steps` | 8 |
| `--tool-format` | `native`（另一個是 `prompt`） |
| `--no-parallel-tool-calls` | 不帶（請求沒有 `parallel_tool_calls` 欄位）；給了就在每個請求帶 `"parallel_tool_calls": false`，只用於 `native` |
| `--tool-timeout` | 60 秒（每次工具呼叫） |
| `--policy` | 無（全部允許）；政策檔的路徑 |
| `--approver` | `terminal`（另有 `approve`、`deny`；要有 `--policy`） |
| `--approval-timeout` | 60 秒（等人回答的時間；要有 `--policy`） |
| `--feedback` | `states-outcome-and-asks`（被擋下的呼叫回給模型的文字的版本，另有 `current`、`states-outcome`；2026-12-05 之前預設是 `current`；要有 `--policy`），見[回填文字的版本](agent-permissions.md#回填文字的版本) |
| `--on-tool-call-text` | `answer`（回覆是 server 沒有解析的 tool call 文字時當成最終回答；`retry` 請模型重送），見 [server 沒有解析的 tool call 文字](#server-沒有解析的-tool-call-文字--on-tool-call-text) |
| `--server-manifest` | `.server/manifest.json` |
| `--runs-dir` | `runs` |

## 每則回覆只要一個呼叫：`parallel_tool_calls`

```bash
uv run agent run --no-parallel-tool-calls "Find the process using the most CPU, then open a ticket."
PARALLEL_TOOL_CALLS=false scripts/agent-tasks.sh host-ticket
```

另一種作法是在請求中要求引擎每則回覆最多一個呼叫：`--no-parallel-tool-calls` 讓 `native` 格式的每個請求多帶 `"parallel_tool_calls": false`（放在 `tool_choice` 之後），並記在 `workload.tools.format.parallel_tool_calls`，所以與沒有這個旗標的執行比較時，`runs diff` 只列出這一行。沒有這個旗標時請求不帶這個欄位，與加入它之前逐位元相同。`prompt` 格式的請求沒有 `tools`，這個欄位對它沒有意義，所以與 `--tool-format prompt` 一起給時以結束碼 2 停止，不連線、不寫 run record。

vLLM 0.33.0（hermes parser）接受這個欄位：2026-12-03 在 VM 上帶這個欄位的 48 個請求都沒有錯誤，回覆都只有一個呼叫（見 [2026-12-03 在 VM 上比較單獨一輪與 `parallel_tool_calls`](results/agent-policies.md#2026-12-03-在-vm-上比較單獨一輪與-parallel_tool_calls)）。其他引擎與版本沒有量。loop 不依賴它：引擎仍回多個呼叫時，照常逐一處理。它與 `own_turn` 的差別是作用的位置：`parallel_tool_calls` 在模型產生之前要求，對所有工具都一樣；`own_turn` 在 client 端檢查，只對政策指定的呼叫，並把原因告訴模型。

## server 沒有解析的 tool call 文字：`--on-tool-call-text`

```bash
uv run agent run --on-tool-call-text retry "Look up the restart backoff, then open a ticket."
uv run agent taskset run --on-tool-call-text retry
```

模型的回覆沒有 tool call，內容卻有 `<tool_call>`：模型寫了呼叫，但 server 的 parser 沒有把它轉成 tool call（例如 JSON 字串中有未跳脫的換行，見[回答是 tool call 文字](results/agent-tasks.md#回答是-tool-call-文字)），回覆以一般文字回傳。`agent run` 與 `agent taskset run` 的 `--on-tool-call-text` 決定 loop 怎麼處理這種回覆：

| 值 | 行為 |
| --- | --- |
| `answer`（預設） | 當成最終回答，停止原因是 `answer`。與加入這個選項之前相同，送給模型的請求逐字相同 |
| `retry` | 不當成最終回答：回覆照原樣留在對話中（assistant message），後面接一則 user message，再進入下一步 |

`retry` 加的 user message 是 `agent/loop.py` 的 `TOOL_CALL_TEXT_RETRY`，全文如下（`\n` 是反斜線與 n 兩個字元）：

`Error: your last message contains tool-call text that was not parsed as a tool call, so no tool was run. If you need a tool, send the call again with valid JSON arguments; inside a JSON string, write a line break as \n. If you need no tool, reply with your final answer.`

- **判斷條件**：回覆沒有被解析出的 tool call，而且內容含有 `<tool_call>`。任務集回答一欄的 `tool_call_text` 用同一個函式（`loop.holds_tool_call_text`）。
- **步數**：重試佔一步，沒有另外的次數上限，步數上限就是上限。最後一步的回覆是這種文字時不再加 user message（沒有下一次模型呼叫會讀到），停止原因是 `step_limit`，沒有最終回答。
- **為什麼用 user message**：被解析出的呼叫才有 tool call id，`native` 格式的 `tool` message 要對應一個 id，這裡沒有。
- **不做的事**：loop 不自己解析或修補這段文字。那等於由 client 代替 server 的 parser，量到的就不是引擎的行為。Server 的 parser 設定與 system prompt 都不改。
- **`prompt` 格式**：回覆有 `<tool_call>` 時，`PromptFormat` 一定會讀出呼叫，讀不懂的記為 `malformed_call` 回給模型，所以不會走到這裡。這個選項實際上只影響 `native` 格式。
- **輸出**：這種回覆那一步印 `step N: tool-call text (...)`，`answer` 也一樣（之前印的是 `answer`）；`retry` 另印一行說明已請模型重送；停在步數上限時印出原因。`retry` 時開始的地方另印 `on tool-call text: retry`。

**紀錄**（`agent run` 的[紀錄](#紀錄)與任務集的[紀錄](agent-tasks.md#紀錄)兩節也列出這些欄位）：

- `workload.on_tool_call_text`：`{"mode": "answer"}`，或 `{"mode": "retry", "message": 全文}`。每筆都寫，預設也寫。沒有這個欄位的紀錄是加入選項之前的，讀成 `answer`（`loop.recorded_on_tool_call_text`），因為那時只有這一種行為。
- `results.steps[].tool_call_text`：這一步的回覆是不是這種文字，兩種設定都記。`results.tool_call_text_replies`：這種回覆的次數。舊紀錄沒有這兩個欄位，次數以同一個判斷從 `results.steps` 算出（`loop.recorded_tool_call_text_replies`）；舊紀錄只可能在最後一步出現。
- Trace：每則這種回覆一個 `agent.tool_call_text` span（在 `agent.run` 底下），屬性有 `agent.step`、`agent.on_tool_call_text`，以及 `agent.tool_call_text.action`（`answer`、`retry`，或最後一步時的 `step_limit`）。
- 任務集紀錄的 `workload.on_tool_call_text` 同上，每次執行另記 `tool_call_text_replies`。舊的任務集紀錄讀成 `answer`；每次執行的次數，回答一欄是 `tool_call_text` 時是 1，否則是 0（`taskrun.text_replies`）。`recheck` 照抄來源的 `workload`，次數從每次執行的 run record 讀。

**顯示**：

- 任務集的成功率表：第一行印 `on tool-call text 模式`；多一欄 `text replies`，是有這種回覆的執行數，不論之後怎樣。`tool-call text` 一欄仍是最終回答是這種文字的執行數，在 `retry` 下是 0。每次執行印的那一行與 `failures`，在次數不為 0 時印 `tool-call text replies N`。
- `taskset classify`：`tool_call_text` 類別分為 `taken as the answer`（`answer` 下把文字當成回答）、`step limit after a retry`（`retry` 之後停在步數上限），以及 `answered after a retry`（`retry` 之後以一般回答結束而沒有通過，而且其他類別都不成立）。`retry` 之後通過的執行不分類；之後因其他類別說得出的原因沒通過的，歸到那一類。報告另有一段，依紀錄的模式列出有這種回覆的執行數、回覆數、其中通過幾次，以及題目。
- `agent compare`：每次執行那一行印 `tool-call text N (模式)`，步驟列中這種回覆記為 `tool-call text`，總計多一列 `tool-call text`。兩組只差模式時，以模式當作兩組的名稱。

**限制**：

- `step limit after a retry` 只看「有這種回覆」與「停在步數上限」。重試後模型送出了合法的呼叫，之後因其他原因用完步數的執行，也歸到這一類。是不是重試佔掉的那一步造成的，要讀 trace。
- 重試佔一步，所以步數上限小的題目更早碰到上限。
- `tasks/agent.toml` 的 `step-limit`（`max_steps = 2`，成功條件是停在 `step_limit`、0 張工單）：第 2 步的回覆是這種文字時，`answer` 下停止原因是 `answer`，失敗；`retry` 下那是最後一步，不重送，停止原因是 `step_limit`，通過。這是規則的結果，模型沒有重送，所以比較兩種設定的成功率時，這一題要分開看。
- `answered after a retry` 只看「有這種回覆」與「其他類別都不成立」，不知道重試之後模型有沒有送出合法的呼叫；要讀 trace。
- 重送的訊息只有一種措辭，沒有比較過其他寫法。
- 2026-12-05 在 VM 上量過一次，見[量測結果](results/agent-tool-calls.md#--on-tool-call-text-的量測結果)。

## prompt 格式

`agent run --tool-format prompt` 的請求只有 `messages`，system message 是 `SYSTEM_PROMPT` 加上一段工具說明（樣板是 `agent/prompt_format.py` 的 `INSTRUCTIONS`）：每行一個工具，是含 `name`、`description` 與 `parameters`（工具的 `inputSchema`）的 JSON 物件，取自 `tools/list` 的結果，與 `native` 格式送出的定義相同；接著說明呼叫的寫法：

```
<tool_call>
{"name": "host_status", "arguments": {"check": "disk"}}
</tool_call>
```

選這個寫法的原因：它是 Qwen2.5 的 chat template 教模型呼叫工具的寫法，7B 模型在沒有 template 幫助時也照得出來；固定的標籤加上一個 JSON 物件，讓 client 可以嚴格地讀，寫錯時也知道錯在哪裡。代價是這個寫法對 Qwen 系列最熟悉，換成其他模型時它只是一段說明；比較的對象是「誰把工具放進 prompt、誰讀出呼叫、結果以什麼角色送回」，不是標籤本身。

讀法（`parse_calls`）：

- 回覆中沒有 `<tool_call>` 也沒有 `</tool_call>`：整段是最終回答。
- 每一對 `<tool_call>`…`</tool_call>` 是一個呼叫，同一則回覆可以有多個，依出現的順序執行。標籤外的文字保留在對話與紀錄中，但有呼叫時它不是回答。
- 標籤之間要是一個 JSON 物件，只有 `name`（非空字串）與 `arguments`（物件；省略時當作 `{}`）兩個鍵。不是合法的 JSON、不是物件、沒有 `name`、`arguments` 不是物件（例如寫成 JSON 字串），或有其他的鍵，都是格式錯誤的呼叫。
- `<tool_call>` 在下一個 `<tool_call>` 或回覆結尾之前沒有 `</tool_call>`、或 `</tool_call>` 之前沒有 `<tool_call>`，也是格式錯誤的呼叫。回覆因 `max_tokens` 停止（`finish_reason` 是 `length`）而標籤沒有關上時，錯誤訊息說明呼叫被截斷。
- 格式錯誤的呼叫不執行，以 `Error: ` 開頭的說明（包括正確的寫法）當作它的結果回給模型，計入 `malformed_call`，loop 繼續。所以明顯想呼叫工具的回覆不會被當成最終回答。讀得出來的呼叫之後的檢查與 `native` 相同：不存在的工具是 `unknown_tool`，參數不符 schema 是 `invalid_arguments`。
- 呼叫的 id 是 `call-<步數>-<序號>`。紀錄中的 `arguments` 是解析後重新序列化的 JSON；模型寫的原文在該步的 `content`。

結果在同一步的所有呼叫執行完後，以一則 `user` message 送回，每個呼叫一段，順序與呼叫相同：

```
<tool_response name="host_status">
{"check": "disk", ...}
</tool_response>
```

LLM server 不需要 tool call 的設定。依 vLLM 0.33.0 的原始碼，以 `--enable-auto-tool-choice --tool-call-parser hermes` 啟動的 server 也可以用：沒有 `tools` 的請求，`tool_choice` 預設是 `none`，hermes parser 不從文字中取出呼叫，`<tool_call>` 原樣留在 `content`（`entrypoints/openai/chat_completion/protocol.py`、`parser/abstract_parser.py` 的 `_extract_tool_calls`）。這是讀原始碼的推論，在 VM 上的量測見下一節。

## 兩種格式的比較

```bash
TOOL_FORMAT=prompt scripts/agent-tasks.sh          # 十個任務，prompt 格式；預設是 native
uv run agent compare --since <第一個 run id>      # 或列出 run id
```

`agent compare` 離線讀 `runs/` 中的 `agent run` 紀錄（`--since` 加上從那個 id 起的全部執行，也可以直接列出 run id），依 `workload.tools.format.name` 分成兩組，以任務的文字與步數上限配對，每個任務列出兩組各次執行的停止原因、步數、每一步的工具呼叫（`名稱[檢查點的決定]:結果種類`，例如 `create_ticket[rejected]:approval_rejected`；沒有政策時沒有方括號）、非零的錯誤種類、token 數、有政策時的政策檔與核准者，以及每張工單：`create_ticket` 寫入的嚴重度、標題與內容，與工具結果回傳的 id。最後是兩組的合計（執行數、各停止原因、步數、工具呼叫、工單、token、秒數、等待核准的秒數、各種錯誤與檢查點的各種決定）。這個版本之前的紀錄沒有檢查點的決定，它們的錯誤種類（例如 `denied`）以原本的名稱另列一行。它不評分，也不看最終回答：任務有沒有完成要看工具結果與工單的內容（2026-12-02 的 `host-ticket` 就是回答與工單不一致的例子）。不是剛好兩種格式時結束碼為 2。

同一種格式的兩組（例如同一個格式在兩種 server 設定或兩份政策下）以 `--against` 指定：`agent compare <第一組的 run id> --against <第二組的 run id> [--labels 名稱一 名稱二]`。沒有 `--labels` 時，兩組的格式不同就以格式命名，格式相同而政策不同就以「政策檔名/核准者」命名（沒有政策是 `allow_all`），否則是 `first` 與 `second`。每次執行另印出 `agent.run` span 的秒數（有等待核准時另印等待的秒數），合計多一列秒數。

以真的模型量測的結果見 [2026-12-02 在 VM 上比較兩種 tool call 格式](results/agent-tool-calls.md#2026-12-02-在-vm-上比較兩種-tool-call-格式)。

## 紀錄

`agent run` 的 `run.json`。`run_id` 在第一次工具呼叫之前就決定（工單要記錄它），所以執行目錄在開始時建立。

| 欄位 | 內容 |
| --- | --- |
| `environment.server` | LLM endpoint 的事實與 manifest，與 `chat` 相同 |
| `environment.mcp_server` | MCP server 的 port；這次連線實際使用的 `protocol_version`（`2026-07-28` 或 `2025-11-25`）與 `negotiation`（`server/discover`，或 `initialize` 與 `server/discover` 被拒絕的情形）；`server/discover` 列出的 `supported_versions`（握手時是 null）；server 回報的 `server_info`（名稱、版本）、`capabilities`、`meta`（server 的設定）與 `instructions` |
| `workload.task` | 任務 |
| `workload.system_prompt` | system message 全文與 SHA-256 |
| `workload.request` | 每次模型呼叫的參數：`model`、`max_tokens`、`temperature`、`stream`，有 `--seed` 時另有 `seed`；格式自己的欄位（`native` 的 `tool_choice`）記在 `workload.tools.format` |
| `workload.tools` | tool call 格式（`format`：`name` 是 `native` 或 `prompt`，`native` 有 `--no-parallel-tool-calls` 時另記 `parallel_tool_calls: false`，`prompt` 另記 system message 中工具說明的全文樣板 `instructions`）、`tools/list` 回傳的工具定義（`definitions`）與它的 SHA-256（以排序鍵、無空白的 JSON 計算） |
| `workload.max_steps`、`workload.tool_timeout_s` | 步數上限、每次工具呼叫的逾時 |
| `workload.on_tool_call_text` | `--on-tool-call-text` 的模式（`mode`），`retry` 時另有重送的訊息全文（`message`）；沒有這個欄位的紀錄讀成 `answer` |
| `workload.gate` | 檢查點。沒有政策時是 `{"name": "allow_all"}`；有政策時 `name` 是 `policy`，`policy` 是政策檔的 `path`（照指令給的寫法）、`sha256`、全文 `text`，與解析後的 `default` 與 `rules`；`approver`（`terminal`、`approve`、`deny`）、`approval_timeout_s`、重送被拒絕的呼叫時的作法（`repeated_rejections`）回給模型的文字的版本（`feedback_version`，2026-12-05 起每筆都有；沒有這個鍵的是之前的紀錄，用的是 `current`）與樣板全文（`feedback`） |
| `results.stop_reason`、`results.steps_taken`、`results.answer` | 停止原因（`answer`、`step_limit`、`model_error`）、步數、最終回答 |
| `results.tool_call_text_replies` | 回覆是 server 沒有解析的 tool call 文字的次數；舊紀錄沒有，從 `results.steps` 算出 |
| `results.tool_calls`、`results.errors`、`results.tokens` | 工具呼叫數（包括被擋下的）；依種類的錯誤數（`malformed_call`（只在 `prompt` 格式）、`invalid_json`、`invalid_arguments`、`unknown_tool`、`policy_denied`、`own_turn_required`、`approval_rejected`、`approval_missing`、`tool_error`、`timeout`、`protocol_error`、`transport_error`；加入政策之前的紀錄有 `denied`，沒有檢查點的種類；加入單獨一輪之前的紀錄沒有 `own_turn_required`）；全部模型呼叫的 prompt 與 completion token 數 |
| `results.gate_outcomes` | 檢查點各種決定的次數：`allow_all`（沒有政策）、`policy_allow`、`policy_deny`、`shared_reply`（規則要求單獨一輪而沒有單獨，沒有執行；之前的紀錄沒有這個鍵）、`approved`、`rejected`、`timeout`、`input_closed`、`no_terminal`。參數沒通過檢查而沒走到檢查點的呼叫不算 |
| `results.time_ms` | 這次執行的時間依用途分開，單位毫秒（都不含開始之前描述 client 硬體的時間，見表下）：`run`（`agent.run` span）、`model`（全部 `chat.completions` span 的合計）、`approval`（全部 `agent.approval` span 的合計，即等待核准者的時間）、`tool_execution`（全部 `mcp.tools_call` span 的合計，即工具實際執行的時間） |
| `results.steps[]` | 每一步的模型呼叫結果（`trace_id`、`error`、`finish_reason`、token 數）、模型的文字，以及每個工具呼叫：id、名稱、模型寫的參數原文、結果種類（`ok` 或錯誤種類，步數上限時是 `not_run`）、回給模型的文字、字元數、`gate`、`executed`、四個時間欄位與 span id；每一步另有 `tool_call_text`（回覆是不是 server 沒有解析的 tool call 文字，舊紀錄沒有）。`gate` 是檢查點的決定：`outcome`（同 `results.gate_outcomes` 的種類），有政策時加上 `action`（`allow`、`ask`、`deny`；`shared_reply` 時是規則單獨時的動作，這次沒有套用）與 `rule`（規則的 `id` 或 `default`），`shared_reply` 時加上 `calls_in_reply`（那則回覆的呼叫數，包括這一個），問過核准者時加上 `approval`（`approver`、`decision`、拒絕的 `reason`、`waited_ms`，以及重送被拒絕的呼叫時的 `repeat_of`）；參數沒通過檢查時是 null。`executed` 是呼叫有沒有送到 MCP server |
| `results.messages` | 送給模型的完整對話：system（`prompt` 格式包括工具說明）、user、每一步的 assistant message 與結果（`native` 是 `tool` message，`prompt` 是 `user` message） |
| `results.requests[]` | 每次模型呼叫的結果，與 `chat` 相同 |

**描述 client 硬體的時間不算在內**：

- `environment.client` 在開始之前描述一次：`agent run` 每次一次，`agent taskset run` 每個任務集一次，所有執行共用。
- Linux 上的 `nvidia-smi` 在 GPU 閒置時可能要好幾秒。
- 這段時間在 `agent.run` span 之外，所以不在 `results.time_ms` 與任務集的平均秒數中；`tests/test_host_probe_timing.py` 以假的慢 `nvidia-smi` 檢查這一點。
- 已發表的每次執行秒數因此不受它影響。

每個工具呼叫的時間欄位：`duration_ms` 是 `agent.tool_call` span 的長度，包括參數檢查、政策判定、等待核准與執行；`approval_ms` 是 `agent.approval` span 的長度，即等待核准者回答的時間，沒有問核准者時（包括重送被拒絕的呼叫）是 null；`execution_ms` 是 `mcp.tools_call` span 的長度，即 MCP 請求送出到收到結果（含 HTTP 與 server 端的執行），沒有送出時是 null。`duration_ms` 減去另外兩者是 agent 端的檢查，通常不到一毫秒。模型呼叫的時間在 `results.time_ms.model` 與每個 `chat.completions` span。

設定相同的兩次 `agent run`，`runs diff` 印出 `identical`；回答、步數與工具結果都在 `results`，不比對。只換政策檔（或核准者、逾時）的兩次執行，`runs diff` 只列出 `workload.gate` 底下的欄位。同一個任務以兩種格式各跑一次，`runs diff` 只列出 `workload.tools.format` 底下的欄位（`workload.system_prompt` 記的是兩種格式共用的部分）。這個 commit 之前的 `native` 執行把 `tool_choice` 記在 `workload.request`，與之後的執行比較時會多出這兩行。

Trace 是一棵樹：根是 `agent.run`（屬性有 `run_id`、步數上限與停止原因），底下依序是 `mcp.connect`（屬性 `mcp.protocol_version` 與 `mcp.negotiation`）、`mcp.tools_list`，以及每一步的 `chat.completions`（屬性 `agent.step`，底下的 span 與 `chat` 相同）與每個工具呼叫的 `agent.tool_call`；回覆是 server 沒有解析的 tool call 文字時另有一個 `agent.tool_call_text`（屬性 `agent.step`、`agent.on_tool_call_text`、`agent.tool_call_text.action`）。`agent.tool_call` 的屬性是 `agent.step`、`tool.name`、`tool.call_id`、`tool.arguments`（模型寫的原文，最多 2,000 字元）、`gate.outcome`（呼叫有走到檢查點時，種類同 `results.gate_outcomes`）、`policy.action` 與 `policy.rule`（有政策時）、`gate.calls_in_reply`（`shared_reply` 時）、`gate.repeat_of`（重送被拒絕的呼叫時）、`tool.outcome`、`tool.is_error`、`tool.executed`（有沒有送到 MCP server）與 `tool.result_chars`，span 的長度是整個呼叫的時間；失敗或被擋下的呼叫 `status` 是 `error`。它底下有兩種子 span：`agent.approval` 是等待核准者的那一段（屬性 `approval.approver`、`approval.timeout_s`、`policy.rule`、`approval.decision`（`approved`、`rejected`、`timeout`、`input_closed`、`no_terminal`）與 `approval.reason`），`mcp.tools_call` 是送到 MCP server 的那一段（屬性 `tool.name` 與 `tool.outcome`）。這個版本之前的 trace 在 `agent.tool_call` 上記的是 `policy.allowed`，沒有子 span。

## 互通性檢查

以官方的 MCP Python SDK 檢查兩個方向：SDK 的 client 連手寫的 server，以及手寫的 client 連 SDK 做的 server。SDK 裝在 repo 內自己的環境 `.engines/mcp-sdk`，不是專案的相依：

```bash
uv venv --python 3.12 .engines/mcp-sdk
VIRTUAL_ENV=.engines/mcp-sdk uv pip install mcp==2.3.0
uv run agent serve        # 另一個終端機
.engines/mcp-sdk/bin/python -I scripts/mcp-interop.py
.engines/mcp-sdk/bin/python -I scripts/mcp-sdk-server.py          # 另一個終端機；加 --json 改成 JSON 回應
uv run python scripts/mcp-client-check.py
```

`scripts/mcp-interop.py` 以 SDK 的 `Client` 連三次：預設的 `auto` 模式（先送 `server/discover`，被拒絕才握手）、固定 `2026-07-28`（不探測、不退回），以及只用握手的 `legacy` 模式。每次檢查使用的版本，列出工具，呼叫 `host_status`（`uptime`）、`create_ticket`、`search_docs`，以及三個應該失敗的呼叫（不在清單中的檢查、缺參數的工單、不存在的工具），印出結果，有任何不符預期時結束碼為 1。`scripts/mcp-sdk-server.py` 以 SDK 的 `MCPServer` 提供一個 `add` 工具（127.0.0.1:8013/mcp），`scripts/mcp-client-check.py` 以專案的 client 在 `auto`、`modern`、`legacy` 三種模式各連一次並呼叫 `add`。

互通性檢查的結果見 [2026-12-03 的互通性檢查](results/agent-tool-calls.md#2026-12-03-的互通性檢查)。
