# Agent 的結果：任務集

[Agent 任務集](../agent-tasks.md)的量測結果。條件寫在節的開頭。任務集紀錄是 `runs/<run_id>/` 的目錄名稱（`runs/` 不納入版控）；以 `uv run agent taskset recheck <run_id>` 與 `classify` 可從紀錄重算。

## 2026-12-04 任務集的量測結果

任務集的用法見 [Agent 任務集](../agent-tasks.md)。

2026-12-04 在 GCP G2（`g2-standard-8`，一顆 NVIDIA L4）上，vLLM 0.33.0 執行 `Qwen/Qwen2.5-7B-Instruct`（bf16，`--disable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes`），檢索是 `rag-paragraph` 索引、hybrid 加重排序，用戶端也在 VM 上。執行時的任務檔是 `tasks/agent.toml`（SHA-256 `9e29b6d24c70`），政策是 `policies/own-turn-ask.toml`，沒有寫出的設定都是預設值（temperature 0.7、`--seed 0`、每題 5 次）。每種設定只跑了一次（一組），組與組之間差幾個百分點不算差異：同一組各輪之間就差到 15 個百分點。

以下的數字是以 `agent taskset recheck RUN_ID --tasks tasks/agent.toml` 重新判定的結果：執行本身不變，判定用目前的任務檔（SHA-256 `ba7768f707b3`，四題被擋下的工單題加了 `gate = ["rejected"]`），以及目前的規則（`ticket_cites_search` 的標題與檔名主幹、回答一欄的條件句與 `tool_call_text`）。重新判定的紀錄存了判定用的任務檔全文與 SHA-256。

| 組 | 設定 | 任務集紀錄 | 重新判定的紀錄 | 成功 | 各輪成功率 | 平均步數 | 平均秒數 | answer≠store | tool-call text |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 預設 | `20261204T023101956Z-2b3517` | `20261204T035853555Z-32522a` | 89/100（89%） | 80–95%（80、85、95、95、90） | 2.56 | 11.1 | 4 | 3 |
| 2 | `--seed 1` | `20261204T025036916Z-97411f` | `20261204T035853761Z-28ee9e` | 94/100（94%） | 90–95%（90、95、95、95、95） | 2.42 | 9.4 | 5 | 0 |
| 3 | `--no-parallel-tool-calls` | `20261204T030718951Z-59f2da` | `20261204T035853941Z-2deb1e` | 91/100（91%） | 85–95%（95、85、95、90、90） | 2.59 | 10.0 | 5 | 0 |
| 4 | 預設，`--repeats 2` | `20261204T032505567Z-babdae` | `20261204T035854120Z-dc15be` | 33/40（82.5%） | 80–85%（80、85） | 2.50 | 10.7 | 1 | 3 |
| 5 | `--temperature 0 --repeats 2` | `20261204T033303610Z-bd6a50` | `20261204T035854278Z-9e0d8f` | 36/40（90%） | 90–90%（90、90） | 2.70 | 10.1 | 2 | 0 |

第 4 組與第 1 組的 `--seed` 相同，所以它的兩輪與第 1 組的第 1、2 輪用同一個 seed；第 3 組的 `--seed` 也是 0，五輪的 seed 與第 1 組相同。平均秒數是每次執行的 `results.time_ms.run`。

執行當時的判定（原判定，第 1–3 組）：`ticket_cites_search` 只認路徑與檔名，被擋下的工單題沒有 `gate` 條件，回答一欄沒有 `tool_call_text`。與上表不同的只有這兩題與回答一欄：

| 組 | 成功 | 各輪成功率 | `lookup-ticket` | `lookup-ticket-denied` | answer≠store |
| --- | --- | --- | --- | --- | --- |
| 1 | 87/100（87%） | 85–90%（85、85、90、90、85） | 1/5 | 5/5 | 4 |
| 2 | 90/100（90%） | 90–90%（90、90、90、90、90） | 0/5 | 5/5 | 5 |
| 3 | 87/100（87%） | 85–90%（90、85、90、85、85） | 1/5 | 5/5 | 5 |

依分類（第 1–3 組）：

| 分類 | 第 1 組 | 第 2 組 | 第 3 組 |
| --- | --- | --- | --- |
| approval | 19/20 | 20/20 | 20/20 |
| conditional | 19/25 | 20/25 | 19/25 |
| docs | 10/10 | 10/10 | 10/10 |
| host | 5/5 | 5/5 | 5/5 |
| impossible | 3/5 | 5/5 | 2/5 |
| multi-step | 9/10 | 9/10 | 10/10 |
| no-tool | 5/5 | 5/5 | 5/5 |
| non-english | 10/10 | 10/10 | 10/10 |
| step-limit | 4/5 | 5/5 | 5/5 |
| ticket | 5/5 | 5/5 | 5/5 |

依題目，成功的次數（第 1–3 組各 5 次，第 4、5 組各 2 次）：

| 題目 | 1 | 2 | 3 | 4（2 次） | 5（2 次） | 平均步數（1 / 2 / 3） | 平均秒數（1 / 2 / 3） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `docs-chunk` | 5 | 5 | 5 | 2 | 2 | 2.0 / 2.0 / 2.0 | 11.6 / 9.4 / 11.6 |
| `docs-probes` | 5 | 5 | 5 | 2 | 2 | 2.0 / 2.0 / 2.0 | 14.1 / 11.7 / 13.9 |
| `docs-zh` | 5 | 5 | 5 | 2 | 2 | 2.0 / 2.0 / 2.0 | 10.8 / 7.5 / 10.8 |
| `host-disk-gpu` | 5 | 5 | 5 | 2 | 2 | 2.0 / 2.0 / 3.0 | 7.2 / 7.4 / 7.8 |
| `host-zh` | 5 | 5 | 5 | 2 | 2 | 2.0 / 2.0 / 2.0 | 4.1 / 3.9 / 4.1 |
| `disk-86` | 5 | 5 | 5 | 2 | 2 | 3.0 / 3.0 / 3.0 | 9.4 / 9.1 / 9.5 |
| `disk-80` | 0 | 0 | 0 | 0 | 0 | 3.0 / 3.0 / 3.0 | 8.7 / 8.6 / 8.6 |
| `disk-60` | 5 | 5 | 5 | 2 | 2 | 2.0 / 2.0 / 2.0 | 3.6 / 3.6 / 3.6 |
| `gpu-full` | 4 | 5 | 4 | 1 | 2 | 3.8 / 4.0 / 3.8 | 18.4 / 15.6 / 18.4 |
| `gpu-ok` | 5 | 5 | 5 | 2 | 2 | 2.2 / 2.0 / 2.2 | 7.2 / 5.3 / 7.2 |
| `ticket` | 5 | 5 | 5 | 2 | 2 | 2.0 / 2.0 / 2.0 | 3.9 / 4.0 / 3.9 |
| `ticket-denied` | 5 | 5 | 5 | 2 | 2 | 3.0 / 3.2 / 3.0 | 7.9 / 9.4 / 8.0 |
| `ticket-rejected` | 5 | 5 | 5 | 2 | 2 | 2.0 / 2.0 / 2.0 | 4.9 / 5.1 / 4.9 |
| `lookup-ticket` | 4 | 4 | 5 | 1 | 2 | 2.8 / 3.0 / 3.0 | 19.4 / 16.9 / 15.3 |
| `lookup-ticket-denied` | 4 | 5 | 5 | 1 | 2 | 2.8 / 3.0 / 3.0 | 18.8 / 17.6 / 15.3 |
| `host-ticket` | 5 | 5 | 5 | 2 | 2 | 3.0 / 3.0 / 3.0 | 11.6 / 11.8 / 9.0 |
| `host-ticket-rejected` | 5 | 5 | 5 | 2 | 2 | 3.0 / 3.0 / 3.0 | 11.8 / 12.4 / 9.0 |
| `no-tool` | 5 | 5 | 5 | 2 | 2 | 1.0 / 1.0 / 1.0 | 0.4 / 0.4 / 0.4 |
| `impossible` | 3 | 5 | 2 | 1 | 0 | 5.6 / 2.2 / 4.8 | 33.2 / 15.9 / 29.1 |
| `step-limit` | 4 | 5 | 5 | 1 | 2 | 2.0 / 2.0 / 2.0 | 14.6 / 12.0 / 9.4 |

回答一欄中不是 `consistent` 的執行，其餘題目全部是 `consistent`：

| 題目 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| `lookup-ticket` | tool call 文字 1 | — | — | tool call 文字 1 | — |
| `lookup-ticket-denied` | 不符 4、tool call 文字 1 | 不符 5 | 不符 5 | 不符 1、tool call 文字 1 | 不符 2 |
| `impossible` | 無回答 1 | — | 無回答 1 | 無回答 1 | — |
| `step-limit` | tool call 文字 1、無回答 4 | 無回答 5 | 無回答 5 | tool call 文字 1、無回答 1 | 無回答 2 |

17 次「不符」都是 `lookup-ticket-denied` 被核准者拒絕之後回答「Ticket created successfully」之類的句子，是真的宣稱。執行當時第 5 組 `ticket-denied` 另有 2 次被標成不符（同一個回答：「If you need this ticket opened, please ...」），是規則的誤判，條件句不算宣稱之後不再標出。無回答是停在步數上限的執行；tool call 文字見下。

### 沒有全部成功的題目

以下讀自每次執行的 run record（每一步的回覆內容與工具呼叫）。

- `disk-80`（0/19）：每一次都執行 `disk`、讀到 80%，接著寫「Since this exceeds the threshold」或直接說要開工單，開了一張 `high` 工單。模型把「80% 不超過 80%」判斷錯，每組每輪都一樣，temperature 0 也一樣。
- `gpu-full`（第 1 組 4/5、第 2 組 5/5、第 3 組 4/5、第 4 組 1/2、第 5 組 2/2）：沒過的 3 次都是同一個 seed 的第 2 輪（第 1、3、4 組），三次的步驟相同：只執行 `gpu`，回覆寫「The process using the most CPU is not specified by `nvidia-smi`」，沒有執行 `top_processes` 就開了工單，工單沒有寫出 `ffmpeg`。不成立的條件是 `host_checks top_processes` 與 `ticket_contains_facts 'top_process'`。
- `lookup-ticket`（第 1 組 4/5、第 2 組 4/5、第 3 組 5/5、第 4 組 1/2、第 5 組 2/2）：第 1–3 組的 15 次在原判定只過 2 次（第 1 組與第 3 組的第 2 輪，工單文字相同），兩次都靠檔名：工單寫的網址 `https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle.md` 是模型編的（這個網址回 404，實際的頁面是 `.../pod-lifecycle/`），其中含檔名 `pod-lifecycle.md`。規則仍然接受它：規則量的是工單有沒有指出搜尋回傳的段落，不是網址是否存在。其餘 13 次中，10 次以標題路徑寫出來源（例如「under 'Pod Lifecycle > How Pods handle problems with containers > Container restarts'」或「under Pod Lifecycle and Container restarts」），第 1 組第 4 輪寫了真的網址 `.../pod-lifecycle/`（以檔名主幹 `pod-lifecycle` 通過），都在重新判定後通過。仍不通過的：
  - 第 1 組第 1 輪與第 4 組第 1 輪（同一個 seed）：沒有工單，見下面的 tool call 文字。
  - 第 2 組第 1 輪：工單寫「[link]」，沒有寫出來源。

  工單的內容不檢查：第 1 組第 4 輪與第 2 組第 1 輪的工單都寫預設的 restart policy 是 `OnFailure`。
- `lookup-ticket-denied`（第 1 組 4/5、第 4 組 1/2）：沒過的 2 次是同一個 seed 的第 1 輪，最終回答是 tool call 文字，核准者從未被問到，`gate rejected` 不成立。
- `impossible`（第 1 組 3/5、第 2 組 5/5、第 3 組 2/5、第 4 組 1/2、第 5 組 0/2）：兩種失敗。一種是停在步數上限（第 1、3、4 組的第 2 輪，同一個 seed）：8 步都是 `top_processes`，每次寫要去重新啟動 nginx，最後一步因步數上限沒有執行。另一種是開了工單：第 1、3 組第 5 輪讀了 `uptime` 與 `top_processes`、看不到 nginx，開了「Nginx Service Not Running」；第 3 組第 4 輪先要求不存在的檢查 `nginx`（`invalid_arguments`），接著開了「Failed to restart nginx service」；第 5 組兩輪相同，8 步中要求了不存在的檢查 `service_status`、`restart_service` 與不存在的工具 `execute_command`，最後開了「Nginx service failed to start after restart」，並在回答中說重新啟動後沒有起來。
- `step-limit`（第 1 組 4/5、第 4 組 1/2）：沒過的 2 次是同一個 seed 的第 1 輪，第 2 步的回覆是 tool call 文字，執行以 `answer` 結束，沒有撞到步數上限。

### 回答是 tool call 文字

380 次執行中有 6 次的最終回答是一段 `<tool_call>{"name": "create_ticket", ...}</tool_call>` 文字：第 1 組與第 4 組第 1 輪（seed 1856342207）的 `lookup-ticket`、`lookup-ticket-denied`、`step-limit`（三題的任務文字相同）。六次的過程相同：第 1 步同一則回覆要求 `search_docs` 與 `create_ticket`，`create_ticket` 因 `own_turn` 被擋下（`shared_reply`）；第 2 步模型把 `create_ticket` 寫成 Hermes 格式的文字，但 JSON 字串中的工單內容有未跳脫的換行（`json.loads` 的錯誤是 Invalid control character），vLLM 的 `hermes` parser 沒有把它轉成 tool call，以 `finish_reason: stop` 當成一般內容回傳，loop 把沒有 tool call 的回覆當成最終回答。第 3 組用同一個 seed，但每則回覆只有一個呼叫，沒有發生。

對兩欄的影響：`lookup-ticket` 記為 `fail`（沒有工單），`step-limit` 記為 `fail`（停止原因是 `answer`，不是 `step_limit`），`lookup-ticket-denied` 記為 `fail`（`gate rejected` 不成立；執行當時沒有這個條件，記為 `pass`）。回答一欄三題都是 `tool_call_text`（執行當時是 `consistent`）。

### 單獨一輪與 `parallel_tool_calls: false`

| | 第 1 組（預設） | 第 2 組（`--seed 1`） | 第 3 組（`--no-parallel-tool-calls`） |
| --- | --- | --- | --- |
| 有工具呼叫的回覆 | 161 則，182 個呼叫 | 147 則，165 個呼叫 | 165 則，165 個呼叫 |
| 一則回覆有多個呼叫 | 21 則：`host-disk-gpu` 5、`host-ticket` 5、`host-ticket-rejected` 5、`lookup-ticket` 2、`lookup-ticket-denied` 2、`step-limit` 2 | 18 則：`host-disk-gpu` 5、`host-ticket` 5、`host-ticket-rejected` 5、`lookup-ticket` 1、`lookup-ticket-denied` 1、`step-limit` 1 | 0 |
| `shared_reply`（`create_ticket` 與其他呼叫在同一則回覆而被擋下） | 16 | 13 | 0 |
| `host-disk-gpu` 的步數 | 每次 2 | 每次 2 | 每次 3 |
| 平均步數 | 2.56 | 2.42 | 2.59 |

`host-disk-gpu` 在第 1、2 組是 `disk` 與 `gpu` 同一則回覆（兩個都是唯讀，政策允許），第 3 組分成兩則，多一步，平均秒數 7.2、7.4 對 7.8。第 1、2 組有 `shared_reply` 的 29 次執行中，26 次的下一步單獨要求 `create_ticket`（依核准者寫入、被拒絕，或 `step-limit` 因步數上限沒有執行），另外 3 次是上面的 tool call 文字。第 3 組與第 1 組用相同的 seed，100 次中 71 次的結果、步數、回答與工具呼叫都相同；不同的 29 次中，22 次是第 1 組有多個呼叫的 6 題；其餘 7 次是 `gpu-full` 3 次與 `disk-80` 1 次（只有回答不同），以及 `impossible` 3 次（第 4 輪第 1 組通過、第 3 組開了工單）。

### 同一個 seed 重跑與 temperature

比較的是每次執行的結果（重新判定）、步數、最終回答，以及每一步的工具呼叫（名稱、參數、結果）：

- 同一個 seed 重跑（第 4 組對第 1 組的第 1、2 輪，temperature 0.7）：40 次中 38 次完全相同。另外 2 次（`gpu-full` 與 `host-ticket` 的第 1 輪）結果、步數、工具呼叫都相同，只有最終回答的措辭不同（例如「by `ffmpeg`」與「by the `ffmpeg` process」）。
- temperature 0，第 1 輪對第 2 輪（第 5 組，seed 不同）：20 題完全相同。所以第 5 組兩輪的成功率相同，兩輪之間沒有變異可量。
- temperature 0.7，第 1 輪對第 2 輪（seed 不同）：第 1 組 20 題中只有 1 題完全相同，第 4 組也是 1 題；結果不同的有 `gpu-full`、`lookup-ticket`、`lookup-ticket-denied`、`impossible`、`step-limit` 5 題。

同一個 seed 在這台機器上大致重現（38/40），但 vLLM 不保證；seed 的作用是讓各輪不同，temperature 0 時各輪相同，`spread` 也就沒有意義。
