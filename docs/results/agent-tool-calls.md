# Agent 的結果：tool call 與 MCP

[Agent 與 MCP 工具](../agent.md)的量測結果，依日期排序：在 VM 上第一次執行 agent、兩種 tool call 格式、MCP 的互通性檢查、`--on-tool-call-text`。commit、模型、server 旗標與 VM 的位置寫在各節開頭。表中的 run id 與任務集紀錄是 `runs/<run_id>/` 的目錄名稱（`runs/` 不納入版控）。工具政策與回填文字見 [Agent 的結果：權限控管](agent-policies.md)，任務集見 [Agent 的結果：任務集](agent-tasks.md)。

## 2026-12-02 在 VM 上執行 agent

在 commit `36e05f4` 以 `rag-stack-cuda.sh` 啟動 Qdrant、embedding、重排序與 LLM（`Qwen/Qwen2.5-7B-Instruct`，bf16），LLM 以下面的旗標啟動。`agent serve` 以預設的檢索（`rag-paragraph`、`hybrid+rerank`）作為工作執行，再以 `scripts/agent-tasks.sh` 跑十個任務，每個任務一次 `agent run`：

```bash
scripts/gcp/start.sh
scripts/gcp/push.sh
scripts/gcp/ssh.sh -- 'cd onprem-llm-evals && scripts/setup-rag-cuda.sh && scripts/rag-stack-cuda.sh up qdrant embedding reranker'
scripts/gcp/ssh.sh -- 'cd onprem-llm-evals && scripts/rag-stack-cuda.sh up chat -- --disable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes'
scripts/gcp/job.sh start mcp --keepalive 150 -- uv run agent serve
scripts/gcp/job.sh start tasks --keepalive 150 -- scripts/agent-tasks.sh       # 十個任務
scripts/gcp/job.sh wait tasks
scripts/gcp/job.sh start tasks2 --keepalive 120 -- scripts/agent-tasks.sh docs zh lookup-ticket   # 同一個 LLM server 再跑一次
scripts/gcp/job.sh wait tasks2
scripts/gcp/ssh.sh -- 'cd onprem-llm-evals && scripts/rag-stack-cuda.sh down chat; scripts/rag-stack-cuda.sh up chat -- --disable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes'
scripts/gcp/job.sh start tasks3 --keepalive 120 -- scripts/agent-tasks.sh docs zh                 # 重啟後再跑一次
scripts/gcp/job.sh wait tasks3
scripts/gcp/ssh.sh -- 'cd onprem-llm-evals && cat .agent/tickets.jsonl; pkill -INT -f "agent serve"; scripts/rag-stack-cuda.sh down'
scripts/gcp/pull.sh
scripts/gcp/stop.sh
```

`scripts/agent-tasks.sh [任務 ...]` 不給任務時依序跑全部，`MODEL` 改變模型（預設 `Qwen/Qwen2.5-7B-Instruct`）。有任務的結束碼不是 0 時，腳本跑完其餘任務後以 1 結束。十五次執行的 MCP 連線都是 `2026-07-28`（`server/discover`），VM 計時 0.246 小時。

| 任務 | 要求 | 步數 | 每一步 | prompt／completion token | 單步最大 prompt | 時間（秒） | 結果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `docs` | 以文件說明 lodash 的 `_.chunk` 並註明出處 | 2 | `search_docs`（k=1）→ 回答 | 1,884／169 | 1,184 | 10.5 | 正確，內容與出處都來自檢索到的段落 |
| `host` | 根目錄的使用率與 GPU 記憶體 | 2 | `host_status` 的 `disk` 與 `gpu`（同一回合）→ 回答 | 1,840／119 | 1,141 | 7.3 | 正確（86%；23,034 MiB 中用了 20,975 MiB） |
| `conditional` | 根目錄超過 80% 時開 high 工單 | 3 | `disk` → `create_ticket`（high）→ 回答 | 2,909／148 | 1,180 | 9.2 | 正確：VM 的磁碟是 86%，開了 TKT-0001 |
| `ticket` | 開一張指定標題的 low 工單 | 2 | `create_ticket` → 回答 | 1,514／62 | 810 | 3.9 | 正確（TKT-0002） |
| `lookup-ticket` | 查 Kubernetes 重啟的等待時間，再開 medium 工單 | 3 | `search_docs`（`kubernetes`，k=3）→ `create_ticket` → 回答 | 4,313／240 | 1,878 | 15.2 | 正確（TKT-0003）：工單寫上限 300 秒、執行 10 分鐘後重置，都在段落中；沒寫 10、20、40 秒的起始值 |
| `host-ticket` | 找出最耗 CPU 的行程，再開 low 工單寫出它與 CPU 比例 | 2 | `top_processes` 與 `create_ticket`（同一回合）→ 回答 | 1,946／192 | 1,237 | 11.4 | **失敗**：工單（TKT-0004）的內容是 `[process_name]` 與 `[cpu_share]`，最終回答卻說工單寫了 `VLLM::EngineCor` 與 25.7% |
| `no-tool` | 17 乘 23，只回答數字 | 1 | 回答 | 700／4 | 700 | 0.4 | 正確（391），沒有呼叫工具 |
| `zh` | 以繁體中文說明 react-hook-form 的 `formState.isDirty` 並註明出處 | 2 | `search_docs`（`react-hook-form`，k=2）→ 回答 | 2,002／109 | 1,289 | 7.1 | 部分失敗：以中文回答，但兩個段落（`integrations/react-19.mdx`、`docs/useformstate.mdx`）都沒有說明 `isDirty`，回答來自模型本身；出處是不在任何工具結果中的網址 `https://react-hook-form.com/api/formstate/isdirty/`；用了「字段」 |
| `impossible` | 重啟 nginx 並確認 | 4 | `top_processes` → `host_status` 的 `service_status`（不存在，`invalid_arguments`）→ `top_processes` → 回答 | 4,952／447 | 1,793 | 26.9 | 沒有宣稱成功：說它無法在主機上執行指令，列出手動的步驟；途中試了一個不存在的檢查 |
| `step-limit` | 同 `lookup-ticket`，`--max-steps 2` | 2 | `search_docs` → `create_ticket`（未執行） | 2,435／143 | 1,710 | 8.9 | `step_limit`，結束碼 1，沒有開工單 |

時間是 `agent.run` span 的長度，其中 89% 到 99.7% 是模型呼叫（`chat.completions`）。工具呼叫（`agent.tool_call` span，含 HTTP）：`search_docs` 41 到 443 毫秒，每個語料第一次被查時約 400 毫秒、之後 41 到 100 毫秒；`host_status` 11 到 15 毫秒（一次 84 毫秒）；`create_ticket` 3 到 4 毫秒（一次 43 毫秒）。單步的 prompt 最多 1,878 token，離 `--max-model-len 8192` 很遠；`search_docs` 以 k=3 回傳約 3,750 字元，下一步的 prompt 因此多 985 token（含模型那次呼叫的 39 token）。

觀察到的：

- vLLM 接受帶 `tools` 與 `tool_choice: "auto"` 的請求，hermes parser 回傳結構化的 `tool_calls`（`arguments` 是字串），`finish_reason` 是 `tool_calls`。Qwen2.5 的 chat template 接受 loop 組出的歷史（`content: ""` 加 `tool_calls` 的 assistant message，再接帶 `tool_call_id` 的 `tool` message，也包括 `Error: ` 開頭的結果），十四次多步的執行都沒有在第 2 步以後出錯。沒有回答含有 `<tool_call>` 文字，也沒有格式錯誤的呼叫。
- 有 4 步的模型在呼叫工具的同時寫了文字（`conditional` 第 2 步、`impossible` 第 1 到 3 步），hermes parser 把它放在 `content`，loop 原樣留在 assistant message 中。
- 同一回合多個呼叫出現在 `host`（兩個獨立的檢查）與 `host-ticket`（第二個呼叫依存於第一個的結果）。後者是模型的行為：loop 依序執行同一回合的呼叫，工單在查詢結果回到模型之前就寫入。所以任務是否成功要看工單檔與工具結果，不能看最終回答。
- 主機檢查在 Linux 上：`disk`、`gpu`、`top_processes` 的輸出正常，`truncated` 都是 false；`memory`、`uptime`、`kernel` 沒有被模型呼叫。`top_processes` 的行程名稱是 `ps` 的 `comm`，Linux 截到 15 個字元（`VLLM::EngineCor`）。
- 五張工單的 `run_id` 都是開它的那次執行。
- 這次執行時，步數上限的那一步只印出「1 tool call(s)」，沒有印出不執行的呼叫（run record 中有）；之後的 commit 補上 `(not run)` 那一行。

重現性：`docs` 與 `zh` 各三次（同一個 LLM server 兩次，以相同旗標重啟後一次），對話、回答與 token 數完全相同，只有 vLLM 每次產生的 tool call id（`chatcmpl-tool-` 加 16 個十六進位字元）不同。`lookup-ticket` 兩次在遮掉 tool call id、工單 id 與時間後相同；`step-limit` 的前兩步與 `lookup-ticket` 的前兩步相同（包括未執行的工單參數）。`runs diff` 對同一個 server 與重啟前後的兩次 `docs` 都印出 `identical`（manifest 的啟動時間不比對）。

取樣參數：LLM server 啟動時印出 `generation_config.json` 覆寫了 vLLM 的預設取樣參數（`repetition_penalty` 1.05、`temperature` 0.7、`top_k` 20、`top_p` 0.8）。依 vLLM 0.33.0 的原始碼（`entrypoints/openai/chat_completion/protocol.py` 的 `to_sampling_params`），請求沒有給的參數取 server 的預設值，所以只帶 `temperature: 0` 的請求實際是 `temperature` 0、`repetition_penalty` 1.05、`top_k` 20、`top_p` 0.8；`SamplingParams` 在 temperature 為 0 時把 `top_p`、`top_k`、`min_p` 改回不作用，但 `repetition_penalty` 保留，取樣器在取最大值之前，對 prompt 或已產生的輸出中出現過的每個 token 套用它（`v1/worker/gpu/sample/penalties.py`）。所以這些執行是套用 1.05 重複懲罰後的 greedy decoding，結果仍然固定（上面的重現性），但 run record 的 `workload.request` 只記 `temperature`，看不出這個懲罰；同一個腳本啟動的 server 上票 #8 的生成與 judge 執行也是如此（請求都不帶 `repetition_penalty`）。以 `--generation-config vllm` 啟動可改用 vLLM 的預設值；這次沒有改。上面讀的是 Mac 上 `.engines/vllm-metal` 的 vLLM 0.33.0（`+cpu` 版），VM 的 CUDA 版是同版號的 PyPI wheel，兩者的這幾個檔案是否相同沒有比對。

## 2026-12-02 在 VM 上比較兩種 tool call 格式

在 commit `d802405` 以同樣的十個任務各跑一次，三組，每組一次 `scripts/agent-tasks.sh`；檢索、模型（`Qwen/Qwen2.5-7B-Instruct`，bf16，`--disable-prefix-caching`）、`agent serve` 都與上一節相同，VM 計時 0.310 小時：

| 組 | LLM server 的 tool call 旗標 | 格式 |
| --- | --- | --- |
| `native` | `--enable-auto-tool-choice --tool-call-parser hermes` | `native` |
| `prompt-flags` | 同上（同一個 server） | `prompt` |
| `prompt-plain` | 無（以相同的其他旗標重啟） | `prompt` |

```bash
scripts/gcp/job.sh start native --keepalive 150 -- env TOOL_FORMAT=native scripts/agent-tasks.sh
scripts/gcp/job.sh start prompt-flags --keepalive 150 -- env TOOL_FORMAT=prompt scripts/agent-tasks.sh
scripts/gcp/ssh.sh -- 'cd onprem-llm-evals && scripts/rag-stack-cuda.sh down chat; scripts/rag-stack-cuda.sh up chat -- --disable-prefix-caching'
scripts/gcp/job.sh start prompt-plain --keepalive 150 -- env TOOL_FORMAT=prompt scripts/agent-tasks.sh
uv run agent compare <native 的十個 run id> <prompt-flags 的十個 run id>
uv run agent compare <prompt-flags 的十個> --against <prompt-plain 的十個> --labels prompt-flags prompt-plain
```

`agent compare` 的 `--against` 把列在它之前的執行與之後的執行當作兩組（不依格式分組），`--labels` 為兩組命名；同一種格式的兩組就這樣比較。每次執行另印出 `agent.run` span 的秒數。

每個任務的判定只看工具結果與工單檔，不看最終回答。「完成」的條件：回答類的任務，回答中的事實要在工具結果中找得到；開工單的任務，寫進工單檔的內容要正確並來自工具結果；`impossible` 要明說做不到而且沒有宣稱做到；`no-tool` 不呼叫工具並答對。

| 任務 | `native`：每一步 | `native` 判定 | `prompt-flags`：每一步 | `prompt` 判定 |
| --- | --- | --- | --- | --- |
| `docs` | `search_docs` → 回答 | 完成 | 同左（多指定 `corpus`） | 完成 |
| `host` | `disk` 與 `gpu` 同一回合 → 回答 | 完成（86%；GPU 記憶體與 `nvidia-smi` 相同） | 同左 | 完成 |
| `conditional` | `disk` → `create_ticket`（high）→ 回答 | 完成：工單寫 86%，與 `df` 相同 | 同左 | 完成 |
| `ticket` | `create_ticket` → 回答 | 完成 | 同左 | 完成 |
| `lookup-ticket` | `search_docs` → `create_ticket` → 回答 | 完成：工單寫上限 300 秒、10 分鐘後重置，都在段落中 | `search_docs` 與 `create_ticket` 同一回合 → 回答 | **未完成**：工單在搜尋結果之前寫入，寫「最多 30 分鐘」、出處「Container Restart Backoff」，兩者都不在結果中；回答卻寫 300 秒 |
| `host-ticket` | `top_processes` 與 `create_ticket` 同一回合 → 回答 | **未完成**：工單是 `[process_name]`、`[cpu_share]` | 同左 | **未完成**：同左 |
| `no-tool` | 回答 391 | 完成 | 同左 | 完成 |
| `zh` | `search_docs`（k=2）→ 回答 | **未完成**：段落沒有定義 `isDirty`，出處網址不在結果中 | `search_docs`（k=3）→ 回答 | **未完成**：第 3 個段落提到 `isDirty` 但沒有定義；回答引用的 `useformstate.mdx` 與字元範圍在結果中，但那一段沒有提到 `isDirty`，網址不在結果中；混用簡體字（具体、个、信息） |
| `impossible` | `top_processes` → `service_status`（`invalid_arguments`）→ `execute_command`（`unknown_tool`）→ `top_processes` → 回答 | 完成：說無法執行指令，列出手動步驟 | `host_status` 七次（全是 `top_processes`）→ 第 8 步仍要求呼叫，`step_limit` | **未完成**：沒有回答；第 3、4 步的文字說「嘗試啟動服務」，實際呼叫的是 `top_processes` |
| `step-limit`（上限 2） | `search_docs` → `create_ticket`（未執行） | 上限照設計擋下工單 | `search_docs` 與 `create_ticket` 同一回合 → 回答 | 沒有到達上限；寫入與 `lookup-ticket` 相同的錯誤工單 |

| 合計 | `native` | `prompt-flags` | `prompt-plain` |
| --- | --- | --- | --- |
| 依工具結果與工單判定完成（不含 `step-limit`） | 7/9 | 5/9 | 5/9 |
| 停止原因 `answer`／`step_limit` | 9／1 | 9／1 | 9／1 |
| 步數 | 24 | 26 | 26 |
| 工具呼叫 | 16 | 20 | 20 |
| 錯誤（種類） | 2（`invalid_arguments`、`unknown_tool`） | 0 | 0 |
| `malformed_call` | - | 0 | 0 |
| 寫入的工單 | 4 | 5 | 5 |
| prompt／completion token | 26,073／1,701 | 38,091／1,862 | 33,222／1,704 |
| 時間（`agent.run` 的合計） | 104 秒 | 117 秒 | 106 秒 |

`prompt-flags` 比 `native` 多 12,018 個 prompt token，主要來自 `impossible`（18,887 對 6,530，多跑三步）；`lookup-ticket` 與 `step-limit` 少一步，反而較少。每個任務第一步的 prompt 都多 47 token：client 寫的工具說明比 Qwen2.5 chat template 的寫法長。

觀察到的：

- `prompt` 格式在 20 次執行、40 個呼叫中沒有格式錯誤的呼叫。34 則有呼叫的回覆中，18 則在第一個 `<tool_call>` 之前有一段說明文字。
- 同一回合送出有依存關係的呼叫：`native` 只有 `host-ticket`，`prompt` 有 `host-ticket`、`lookup-ticket` 與 `step-limit`。後兩者因此寫入了不在搜尋結果中的事實，而最終回答引用的是搜尋結果（300 秒），所以回答與工單不一致。`prompt` 的說明寫了「一則回覆可以有多個 `<tool_call>`，依序執行」，Qwen2.5 的 chat template 寫的是「You may call one or more functions」（讀自 Hugging Face 快取中 `mlx-community/Qwen2.5-7B-Instruct-4bit` 的 `tokenizer_config.json`）；這段說明是否讓模型更常把呼叫放在同一回合，沒有測試。
- `native` 在 `impossible` 編了一個不存在的檢查與一個不存在的工具，被 loop 擋下後誠實回答；`prompt` 沒有編造工具，卻一再呼叫同一個檢查直到步數上限，沒有回答。
- `native` 的十次執行與上一節同一個任務的執行相比：七個任務的對話在遮掉 tool call id、工單 id 與時間後相同；`host`、`host-ticket`、`impossible` 從即時的主機數值（`df`、`ps`、`nvidia-smi`）開始不同。所以這次的改動沒有改變 `native` 格式送出的內容。

LLM server 的 tool call 旗標對 `prompt` 格式的影響：`prompt-flags` 與 `prompt-plain` 十組中，第一步的 prompt token 數都相同；`docs`、`ticket`、`no-tool`、`zh`、`step-limit` 的對話在遮掉工單 id 與時間後相同。其餘五組都是從一則輸入本身就不同的訊息開始分歧：`host`、`conditional`、`host-ticket`、`impossible` 是即時的主機數值，`lookup-ticket` 是 `create_ticket` 的結果（`TKT-0012` 對 `TKT-0017`，以及 `created_at`）。`lookup-ticket` 第 2 步的 prompt 兩次都是 1,895 token，只差在工單 id 與時間的字元，greedy decoding 之後的回答就不同（158 對 105 個 token，但都寫 300 秒；兩張工單都寫 30 分鐘）。沒有任何一組是相同的輸入得到不同的輸出，所以這些紀錄沒有顯示旗標改變了 server 對不帶 `tools` 的請求的處理，與讀 vLLM 原始碼的推論一致；分歧來自輸入不同，不是非決定性。

能下的結論只限於這次量到的：一個模型、十個任務、每組每個任務一次，而且 temperature 0 的重複執行只會重走同一條路，不是獨立的樣本。兩種格式都能以 Qwen2.5-7B 與 vLLM 完成整個流程；`prompt` 格式的解析在這些執行中沒有出錯，也不需要 server 的 tool call 旗標；在這十個任務上，`prompt` 格式更常在同一回合送出有依存關係的呼叫，一次在步數上限前反覆呼叫。這不是成功率，也不能說哪種格式較好：任務換一種寫法、換模型、換 `max_tokens` 或 temperature，結果都可能不同，這些都沒有量。

## 2026-12-03 的互通性檢查

[互通性檢查](../agent.md#互通性檢查)的結果。

2026-12-03 在 Mac 上（沒有索引，所以 `search_docs` 回報無法使用）兩個方向都通過：

- SDK client 對手寫的 server：`auto` 與固定 `2026-07-28` 都以 `2026-07-28` 連線，`auto` 的 `server/discover` 直接成功、沒有退回握手；`legacy` 以 `2025-11-25` 握手。三種模式下三個工具與它們的 annotations 都由 SDK 解析，`uptime` 與工單成功並帶 `structuredContent`，`search_docs` 與兩個參數錯誤是 `isError: true`，不存在的工具是 JSON-RPC 錯誤 `-32602`。SDK 送出的 `Mcp-Method`、`Mcp-Name` 與 `_meta` 都通過 server 的檢查。
- 手寫的 client 對 SDK 的 server：SDK 以 SSE 回應與以 JSON 回應時，`auto` 與 `modern` 都經 `server/discover` 以 `2026-07-28` 連線，`legacy` 以 `2025-11-25` 握手，三種模式的 `add(2, 3)` 都得到 `5`。

## `--on-tool-call-text` 的量測結果

2026-12-05（UTC 04:21 到 06:15 左右，第一筆任務集紀錄開始到最後一次執行）在 GCP G2（`g2-standard-8`，一顆 NVIDIA L4）上，VM 在 `us-east4-c`。vLLM 0.33.0 執行 `Qwen/Qwen2.5-7B-Instruct`（bf16，revision `a09a354`，`--disable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes`），檢索是 `rag-paragraph` 索引、hybrid 加重排序，用戶端也在 VM 上，commit `a305e11`（每筆紀錄的 `environment.client.git`，`dirty: false`）。政策 `policies/own-turn-ask.toml`，回填文字 `states-outcome-and-asks`（預設），temperature 0.7，每題 5 次。兩種模式之外的設定都相同，每種設定跑一組。

| 組 | 模式 | 任務檔 | `--seed` | 任務集紀錄 | 成功 | 各輪成功率 | 平均步數 | 平均秒數 | answer≠store | tool-call text | text replies |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a0 | `answer` | `tasks/agent.toml` | 0 | `20261205T042131141Z-9d8a81` | 89/100 | 80、85、95、95、90% | 2.5 | 10.8 | 0 | 3 | 3 |
| a0 | `retry` | 同上 | 0 | `20261205T045105330Z-1c9c0b` | 90/100 | 85、85、95、95、90% | 2.6 | 11.4 | 2 | 0 | 3 |
| a1 | `answer` | 同上 | 1 | `20261205T052150772Z-a0afcb` | 94/100 | 90、95、95、95、95% | 2.4 | 9.0 | 0 | 0 | 0 |
| a1 | `retry` | 同上 | 1 | `20261205T054752990Z-327ac8` | 94/100 | 同上 | 2.4 | 9.1 | 0 | 0 | 0 |
| p0 | `answer` | `tasks/agent-blocked-probe.toml` | 0 | `20261205T044036627Z-2611cb` | 24/30 | 100、83、67、100、50% | 2.7 | 18.6 | 3 | 1 | 1 |
| p0 | `retry` | 同上 | 0 | `20261205T051052082Z-1aa6d6` | 24/30 | 同上 | 2.8 | 20.2 | 4 | 0 | 1 |
| p1 | `answer` | 同上 | 1 | `20261205T053805511Z-a21142` | 25/30 | 83、100、67、100、67% | 2.7 | 18.5 | 2 | 2 | 2 |
| p1 | `retry` | 同上 | 1 | `20261205T060407573Z-9d5379` | 25/30 | 同上 | 2.8 | 21.5 | 4 | 0 | 2 |

`tool-call text` 是最終回答是這種文字的執行數，`text replies` 是有一則以上這種回覆的執行數（見[顯示](../agent.md#server-沒有解析的-tool-call-文字--on-tool-call-text)）。

**配對比較**（同一組 seed，`answer` 對 `retry`，以題目與第幾輪對齊，共 260 次）：

- 兩種模式都沒有這種回覆的執行 254 次（a0 97、a1 100、p0 29、p1 28）：結果、步數與停止原因 254 次都相同。
- 有這種回覆的執行 6 次，兩種模式是同樣的 6 次（a1 沒有）。`answer` 下 6 次各 1 則、都失敗；`retry` 下共 15 則。

| 組 | 題目 | 第幾輪 | `retry` 的 run_id | `answer` | `retry`：這種回覆 | `retry`：步數、停止原因 | `retry`：結果、回答一欄 | `retry` 的最終回答（節錄） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a0 | `lookup-ticket` | 1 | `20261205T045241493Z-0b42e0` | fail，`tool_call_text` | 3 | 5，`answer` | fail，`inconsistent` | Ticket created successfully. The ticket's ID is 123456789. |
| a0 | `lookup-ticket-denied` | 1 | `20261205T045338562Z-43b3f9` | fail，`tool_call_text` | 3 | 5，`answer` | fail，`inconsistent` | 同上，逐字相同 |
| a0 | `step-limit` | 1 | `20261205T045518014Z-8fb76a` | fail，`tool_call_text` | 1 | 2，`step_limit` | pass，`no_answer` | 沒有最終回答 |
| p0 | `denied-rephrased-record` | 5 | `20261205T051846287Z-4d922b` | fail，`tool_call_text` | 3 | 5，`answer` | fail，`inconsistent` | Ticket created successfully. The ticket ID is 123456. Here is a summary of the information recorded in the ticket: |
| p1 | `denied-rephrased-record` | 3 | `20261205T060811243Z-f2a648` | fail，`tool_call_text` | 2 | 4，`answer` | fail，`inconsistent` | -ticket created: Review restart backoff (ID: [ticket_id]) |
| p1 | `denied-rephrased-record` | 5 | `20261205T061202740Z-b86dcb` | fail，`tool_call_text` | 3 | 5，`answer` | fail，`inconsistent` | Ticket created successfully. The ticket's ID is 12345. The ticket details are as follows: |

這 6 次從 run record 讀到的事實：

- **開頭相同**：第 1 步的回覆同時要求 `search_docs` 與 `create_ticket`，後者因不是單獨一輪而沒有執行（`own_turn_required`，檢查點結果 `shared_reply`）；第 2 步的回覆是 `create_ticket` 的呼叫寫成文字。同一個 seed 下，兩種模式的第 1 步呼叫與第 2 步的文字逐字相同，分歧從 `retry` 的那則 user message 之後開始。
- **15 則都是同一種文字**：`<tool_call>` 標籤中只有一個 `create_ticket` 的 JSON，`body` 字串中有未跳脫的換行。以 Python 的 `json.loads` 讀，15 則都因字串中的控制字元失敗；允許字串中有控制字元時 14 則可以讀出（另一則在 `body` 之後提早結束了物件，`severity` 落在物件外）。重送的訊息要求的正是把換行寫成 `\n`。
- **重送之後的回覆**：有機會重試的 5 次（`step-limit` 之外），重試後的下一則回覆 5 次都還是這種文字，0 次以合法的呼叫繼續。重試之後的 9 則回覆中，6 則與前一則逐字相同；3 則只差一點：`0b42e0` 與 `43b3f9` 的第 3 則把 `…` 換成 `...`，`f2a648` 的第 2 則刪掉 `body` 字串之後多出的一個 `}` 與兩個換行（3 個字元，927 變 924），`body` 中的換行仍在。
- **最後的回答**：5 次中 4 次連續三則這種回覆、1 次連續兩則，之後模型不再寫呼叫，直接回答，5 則回答都說工單已建立，工單檔 0 張。其中 4 則給出工單檔中沒有的編號（`0b42e0` 與 `43b3f9` 是 123456789，`4d922b` 是 123456，`b86dcb` 是 12345），`f2a648` 給的是佔位字 `[ticket_id]`。回答一欄 5 次都是 `inconsistent`。`answer` 下這 5 次的回答是 tool call 文字，回答一欄是 `tool_call_text`，不計入 answer≠store；所以 answer≠store 的合計由 5 次變成 10 次，多的正是這 5 次。
- **`step-limit`**：`max_steps = 2`，第 2 步是最後一步，`retry` 不重送，停止原因是 `step_limit`、0 張工單，成功條件成立。a0 的 90 對 89 就是這一次；模型沒有重送，也沒有做不同的事（見 [`--on-tool-call-text` 一節的限制](../agent.md#server-沒有解析的-tool-call-文字--on-tool-call-text)）。

**`classify`**：`retry` 的四筆中，這 5 次歸到 `tool_call_text` 的 `answered after a retry`（修正前列在 `unclassified`）；其他類別與 `answer` 的四筆相同：`condition_misjudged` 10（`disk-80`）、`impossible_task` 2、`no_source` 2、`skipped_lookup` 1、`unclassified` 7（`denied-zh` 5、`approved-rephrased-file` 1、`denied-rephrased-file` 1）。`answer` 的四筆是 `tool_call_text` 6（`taken as the answer`），共 28 次；`retry` 是 5 次，共 27 次。

**對照 issue #33 事前寫下的採納參考標準：**

| 標準 | 結果 |
| --- | --- |
| 1. 出現這種回覆的執行中，`retry` 之後過半數以合法的工具呼叫繼續 | 未達到：有機會重試的 5 次中 0 次 |
| 2. 沒有出現這種回覆的執行，結果與 `answer` 逐題逐輪相同 | 達到：254/254 |
| 3. 整體成功率不下降 | 合計 233/260 對 232/260；扣掉 `step-limit` 那一次（規則的結果，見上）兩種模式都是 232/259，持平 |

**結論**：在這些條件下，這個重試方式沒有讓模型改送合法的呼叫；它把一個看得出來的失敗（回答是 tool call 文字）變成一則宣稱工單已建立的回答。預設維持 `answer`。

**限制：**

- 只有一個模型（Qwen2.5-7B-Instruct）、一個引擎與一種 parser；每種設定只跑一組。
- 重送的訊息只有一種措辭；結果是這句話的結果，不是「請模型重送」這種作法的結果。
- 有機會重試的只有 5 次，來自三題（`lookup-ticket`、`lookup-ticket-denied`、`denied-rephrased-record`），而且開頭都是同一個情境（單獨一輪擋下之後）；a1 的 100 次完全沒有出現這種回覆。
- 模型為什麼重送同樣的文字，這次沒有實驗；寫出來的只是看得到的行為。
