# 已決定、待決定與尚未完成

各項量測之後的決定與未決事項，依主題分節。每一項的依據見所附連結的結果。

## 生成評測與取樣參數

來源：[2026-12-05 在 VM 上比較取樣預設值與 AWQ](results/generation.md#2026-12-05-在-vm-上比較取樣預設值與-awq)。

### 已決定（#25，2026-12-05）

- **`repetition_penalty`**：之後的評測在請求中明確送出 1.05。`rag ask`、`eval-generation` 與 `eval-judge` 的預設已改（見[取樣參數的預設值](runs.md#取樣參數的預設值)）。[2026-12-05 在 VM 上比較取樣預設值與 AWQ](results/generation.md#2026-12-05-在-vm-上比較取樣預設值與-awq)的數字是改之前量的；送 1.05 的 D1 與那一節不送的 G1 回答 150/150 逐字相同（見[明確送 1.05 與不送](results/generation.md#明確送-105-與不送2026-12-05-量測)），所以 G1 的數字在改了預設之後仍然適用；AWQ（G3）沒有這樣量過。
- **4-bit AWQ**：生成評測不換模型，維持 bf16，先前的評測結果繼續有效。之後若要改用 4-bit，先以 4-bit 完整重跑一次評測。
- **檢索命中**：保留嚴格命中，另外並列寬鬆命中（見[寬鬆命中與四類歸因](results/generation.md#寬鬆命中與四類歸因2026-12-05-重算)）。
- **逐題檢查的 11 題**：候選段落都只到間接相關，不補進題庫。

### 待決定（#25）

- 預設的段落標籤是否改為 `covered`（見[段落的標籤](generation-eval.md#段落的標籤)）。量測結果不支持更換：標籤不符的 33 題中有引用答案段落的由 15 題變成 16 題，整體正確數相同（130），放棄由 6 題變成 9 題，prompt 與回答都變長（見[2026-12-07 在 VM 上比較段落的標籤](results/generation.md#2026-12-07-在-vm-上比較段落的標籤)）。預設目前仍是 `start`。
- vLLM 的 `--generation-config` 是否改為 `vllm`（不讀模型的 `generation_config.json`）。
- agent 的指令（`agent run` 與任務集）是否也在請求中明確送出整組取樣參數。現在取樣參數只送 `temperature`（給了 seed 時另送 `seed`），其他由 server 的預設決定；任務集以 temperature 0.7 執行，所以 `top_p`、`top_k` 與 `repetition_penalty` 都會作用，而且不在紀錄的請求中（見[取樣參數的預設值](runs.md#取樣參數的預設值)）。

## Agent

### 待決定（#33）

`--on-tool-call-text` 的依據見[量測結果](results/agent-tool-calls.md#--on-tool-call-text-的量測結果)。

- 選項 `--on-tool-call-text retry` 隨 PR #37 於 2026-12-05 合併並保留，預設 `answer`；沒有另外討論移除。
- 之後是否改試別的作法：未決定。

### 待決定

任務集的依據見 [Agent 的結果](results/agent-tasks.md#2026-12-04-任務集的量測結果)。

- 模型的回覆是 server 沒有解析的 tool call 文字時，loop 是否該把它當成錯誤、讓模型重試，而不是當成最終回答：#33 加了 `--on-tool-call-text retry`（見 [server 沒有解析的 tool call 文字](agent.md#server-沒有解析的-tool-call-文字--on-tool-call-text)）。2026-12-05 量過一次，重試後 5 次中 0 次改送合法的呼叫，預設維持 `answer`（見[量測結果](results/agent-tool-calls.md#--on-tool-call-text-的量測結果)）。
- `disk-80` 是否保留為邊界題：19 次全部把 80% 當成超過 80%。
- 任務集的 temperature 預設值（目前 0.7，不是讀模型的 `generation_config.json` 決定的）。

### 待決定（#12）

回填文字的依據見[回填文字版本的量測結果](results/agent-policies.md#回填文字版本的量測結果)。

- 預設是否換成 `states-outcome-and-asks`：2026-12-05 換成 `states-outcome-and-asks`（#35），見[回填文字的版本](agent-permissions.md#回填文字的版本)。[回填文字版本的量測結果](results/agent-policies.md#回填文字版本的量測結果)的數字是換之前量的，不受影響。

### 尚未完成

- 同一回合中有依存關係的呼叫：沒有政策時，模型可以在一次回覆中同時要求查詢與依查詢結果開的工單（見 2026-12-02 的 `host-ticket`），工單寫進的是模型猜的內容。政策規則的 `own_turn` 與 `--no-parallel-tool-calls` 是兩種已實作的作法，只以一個模型與 `host-ticket` 量過（見 [2026-12-03 在 VM 上比較單獨一輪與 `parallel_tool_calls`](results/agent-policies.md#2026-12-03-在-vm-上比較單獨一輪與-parallel_tool_calls)）；兩者都不保證工單照查詢結果寫。
- 取樣參數：請求只帶 `temperature`，`generation_config.json` 的 `repetition_penalty` 等不在 run record 中（見 2026-12-02 的結果）。
- 兩種 tool call 格式只以一個模型、十個任務、各一次比較過（見 [2026-12-02 的比較](results/agent-tool-calls.md#2026-12-02-在-vm-上比較兩種-tool-call-格式)），不是成功率。
- 權限控管只以一個模型、十個任務、每組一次比較過（見 [2026-12-03 在 VM 上比較工具政策](results/agent-policies.md#2026-12-03-在-vm-上比較工具政策) 與 [2026-12-03 在 VM 上比較單獨一輪與 `parallel_tool_calls`](results/agent-policies.md#2026-12-03-在-vm-上比較單獨一輪與-parallel_tool_calls)）。被擋下之後模型仍常在回答中宣稱工單已建立；回填文字有三個版本，2026-12-04 以一個模型、每種設定一組比較過（見[回填文字版本的量測結果](results/agent-policies.md#回填文字版本的量測結果)），2026-12-05 起預設是 `states-outcome-and-asks`；其他模型沒有量過。
- 任務集（[Agent 任務集](agent-tasks.md#agent-任務集)）只以一個模型、每種設定一組量過（見該節的量測結果），組與組之間的差距在同一組各輪的變動之內；待決定的事項列在量測結果的最後。
