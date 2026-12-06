# onprem-llm-evals

量測地端 LLM、RAG 檢索與 agent 的實驗台。用途與架構見 [README.md](README.md)，各元件的用法見 `docs/`（索引在 README 的[文件](README.md#文件)一節）。

## 開發流程

- Ticket 是 GitHub issue。一項工作對應一張 issue，issue 寫明目的、工作步驟與預計結果。
- 一張 ticket 一個分支，分支命名為 `ticket/<issue 編號>-<簡短描述>`。
- Commit 訊息用 Conventional Commits，並引用 issue 編號。
- PR 描述寫 `Closes #<issue 編號>`，並附上實際執行的指令與輸出。
- 新增或改變可執行的指令時，同步更新該元件的用法文件與 README 的[元件](README.md#元件)狀態：
  - `chat` 與啟動、停止 server 的腳本：`docs/serving.md`；
  - run record、trace、`runs` 與取樣參數：`docs/runs.md`；
  - `sweep`、`runs compare`、`scripts/bench-cuda.sh`：`docs/benchmark.md`；
  - `rag` 的索引與提問、embedding 與重排序伺服器：`docs/rag.md`；
  - 題庫與 `rag eval-retrieval` 系列：`docs/retrieval-eval.md`；
  - `rag eval-generation`、確定性檢查與 `eval-judge` 系列：`docs/generation-eval.md`；
  - `agent serve`、`agent run`、MCP 與 tool call 格式：`docs/agent.md`；
  - 政策檔、核准者與回填文字：`docs/agent-permissions.md`；
  - `agent taskset` 與任務檔：`docs/agent-tasks.md`；
  - `scripts/gcp/` 與 VM 上的安裝：`docs/gcp.md`；
  - 測試：`docs/testing.md`。
- 新增文件或結果檔時，在 README 的[文件](README.md#文件)索引加一行說明。
- 記錄量測結果時，寫進 `docs/results/` 對應主題的檔案，依日期排在檔尾，開頭寫明條件與紀錄 id，並在用法文件的對應處連結過去：
  - 檢索評測：`docs/results/retrieval.md`；
  - 生成評測與 LLM judge：`docs/results/generation.md`；
  - agent 的 tool call、MCP 與 agent loop 的選項：`docs/results/agent-tool-calls.md`；
  - 工具政策、核准與回填文字：`docs/results/agent-policies.md`；
  - 任務集：`docs/results/agent-tasks.md`；
  - 引擎效能（`sweep`、`bench-cuda.sh`）：`docs/results/engine-performance.md`；
  - GCP 腳本在真的專案上的實測：`docs/results/gcp-operations.md`。
- 量測之後的「已決定」「待決定」與「尚未完成」寫在 `docs/status.md`，不寫在結果檔或用法文件中。
- 改標題時一併改指向它的連結；`tests/test_doc_links.py` 檢查 repo 內所有 Markdown 的相對連結與錨點。

## 規則

- 遵守 README [架構](README.md#架構)一節的四條設計規則。
- 不 commit 模型權重、下載的語料、執行產生的紀錄檔或任何憑證。
- 文件用繁體中文。程式碼、識別字與 commit 訊息用英文。
