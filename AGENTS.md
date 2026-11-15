# onprem-llm-evals

量測地端 LLM、RAG 檢索與 agent 的實驗台。用途與架構見 [README.md](README.md)。

## 開發流程

- Ticket 是 GitHub issue。一項工作對應一張 issue，issue 寫明目的、工作步驟與預計結果。
- 一張 ticket 一個分支，分支命名為 `ticket/<issue 編號>-<簡短描述>`。
- Commit 訊息用 Conventional Commits，並引用 issue 編號。
- PR 描述寫 `Closes #<issue 編號>`，並附上實際執行的指令與輸出。
- 新增或改變可執行的指令時，同步更新 README 的用法一節與元件狀態。

## 規則

- 遵守 README 架構一節的四條設計規則。
- 不 commit 模型權重、下載的語料、執行產生的紀錄檔或任何憑證。
- 文件用繁體中文。程式碼、識別字與 commit 訊息用英文。
