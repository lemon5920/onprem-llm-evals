# onprem-llm-evals

量測地端 LLM、RAG 檢索與 agent 的實驗台。同一套測試可以對不同的硬體、推論引擎、模型與檢索設定重跑，再比較結果。

## 用途

- 比較推論引擎。vLLM 與 SGLang 跑同一個模型、同一份 workload。
- 比較模型。同一個引擎換上不同的地端模型。
- 比較硬體。同一份 workload 在 MacBook Pro M1 Pro、GCP G2、GCP G4 上執行。
- 量測效能。指標是 TTFT（time to first token，送出請求到收到第一個 token 的時間）與吞吐量（每秒輸出的 token 數），以及兩者在不同併發數下的消長。
- 量測 RAG。比較不同切塊方式與檢索策略的檢索準確率，知識庫是一批公開技術文件。
- 量測 agent。Agent 透過 MCP 呼叫工具（查文件、查 Linux 主機狀態、開工單），以一套固定任務計算成功率。工具呼叫受權限控管，指定的動作需要人工核准。
- 歸因。每次執行留下 log 與 trace，用來判斷回答慢或答錯的原因在檢索還是在生成。

## 架構

```
硬體      M1 Pro (MLX)     GCP G2 (L4, CUDA)     GCP G4 (RTX PRO 6000, CUDA)
            │                  │                     │
引擎      vLLM 或 SGLang，啟動為 HTTP server，載入一個模型
            │
介面      OpenAI 相容 API（/v1/chat/completions，含串流）
            │
上層      效能量測      RAG pipeline      Agent 與 MCP 工具
            │               │                 │
紀錄      run record 與 trace（每次執行都寫）
```

四條設計規則決定了上面的分層。

1. 上層只透過 OpenAI 相容 API 與引擎溝通。換引擎、模型或硬體時，只改 endpoint 與設定，上層程式不變。
2. 每次執行寫一筆 run record，內容是硬體、引擎與版本、模型與量化格式、引擎啟動參數、workload 與指標。兩個數字要比較，兩筆 run record 必須只差一個變因。
3. 效能評測與品質評測分開。效能評測量 TTFT 與吞吐量。品質評測量檢索準確率、答案正確性與任務成功率。
4. 核心流程直接實作，不依賴 LangChain、LlamaIndex 這類 orchestration framework。核心流程是指量測、切塊、檢索、評分與 agent loop。

### 執行環境

| 環境 | 加速器 | 記憶體 | 用途 |
| --- | --- | --- | --- |
| MacBook Pro M1 Pro | Apple GPU，經 MLX | 32 GB，CPU 與 GPU 共用 | 本機開發與小模型 |
| GCP G2 | NVIDIA L4 | 24 GB VRAM | 雲端預設 |
| GCP G4 | NVIDIA RTX PRO 6000 Blackwell | 96 GB VRAM | 放不進 G2 的模型 |

### 元件

| 元件 | 職責 | 狀態 |
| --- | --- | --- |
| 引擎啟動設定 | 以固定參數啟動 vLLM 或 SGLang 並載入指定模型 | 未開始 |
| run record 與 trace | 記錄每次執行的設定、各階段時間與結果 | 未開始 |
| 效能量測 | 對 endpoint 送出 workload，計算 TTFT 與吞吐量 | 未開始 |
| RAG pipeline | 切塊、embedding、寫入向量資料庫、檢索、組 prompt | 未開始 |
| 檢索評測 | 以固定題庫計算各切塊方式與檢索策略的準確率 | 未開始 |
| Agent 與 MCP 工具 | Agent loop、工具 server、權限控管與人工核准 | 未開始 |
| 任務評測 | 以固定任務集計算 agent 成功率 | 未開始 |

## 用法

目前沒有可執行的程式。第一個可執行的指令加入後，這一節會列出安裝與執行步驟。
