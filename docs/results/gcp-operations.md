# GCP 操作的實測

[GCP G2](../gcp.md) 的腳本在真的 GCP 專案上執行的紀錄，依日期排序。時間是 UTC；開機與停機的時刻讀自 `.gcp/usage.tsv`（不納入版控）。

**實測（2026-12-05，UTC）**：

- **執行**：15:47:52 執行 `scripts/gcp/start.sh --max-minutes 180`。VM 原在 `us-east4-c`，當晚 14:18 起已有 14 次啟動缺貨（`.gcp/usage.tsv` 中 14:18:51 到 15:22:15 的 14 行停機，是舊腳本為失敗的啟動多記的）。
- **經過**：
  - `us-east4-c` 啟動缺貨，拍快照 `llm-evals-g2-move-20261205t041229`；
  - 依序在 `us-east4-a`、`us-central1-a`、`us-central1-b` 建立都缺貨；
  - `us-central1-c` 建立成功，GCP 記錄的開機時刻是 16:10:01。
- **耗時**：從執行到開機約 22 分鐘，包含一次缺貨的啟動（`us-east4-c`）、拍快照與三次缺貨的建立（`us-east4-a`、`us-central1-a`、`us-central1-b`）。腳本沒有記錄各步驟的時間，所以各步驟的耗時不知道。
- **刪除**：接著自動刪除舊 VM、舊磁碟（`usage.tsv` 記 16:10:55 `delete` `us-east4-c`）與快照。之後以 gcloud 盤點，專案內只剩 `us-central1-c` 的一台 VM 與一顆 100 GB 磁碟，快照 0 個。
- **搬過去之後**：新 VM 上 `scripts/rag-stack-cuda.sh up` 正常，不必重裝或重建索引；17:11:09 停機。
- **`usage.tsv`**：這次的 `start`、`delete`、`stop` 三行正確，失敗的啟動沒有再多記停機。
- **整輪缺貨後等待再試（2026-12-05 實測）**：18:28:41 執行 `start.sh`，VM 在 `us-central1-c`，啟動缺貨；第一輪其餘 16 個 zone 中 15 個缺貨，`us-east1-d` 回報不提供這個組合（`reason: configuration_availability`，當時的 `start.sh` 把它當成缺貨），等 600 秒後第二輪在 `us-central1-c` 啟動仍缺貨，接著在 `us-east4-a` 建立成功，開機時刻 19:44:07。`usage.tsv` 記了 19:44:07 在 `us-east4-a` 的 `start` 與 19:45:00 在 `us-central1-c` 的 `delete`；各輪的嘗試只在執行時的輸出中，沒有寫進紀錄。
- **第二次開機（2026-12-05 實測）**：20:03:00 執行 `start.sh`，VM 在 `us-east4-a`。`us-east4-a` 的啟動與 11 次建立缺貨（12 個 zone），`us-east1-d` 同樣回報不提供，`northamerica-northeast2-a` 是第 14 個嘗試的 zone，建立成功，`usage.tsv` 記 20:40:41 的 `start`。北美東北兩區（`northamerica-northeast1-b`、`-c`）的缺貨回應是不帶 `_WITH_DETAILS` 的 `ZONE_RESOURCE_POOL_EXHAUSTED`。各次嘗試的結果只在執行時的輸出中。
- **沒有實測到的路徑**：中斷後重跑收斂、刪除失敗。這兩種只有 `tests/test_gcp_start.py` 以假的 gcloud 測過。
