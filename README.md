# topstep-research
Topstep 50K 考核用的期貨日內策略研究（那指 MNQ、標普 MES）。

- **目前主策略：盤前窄幅 → 現貨順勢**。說明 `docs/04_新思路_規則反推與窄幅順勢.md`，每日手冊 `docs/03_每日執行手冊.md`，TradingView 腳本 `pine/topstep_narrow_overnight_trend.pine`。
- 備案：噪音邊界全天版（`docs/02`、`docs/03b`、`pine/topstep_nq_noise_boundary.pine`）。
- 資料：Dukascopy 指數 CFD 1 分 K（公開、免帳號），在 GitHub Actions 下載後轉 5 分 K 快取；用 Yahoo 期貨價核對過。
- 研究程式在 `code/`：`rule_math*.py`（規則數學）、`bracket_research.py`（固定停損停利與均值回歸）、`regime_analysis.py`（盤勢過濾）、`narrow_on_sim.py`（Topstep 模擬）。
- 結果在 `results-out` 分支。
