# topstep-research（私人）
Topstep 50K 考核用的 MNQ 紐約開盤區間突破策略研究。
- `.github/workflows/backtest.yml`：下載 Dukascopy 那斯達克 100 指數 CFD 1 分 K（公開、免帳號）→ 5 分 K → 回測 → Topstep 規則蒙地卡羅；另用 Yahoo NQ=F 近 60 天期貨資料對照。
- 結果在 Actions 的 artifact（保留 14 天）。
- 說明文件在 `docs/`，TradingView 腳本在 `pine/`。
