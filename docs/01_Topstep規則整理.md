# Topstep 規則整理(查詢日期:2026-12-12,台灣時間)

> 來源皆為 Topstep 官方說明中心(help.topstep.com)與官網(topstep.com)。各頁只標示「最近更新」相對時間,沒有確切日期。
> 規則常改,開帳戶與每次交易前請以 TopstepX 後台 Risk Settings 與官方頁面為準。

## 1. Trading Combine(考核)

| 項目 | 50K | 100K | 150K |
|---|---|---|---|
| 獲利目標 | $3,000 | $6,000 | $9,000 |
| 最大虧損限制 MLL(追蹤) | $2,000 | $3,000 | $4,500 |
| 每日虧損上限 DLL(購買時可選) | $1,000 | $2,000 | $3,000 |
| 最大部位(小型/微型) | 5 / 50 | 10 / 100 | 15 / 150 |
| 一致性:最佳單日 < 獲利目標 55% | < $1,650 | < $3,300 | < $4,950 |
| 最少交易天數 | 2 | 2 | 2 |
| 期限 | 無 | 無 | 無 |

- **MLL 怎麼追蹤**:以「每日收盤後帳戶餘額」往上追,永不往下;追到起始餘額(50K 帳戶即 $50,000)就鎖住。但檢查是**即時**的,含未實現損益,盤中浮虧碰到就當日強制平倉,考核失敗(要付 Reset 才能重來)。
  - 例:50K 起始 MLL $48,000。第 1 天 +$500 → MLL 變 $48,500;第 2 天 −$500 → 餘額 $50,000,MLL 仍是 $48,500(緩衝只剩 $1,500)。
- **一致性**:最佳單日超過 55% 不會直接失敗,而是獲利目標自動提高(新目標 = 最佳單日 ÷ 0.55),而且補的獲利要在別的交易日賺。
- **DLL**:觸發只是當天停止交易,不算違規。沒買 DLL 也可以在 Risk Settings 自設「個人每日虧損上限」。
- **交易時段**:交易日是芝加哥時間 17:00 到隔天 15:10(CT)。**所有部位須在 15:10 CT 前平倉**,15:08 後別再開新倉。只能當沖,不可留倉過夜。
  - 換算台灣時間(冬令,CT = UTC−6):收盤強平 = 台灣 05:10;美股現貨開盤 9:30 ET = 台灣 22:30。夏令時間各提早 1 小時。
- **重大新聞**(CPI、PPI、非農、FOMC):公布前後約 10 分鐘內,小型合約禁止新開倉;微型合約 50K 帳戶新開倉上限 3 口。既有部位可以續抱並管理。

## 2. Express Funded Account(XFA,考過後的模擬資金帳戶)

- 起始餘額 $0,MLL 起點 −$2,000(50K),一樣按收盤餘額往上追,追到 $0 鎖住。**碰到 MLL 帳戶永久關閉**(可付費 Back2Funded 復活,50K 為 $599,最多 2 次)。
- **第一次出金後 MLL 直接設為 $0**:之後餘額歸零即關帳戶。
- **Scaling Plan(可持有口數依餘額增加,升級從下一個交易日生效)**:官方頁面只放圖片,以下取自第三方整理(futureshive.com,2026-10-05),請以後台為準:

| XFA 餘額 | 50K 可用口數(小型等值) |
|---|---|
| < $1,500 | 2(= 20 口微型) |
| $1,500–$1,999 | 3 |
| ≥ $2,000 | 5 |

### 出金條件(兩種路徑,啟用 XFA 時二選一)
| | Standard | Consistency |
|---|---|---|
| 條件 | 5 個「獲利日」(單日淨利 ≥ $150,不必連續),且自上次出金後淨利 > $0 | 至少 3 個交易日;最大單日 ≤ 總淨利 40% |
| 單次上限(50K) | 餘額 50%,最多 $2,000 | 餘額 50%,最多 $3,000 |
| 分潤 | 90/10(交易者拿 90%) | 同左 |
| 最低出金 | $125 | $125 |

- 出金手續:國際電匯 $30,5–10 個工作天(台灣適用)。
- 獲利日在 16:00 CT 鎖定。

## 3. Live Funded Account
- 由 Topstep 依 XFA 表現邀請。DLL 強制。每 5 個獲利日可出金一次,累積 30 個獲利日後可每日出金,上限為餘額 50%、無金額上限。

## 4. 費用(50K)
| 方案 | 月費 | XFA 啟用費 | Reset |
|---|---|---|---|
| Standard | $49/月 | $149(一次) | $49 |
| No Activation Fee | $95/月(加選 DLL 為 $85) | $0 | $95 |

## 5. 交易手續費(TopstepX,來回一趟,官方 2026-09-30 更新)
| 商品 | 來回 |
|---|---|
| MES、MNQ、M2K、MYM | $1.22 |
| ES、NQ | $3.78 |
| MGC | $1.92 |
| MCL | $1.72 |

## 來源
- Trading Combine Parameters:https://help.topstep.com/en/articles/8284197-trading-combine-parameters
- Maximum Loss Limit:https://help.topstep.com/en/articles/8284204-what-is-the-maximum-loss-limit
- Consistency:https://help.topstep.com/en/articles/8284208-what-is-the-consistency-target
- Daily Loss Limit:https://help.topstep.com/en/articles/10490293-daily-loss-limit-in-the-trading-combine-and-express-funded-account
- Payout Policy:https://help.topstep.com/en/articles/8284233-topstep-payout-policy
- XFA Parameters:https://help.topstep.com/en/articles/8284215-express-funded-account-parameters
- XFA Rules:https://www.topstep.com/express-funded-account-rules
- Pricing:https://help.topstep.com/en/articles/9208217-topstep-pricing
- Commissions:https://help.topstep.com/en/articles/8284213-topstepx-commissions-and-fees
- News risk adjustments:https://help.topstep.com/en/articles/13613539-risk-adjustments-high-risk-high-volatility
- Scaling Plan(第三方):https://www.futureshive.com/blog/topstep-scaling-plan-explained
