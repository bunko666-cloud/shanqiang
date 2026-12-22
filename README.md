# 台灣山羌（shanqiang）

![台灣山羌 shanqiang Hero](docs/images/shanqiang-hero.jpg)

![台灣山羌 shanqiang Logo](docs/images/shanqiang-logo.png)

台灣山羌（`shanqiang` v0.1.0）是台灣野生動物系列的 PostgreSQL 19 純 Rust 擴充。它只做一件事：把一棵已經定好的決策樹，套到一列特徵上。

樹可以是人訂的規則，也可以是外面訓練好的模型。查詢不必把分支寫成一層層 `CASE`。樹是 JSON，換一棵樹就是換這份資料。

函式都是 `IMMUTABLE`、`PARALLEL SAFE`、`STRICT`。輸入不合法時，SQLSTATE 是 `22023`。

## 函式

| 函式 | 用途 |
| :--- | :--- |
| `sq_predict(tree jsonb, features jsonb)` | 回傳葉節點的值、路徑與深度 |
| `sq_predict_value(tree jsonb, features jsonb)` | 只回傳葉節點的值 |
| `sq_validate(tree jsonb)` | 檢查樹是否由數值分割與葉節點組成 |

數值特徵小於或等於門檻時走 `left`，否則走 `right`。分割只接受數值特徵。

## 範例

```sql
CREATE EXTENSION shanqiang;

SELECT sq_predict(
  '{"feature":"overdue_days","threshold":30,"left":{"feature":"debt_ratio","threshold":0.4,"left":{"leaf":"low"},"right":{"leaf":"mid"}},"right":{"leaf":"high"}}'::jsonb,
  '{"overdue_days":12,"debt_ratio":0.55}'::jsonb
);
```

這棵示範樹是說明用的手寫規則，不是從資料訓練出來的。逾期 12 天、負債比 0.55 的結果是 `mid`，路徑是 `overdue_days<=30`、`debt_ratio>0.4`，深度是 2。

同一棵樹可以對多列各走一次：

```sql
WITH tree AS (
  SELECT '{"feature":"overdue_days","threshold":30,"left":{"feature":"debt_ratio","threshold":0.4,"left":{"leaf":"low"},"right":{"leaf":"mid"}},"right":{"leaf":"high"}}'::jsonb AS model
),
rows AS (
  SELECT * FROM (VALUES
    (1, 12, 0.55),
    (2, 30, 0.40),
    (3, 45, 0.10)
  ) AS v(id, overdue_days, debt_ratio)
)
SELECT r.id,
       sq_predict_value(t.model, jsonb_build_object('overdue_days', r.overdue_days, 'debt_ratio', r.debt_ratio)) AS tree_value
FROM rows r, tree t
ORDER BY r.id;
```

三列的結果依序是 `mid`、`low`、`high`。

## CLI

```bash
shanqiang version
shanqiang predict --tree-json '{"feature":"x","threshold":1.5,"left":{"leaf":10},"right":{"leaf":20.5}}' --features-json '{"x":1.6}'
shanqiang validate --tree-json '{"feature":"x","threshold":1.5,"left":{"leaf":10},"right":{"leaf":20.5}}'
```
