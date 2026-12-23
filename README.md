# 台灣山羌（shanqiang）

![台灣山羌 shanqiang Hero](docs/images/shanqiang-hero.jpg)

![台灣山羌成長後的 Logo](docs/images/shanqiang-logo-growth.png)

![台灣山羌第一版 Logo](docs/images/shanqiang-logo-v1.png)

台灣山羌（`shanqiang` v0.3.0）是台灣野生動物系列的 PostgreSQL 19 純 Rust 擴充。第一版只把一棵已經定好的決策樹，套到一列特徵上。v0.2.0 讓它長大，成為一組存在資料裡的機器學習評分函式。訓練留在外面。資料庫裡做的是把已經定好的模型套到每一列上。

上面第一張 logo 是成長後的樣子，第二張是第一版。第一版的檔案保留在 `docs/images/shanqiang-logo-v1.png`，內容沒有改。

樹、模型與特徵都是 JSON。直接接收模型 JSON 的函式都是 `IMMUTABLE`、`PARALLEL SAFE`、`STRICT`。依名稱讀取 `sq_model` 的 `sq_model_predict` 是 `STABLE`、`PARALLEL SAFE`、`STRICT`，因為它要讀表。輸入不合法時，SQLSTATE 是 `22023`。

## 函式

| 函式 | 用途 |
| :--- | :--- |
| `sq_predict(tree jsonb, features jsonb)` | 回傳葉節點的值、路徑與深度 |
| `sq_predict_value(tree jsonb, features jsonb)` | 只回傳葉節點的值 |
| `sq_validate(tree jsonb)` | 檢查樹的分割與葉節點 |
| `sq_logistic_predict(model jsonb, features jsonb)` | 回傳邏輯迴歸的機率 |
| `sq_logistic_probability(model jsonb, features jsonb)` | 只回傳邏輯迴歸的機率 |
| `sq_logistic_class(model jsonb, features jsonb, threshold double precision)` | 依門檻回傳類別 0 或 1 |
| `sq_forest_predict(model jsonb, features jsonb)` | 讓一組已定好的樹投票或取平均 |
| `sq_bayes_predict(model jsonb, features jsonb)` | 用已定好的高斯單純貝氏模型選類別 |
| `sq_knn_predict(model jsonb, features jsonb)` | 用已存好的樣本做 k 近鄰 |
| `sq_kmeans_assign(model jsonb, features jsonb)` | 把一列指派到已存好的中心，不重新分群 |
| `sq_evaluate(actual jsonb, predicted jsonb)` | 回傳筆數、答對筆數、準確率與混淆表 |
| `sq_evaluate_binary(actual jsonb, predicted jsonb, positive jsonb)` | 另外回傳正類的 precision 與 recall |

數值特徵小於或等於門檻時走 `left`，否則走 `right`。分割也可以寫 `equals`，特徵值相等時走 `left`。同一個節點不能同時有 `threshold` 和 `equals`。

## 決策樹範例

```sql
CREATE EXTENSION shanqiang;

SELECT sq_predict(
  '{"feature":"overdue_days","threshold":30,"left":{"feature":"debt_ratio","threshold":0.4,"left":{"leaf":"low"},"right":{"leaf":"mid"}},"right":{"leaf":"high"}}'::jsonb,
  '{"overdue_days":12,"debt_ratio":0.55}'::jsonb
);
```

這棵示範樹是說明用的手寫規則，不是從資料訓練出來的。逾期 12 天、負債比 0.55 的結果是 `mid`，路徑是 `overdue_days<=30`、`debt_ratio>0.4`，深度是 2。

## 長大後的範例

下面的模型也都是手寫的示範資料。

```sql
SELECT sq_logistic_probability(
  '{"intercept":-2.0,"coefficients":{"overdue_days":0.04,"debt_ratio":1.5}}'::jsonb,
  '{"overdue_days":12,"debt_ratio":0.55}'::jsonb
);
```

這個機率是 0.3329217229043748。

```sql
SELECT sq_evaluate(
  '["yes","yes","no","no"]'::jsonb,
  '["yes","no","yes","no"]'::jsonb
);
```

4 筆裡答對 2 筆，`accuracy` 是 0.5。

## 模型入表

v0.3.0 增加表 `sq_model`，以及函式 `sq_model_predict(model_name text, features jsonb)`。

`sq_model` 有三個欄位：`model_name`、`algorithm`、`model`。`algorithm` 只能是 `tree`、`logistic`、`forest`、`bayes`、`knn`、`kmeans`。

模型先寫進表裡。之後查詢只給模型名稱和這一列的特徵。

```sql
INSERT INTO sq_model (model_name, algorithm, model) VALUES
(
  'credit_tree',
  'tree',
  '{"feature":"overdue_days","threshold":30,"left":{"feature":"debt_ratio","threshold":0.4,"left":{"leaf":"low"},"right":{"leaf":"mid"}},"right":{"leaf":"high"}}'
);

SELECT sq_model_predict(
  'credit_tree',
  '{"overdue_days":12,"debt_ratio":0.55}'::jsonb
);
```

這個示範的結果是 `mid`，和直接把同一棵樹傳給 `sq_predict` 相同。找不到模型時，SQLSTATE 是 `22023`。

## 從 0.1.0 升級

```sql
ALTER EXTENSION shanqiang UPDATE TO '0.2.0';
```

升級腳本會補上新的函式。第一版的 3 支函式仍在。

## 從 0.2.0 升級

```sql
ALTER EXTENSION shanqiang UPDATE TO '0.3.0';
```

升級腳本會補上 `sq_model_predict` 和表 `sq_model`。v0.2.0 的 12 支函式仍在。

## CLI

```bash
shanqiang version
shanqiang predict --tree-json '{"feature":"x","threshold":1.5,"left":{"leaf":10},"right":{"leaf":20.5}}' --features-json '{"x":1.6}'
shanqiang validate --tree-json '{"feature":"x","threshold":1.5,"left":{"leaf":10},"right":{"leaf":20.5}}'
```
