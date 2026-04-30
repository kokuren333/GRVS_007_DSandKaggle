---
title: "submissionファイルの作り方"
description: "Kaggleやデータ分析コンペで、sample submission、ID整合、列名、確率形式、後処理、提出前チェックを外さないための実務メモ。"
aliases:
  - "submissionファイルの作り方"
  - "提出ファイルの作り方"
  - "submission.csvの作り方"
tags:
  - vault/データサイエンスとkaggle
  - 種別/リサーチノート
  - 分野/Kaggle
  - 分野/データ分析コンペ
research_question: "sample submission、ID整合、列名、確率形式、後処理、提出前チェックをどう整理すれば、提出エラーと評価指標上の事故を減らせるか。"
source_policy: "Kaggle公式CLIドキュメント、pandas・scikit-learn・RFC 4180などの公式仕様を優先し、日本語ソースはSIGNATE公式サポートと公式チュートリアルで提出ファイル実務を確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# submissionファイルの作り方

## このノートの問い

KaggleやSIGNATEのようなデータ分析コンペで、`submission.csv` をどのように作ればよいか。特に、sample submissionの読み方、ID整合、列名、確率形式、後処理、提出前チェックを整理し、モデルは動いたのに提出ファイルで失敗する状況を減らす。

## 先に要点

- 提出ファイルは「予測値の表」ではなく、コンペ側の採点プログラムが期待するスキーマに合わせた入出力契約である。まず `sample_submission.csv` または `sample_submit.csv` を読み、列名、列数、行数、ID順、ヘッダ有無、区切り文字、予測値の型をコピーするのが基本になる[1][2]。
- Kaggle CLIの `kaggle competitions submit` は、競技ID、提出ファイル、提出メッセージを指定して提出する設計になっており、標準的なコンペではCSVなどの提出ファイルを採点システムへ送る[1]。
- pandasでCSVを書き出すときは、既定でindexも出力される。sample submissionにindex列がないなら `to_csv(..., index=False)` を明示し、ヘッダなし指定のコンペでは `header=False` も明示する[3]。
- CSVは各行のフィールド数が揃っていること、ヘッダがある場合はデータ行と同じフィールド数であること、行末に余分なカンマを置かないことが基本である[4]。SIGNATE公式サポートも、数値以外の混入、日時表記違い、行末カンマを提出エラー例として挙げている[5]。
- 評価指標がlog lossやcross entropy系なら、`predict` のクラスラベルではなく `predict_proba` の確率を提出する。scikit-learnのlog lossは予測確率を入力として定義される[6]。
- 確率提出では、対象クラスの列順が重要である。scikit-learnの `predict_proba` 出力は `classes_` に対応するため、陽性クラスや各クラス列がsample submissionの列と一致しているかを確認する必要がある[6][7]。
- 後処理は「採点仕様に合わせるための制約処理」と「スコア改善目的の補正」に分ける。前者は必須だが、後者はCVやOOFで検証しないとpublic LBへの過適合になりやすい。
- 提出前チェックは、`sample_submission` と自作submissionを機械的に比較する。行数、ID集合、ID順、列名、欠損、無限大、重複ID、値域、dtype、保存後の再読み込み結果を確認してから提出する。

## 背景

コンペでは、モデルの性能以前に提出ファイルの形式が間違っていると採点されない。たとえば、回帰なら `Id,SalePrice` の2列、二値分類なら `id,target_probability` の2列、多クラス分類なら `id,class_0,class_1,...` のように、コンペごとに期待される形式が異なる。SIGNATEの公式チュートリアルでも、見本の `sample_submit.csv` を読み込み、ID列を残したまま予測値の列だけを置き換えて投稿ファイルを作る流れが示されている[2][8]。

KaggleではコンペごとにDataページ、Evaluationページ、Rules、Notebookの出力、Code Competitionか通常提出かが異なる。したがって「いつも `submission.csv` という名前で、列は `id,target`」と覚えるより、sample submissionを契約書として読むほうが安全である。

## 基本概念

**sample submission**

sample submissionは、提出ファイルの最小仕様を示す見本である。見るべき点は、ファイル名、列名、列順、ヘッダ有無、ID列、予測列、行数、予測値の例、区切り文字である。SIGNATEでは「応募用サンプルファイルのフォーマットに倣う」ことが明示される例があり、ヘッダなしCSVやTSVを要求するコンペもある[5][9]。

**ID整合**

ID整合とは、提出ファイルのIDがtestデータまたはsample submissionのIDと同じ集合・同じ順序になっていることを指す。KaggleやSIGNATEの多くのコンペでは、採点側がIDで結合する場合も、行順で読む場合もありうる。仕様が明示されないときは、sample submissionのID列と順序をそのまま使い、予測値だけを代入するのが安全である[2][8]。

**列名とヘッダ**

Kaggleの通常CSV提出ではヘッダ付きの `sample_submission.csv` が多い。一方、SIGNATEの一部コンペではヘッダなしで `sample_submit.csv` と同じ形式を要求する[5][9]。pandasの `to_csv` は `header` と `index` を個別に制御できるため、sample submissionと同じヘッダ有無に合わせる[3]。

**確率形式**

確率形式とは、クラスラベルではなく、各行が対象クラスに属する確率や各クラスの確率ベクトルを持つ形式である。log lossは、真のラベルと予測確率に対する負の対数尤度として定義されるため、0/1の硬い予測ではなく、確率の品質が直接スコアに効く[6]。確率が評価されるコンペでは、確率の列順、値域、合計が重要になる。

**後処理**

後処理には、負の価格を0に丸める、確率を `[0,1]` に収める、クラス確率の行和を1に正規化する、順位制約やカテゴリ制約を満たす、log変換した目的変数を元スケールに戻す、といった処理が含まれる。これは提出スキーマを満たすために必要な場合がある一方、閾値調整やclip幅調整のようにスコア最適化へ踏み込む場合は、[[CV設計とprivate LB再現]] や [[calibrationの基礎]] と合わせて検証する必要がある。

## 主要論点

### 1. sample submissionを最初に読み込む

提出ファイル作成の基本形は、sample submissionを読み、予測列だけを置き換えることである。

```python
import pandas as pd

sample = pd.read_csv("sample_submission.csv")
sub = sample.copy()
sub["target"] = y_pred
sub.to_csv("submission.csv", index=False)
```

この方法の利点は、ID列、行順、列名、列順をsample submissionから引き継げることである。pandas公式ドキュメントでは、`to_csv("out.csv", index=False)` によってindexなしCSVを書き出せる例が示されている[3]。

ヘッダなし指定の場合は、読み込みと書き出しの両方で明示する。

```python
sample = pd.read_csv("sample_submit.csv", header=None)
sub = sample.copy()
sub[1] = y_pred
sub.to_csv("submission.csv", header=False, index=False)
```

SIGNATEの公式チュートリアルでも、`sample_submission.csv` または `sample_submit.csv` を読み、2列目に予測値を入れて `header=None, index=False` で保存する例が確認できる[2][8]。

### 2. IDは「集合」と「順序」の両方を確認する

ID整合で見るべきチェックは2段階である。

```python
assert len(sub) == len(sample)
assert sub["id"].is_unique
assert sample["id"].is_unique
assert set(sub["id"]) == set(sample["id"])
assert sub["id"].tolist() == sample["id"].tolist()
```

最後の順序チェックに失敗する場合は、sample submission側の順に並べ直す。

```python
pred_df = pd.DataFrame({"id": test["id"], "target": y_pred})
sub = sample.loc[:, ["id"]].merge(pred_df, on="id", how="left")
assert sub["target"].notna().all()
```

ID順が崩れる典型例は、testデータを前処理中にsortした、予測前に欠損行を落とした、画像や音声ファイルをファイル名順ではなくOSの列挙順で読んだ、推論バッチの結合順を間違えた、といったケースである。

### 3. 列名は評価対象そのものではなくても崩さない

採点プログラムが列名を見るか行順だけを見るかはコンペごとに異なる。したがって、列名があるsample submissionでは列名を完全一致させる。

```python
assert list(sub.columns) == list(sample.columns)
```

多クラス分類では、`predict_proba` の列順と提出列順がずれやすい。

```python
proba = model.predict_proba(X_test)
print(model.classes_)
```

scikit-learnのlog lossドキュメントは、二次元の `y_pred` ではクラス確率を入力とし、ラベル順の扱いに注意が必要であることを説明している[6]。提出列が `class_a,class_b,class_c` なら、`model.classes_` と見比べてから代入する。

```python
for class_name in sample.columns[1:]:
    class_index = list(model.classes_).index(class_name)
    sub[class_name] = proba[:, class_index]
```

### 4. 確率提出では値域と行和を検査する

二値分類で陽性クラス確率を出すなら、値域は原則として `0 <= p <= 1` である。

```python
p = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
assert ((0 <= p) & (p <= 1)).all()
```

多クラス分類で各クラス確率を出すなら、各行の合計が1に近いかを確認する。

```python
class_cols = sample.columns[1:]
row_sum = sub[class_cols].sum(axis=1)
assert row_sum.between(0.999999, 1.000001).all()
```

log lossでは極端な0や1が大きな損失を生む。scikit-learnのlog loss実装も予測値を機械精度の範囲にclipして扱う[6]。ただし、自分でclip幅を調整する場合は、OOF予測やvalidationで検証し、public LBだけを見て決めない。確率の信頼性そのものは [[calibrationの基礎]] と関連する。

### 5. 後処理は評価指標と提出仕様から逆算する

後処理は、必須制約と任意補正に分ける。

| 種類 | 例 | 注意 |
|---|---|---|
| スキーマ制約 | ヘッダなし、列順固定、ID順固定 | sample submissionに合わせる |
| 型制約 | 整数ラベル、float確率、文字カテゴリ | `dtype` と保存後の再読み込みで確認 |
| 値域制約 | 確率を0から1へ、価格を非負へ | 評価指標とドメイン制約を確認 |
| 逆変換 | `log1p` 学習後に `expm1` する | 学習時の変換と完全対応させる |
| 丸め | 小数桁削減、整数化 | 指標が連続値を見るなら不用意に丸めない |
| 閾値調整 | 確率から0/1へ変換 | 確率提出コンペでは逆効果になりうる |

たとえば、分類の評価がF1で提出形式が0/1ラベルなら閾値調整が必要になることがある。一方、評価がlog lossで提出形式が確率なら、0/1へ丸めるのは情報を捨てる。閾値の話は [[閾値調整と意思決定]]、評価指標の選択は [[評価指標の選び方]] とつながる。

### 6. 保存したファイルを再読み込みして検査する

提出直前の検査は、メモリ上のDataFrameではなく、保存したCSVを再読み込みして行う。

```python
sub.to_csv("submission.csv", index=False)
check = pd.read_csv("submission.csv")

assert check.shape == sample.shape
assert list(check.columns) == list(sample.columns)
assert check.iloc[:, 0].tolist() == sample.iloc[:, 0].tolist()
assert check.notna().all().all()
assert check.replace([float("inf"), float("-inf")], pd.NA).notna().all().all()
```

CSVの一般形式として、各レコードは行単位で、各行のフィールド数は揃っているべきであり、行末の最後のフィールドの後にカンマを置かないことがRFC 4180で説明されている[4]。SIGNATE公式サポートも、行末カンマ、数値以外の混入、日時表記違いを提出エラーの代表例として挙げている[5]。

## 信頼できるソースの読み方

このテーマでは、コンペごとの提出仕様が最優先である。KaggleやSIGNATEの一般記事より、対象コンペのData/Evaluationページ、sample submission、公式チュートリアル、提出エラーログを先に読む。

実装面では、pandasの `to_csv` 公式ドキュメントで `index`、`header`、`float_format`、`encoding` の挙動を確認する[3]。CSV形式そのものはRFC 4180が参考になるが、これは情報提供RFCであり、すべてのコンペ採点プログラムが厳密にRFC準拠とは限らない[4]。したがって、最終判断はsample submissionとコンペ説明に戻す。

確率提出では、scikit-learnの `log_loss` と `predict_proba` 関連ドキュメントを確認する[6][7]。確率の補正やclipを考える場合は、[[calibrationの基礎]]、OOF予測、CV設計を合わせて読む。

## 日本語ソースで確認した点

日本語の信頼ソースとしては、SIGNATE公式サポートと公式チュートリアルを確認した。SIGNATE公式サポートでは、提出エラー時に結果ログを確認し、応募用サンプルファイルと自分の投稿ファイルのフォーマットが一致しているかを比較すること、よくある原因として日時表記違い、数値以外の混入、行末カンマがあることが示されている[5]。

SIGNATE Cup 2024の公式チュートリアルでは、`predict_proba()` でテストデータの予測確率を出し、`sample_submit.csv` のID列を残したまま予測確率列を置き換える流れが示されている[2]。別のSIGNATE公式チュートリアルでも、見本の `sample_submission.csv` を用い、投稿ファイルを `header=None, index=False` で作る例が確認できる[8]。

Kaggleそのものの日本語公式ドキュメントは提出ファイル作成の細部について十分に見つからなかったため、Kaggle固有の操作はKaggle公式CLIドキュメントとコンペページを優先し、日本語ではSIGNATE公式資料を「国内コンペで同じ提出ファイル思想を確認する資料」として扱った。

## 限界と未解決問題

- Kaggleの各コンペページはログインや動的表示の影響を受けるため、一般化した説明だけでは対象コンペの提出仕様を代替できない。実案件では必ず当該コンペのData/Evaluationページとsample submissionを確認する。
- 採点側がIDでmergeするか、行順で読むか、列名をどの程度厳密に見るかはコンペごとに異なる。仕様不明ならsample submissionの行順・列順・列名を完全に保つのが保守的である。
- 確率clip、順位平均、閾値調整、ラベル補正などの後処理は、public LBでは改善してもprivate LBで崩れることがある。[[CV設計とprivate LB再現]] を先に固めないと、提出ファイル作成の問題とモデル選択の問題が混ざる。
- CSVの文字コードは通常UTF-8で問題ないが、日本語カテゴリやWindows Excel確認を含む場合はBOMやエンコーディング差が問題になることがある。コンペ指定があればそれに従う。
- Code Competitionでは、CSVファイルだけでなくNotebookのcommit、出力ファイルの場所、推論時間、外部データ使用制限が提出成否に関わる。通常CSV提出とは別に確認する必要がある。

## 次に学ぶべき概念

- sample submissionの読み方
- Kaggle API / Kaggle CLI
- `pandas.DataFrame.to_csv`
- `predict` と `predict_proba` の違い
- log loss と確率提出
- 多クラス分類のクラス順
- calibration
- out-of-fold prediction
- 閾値調整
- public LB overfitting
- Code Competitionの提出方式
- 提出前validationスクリプト

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[discussionの読み方]]
- [[notebook運用の基本]]
- [[private leaderboardの意味]]
- [[public leaderboardの読み方]]
- [[コンペ終了後の振り返り]]

今後の作成候補:

- Kaggle運用サブMOC
- submissionファイルの作り方の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「Kaggle運用」にこのノートを配置済み。
- 保存先: `60_Kaggle運用/submissionファイルの作り方.md`
- 将来、同カテゴリのノートが増えた場合は Kaggle運用サブMOC を作る。

## 参考文献

[1] Kaggle. "Competitions Commands." Kaggle CLI documentation. https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md

[2] SIGNATE. "SIGNATE Cup 2024 チュートリアル." https://signate.jp/competitions/1523/tutorials

[3] pandas developers. "pandas.DataFrame.to_csv." pandas API reference. https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html

[4] Shafranovich, Y. (2005). "Common Format and MIME Type for Comma-Separated Values (CSV) Files." RFC 4180. https://doi.org/10.17487/RFC4180

[5] SIGNATEサポート. "投稿の評価処理でエラーが発生しました." https://support-competition.signate.jp/ja-JP/support/solutions/articles/157000230948-%E3%83%95%E3%82%A1%E3%82%A4%E3%83%AB%E3%82%92%E6%8F%90%E5%87%BA%E3%81%97%E3%81%9F%E3%82%89%E3%82%A8%E3%83%A9%E3%83%BC%E3%81%A8%E3%81%AA%E3%82%8A%E3%81%BE%E3%81%99-%E3%81%AA%E3%81%9C%E3%81%A7%E3%81%97%E3%82%87%E3%81%86%E3%81%8B-

[6] scikit-learn developers. "log_loss." scikit-learn API reference. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.log_loss.html

[7] scikit-learn developers. "CalibratedClassifierCV." scikit-learn API reference. https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV

[8] SIGNATE. "SMBC Group GREEN×DATA Challenge 2024 チュートリアル." https://signate.jp/competitions/1491/tutorials

[9] SIGNATE. "練習問題：機械稼働音の異常検知 データ説明." https://signate.jp/competitions/358/data

## 更新ログ

- 2026-04-30: 初稿作成。sample submission、ID整合、列名、確率形式、後処理、提出前チェックを整理し、既存ノートとの内部リンクとMOC更新候補を追加。
