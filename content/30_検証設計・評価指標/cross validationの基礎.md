---
title: "cross validationの基礎"
description: "KFold、StratifiedKFold、GroupKFold、TimeSeriesSplitの使い分けと、汎化性能推定としてのcross validationの考え方を整理する。"
aliases:
  - "cross validationの基礎"
  - "交差検証の基礎"
  - "クロスバリデーションの基礎"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - 分野/機械学習
  - 分野/Kaggle
research_question: "KFold、StratifiedKFold、GroupKFold、TimeSeriesSplitをどう使い分け、cross validationを汎化性能推定としてどう読むべきか。"
source_policy: "scikit-learn公式ドキュメント、交差検証の代表的レビュー・方法論論文、時系列評価論文、日本語の公的教材・大学講義情報を優先して確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# cross validationの基礎

## このノートの問い

KFold、StratifiedKFold、GroupKFold、TimeSeriesSplitは、どれも「データを複数回に分けて学習・検証する」ための道具だが、守っている前提が違う。分類比率を守るのか、同一ユーザーや同一患者の混入を防ぐのか、未来情報を使わないのかによって、選ぶべきsplitterは変わる。

このノートでは、cross validationを単なるスコア計算ではなく、「未知データに対する期待損失を、手元のデータ分割で近似する設計」として整理する。

## 先に要点

- cross validationは、同じデータで学習と評価をして過学習を見逃す問題を避けるため、学習に使わないfoldで性能を測る方法である[1]。
- KFoldは、サンプルが独立同分布に近く、クラス比率・グループ・時系列順序などの制約が強くないときの基本形である[2]。
- StratifiedKFoldは、分類問題で各foldのクラス比率をなるべく保ちたいときに使う。ただしscikit-learnは、層化は統計的万能薬ではなく、主に工学的な問題を避けるための工夫だと説明している[1][3]。
- GroupKFoldは、同じユーザー、患者、店舗、試合、セッションなどがtrainとvalidの両方に入るとリークする場合に使う。グループは各foldのtest側に一度だけ現れる[4]。
- TimeSeriesSplitは、過去で学習し未来を検証するための分割であり、通常のランダムKFoldが未来情報をtrainに混ぜる場面で使う[5]。
- CVスコアは「真の汎化性能」そのものではなく、分割設計・metric・前処理・ハイパーパラメータ探索に依存する推定値である。モデル選択にCVを使った後、その同じCVスコアを最終性能として読むと楽観的になりやすい[6][8]。

## 背景

機械学習では、訓練データでよく当たることより、まだ見ていないデータでどれくらい当たるかが重要である。scikit-learnのユーザーガイドも、同じデータで学習とテストを行うと、見たラベルを覚えるだけのモデルでも高得点になり、未知データでは役に立たないと説明している[1]。

最も単純な評価はhold-outで、trainとtestを一度だけ分ける方法である。しかしデータが少ないと、どのサンプルがvalidに入るかでスコアが大きく動く。cross validationは、複数の分割で「学習に使わなかった部分」を順番に評価し、その平均やばらつきを見ることで、hold-out一回より安定した性能推定を狙う[1][6]。

Kaggleでは、手元のCVがpublic/private leaderboardに近いほどモデル改善の判断がしやすい。逆に、CV分割が本番のデータ生成過程と違うと、ローカルCVだけ上がってleaderboardや実運用で崩れる。したがってsplitter選びは、モデル選びと同じくらい重要な設計である。

## 基本概念

**汎化性能**

汎化性能は、未知データに対する予測性能である。損失関数を \(L(y, \hat{f}(x))\) とすると、理想的には未知のデータ分布に対する期待損失

$$
R(f) = \mathbb{E}_{(X,Y)}[L(Y, f(X))]
$$

を小さくしたい。しかし真の分布は直接見えないので、手元の検証データで近似する。

**K-fold cross validation**

K-fold CVでは、データを \(K\) 個のfoldに分け、各回で1つのfoldを検証用、残りを学習用にする。scikit-learnのKFoldは、各foldを一度ずつvalidationとして使い、残りの \(K-1\) foldをtraining setにするsplitterである[2]。

CV推定値は、たとえばfoldごとの損失 \(\hat{R}_1,\ldots,\hat{R}_K\) の平均として読める。

$$
\hat{R}_{CV} = \frac{1}{K}\sum_{k=1}^{K}\hat{R}_k
$$

実務では平均だけでなく、fold間の標準偏差、最悪fold、特定グループでの失敗も見る。

**リーク**

リークは、予測時には使えない情報が学習や検証設計に混入することである。CVでは、前処理、特徴量生成、欠損補完、target encoding、oversamplingなどを分割前に全データでfitすると、valid foldの情報がtrain側に漏れやすい。scikit-learnは、標準化や特徴選択などの変換もtraining setで学習しheld-out dataへ適用すべきで、Pipelineを使うとCV中でこの扱いを保ちやすいと説明している[1]。

## 主要論点

### 1. KFoldは「特別な依存構造がない表形式データ」の基準線

KFoldは、回帰問題、クラス比率が極端でない分類問題、行同士がほぼ独立とみなせる表形式データで最初に検討する基準線である[2]。たとえば住宅価格の行が物件単位で独立し、時系列順序や同一ユーザー重複が強くないなら、KFoldは扱いやすい。

注意点は、データの並び順である。KFoldはデフォルトではshuffleしないため、データが目的変数順・日付順・カテゴリ順に並んでいるとfoldが偏る可能性がある[2]。独立な表形式データなら、`shuffle=True` と固定した `random_state` を使うほうが検証の再現性を保ちやすい。

使う場面:

| 状況 | KFoldの適性 |
|---|---|
| 回帰問題で行が独立に近い | 高い |
| 分類だが各クラスが十分多い | 使える |
| 目的変数順・日付順に並んでいる | shuffle検討 |
| 同一ユーザーの複数行がある | GroupKFoldを検討 |
| 未来予測 | TimeSeriesSplitを検討 |

### 2. StratifiedKFoldは「分類のクラス比率」を守る

StratifiedKFoldは、binaryまたはmulticlass分類で、各foldのクラス割合が全体に近くなるように分割するKFoldの変種である[3]。不均衡分類では、通常のKFoldだとあるfoldに少数クラスがほとんど入らず、ROC AUCやF1の計算が不安定になったり、学習時にクラスが欠けたりする。層化はこの工学的問題を避けるために有効である[1][3]。

ただし、層化したから汎化性能推定が常に統計的に正しくなるわけではない。scikit-learnは、層化によりfold間のばらつきが人工的に小さく見えることがあり、少数クラスがある状況での不確実性を隠す場合があると注意している[1]。

使う場面:

| 状況 | StratifiedKFoldの適性 |
|---|---|
| binary/multiclass分類 | 高い |
| クラス不均衡がある | 高い |
| 各クラスのサンプル数がfold数より少ない | fold数を減らす |
| 回帰問題 | 原則使わない |
| 同一ユーザー重複もある | StratifiedGroupKFold候補 |

Kaggleの分類コンペでは、まずStratifiedKFoldを基準にし、foldごとのクラス比率、metric、OOF予測の分布を確認するのが実践的である。

### 3. GroupKFoldは「同じ主体が両側に入るリーク」を防ぐ

GroupKFoldは、グループ単位でtrain/testを分け、同じグループがtrainとtestの両方に現れないようにするsplitterである。scikit-learnの説明では、各groupは全foldを通じてtest setにちょうど一度だけ現れ、distinct group数はfold数以上必要である[4]。

典型例は次の通り。

| groupの例 | リークの理由 |
|---|---|
| user_id | 同一ユーザーの履歴がtrainとvalidにまたがると個人差を覚える |
| patient_id | 同一患者の検査値や画像が両側にあると患者固有特徴を覚える |
| store_id | 店舗固有の売上水準を覚えて新店舗性能を過大評価する |
| match_id / session_id | 同じイベント内の相関を利用してしまう |
| document_id | 同じ文書から切った複数サンプルが両側に入る |

GroupKFoldを使うべきかは、「本番で予測したい単位が既知グループ内の新しい行なのか、未知グループなのか」で決める。既存ユーザーの次の行を予測するなら時系列分割が近い場合もある。未知ユーザー・未知患者・未知店舗への汎化を見たいならGroupKFoldが近い。

### 4. TimeSeriesSplitは未来情報を使わないための分割

TimeSeriesSplitは、時間順序を持つデータで、過去をtrain、未来をtestにするsplitterである。scikit-learnは、通常のCVが未来で学習して過去を評価する形になり不適切な場面でTimeSeriesSplitを使うと説明している[5]。

基本形はexpanding windowである。たとえば5分割なら、最初は初期期間で学習して次の期間を検証し、次はより長い過去期間で学習してさらに先を検証する。`gap`を置くと、train末尾とtest先頭の間に空白期間を作れる。これは、ラグ特徴量、移動平均、集計特徴量、データ反映遅延があるときのリーク対策になる[5]。

時系列では「ランダムKFoldは常に禁止」と単純化しすぎるのも危険である。Bergmeir、Hyndman、Kooは、自己回帰型の時系列予測では誤差が無相関などの条件下で通常KFoldが妥当になりうることを論じている[9]。ただしKaggleや実務の予測では、非定常性、季節性、プロモーション、データ更新遅延、未来特徴量の可否が絡むため、まずは本番の予測時点を再現する時系列splitを基準にするほうが安全である。

### 5. CVでモデル選択したスコアを、そのまま最終性能と読まない

CVはモデル選択にも性能推定にも使えるが、この2つを混ぜると楽観的な評価になりやすい。たとえば100個のハイパーパラメータ候補を試し、CV平均が最も高いものを選ぶと、そのスコアには「たまたまその分割で良かった」効果も含まれる。Varma and Simonは、CV誤差を最小化して選んだ分類器の同じCV誤差を真の誤差推定として使うとバイアスが生じることを示し、モデル選択を内側、性能推定を外側で行うnested CVの必要性を論じている[8]。

Kaggleでは最終的にleaderboardがあるため、厳密なnested CVを毎回使うとは限らない。それでも、次の区別は重要である。

| 目的 | 読み方 |
|---|---|
| 特徴量やモデルの比較 | 同じsplit、同じmetric、同じ前処理で比較する |
| 最終性能の報告 | 可能ならhold-outまたはouter CVを別に残す |
| public leaderboard改善 | local CVとpublicの相関をログで見る |
| 実運用判断 | 本番に近い時間・グループ・母集団で検証する |

## 信頼できるソースの読み方

このテーマでは、実装上の正確な挙動はscikit-learn公式ドキュメントを優先した。特にKFold、StratifiedKFold、GroupKFold、TimeSeriesSplitは、引数や制約、バージョン差分が実装依存なので公式APIページを参照する必要がある[2][3][4][5]。

理論・方法論としては、Arlot and Celisseのレビューが、cross validationをリスク推定・モデル選択の手続きとして広く整理している[6]。Kohaviの古典的実験は、分類器のaccuracy推定とモデル選択におけるcross validationとbootstrapの比較、特に10-fold stratified CVが実務でよく使われる背景を確認する材料になる[7]。

ただし古典論文の推奨を、現在のKaggleや時系列・グループ依存データにそのまま当てはめるのは危険である。現在の実務では、データリーク、ハイパーパラメータ探索、グループ重複、時系列の非定常性が主要な失敗原因になるため、splitter選択は「データ生成過程をどれだけ再現しているか」で評価する。

## 日本語ソースで確認した点

日本語では、総務省統計局の教材PDFで、K分割法が「学習データをk個に分割し、1つを検証用、残りをモデル構築用としてk回繰り返し、平均値を結果とする」方法として説明されていることを確認した[10]。この説明は、KFoldの初学者向け理解として妥当である。

東京大学OCWの「情報数理科学VII」では、教師あり学習の項目として「過学習と正則化」「交差検証」が並んでおり、交差検証がモデル評価だけでなく、過学習制御や正則化の文脈で学ぶべき概念として位置づけられていることを確認した[11]。

一方で、日本語の入門記事だけでは、StratifiedKFoldのばらつき縮小、GroupKFoldのグループ制約、TimeSeriesSplitのgapや等間隔性、nested CVのバイアス問題までは不足しやすい。そのため、実装・細部はscikit-learn公式、理論的な注意点は査読論文で補った。

## 限界と未解決問題

- CVのfold数をいくつにするべきかは、データ数、学習コスト、metricの分散、モデル選択の目的によって変わる。Kohaviは10-fold stratified CVの有用性を示したが、すべてのデータセットに万能な値ではない[7]。
- GroupKFoldはグループリークを防ぐが、クラス比率を同時に保てるとは限らない。分類不均衡とグループ制約が同時にある場合はStratifiedGroupKFoldや独自splitの検討が必要になる。
- TimeSeriesSplitは時系列順序を守るが、本番の予測間隔、再学習頻度、特徴量の利用可能時点まで自動で保証するわけではない。
- CV平均が高くても、特定foldだけ大きく失敗するモデルは実運用で危険な場合がある。fold別のエラー分析が必要である。
- Kaggleのpublic leaderboardは外部検証の一部だが、public subsetへの過適合を起こすため、CVの代替ではない。

## 次に学ぶべき概念

- train / validation / test split
- out-of-fold prediction
- nested cross validation
- data leakage
- Pipelineによる前処理のリーク防止
- StratifiedGroupKFold
- LeaveOneGroupOut
- repeated cross validation
- rolling window validation
- expanding window validation
- time-aware feature engineering
- target encodingとOOF設計
- public/private leaderboard split
- CVスコアの平均・標準偏差・信頼区間

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[AUPRCの読み方]]
- [[AUROCの読み方]]
- [[CV設計とprivate LB再現]]
- [[F1-scoreの読み方]]
- [[accuracyの使い所と限界]]

今後の作成候補:

- 検証設計・評価指標サブMOC
- cross validationの基礎の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「検証設計・評価指標」にこのノートを配置済み。
- 保存先: `30_検証設計・評価指標/cross validationの基礎.md`
- 将来、同カテゴリのノートが増えた場合は 検証設計・評価指標サブMOC を作る。

## 参考文献

[1] scikit-learn developers. "3.1. Cross-validation: evaluating estimator performance." scikit-learn User Guide. https://scikit-learn.org/stable/modules/cross_validation.html

[2] scikit-learn developers. "KFold." scikit-learn API Reference. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html

[3] scikit-learn developers. "StratifiedKFold." scikit-learn API Reference. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html

[4] scikit-learn developers. "GroupKFold." scikit-learn API Reference. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html

[5] scikit-learn developers. "TimeSeriesSplit." scikit-learn API Reference. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html

[6] Arlot, S., & Celisse, A. (2010). "A survey of cross-validation procedures for model selection." Statistics Surveys, 4, 40-79. https://doi.org/10.1214/09-SS054

[7] Kohavi, R. (1995). "A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection." Proceedings of the 14th International Joint Conference on Artificial Intelligence, 1137-1143. https://doi.org/10.5555/1643031.1643047

[8] Varma, S., & Simon, R. (2006). "Bias in error estimation when using cross-validation for model selection." BMC Bioinformatics, 7, 91. https://doi.org/10.1186/1471-2105-7-91

[9] Bergmeir, C., Hyndman, R. J., & Koo, B. (2018). "A note on the validity of cross-validation for evaluating autoregressive time series prediction." Computational Statistics & Data Analysis, 120, 70-83. https://doi.org/10.1016/j.csda.2017.11.003

[10] 総務省統計局. 「第3章 機械学習（教師あり学習）」統計データ利活用教材. https://www.stat.go.jp/teacher/dl/pdf/c4learn/materials/fourth/dai3.pdf

[11] 東京大学OCW. 「情報数理科学VII Mathematical and Information Sciences VII」. https://ocw.u-tokyo.ac.jp/course_11418/

## 更新ログ

- 2026-04-30: 初版作成。KFold、StratifiedKFold、GroupKFold、TimeSeriesSplitの使い分け、汎化性能推定、モデル選択時の注意、関連ノートとMOC更新候補を整理した。
