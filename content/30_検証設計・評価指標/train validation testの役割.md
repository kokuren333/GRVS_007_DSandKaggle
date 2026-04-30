---
title: "train validation testの役割"
description: "学習、モデル選択、最終評価のデータ分割を整理し、testを改善に使うと評価がなぜ壊れるかを理解する。"
aliases:
  - "train validation testの役割"
  - "訓練・検証・テスト分割"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - 分野/機械学習
  - 分野/Kaggle
research_question: "学習、モデル選択、最終評価のデータ分割は何が違い、なぜtestを改善に使ってはいけないのか。"
source_policy: "機械学習評価の古典論文、JMLR/BMC Bioinformatics論文、scikit-learn公式ドキュメント、Google Developers公式教材、日本語公式ページとCiNiiを優先した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# train validation testの役割

## このノートの問い

機械学習でデータを `train`、`validation`、`test` に分けるとき、それぞれは何のために使うのか。特に、モデル改善やハイパーパラメータ調整に `test` を使うと、なぜ「まだ見ぬデータへの性能」を測れなくなるのかを整理する。

## 先に要点

- `train` はモデルのパラメータを学習するためのデータ、`validation` は特徴量・ハイパーパラメータ・モデル候補を選ぶためのデータ、`test` は最後に一度だけ性能を確認するためのデータである[1][2]。
- 学習したデータで評価すると、記憶しただけのモデルでも高得点を出せるため、未知データへの汎化性能を測れない。scikit-learn公式は、同じデータで学習とテストを行うことを方法論上の誤りと説明している[1]。
- `test` の結果を見て特徴量、モデル、しきい値、提出物を調整すると、正解ラベルを直接使っていなくても、意思決定を通じて `test` の癖がモデル選択に漏れる[1][2]。
- `validation` は何度も使ってよいが、使うほど validation に過剰適合する。候補を大量に試すほど、たまたま validation に合ったモデルを選びやすくなる[4][5]。
- `test` は「改善する場所」ではなく「改善プロセス全体を監査する場所」である。testで悪かったら、その値を記録し、データ分割や仮説を見直して新しい実験としてやり直す。
- データが少ない場合は固定 validation の代わりに cross-validation を使えるが、最終評価用の test は別に残す。モデル選択を含む性能推定では nested cross-validation が必要になる場合がある[1][6]。
- Kaggle では、手元の validation/CV がローカルな開発用評価、Public Leaderboard が限定的な外部シグナル、Private Leaderboard が最終評価に近いものとして対応する。ただし Public を見て提出を選び続けると、Public に過剰適合する。

## 背景

機械学習の目的は、手元のデータに当てることではなく、将来または未知のデータに対して有用な予測を行うことである。したがって、評価では「モデルが学習に使っていないデータ」で性能を見る必要がある。Stone の古典的な cross-validation 論文は、予測手続きの選択と評価をデータ上で行う枠組みを扱い、モデル選択と予測性能評価を分けて考える土台を作った[3]。

しかし、実務や Kaggle ではモデルを一回だけ作ることは少ない。特徴量を変え、欠損処理を変え、アルゴリズムを変え、ハイパーパラメータを探索し、しきい値や後処理を調整する。この反復過程でどのデータを見て判断したかが、評価の信頼性を決める。

Google Developers の教材は、元データを `training`、`validation`、`test` に分け、trainingで学習し、validationで調整し、最後にtestで確認する流れを推奨している[2]。同じ教材は、同じ test set を使う頻度が高いほど、その test set の特殊性に暗黙的に適合しやすいとも説明している[8]。

## 基本概念

### train

`train` は、モデルの内部パラメータを学習するためのデータである。線形回帰なら係数、ニューラルネットなら重み、勾配ブースティング木なら木構造や葉の値が、train上の損失を小さくするように更新される。

前処理も原則として train で `fit` する。たとえば標準化の平均・分散、欠損補完の代表値、カテゴリエンコーディングの語彙、特徴選択の基準を全データで計算すると、validation/test の情報が学習工程に混ざる。scikit-learn公式は、標準化などの変換も training set で学習し、held-out data に適用するべきだと説明している[1]。

### validation

`validation` は、モデル開発中の意思決定に使うデータである。具体的には、次の判断に使う。

- どの特徴量を採用するか。
- どの前処理を使うか。
- どのアルゴリズムを使うか。
- ハイパーパラメータをどう設定するか。
- 分類のしきい値や後処理をどう決めるか。
- 複数モデルのどれを最終候補にするか。

validation は「学習には直接使わないが、改善判断には使う」データである。そのため、validationスコアは model selection の基準にはなるが、最終的な汎化性能の無偏な見積もりとは限らない。Cawley and Talbot は、有限サンプル上のモデル選択基準を最適化すると、その基準自体に過剰適合し、性能評価に選択バイアスが入ることを論じている[5]。

### test

`test` は、最終候補を一つに決めた後で、開発プロセス全体の外側から性能を確認するためのデータである。testの役割は「このモデルが未知データに対してどれくらい働きそうか」を最後に推定することであり、改善の方向を探すためのデータではない[1][2]。

testを見てから改善すると、次の評価はもう純粋なtest評価ではない。たとえ「少し特徴量を変えただけ」「しきい値を変えただけ」「Public Leaderboardが上がった提出を選んだだけ」でも、testの情報を使って候補を選んだことになる。

### cross-validation

固定の validation set を置くと、学習に使えるデータが減り、たまたまの分割に結果が左右される。そこで、training部分を複数のfoldに分け、各foldを順にvalidationとして使うのが k-fold cross-validation である[1]。

ただし、CVはtestを不要にする仕組みではない。scikit-learn公式も、CVを行う場合でも final evaluation のための test set は保持するべきだと説明している[1]。CVは「train内部でのモデル選択を安定させる方法」であり、最終評価の独立性を保証するものではない。

## 主要論点

### 1. train/validation/test は役割であってファイル名ではない

実務で重要なのは、データの名前ではなく「そのデータを何に使ったか」である。`test.csv` というファイル名でも、Kaggleのように正解ラベルがなく提出用予測を作るだけなら、参加者にとっては最終評価ラベルではない。逆に、手元で `valid.csv` と呼んでいても、そのスコアを最終報告だけに使い、改善には一切使っていないなら、役割としては test に近い。

役割を整理すると次のようになる。

| データ | 使う目的 | 使ってよい判断 | 使ってはいけない判断 |
|---|---|---|---|
| train | パラメータ学習 | モデルのfit、前処理のfit | 最終性能の報告 |
| validation | モデル選択 | 特徴量、ハイパーパラメータ、しきい値、候補選択 | 最終性能の唯一の根拠 |
| test | 最終評価 | 開発完了後の一回の確認 | 特徴量追加、チューニング、候補選択 |

### 2. testを改善に使うと「未知データ」ではなくなる

testを改善に使ってはいけない理由は、ラベルを直接学習するからだけではない。評価値を見て判断するだけでも、その判断は test set の情報に依存する。たとえば、100個の特徴量案を試し、testスコアが一番よい案を採用すると、その案は真に優れているのではなく、test set の偶然に合っただけかもしれない。

この問題は、モデル本体の過学習とは別に、モデル選択の過学習として起こる。Cawley and Talbot は、cross-validationなどの性能推定値に分散があると、その推定値を最適化する過程でモデル選択基準に過剰適合し、性能差と同程度の大きさの評価劣化が起こりうると示している[5]。

### 3. validationも「使いすぎる」と消耗する

validation は改善に使うためのデータなので、何度も見ること自体は想定されている。しかし、何度も見るほど validation の癖に合わせた開発になる。Google Developers は、validation set と test set は繰り返し使うと「消耗」し、同じデータをモデル改善に使うほど新しいデータへの予測に対する確信が低くなると説明している[8]。

したがって、validationで良いモデルを選んだ後でも、validationスコアを最終性能としてそのまま報告しない。最終報告には、独立したtest、またはモデル選択を外側に含めた nested cross-validation のような評価設計が必要になる。

### 4. ハイパーパラメータ探索はvalidationへの最適化である

ハイパーパラメータ探索は、学習率、木の深さ、正則化係数、特徴量数、しきい値などを、validationスコアがよくなるように選ぶ作業である。つまり、探索回数が増えるほど「validationに一番合った設定」を選ぶ圧力が強くなる。

Varma and Simon は、cross-validationで分類器パラメータを最適化した後、その同じCV誤差を最適化済み分類器の真の誤差推定として使うとバイアスが生じることを示し、モデル選択を含む全手順を各CVループ内で繰り返す nested CV がほぼ無偏な推定を与えると論じている[6]。

### 5. 前処理リークはtrain/test分割をしていても起こる

train/testを分けていても、分割前に全データで前処理を `fit` するとリークする。例として、全データの平均で標準化する、全データの欠損中央値で補完する、全データで特徴選択する、全データでターゲットエンコーディングを作る、といった操作がある。

正しい考え方は、各評価単位の train fold だけで前処理を学習し、validation/test fold には `transform` だけを行うことである。scikit-learn の `Pipeline` は、この挙動を cross-validation の中で保ちやすくするための実装パターンである[1]。

### 6. KaggleではPublic Leaderboardをvalidation代わりにしない

Kaggleでは、手元のCVで改善し、Public Leaderboardで外部確認する流れがよい。Public Leaderboardを見て特徴量やパラメータや最終提出を選び続けると、Public部分に合わせたモデル選択になる。これは `test` を改善に使う問題と同じ構造である。

Kaggleの実務では、次のように分けると混乱しにくい。

| Kaggleでの対象 | 役割の近さ | 注意点 |
|---|---|---|
| train.csvの中で作るfold | validation | 特徴量・モデル選択に使う |
| Public Leaderboard | 外部validationに近いが危険 | 見えるため過剰適合しやすい |
| Private Leaderboard | testに近い最終評価 | 競技後まで見えないため改善には使えない |

Publicが上がってCVが下がる変更は、Publicの偶然に合っている可能性がある。逆にCVが一貫して上がりPublicが少し下がる場合も、Privateで改善する可能性はある。提出ログには、CV平均、fold別スコア、Publicスコア、変更内容を残す。

## 信頼できるソースの読み方

このテーマでは、実装上の分割・CV・前処理リークは scikit-learn 公式ドキュメントを強く扱った。実務コードに直結し、`train_test_split`、cross-validation、Pipeline、held-out data の扱いを一貫して説明しているためである[1]。

概念説明は Google Developers Machine Learning Crash Course を使った。英語版と日本語版の両方で、training/validation/test の三分割、test set を使った反復改善の危険、validation/test set の消耗、重複サンプルの問題が明示されている[2][8]。

理論的な根拠は、Stone の cross-validation 論文、Kohavi の cross-validation と bootstrap の実験、Cawley and Talbot のモデル選択過剰適合、Varma and Simon の nested CV 論文を確認した[3][4][5][6]。これらは「CVをすれば安心」ではなく、「何を選び、何を評価しているか」を分ける必要があることを示す。

日本語ソースは、Google Developers の日本語公式ページ、IBM Think日本語版、CiNii Research を確認した。Googleは初学者向けの用語確認、IBMはモデル選択・学習評価の日本語説明、CiNiiは主要論文のDOI・書誌確認に使った[7][8][9]。

## 日本語ソースで確認した点

Google Developers の日本語版では、モデルをテストする際はトレーニングに使ったものとは異なるサンプルセットを使う必要があること、training/validation/test の三分割を推奨すること、validationで調整して最後にtestで確認することが確認できた[8]。また、同じtest setを使う頻度が高いほど、そのtest setの特殊性に暗黙的に適合する可能性が高くなる、という説明も日本語で確認できる[8]。

IBM Think日本語版では、モデル選択は候補モデルを評価指標に基づいて比較するプロセスであり、トレーニング・データセットで学習し、別の部分で性能を確認するという説明を確認した[7]。ただし、testを改善に使うことによる選択バイアスや nested CV の細部は、IBM日本語記事だけでは不足するため、論文と公式ドキュメントで補った。

CiNii Research では、Stone、Kohavi、Varma and Simon などの関連文献のDOI・書誌情報を確認した[9]。CiNiiは日本語の解説本文ではないが、日本語環境で参照しやすい書誌確認ソースとして有用である。

## 限界と未解決問題

- このノートは教師あり学習の一般的な分割設計を扱った。時系列予測、推薦、ランキング、画像の近似重複、患者・ユーザー単位のグループ分割では、ランダム分割が不適切になる場合がある。
- validation/test の比率に絶対解はない。データ量、ラベルの希少性、評価指標の分散、モデル探索回数、運用時分布との近さで決める。
- testで悪かった後にどうするかは難しい。厳密には「test結果を見た後の再改善」は新しい実験であり、可能なら新しいtest setを用意する。
- KaggleのPublic/Private分割はコンペごとに異なる。Public Leaderboardの割合、提出回数、最終提出選択ルール、外部データ可否は各コンペの公式ページで確認する必要がある。
- nested CV は厳密だが計算量が大きい。Kaggleや実務では、固定holdout、GroupKFold、TimeSeriesSplit、複数seed CV、最終holdoutを組み合わせて現実的な妥協を作ることが多い。

## 次に学ぶべき概念

- Cross Validation: KFold、StratifiedKFold、GroupKFold、TimeSeriesSplit
- nested cross-validation
- データリークと前処理リーク
- out-of-fold予測
- ハイパーパラメータ探索: Grid Search、Random Search、Bayesian Optimization
- validation curve と learning curve
- KaggleのPublic/Private Leaderboard
- Group split と時系列split
- しきい値調整と確率校正
- モデル選択バイアス

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[AUPRCの読み方]]
- [[AUROCの読み方]]
- [[CV設計とprivate LB再現]]
- [[F1-scoreの読み方]]
- [[accuracyの使い所と限界]]

今後の作成候補:

- 検証設計・評価指標サブMOC
- train validation testの役割の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「検証設計・評価指標」にこのノートを配置済み。
- 保存先: `30_検証設計・評価指標/train validation testの役割.md`
- 将来、同カテゴリのノートが増えた場合は 検証設計・評価指標サブMOC を作る。

## 参考文献

[1] scikit-learn developers. "3.1. Cross-validation: evaluating estimator performance." scikit-learn User Guide. https://scikit-learn.org/stable/modules/cross_validation.html

[2] Google Developers. "Datasets: Dividing the original dataset." Machine Learning Crash Course. https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets

[3] Stone, M. (1974). "Cross-Validatory Choice and Assessment of Statistical Predictions." *Journal of the Royal Statistical Society: Series B (Methodological)*, 36(2), 111-133. https://doi.org/10.1111/j.2517-6161.1974.tb00994.x

[4] Kohavi, R. (1995). "A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection." *Proceedings of the 14th International Joint Conference on Artificial Intelligence*, 1137-1143. https://doi.org/10.5555/1643031.1643047

[5] Cawley, G. C., & Talbot, N. L. C. (2010). "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation." *Journal of Machine Learning Research*, 11, 2079-2107. https://www.jmlr.org/papers/v11/cawley10a.html

[6] Varma, S., & Simon, R. (2006). "Bias in error estimation when using cross-validation for model selection." *BMC Bioinformatics*, 7, 91. https://doi.org/10.1186/1471-2105-7-91

[7] IBM. "機械学習におけるモデル選択." IBM Think. https://www.ibm.com/jp-ja/think/topics/model-selection

[8] Google Developers. "データセット: 元のデータセットの分割." Machine Learning Crash Course. https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets?hl=ja

[9] CiNii Research. "Cross-Validatory Choice and Assessment of Statistical Predictions." https://cir.nii.ac.jp/crid/1363388844158606208

## 更新ログ

- 2026-04-30: 初版作成。train/validation/test の役割、testを改善に使ってはいけない理由、validationの消耗、CV/nested CV、Kaggle Public/Private Leaderboardとの対応を整理。
