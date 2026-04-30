---
title: "ensembleの基本"
description: "複数モデルの平均、重み付き平均、rank averaging、blendingで汎化性能を上げる考え方を整理する。"
aliases:
  - "ensembleの基本"
  - "アンサンブルの基本"
  - "モデル平均の基本"
tags:
  - vault/データサイエンスとkaggle
  - 種別/リサーチノート
  - 分野/機械学習
  - 分野/Kaggle
research_question: "複数モデルの平均、重み付き平均、rank averaging、blendingで汎化性能を上げる考え方をどう整理すればよいか。"
source_policy: "古典論文、レビュー、scikit-learn公式ドキュメントを一次・準一次資料として優先し、Kaggle文脈のrank averagingやblendingは実務資料・日本語解説で補った。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# ensembleの基本

## このノートの問い

複数モデルの予測を平均、重み付き平均、rank averaging、blendingで組み合わせると、なぜ単体モデルより汎化性能が上がることがあるのか。特にKaggleのような予測コンペで、CV、public/private leaderboard、評価指標、calibrationとの関係をどう見ればよいかを整理する。

## 先に要点

- ensembleは、複数の予測器を組み合わせて最終予測を作る方法であり、古典的には投票、平均、bagging、boosting、stackingなどを含む広い概念である[1]。
- 平均が効く主な理由は、モデルごとの誤差が完全には同じ方向に出ないとき、分散や偶然の外れを打ち消せるからである。ただし、同じ癖を持つモデルばかりでは改善しにくい[1][2]。
- 回帰や確率出力では、単純平均は \(\hat{y}=\frac{1}{M}\sum_{m=1}^{M}\hat{y}_m\)、重み付き平均は \(\hat{y}=\sum_{m=1}^{M}w_m\hat{y}_m\) と書ける。重みは非負かつ \(\sum_m w_m=1\) とすることが多い。
- scikit-learnのVotingRegressorは、複数の回帰器を全データにfitし、個別予測を平均して最終予測を作る公式実装であり、`weights`で重み付き平均も指定できる[5]。
- rank averagingは予測値そのものではなく順位に変換してから平均する実務的手法で、AUCや検索系指標など「順序」が重要な評価で使われやすい。一方、log lossやRMSEのように予測値の絶対スケールが重要な指標では、情報を捨てる危険がある[8]。
- blendingは、ベースモデルの予測を入力にしてメタモデルを学習する考え方で、学術的にはstacked generalization / stackingに近い。Wolpertのstackingは、out-of-sample予測を使ってベースモデルのバイアスを推定・補正する枠組みとして提案された[3]。
- blendingやstackingは強力だが、メタモデルの学習データにリークがあると簡単に過大評価される。OOF予測、holdout、CV設計を厳密に分ける必要がある[3][6]。
- Kaggleでは「CVで良いensemble」ではなく、「private testの生成過程に近いCVで良いensemble」を目指す。public LBに合わせた重み探索は、public subsetへの過学習になりうる。

## 背景

機械学習では、ひとつのモデルだけを磨くより、異なる仮説を持つ複数モデルを組み合わせた方が安定することがある。たとえば、線形モデル、GBDT、ニューラルネット、異なる特徴量セット、異なるseed、異なるfoldで学習したモデルは、それぞれ違う誤差パターンを持つ可能性がある。誤差が完全に相関していなければ、平均によって一部のノイズを相殺できる。

Dietterichは、ensembleが単体分類器より良くなる理由を、統計的理由、計算的理由、表現上の理由として整理した[1]。Kaggleでよく使う平均・重み付き平均・rank averagingは、このうち特に「個々のモデルの不安定さや外れをならす」側面が強い。baggingも同じ発想を持ち、Breimanのbagging predictorsは、bootstrap標本で作った複数予測器を集約することで不安定な手法の精度を改善する方法として示された[2]。

一方、Kaggleの実務では、学術論文でいうensemble全体よりも狭く、「提出CSVを平均する」「OOF予測を使ってメタモデルを作る」「public LBを見ながら重みを調整する」といった運用上の技法として語られることが多い。このノートでは、主に提出予測やOOF予測をどう混ぜるかに焦点を置く。

## 基本概念

### 単純平均

単純平均は、各モデルを同じ重みで扱う。回帰値、確率、スコアなど、同じ意味・同じスケールの出力を持つ場合に使いやすい。

$$
\hat{y}_{ens}(x)=\frac{1}{M}\sum_{m=1}^{M}\hat{y}_m(x)
$$

分類で確率を平均する場合はsoft votingに近い。scikit-learnのVotingClassifierは、hard votingでは予測ラベルの多数決、soft votingでは予測確率の和に基づいてクラスを選ぶ。公式ドキュメントでは、soft votingは確率がよくcalibrateされた分類器のensembleで推奨されると説明されている[4]。このため、確率平均を使うときは[[calibrationの基礎]]と一緒に考える必要がある。

### 重み付き平均

重み付き平均は、信頼できるモデルに大きい重みを置く。

$$
\hat{y}_{ens}(x)=\sum_{m=1}^{M}w_m\hat{y}_m(x), \quad \sum_{m=1}^{M}w_m=1
$$

重みはCVスコア、OOF予測での最適化、手元の誤差分析、モデル多様性を見て決める。単にCV上位モデルに大きい重みを置くだけでは、似たモデルを重複して数えることがある。Caruanaらのensemble selectionは、モデルライブラリから検証指標を改善するモデルを前進選択で追加する方法を示し、accuracy、cross entropy、mean precision、ROC Areaなど複数指標に最適化できることを示した[7]。

### rank averaging

rank averagingは、各モデルの予測値を順位に変換し、その順位を平均する。たとえば、予測確率が \([0.01, 0.02, 0.90]\) のモデルと \([0.40, 0.41, 0.42]\) のモデルはスケールが大きく違うが、順位だけを見ると同じ順序を表している。AUCのように順位が重要な指標では、スケール差や過信・過小信を弱められる場合がある[8]。

ただし、rank averagingは値の間隔を捨てる。log loss、Brier score、RMSEのように「どれくらい強く予測したか」が重要な指標では、確率や回帰値の意味を壊す可能性がある。使う前に[[評価指標の選び方]]と整合しているかを見る。

### blending / stacking

blendingは、ベースモデルの予測を特徴量として、別のモデルで最終予測を作る方法である。Kaggleでは、holdout上のベースモデル予測でメタモデルを学習する簡易stackingをblendingと呼ぶことが多い。＠ITのKaggle解説でも、平均や投票が算術的な集約であるのに対し、blendingは統計・機械学習モデルで集約する方法として説明されている[9]。

学術的には、Wolpertのstacked generalizationが重要である。stackingは、ベースモデルを一部データで学習し、別データへの予測を作り、その予測を第2段階の入力にすることで、ベースモデルのバイアスを推定・補正する考え方として導入された[3]。scikit-learnのStackingRegressorも、最終推定器をcross-validated predictionsで学習する仕様を持つ[6]。

## 主要論点

### 1. ensembleの利益は「多様性」と「単体性能」の両方に依存する

弱いモデルを大量に混ぜれば必ず良くなるわけではない。単体性能が低すぎるモデルや、CV設計に合っていないモデルを混ぜると、平均が悪い方向へ引っ張られる。逆に、単体スコアが少し劣るモデルでも、上位モデルと誤差相関が低ければensembleに貢献することがある。Dietterichの整理でも、ensembleは複数仮説を組み合わせることで単体モデルの制約を補うものとして扱われる[1]。

Kaggleでは、モデル名だけで多様性を判断しない。たとえばLightGBMとXGBoostは別実装だが、同じ特徴量・同じfold・同じ目的関数なら似た誤差を持つことがある。異なる特徴量、異なる前処理、異なる損失、異なるseed、異なるfold、異なるモデル族を組み合わせて、OOF予測の相関やfold別の勝ち負けを見る。

### 2. 平均は「提出後にできる改善」だが、検証設計を置き換えない

提出CSVの平均は、学習をやり直さずに試せる便利な方法である。MLWaveのKaggle Ensembling Guideも、提出ファイルを平均する方法を最も基本的で便利なensembleとして紹介している[8]。ただし、提出ファイルだけを見て混ぜると、学習データ上でのOOF挙動やfold別の破綻を確認できない。

本番に近い判断には、各モデルのOOF予測を保存し、同じCV splitで単体スコア、平均スコア、重み付き平均、rank averaging、blendingを比較するのがよい。ここでの基礎は[[cross validationの基礎]]と[[CV設計とprivate LB再現]]にある。

### 3. 重み探索は小さなメタ学習であり、過学習する

2、3個の重みなら手動調整でも過学習しにくいが、モデル数が増えると重み探索自体が検証データに適合する。特にpublic LBを見ながら重みを変えると、public subsetへの過学習になり、privateで落ちることがある。

安全な手順は、OOFで重みを決め、public LBは最後の sanity check に近い扱いにすること。複数seedや複数foldで重みが安定するかを見る。重みが特定foldだけで効く場合、その重みはデータ分割の偶然を拾っている可能性がある。

### 4. rank averagingは「順位指標向けの正規化」として使う

rank averagingは、モデルごとのスコア分布が大きく違うときに、順位情報だけを揃える方法である。MLWaveのガイドは、calibrationが揃っていない予測や、予測値が狭い範囲に固まるモデルを平均すると影響が小さくなりすぎる問題への対処としてrank averagingを説明している[8]。

ただし、rank averagingは万能ではない。分類確率の絶対値が意味を持つlog lossでは、順位だけにすると確率の校正情報を失う。回帰でも、順位は合っているが値幅が重要な指標では不利になる。AUC、Spearman相関、ランキング提出、検索系指標では候補になるが、確率評価や金額予測では慎重に扱う。

### 5. blendingは強力だが、リークしやすい

blendingでは、メタモデルに入力するベースモデル予測が「その行の目的変数を見ずに作られた予測」でなければならない。train全体でfitしたベースモデルがtrain自身に出した予測をメタモデルに渡すと、メタモデルはベースモデルの過学習を学んでしまう。

正しいstackingでは、各foldでベースモデルを学習し、そのfoldのvalidationに対するOOF予測を集める。scikit-learnのStackingRegressorは、最終推定器をcross-validated predictionsで学習する仕様を明記している[6]。Kaggleで自作する場合も、OOF train行列とtest予測行列を明確に分ける。

## 信頼できるソースの読み方

このテーマでは、概念の由来と実装上の安全策を分けて読むのがよい。

- 理論・由来: Dietterichのレビュー、Breimanのbagging、Wolpertのstackingを優先する。ensembleがなぜ効くか、どのような前提で集約するかを確認できる[1][2][3]。
- 実装仕様: scikit-learn公式ドキュメントを優先する。VotingClassifier、VotingRegressor、StackingRegressorのように、平均・重み・OOF予測の扱いが実装仕様として確認できる[4][5][6]。
- Kaggle実務: MLWaveのKaggle Ensembling GuideやKaggle解説記事は、rank averaging、提出CSV平均、blendingの実務語彙を確認する資料として使う。ただし、査読論文ではないため、主張の強さは実務知見として扱う[8][9]。
- 日本語資料: 日本語の書籍・解説は、用語の訳語やKaggle文脈の説明を確認する補助資料として使う。理論的な根拠は原論文・公式資料に戻る。

## 日本語ソースで確認した点

CiNii ResearchでBreimanの"Bagging predictors"の書誌、DOI、掲載誌情報を確認した[2]。日本語UIの書誌情報であり、中身の理解は原論文と関連レビューで補うのが安全である。

日本語のKaggle解説として、＠ITの「Kaggleで学ぶ、モデルのブレンディングとスタッキング」を確認した。ここでは、平均・投票とblendingの違い、Kaggle文脈でのblendingとstackingの近さが説明されている[9]。

また、O'Reilly Japanの『scikit-learn、Keras、TensorFlowによる実践機械学習 第3版』の章情報で、アンサンブル学習とランダムフォレストが日本語教材として扱われていることを確認した[10]。ただし本文の詳細確認には購読が必要なため、このノートでは主張の根拠としては古典論文とscikit-learn公式ドキュメントを優先した。

## 限界と未解決問題

- ensembleの改善幅は、CV split、評価指標、モデル多様性、データ量に強く依存する。一般に「平均すれば必ず上がる」とは言えない。
- rank averagingはKaggle実務では有名だが、手法名の使われ方が資料によって揺れる。予測値を順位化して平均する意味で使うのか、モデル性能順位から重みを作る意味で使うのかを区別する必要がある。
- blendingとstackingの用語も厳密には統一されていない。Kaggleではholdoutベースの簡易stackingをblendingと呼ぶことが多いが、文献ではstacked generalizationとして広く扱われる。
- public LBを使った重み調整は、検証データの一部を見ているのに近い。private LB再現の観点では、手元CVを信頼できるように設計する方が重要である。
- 確率出力を平均する場合、単体モデルのcalibrationが悪いと、平均後の確率も意思決定に使いにくくなる。順位指標では問題が見えにくい。

## 次に学ぶべき概念

- out-of-fold prediction
- stacking
- blending
- model diversity
- prediction correlation
- ensemble selection
- soft voting / hard voting
- probability calibration
- leaderboard overfitting
- private LB再現

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[CatBoostの基礎]]
- [[GBDTモデル比較]]
- [[LightGBMの基礎]]
- [[Optunaでの探索設計]]
- [[XGBoostの基礎]]

今後の作成候補:

- モデル・チューニングサブMOC
- ensembleの基本の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「モデル・チューニング」にこのノートを配置済み。
- 保存先: `50_モデル・チューニング/ensembleの基本.md`
- 将来、同カテゴリのノートが増えた場合は モデル・チューニングサブMOC を作る。

## 参考文献

[1] Thomas G. Dietterich. "Ensemble Methods in Machine Learning." Multiple Classifier Systems, LNCS 1857, 2000. DOI: https://doi.org/10.1007/3-540-45014-9_1

[2] Leo Breiman. "Bagging Predictors." Machine Learning 24, 123-140, 1996. DOI: https://doi.org/10.1007/BF00058655 / CiNii: https://cir.nii.ac.jp/crid/1360011142940835200

[3] David H. Wolpert. "Stacked Generalization." Neural Networks 5(2), 241-259, 1992. DOI: https://doi.org/10.1016/S0893-6080(05)80023-1

[4] scikit-learn developers. "VotingClassifier." scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingClassifier.html

[5] scikit-learn developers. "VotingRegressor." scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingRegressor.html

[6] scikit-learn developers. "StackingRegressor." scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingRegressor.html

[7] Rich Caruana, Alexandru Niculescu-Mizil, Geoff Crew, Alex Ksikes. "Ensemble Selection from Libraries of Models." ICML 2004. DOI: https://doi.org/10.1145/1015330.1015432

[8] Hendrik Jacob van Veen, Le Nguyen The Dat, Armando Segnini. "Kaggle Ensembling Guide." MLWave, 2015. Archived/reposted access: https://www.cnblogs.com/medsci/articles/9160663.html

[9] ＠IT. "Kaggleで学ぶ、モデルのブレンディングとスタッキング：僕たちのKaggle挑戦記." 2021. https://atmarkit.itmedia.co.jp/ait/articles/2112/02/news016.html

[10] Aurélien Géron 著, 下田倫大・牧允皓 監訳, 長尾高弘 訳. 『scikit-learn、Keras、TensorFlowによる実践機械学習 第3版』O'Reilly Japan, 2024. https://www.oreilly.co.jp/books/9784814400935/

## 更新ログ

- 2026-04-30: 初版作成。平均、重み付き平均、rank averaging、blending/stackingの基本とKaggleでの注意点を整理。
