---
title: "CatBoostの基礎"
description: "カテゴリ変数に強いCatBoostについて、ordered boosting、カテゴリ処理、Kaggleでの使い所を整理する。"
aliases:
  - "CatBoostの基礎"
tags:
  - vault/データサイエンスとkaggle
  - 種別/リサーチノート
  - 分野/Kaggle
  - 分野/機械学習
research_question: "カテゴリ変数に強いCatBoostのordered boosting、カテゴリ処理、Kaggleでの使い所をどう理解すればよいか。"
source_policy: "CatBoostの原論文、CatBoost公式ドキュメント、実装上の公式チュートリアルを主根拠にし、Kaggleでの使い所は競技実務記事と日本語解説で補助確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# CatBoostの基礎

## このノートの問い

カテゴリ変数を多く含むテーブルデータで、なぜCatBoostが強い選択肢になるのか。特に、ordered boosting、ordered target statisticsを中心にしたカテゴリ処理、Kaggleでの実践的な使い所を整理する。

## 先に要点

- CatBoostは、勾配ブースティング木の一種だが、カテゴリ変数を単にone-hot化するのではなく、順序付きのターゲット統計量とordered boostingで、target leakageとprediction shiftを抑える設計を持つ[1]。
- 原論文は、CatBoostの重要な2要素を「ordered boosting」と「カテゴリ特徴量処理」と位置づけ、どちらも通常のブースティングで起きる予測分布のずれを減らすためのものだと説明している[1]。
- CatBoost公式ドキュメントは、カテゴリ特徴量を分割候補の選択前に数値特徴量へ変換し、その際にカテゴリ同士、またはカテゴリと数値特徴量の組み合わせ統計を使うと説明している[3]。
- 公式ドキュメントは、CatBoost利用時に外部前処理でone-hot encodingしないことを警告している。one-hotは低cardinalityの一部カテゴリでは内部的に使われるが、CatBoostのCtr計算対象からは外れる[4]。
- Kaggleでは、カテゴリ列が多い、IDに近い列がある、カテゴリ組み合わせが効きそう、前処理リークを避けたい、ベースラインを速く作りたい場面で試す価値が高い。ただし、CV設計が弱いとCatBoostでもprivate LBは再現できない[5][8]。
- 純粋な数値特徴量が中心で巨大データの場合や、GPU前提の高速探索ではLightGBM/XGBoostのほうが扱いやすい場面もある。CatBoostは「常に最強」ではなく、カテゴリ処理のリスクを内蔵機構で減らす選択肢として見る。

## 背景

Kaggleのテーブルコンペでは、商品カテゴリ、ユーザーID、店舗、地域、デバイス、広告枠、時刻由来のラベル、テキスト由来のクラスタなど、カテゴリ変数が頻繁に出てくる。単純なone-hot encodingは列数を増やしやすく、高cardinality列では疎で不安定になりやすい。一方、target encodingはカテゴリごとの目的変数平均を使えるため強力だが、同じ行の目的変数を特徴量計算に混ぜるとtarget leakageになりやすい[7]。

CatBoostはこの問題に対して、カテゴリ変数を「ネイティブに処理できるGBDT」として設計された。公式の参考論文ページでも、NeurIPS 2018論文はordered boostingとordered categorical features statisticsを説明するものとして位置づけられている[2]。

## 基本概念

**CatBoost**

CatBoostはYandex系の研究者らが開発した勾配ブースティングライブラリで、決定木を逐次的に足して損失を下げるGBDTの枠組みに属する。特徴は、カテゴリ特徴量処理、ordered boosting、対称木、比較的強いデフォルト設定である[1][2]。

**Target statistics / Ctr**

カテゴリ値をそのまま木に入れる代わりに、「そのカテゴリ値を持つ過去データで、目的変数がどのような分布だったか」を数値化する。CatBoost公式ドキュメントでは、カテゴリ特徴量の値や組み合わせを、Ctrと呼ばれる数値特徴量へ変換する処理が説明されている[3]。

分類の単純化したイメージは次の通り。

$$
\mathrm{ctr}(x_i=c) =
\frac{\mathrm{countInClass}(c) + \mathrm{prior}}
{\mathrm{totalCount}(c) + 1}
$$

ただしCatBoostでは、学習時の各行について「シャッフル後の順序で、その行より前に現れたデータ」だけを使う形で計算する。公式ドキュメントも、これらの値は各オブジェクトごとに、前のオブジェクトのデータを使って個別に計算されると説明している[3]。

**Ordered target statistics**

通常のtarget encodingでは、カテゴリ値ごとの目的変数平均を全学習データで計算すると、自分自身のラベルが自分の特徴量に入る。CatBoostはランダム順列を使い、ある行のカテゴリ統計を、その順列上で前にある行だけから計算する。これにより、target encodingの情報量を使いつつ、同じ行の目的変数を直接混ぜるリークを抑える[1][3]。

**Ordered boosting**

通常のboostingでは、ある反復で使う残差や勾配が、同じ学習データ全体から作られた過去モデルに依存する。CatBoost論文は、これがprediction shiftを起こすとし、ordered boostingを使って、各サンプルの残差計算にそのサンプル自身のラベル情報が過度に入り込まないようにする[1]。

**One-hotとの関係**

CatBoostはone-hotを完全に否定しているわけではない。公式ドキュメントでは、低cardinalityのカテゴリは条件に応じて内部的にone-hot化される。ただし、外部でone-hot前処理をすることは、学習速度と品質に影響するため避けるよう警告されている[4]。また、one-hot化された特徴量ではCtrは計算されない[4]。

## 主要論点

### 1. CatBoostが強いのは「カテゴリを渡せる」だけではない

CatBoostの実践上の便利さは、`cat_features`にカテゴリ列を指定して学習できることに見えやすい。しかし本質は、カテゴリ処理をtarget leakageに配慮した統計量計算として組み込み、さらにboosting過程のprediction shiftも抑えようとしている点にある[1][3]。

手元でone-hot、label encoding、target encodingを雑に試すと、CVにだけ効くリーク特徴量を作りやすい。CatBoostはその危険を完全に消すわけではないが、カテゴリ処理の危険な部分をライブラリ内部の設計でかなり肩代わりしてくれる。

### 2. Ordered target statisticsは「OOF target encodingに近い発想」だが同じではない

Kaggle実務では、target encodingをout-of-foldで作ることが多い。これは、valid foldの行に対して、そのfold以外のtrain foldからカテゴリ統計を作る発想である。CatBoostのordered target statisticsは、ランダム順列上の「過去」だけを使って各行を符号化するため、全データを捨てずにリークを抑える別の設計である[1][3]。

この違いは、特にデータが小さいときに重要になる。単純なholdout型target encodingは、統計量作成用データとモデル学習用データを分けるためデータ効率が落ちる。CatBoostのordered方式は、複数のランダム順列を利用しながら、学習データをより有効に使う方向の工夫である[1][3]。

### 3. Kaggleでは「カテゴリ列が効くか」を早く試すベースラインになる

CatBoost公式チュートリアルは、Pythonでの入門、分類問題、GPU利用、ランキング、ハイパーパラメータ探索などを含む教材を提供している[6]。また公式datasetsには、KaggleのAmazon Employee Access ChallengeやTitanic由来のデータセットも含まれており、Kaggle的なカテゴリ入りテーブルデータを試す入口がある[6]。

Kaggleでの典型的な使い方は次の通り。

| 状況 | CatBoostを試す理由 | 注意点 |
|---|---|---|
| カテゴリ列が多い | `cat_features`指定でカテゴリ処理を内蔵できる | 文字列列を不用意に数値ID化しない |
| 高cardinality列がある | one-hotの列爆発を避けやすい | ほぼ一意なIDはリーク源にもなる |
| target encodingを手書きしたくない | ordered statisticsでリークを抑えやすい | CV設計が不適切ならリークは残る |
| LightGBM/XGBoostとアンサンブルしたい | モデルの癖が違うため相補性が出やすい | OOF予測でブレンドする |
| まず強いベースラインがほしい | デフォルトが比較的強い | 早期停止と評価指標は明示する |

NVIDIAのKaggle Grandmasters向け記事でも、テーブルコンペでは高速な実験、CV、カテゴリ組み合わせを含む特徴量生成、XGBoost/LightGBM/CatBoostなどの多様なモデルの活用が実務上重要だとされている[8]。これは「CatBoost単体で勝つ」というより、検証設計と特徴量生成、アンサンブルの中でCatBoostを使うという実務感に近い。

### 4. チューニングはまず過学習検出とCVから見る

公式のparameter tuningでは、他のパラメータを調整する前に、validation metricを見て明らかな過学習・未学習がないか確認し、`iterations`を大きめにしてoverfitting detectorや`use_best_model`を使う流れが示されている[5]。学習率、木の深さ、L2正則化、bagging temperatureなどを触る前に、評価分割がprivate LBに近いかを確認するほうが重要である。

特にKaggleでは、ランダムKFoldで高く出るモデルが、時系列splitやGroupKFoldでは崩れることがある。CatBoostはカテゴリ処理のリークを減らせるが、ユーザー、商品、時刻、重複、生成ルールのリークまでは自動で防がない。ここは[[CV設計とprivate LB再現]]や[[過学習の見つけ方]]とセットで考える。

### 5. 使いどころと避けどころ

CatBoostを優先して試す場面は、カテゴリ列が多い、テーブルサイズが中小規模、特徴量エンジニアリングより先に強いベースラインが欲しい、target encodingのリークが怖い、LightGBM/XGBoostと違う予測をブレンドしたいときである。

一方で、全列が数値でカテゴリ処理の利点が薄い場合、非常に大規模で学習速度が最優先の場合、既にLightGBM向けの特徴量生成・binning・GPUパイプラインが整っている場合は、CatBoostだけに寄せる必要はない。CatBoostの強みは「カテゴリを安全寄りに使う設計」であって、すべてのテーブル問題で最速・最高精度を保証するものではない。

## 信頼できるソースの読み方

CatBoostの仕組みは、まず原論文と公式ドキュメントを読むのがよい。原論文はordered boostingとカテゴリ処理がなぜ必要なのか、つまりprediction shiftとtarget leakageの問題設定を説明している[1]。公式ドキュメントは、実際のカテゴリ変換、one-hotの扱い、パラメータ調整、チュートリアル、公式データセットの入口を確認するために使う[3][4][5][6]。

target encoding一般の効き方や高cardinality特徴量の扱いは、CatBoost論文だけでなく、target encodingの比較研究も見るとよい。Pargentらは、高cardinality特徴量を含む複数データセット・複数モデルで、正則化target encodingが多くの条件で有効だったことを検証している[7]。ただし、これはCatBoostそのものの優劣を保証する資料ではなく、「カテゴリ統計量が予測に効きうる」という補助根拠として読む。

Kaggleでの実務的な使い方は、公式論文だけでは不足する。NVIDIAの記事のようなGrandmaster実務記事は、CV、特徴量組み合わせ、アンサンブル、GPU高速実験の文脈を確認する補助資料として読む[8]。ただし、特定コンペの勝ち筋はデータ分割と評価指標に依存するため、一般法則として読みすぎない。

## 日本語ソースで確認した点

日本語では、CatBoostのordered target statistics、ordered boosting、対称木を解説した記事を確認した。k-dm.workのCatBoost解説は、原論文と公式ドキュメントを参照しつつ、ordered target statisticsを日本語で直感的に説明しているため、初学者向けの補助資料として有用だった[9]。同サイトのOrdered Target Statistics解説も、ランダム順または時間順に並べ、以前に出現したデータのみでターゲット平均を計算するという要点確認に使える[10]。

ただし、主要主張の根拠は英語の原論文と公式ドキュメントに置いた。日本語ブログは、用語の理解、数式の読み下し、Kaggle実装時のイメージを補う資料として扱うのが安全である。

## 限界と未解決問題

- CatBoostのカテゴリ処理はtarget leakageを減らすが、コンペ固有のリーク、重複、時系列の未来情報、グループ漏れまでは自動で防がない。
- `cat_features`に渡すべき列を誤ると、数値として扱うべき連続量をカテゴリ扱いしたり、カテゴリとして扱うべきIDを連続数値として扱ったりする。
- 高cardinality列が常に有用とは限らない。ほぼ一意なIDは、汎化しない記憶特徴量になることがある。
- CatBoostはデフォルトが強いが、最終スコアではCV設計、foldごとの安定性、seed差、アンサンブル相性、評価指標への最適化が効く。
- ordered boostingやCtrの詳細実装はパラメータ、CPU/GPU、目的関数、ランキング設定で変わる。公式ドキュメントで現在の仕様を確認する必要がある。

## 次に学ぶべき概念

- gradient boosting decision tree
- target encoding / mean encoding
- ordered target statistics
- out-of-fold encoding
- target leakage
- prediction shift
- high-cardinality categorical features
- CatBoostのCtr
- LightGBMのcategorical feature処理
- XGBoostとの比較
- GroupKFoldとTimeSeriesSplit
- KaggleでのOOF predictionとstacking
- SHAP / feature importance

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[GBDTモデル比較]]
- [[LightGBMの基礎]]
- [[Optunaでの探索設計]]
- [[XGBoostの基礎]]
- [[baselineの作り方]]

今後の作成候補:

- モデル・チューニングサブMOC
- CatBoostの基礎の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「モデル・チューニング」にこのノートを配置済み。
- 保存先: `50_モデル・チューニング/CatBoostの基礎.md`
- 将来、同カテゴリのノートが増えた場合は モデル・チューニングサブMOC を作る。

## 参考文献

[1] Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). "CatBoost: unbiased boosting with categorical features." *Advances in Neural Information Processing Systems 31*. https://papers.neurips.cc/paper/7898-catboost-unbiased-boosting-with-categorical-features

[2] CatBoost. "Reference papers." CatBoost Documentation. https://catboost.ai/docs/en/concepts/educational-materials-papers.html

[3] CatBoost. "Transforming categorical features to numerical features." CatBoost Documentation. https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic

[4] CatBoost. "Categorical features." CatBoost Documentation. https://catboost.ai/docs/en/features/categorical-features

[5] CatBoost. "Parameter tuning." CatBoost Documentation. https://catboost.ai/docs/en/concepts/parameter-tuning

[6] CatBoost. "Tutorials" and "datasets." CatBoost Documentation. https://catboost.ai/docs/en/concepts/tutorials.html / https://catboost.ai/docs/en/concepts/python-reference_datasets

[7] Pargent, F., Pfisterer, F., Thomas, J., & Bischl, B. (2022). "Regularized target encoding outperforms traditional methods in supervised machine learning with high cardinality features." *Computational Statistics*, 37, 2671-2692. https://doi.org/10.1007/s00180-022-01207-6

[8] Onodera, K., Viel, T., Titericz, G., & Deotte, C. (2025). "The Kaggle Grandmasters Playbook: 7 Battle-Tested Modeling Techniques for Tabular Data." NVIDIA Technical Blog. https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data

[9] k-dm.work. "CatBoost｜カテゴリ変数に強い勾配ブースティング." https://k-dm.work/basic/ensemble/catboost/

[10] k-dm.work. "Ordered Target Statistics（CatBoost Encoding）." https://k-dm.work/prep/categorical/orderedtargetstatistics/

## 更新ログ

- 2026-04-30: 初版作成。CatBoostのordered boosting、カテゴリ処理、Kaggleでの使い所を整理し、既存ノートへの確認済みリンクとMOC更新候補を追加。
