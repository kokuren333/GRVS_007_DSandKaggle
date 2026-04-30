---
title: "GBDTモデル比較"
description: "LightGBM、XGBoost、CatBoostを速度、精度、カテゴリ処理、欠損、パラメータ、実装負荷の観点から比較する。"
aliases:
  - "GBDTモデル比較"
  - "LightGBM XGBoost CatBoost 比較"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - topic/GBDT
  - topic/Kaggle
research_question: "LightGBM、XGBoost、CatBoostを、速度、精度、カテゴリ処理、欠損、パラメータ、実装負荷でどう比較すればよいか。"
source_policy: "GBDTの基礎論文、XGBoost/LightGBM/CatBoostの原論文、各ライブラリ公式ドキュメントを主根拠にし、日本語では実務解説と公式系ドキュメントを補助的に確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# GBDTモデル比較

## このノートの問い

LightGBM、XGBoost、CatBoostは、いずれも表形式データで強いGBDT系ライブラリだが、Kaggleや実務で「最初にどれを使うか」「カテゴリ変数や欠損をどう扱うか」「チューニング負荷をどこまで見るか」は違う。このノートでは、速度、精度、カテゴリ処理、欠損、パラメータ、実装負荷の観点から比較する。

## 先に要点

- 速度重視で大きめの表形式データを素早く回すなら、LightGBMが第一候補になりやすい。LightGBMはGOSSとEFBを使い、元論文では従来GBDTより大幅な高速化を示した[3]。
- 安定した汎用性、疎データ処理、パラメータや周辺エコシステムの成熟を重視するなら、XGBoostが堅い。XGBoostは疎性を意識した分割探索、weighted quantile sketch、キャッシュや圧縮などのシステム最適化を中核にする[2]。
- カテゴリ変数が多く、前処理を減らしたいなら、CatBoostが有力である。CatBoostはordered boostingとカテゴリ特徴量処理により、通常のtarget statisticsで起きるprediction shiftを抑える設計を持つ[4]。
- 精度は「どれが常に上」とは言えない。表形式データでは木ベースモデルが強い傾向はあるが、LightGBM/XGBoost/CatBoost間の勝敗はデータ規模、カテゴリ数、欠損、評価指標、CV設計、チューニング予算に依存する[9]。
- 欠損値は3者ともネイティブに扱えるが、挙動は同じではない。LightGBMは欠損処理がデフォルトで有効、XGBoostは`missing`で欠損値を指定でき、CatBoostは数値特徴量に`nan_mode`を持つ[5][7][8]。
- 実装負荷は、数値中心ならLightGBM/XGBoost、カテゴリ中心ならCatBoostが低くなりやすい。ただし本番運用では、学習時と推論時のカテゴリ符号化の一貫性、未出カテゴリ、モデル保存形式まで確認する必要がある[6]。

## 背景

GBDTは、前のモデルが残した誤差を次の弱学習器で順番に補正する勾配ブースティングの考え方を、決定木に適用した手法である。FriedmanのGradient Boosting Machineは、関数空間での勾配降下としてboostingを定式化し、回帰木を使うTreeBoostの基礎を与えた[1]。

Kaggleや実務の表形式データでは、数値、カテゴリ、欠損、外れ値、非線形相互作用が混在する。GBDT系モデルは特徴量スケーリングへの依存が小さく、非線形な分割を自動で学習し、比較的少ない前処理でも強いベースラインを作りやすい。NeurIPS 2022の表形式ベンチマークでも、中規模の典型的な表形式データでは木ベースモデルが深層学習モデルに対して強い結果を示した[9]。

## 基本概念

### GBDT

GBDTは、損失関数を下げる方向に小さな決定木を順番に足していく加法モデルである。一般には次のような形で予測関数を更新する。

$$
F_m(x) = F_{m-1}(x) + \eta h_m(x)
$$

ここで$h_m$は$m$本目の木、$\eta$はlearning rateである。木を深くしすぎる、木の本数を増やしすぎる、learning rateを大きくしすぎると過学習しやすい。

### LightGBM

LightGBMは、ヒストグラムベースの学習に加え、勾配が大きいサンプルを重視するGOSSと、同時に非ゼロになりにくい特徴量を束ねるEFBを特徴とする[3]。leaf-wiseに木を伸ばすため、同じ木数でも精度が出やすい一方、`num_leaves`や`min_data_in_leaf`を緩くしすぎると過学習しやすい。

### XGBoost

XGBoostは、正則化付き目的関数、疎性を意識した分割探索、近似分割、外部メモリ、並列化などを統合したスケーラブルなtree boosting systemである[2]。`tree_method="hist"`などの実装選択、`max_depth`、`min_child_weight`、`subsample`、`colsample_bytree`、`reg_lambda`などが実務上の主要パラメータになる。

### CatBoost

CatBoostはカテゴリ特徴量を主対象の一つにしたGBDTで、ordered target statisticsとordered boostingにより、ターゲットエンコーディング由来のリークやprediction shiftを抑える設計を持つ[4]。対称木を使うため推論が速く、デフォルトパラメータでも比較的強いことを売りにしている[8]。

## 主要論点

### 比較表

| 観点 | LightGBM | XGBoost | CatBoost |
|---|---|---|---|
| 速度 | 大規模・高次元で速いことが多い。GOSS/EFBとヒストグラム処理が強み[3]。 | 高速で安定。`hist`、近似分割、疎データ処理が成熟[2][7]。 | CPUではLightGBM/XGBoostより遅い場面もあるが、GPUやカテゴリ中心の設定では強い。推論は対称木で速い[4][8]。 |
| 精度 | 適切にチューニングすると非常に強い。leaf-wiseの表現力が高い。 | 汎用性が高く、タスクを選びにくい。正則化と探索空間が扱いやすい[2]。 | カテゴリが多いデータで強く、デフォルトでも良い結果を出しやすい[4][8]。 |
| カテゴリ処理 | `categorical_feature`で整数カテゴリを指定。Fisherの方法に基づくカテゴリ分割を使う[5]。 | 近年はネイティブカテゴリ対応があるが、`enable_categorical=True`、保存形式、符号化一貫性に注意[6]。 | `cat_features`で指定。事前one-hotを推奨せず、内部でone-hotやCtr系統の処理を使う[8]。 |
| 欠損 | 欠損処理はデフォルト有効。`use_missing`、`zero_as_missing`を確認する[5]。 | `missing`引数のデフォルトは`np.nan`。疎性を意識したアルゴリズムが中核[2][7]。 | 数値特徴量は`nan_mode`で`Min`/`Max`/`Forbidden`を指定できる。デフォルトは`Min`[8]。 |
| パラメータ | `num_leaves`、`min_data_in_leaf`、`feature_fraction`、`bagging_fraction`、`lambda_l1/l2`。leaf-wise過学習に注意。 | `max_depth`、`min_child_weight`、`eta`、`subsample`、`colsample_bytree`、`reg_lambda`。体系的に調整しやすい。 | `iterations`、`learning_rate`、`depth`、`l2_leaf_reg`、`one_hot_max_size`、`nan_mode`。デフォルト依存でも始めやすい。 |
| 実装負荷 | pandas categoryや整数コードの扱いに慣れれば軽い。カテゴリの負値は欠損扱いになる点に注意[5]。 | エコシステムは成熟。ただしネイティブカテゴリはバージョンと保存形式に注意[6]。 | カテゴリ指定だけで始めやすい。文字列カテゴリをそのまま扱える場面が多く、前処理負荷が低い[8]。 |

### 速度

LightGBMは、大きい行数・列数で試行回数を多く回したいときに有利になりやすい。元論文は、GOSSで小さい勾配のサンプルを一部落として分割利得を推定し、EFBで排他的な特徴量を束ねることで、精度を大きく落とさず学習を速くする狙いを示した[3]。

XGBoostも高速だが、強みは「速さだけ」ではなく、疎行列、外部メモリ、分散処理、正則化を含めた総合的な安定性にある[2]。大規模データでは`tree_method`、GPU利用、メモリ形式の影響が大きい[7]。

CatBoostはカテゴリ処理を内部で持つ分、単純な数値中心データでは学習が重く見えることがある。ただし、カテゴリの前処理を別途作る工数やリーク対策まで含めると、カテゴリ中心データでは総作業時間を短くできる。

### 精度

精度比較では、単発スコアではなく同じCV設計、同じ探索予算、同じ特徴量、同じ評価指標で見る必要がある。表形式データで木ベースモデルが強いという大枠は複数ベンチマークで支持されるが、LightGBM、XGBoost、CatBoostの相対順位は固定ではない[9]。

経験的な目安は次の通り。

- 数値特徴量中心でデータが大きい: LightGBMをまず試す。
- 疎データ、運用安定性、既存資産との相性を重視: XGBoostを試す。
- カテゴリ特徴量が多い、未加工カテゴリを多く持つ: CatBoostを試す。
- コンペでは、3者を個別にチューニングし、最終的にアンサンブルする価値がある。

### カテゴリ変数

LightGBMはカテゴリ特徴量を整数コードとして受け取り、カテゴリ分割を扱える。ただし、カテゴリ値は非負整数で、負値は欠損として扱われる。大きすぎる整数コードはメモリ効率や分割に悪影響が出るため、連続した整数コードにするのが望ましい[5]。

XGBoostはバージョン1.5以降でカテゴリ特徴量対応を導入し、最新ドキュメントでは`enable_categorical=True`や`max_cat_to_onehot`などが説明されている。特にPython以外のインターフェースや古いバージョンでは、学習時と推論時のカテゴリ符号化をユーザー側で一貫させる必要がある[6]。

CatBoostは、事前にone-hot encodingをしないことを公式に勧めている。小さいカテゴリは内部one-hot、大きいカテゴリはCtr系の統計特徴量として扱うため、カテゴリ列を`cat_features`として渡すほうが自然である[8]。

### 欠損値

LightGBMは欠損値処理がデフォルトで有効で、通常は`np.nan`を欠損として扱う。`zero_as_missing=true`にするとゼロや疎行列の未記録値も欠損扱いになるため、ゼロが意味を持つデータでは注意する[5]。

XGBoostはDMatrixやsklearn APIに`missing`を持ち、デフォルトでは`np.nan`を欠損として扱う[7]。元論文でも疎性を意識したアルゴリズムが重要な構成要素として説明されている[2]。

CatBoostは数値特徴量の欠損を`nan_mode`で制御する。`Min`や`Max`では、欠損値を他の値より小さい、または大きい側に置いたうえで、欠損を分離する分割が検討される。カテゴリ特徴量の欠損については、数値特徴量とは異なり特別な欠損処理をするわけではない[8]。

### パラメータ調整の考え方

3者に共通する軸は、`learning_rate`を下げて`n_estimators`/`iterations`を増やす、木の複雑さを抑える、行・列サンプリングや正則化を使う、early stoppingを使う、という流れである。

LightGBMでは`num_leaves`と`min_data_in_leaf`が特に重要である。leaf-wise成長は強いが、葉数を増やしすぎると細かい訓練データの癖を拾いやすい。

XGBoostでは`max_depth`、`min_child_weight`、`subsample`、`colsample_bytree`、`reg_alpha`、`reg_lambda`が主要な過学習制御になる。既存記事、Notebook、Optuna例が多く、調整ノウハウを流用しやすい。

CatBoostでは`depth`、`l2_leaf_reg`、`iterations`、`learning_rate`が基本で、カテゴリ周りでは`one_hot_max_size`やCtr関連パラメータが効く。最初から細かくいじるより、まず公式デフォルトとearly stoppingで基準を作るほうがよい。

### 実装負荷

実装負荷は「コード量」だけでなく、CV中のリーク防止、推論時の前処理再現、未出カテゴリ、モデル保存形式、チーム内の保守性まで含めて見るべきである。

LightGBMは高速で試行しやすいが、カテゴリコードの作り方を誤るとカテゴリ処理の利点を失う。XGBoostは運用資産が豊富だが、ネイティブカテゴリ利用時はバージョン差に注意する。CatBoostはカテゴリ前処理が軽いが、独自のカテゴリ処理を外で重ねると利点を壊しやすい。

## 信頼できるソースの読み方

このテーマでは、次の優先順位で読むのがよい。

1. 原論文: アルゴリズムの狙い、何を改善したのか、どの実験条件で主張しているのかを確認する[1][2][3][4]。
2. 公式ドキュメント: 現在のAPI、デフォルト値、制約、バージョン差を確認する[5][6][7][8]。
3. ベンチマーク論文: 「表形式データで木が強い」という大枠を確認する。ただし個別ライブラリの勝敗をそのまま一般化しない[9]。
4. 日本語実務記事: 実装時のつまずき、Kaggle文脈での使い分け、直感的な説明を補う。ただし、バージョン依存の挙動は公式ドキュメントで再確認する[10]。

特に、カテゴリ処理と欠損処理はライブラリのバージョンで変わりやすい。2026-04-30時点でノート化するなら、XGBoostのカテゴリ対応、LightGBMのカテゴリ値制約、CatBoostの`nan_mode`とカテゴリ処理は、公式ドキュメントを主根拠にする。

## 日本語ソースで確認した点

日本語では、CatBoostのOrdered Target Statisticsや対称木を数式付きで解説するK_DMの記事、LightGBMを「初手」として使う実務感を説明するupura氏の記事、ArcGIS ProのCatBoost解説を確認した[10]。

日本語ソースで補強できた点は、次の3つである。

- Kaggle実務では、LightGBMは欠損値やカテゴリ指定を扱えるため、初期ベースラインとして使われやすい[10]。
- CatBoostはカテゴリ変数を外部でone-hot化せず、内部処理に任せる設計として理解されている[10]。
- Ordered Target Statisticsは、通常のtarget encodingで起きるリークを避けるために、順序上で過去に現れたサンプルだけを使うという説明で理解しやすい[10]。

ただし、日本語記事は実装時点のバージョンに依存することがある。最終的なAPIやデフォルト挙動は、LightGBM、XGBoost、CatBoostの公式ドキュメントで確認する。

## 限界と未解決問題

- この比較は一般論であり、個別データセットの勝敗を保証しない。必ず同じCV設計で比較する。
- GPU利用時の速度差は、GPU種類、データ形状、ライブラリバージョン、カテゴリ処理の有無で変わる。
- ネイティブカテゴリ処理は便利だが、未出カテゴリや学習・推論間の符号化ずれは本番障害になりやすい。
- Kaggleの公開LBに最適化した特徴量処理は、実務の将来データ予測ではリークになる場合がある。
- CatBoostの内部カテゴリ処理は強力だが、どのカテゴリ統計がどのように効いたかを説明するには追加のモデル解釈が必要になる。

## 次に学ぶべき概念

- 勾配ブースティング
- ヒストグラムベース分割
- leaf-wise growthとlevel-wise growth
- early stopping
- learning rateと木数のトレードオフ
- カテゴリ変数エンコーディング
- target encodingとprediction shift
- 欠損値処理
- cross validation設計
- Optunaによるハイパーパラメータ探索
- feature importanceとSHAP
- モデル保存形式と推論パイプライン

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[CatBoostの基礎]]
- [[LightGBMの基礎]]
- [[Optunaでの探索設計]]
- [[XGBoostの基礎]]
- [[baselineの作り方]]

今後の作成候補:

- モデル・チューニングサブMOC
- GBDTモデル比較の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「モデル・チューニング」にこのノートを配置済み。
- 保存先: `50_モデル・チューニング/GBDTモデル比較.md`
- 将来、同カテゴリのノートが増えた場合は モデル・チューニングサブMOC を作る。

## 参考文献

[1] Friedman, J. H. (2001). "Greedy Function Approximation: A Gradient Boosting Machine." *The Annals of Statistics*, 29(5), 1189-1232. https://doi.org/10.1214/aos/1013203451

[2] Chen, T., & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System." *KDD '16*. https://doi.org/10.1145/2939672.2939785

[3] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." *NeurIPS 2017*. https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree

[4] Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). "CatBoost: unbiased boosting with categorical features." *NeurIPS 2018*. https://papers.neurips.cc/paper/7898-catboost-unbiased-boosting-with-categorical-features

[5] LightGBM developers. "Advanced Topics: Missing Value Handle / Categorical Feature Support." LightGBM documentation. https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html

[6] XGBoost developers. "Categorical Data." XGBoost documentation. https://xgboost.readthedocs.io/en/latest/tutorials/categorical.html

[7] XGBoost developers. "Python API Reference" and "Tree Methods." XGBoost documentation. https://xgboost.readthedocs.io/en/stable/python/python_api.html / https://xgboost.readthedocs.io/en/stable/treemethod.html

[8] CatBoost. "Categorical features", "Missing values processing", and "Common parameters." CatBoost documentation. https://catboost.ai/docs/en/features/categorical-features.html / https://catboost.ai/docs/en/concepts/algorithm-missing-values-processing.html / https://catboost.ai/docs/en/references/training-parameters/common.html

[9] Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). "Why do tree-based models still outperform deep learning on typical tabular data?" *NeurIPS 2022 Datasets and Benchmarks Track*. https://proceedings.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html

[10] 日本語補助ソース: K_DM. "CatBoost | カテゴリ変数に強い勾配ブースティング." https://k-dm.work/basic/ensemble/catboost/ ; upura. "「初手LightGBM」をする7つの理由." https://upura.hatenablog.com/entry/2019/10/29/184617 ; Esri Japan/ArcGIS Pro. "CatBoost アルゴリズムの仕組み." https://pro.arcgis.com/ja/pro-app/3.3/tool-reference/geoai/how-catboost-works.htm

## 更新ログ

- 2026-04-30: 初版作成。LightGBM、XGBoost、CatBoostを速度、精度、カテゴリ処理、欠損、パラメータ、実装負荷の観点で比較し、既存ノートへの確認済み内部リンクとMOC更新候補を追加した。
