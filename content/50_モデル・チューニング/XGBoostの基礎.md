---
title: "XGBoostの基礎"
description: "GBDTの代表実装としてのXGBoostについて、目的関数、正則化、欠損値処理、木の構築方法、主要パラメータを整理する。"
aliases:
  - "XGBoost"
  - "Extreme Gradient Boosting"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - topic/機械学習
  - topic/GBDT
research_question: "GBDTの代表実装としてXGBoostの特徴、正則化、欠損処理、主要パラメータをどう理解すればよいか。"
source_policy: "XGBoost原論文、XGBoost公式ドキュメント、FriedmanのGradient Boosting論文を一次・準一次資料として優先し、日本語ではAWSとIBMの公式日本語ドキュメントをサービス固有の補助資料として確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# XGBoostの基礎

## このノートの問い

GBDT（Gradient Boosted Decision Trees）の代表的な実装であるXGBoostについて、何が通常の勾配ブースティング木と違うのか、正則化はどこに入るのか、欠損値をどう扱うのか、実務で最初に見るべきパラメータは何かを整理する。

## 先に要点

- XGBoostは、勾配ブースティングの枠組みでCART系の木を逐次的に足していく、効率化された分散実装である。原論文は、スパース対応、近似分割、重み付き分位点スケッチ、キャッシュ・圧縮・分散処理の工夫を主要貢献としている[1]。
- 通常の「残差に木を当てる」という直感に加えて、XGBoostは損失関数の2階テイラー展開を使い、各候補分割の利得を勾配 \(g_i\) とヘッセ行列対角成分 \(h_i\) の集計で評価する[2]。
- 正則化は目的関数に明示的に入る。典型的には、葉の数へのペナルティ \(\gamma T\) と葉重みへのL2ペナルティ \(\frac{1}{2}\lambda\sum_j w_j^2\) が木の複雑さを抑える[1][2]。
- 欠損値・スパース値については、各分割で「欠損を左に流すか右に流すか」を学習データ上の利得で選ぶ、sparsity-awareな設計がXGBoostの特徴である[1]。Python APIでは、欠損値として扱う値は `missing` で指定でき、既定は `numpy.nan` である[4]。
- 実務では `n_estimators` / `num_boost_round`、`learning_rate`、`max_depth`、`min_child_weight`、`subsample`、`colsample_bytree`、`reg_lambda`、`reg_alpha`、`gamma`、`objective`、`eval_metric`、`tree_method`、`early_stopping_rounds` をまず把握する[3][4][7]。
- Kaggleでは「強いモデル」そのものより、[[cross validationの基礎]]、[[CV設計とprivate LB再現]]、[[過学習の見つけ方]]、[[欠損値処理の実践]]と一緒に読むと実装判断に落とし込みやすい。

## 背景

勾配ブースティングは、弱い予測器を順番に追加し、前段階のモデルがまだ説明できていない部分を次のモデルで補う考え方である。FriedmanのGradient Boosting Machineは、損失関数を関数空間上で最急降下的に最小化する枠組みとしてブースティングを整理した[6]。

XGBoostはこの系譜にあるが、単なる「GBDTライブラリ」ではなく、目的関数・分割探索・欠損値処理・分散処理・メモリ効率を実装レベルで詰めたシステムである。原論文では、Kaggleを含む多数の機械学習課題で広く使われたこと、かつ大規模データに対して効率よく学習できることが強調されている[1]。

## 基本概念

### 加法的な木モデル

XGBoostの木モデルは、複数の木の出力を足し合わせる形で予測を作る[2]。

$$
\hat{y}_i = \sum_{k=1}^{K} f_k(x_i), \quad f_k \in \mathcal{F}
$$

ここで \(f_k\) は1本のCART、\(\mathcal{F}\) は候補となる木の集合である。学習では、すべての木を一度に最適化するのではなく、既存の予測 \(\hat{y}^{(t-1)}\) に新しい木 \(f_t\) を1本ずつ追加する[2]。

### 目的関数

XGBoost公式チュートリアルは、教師あり学習の目的関数を「訓練損失 + 正則化」として説明する[2]。

$$
\mathrm{obj} = \sum_i l(y_i, \hat{y}_i) + \sum_k \Omega(f_k)
$$

この形が重要なのは、精度だけでなく、木の複雑さも同時に最適化対象に入るためである。木を深くすれば訓練データには合わせやすいが、未見データへの汎化は悪くなりやすい。これは[[汎化性能とは何か]]や[[過学習の見つけ方]]の問題と直結する。

### 2階情報を使う分割評価

XGBoostは、各ステップで損失関数を2階までテイラー展開し、1階勾配 \(g_i\) と2階勾配 \(h_i\) を使って新しい木を評価する[1][2]。ある葉 \(j\) に入るサンプル集合を \(I_j\) とすると、

$$
G_j = \sum_{i \in I_j} g_i,\quad H_j = \sum_{i \in I_j} h_i
$$

で集計し、葉重みの最適値は概念的に次の形になる[2]。

$$
w_j^\ast = -\frac{G_j}{H_j + \lambda}
$$

この式から、`reg_lambda` が大きいほど葉の出力が小さく抑えられ、モデル更新が保守的になることがわかる。

## 主要論点

### 1. XGBoostの特徴

XGBoostの代表的な特徴は、次の4つにまとめられる。

| 観点 | 内容 | 読み方 |
|---|---|---|
| 正則化された目的関数 | 損失に木の複雑さペナルティを足す | 過学習を抑える中心設計 |
| 2階情報の利用 | 勾配とヘッセを分割評価に使う | ロジスティック損失などにも同じ枠組みを使える |
| sparsity-aware split finding | 欠損・疎な特徴量の既定方向を分割ごとに学ぶ | 欠損値を単純代入だけで処理しない |
| システム最適化 | 近似分割、分位点スケッチ、キャッシュ考慮、圧縮、分散処理 | 大規模テーブルデータに強い |

原論文は、スパースデータ用のアルゴリズムとweighted quantile sketchを提案し、計算資源を抑えながら大規模データにスケールする点をXGBoostの中核として説明している[1]。公式ドキュメントも、XGBoostを「効率的・柔軟・移植可能な分散gradient boostingライブラリ」と位置づけている[5]。

### 2. 正則化をどう理解するか

木 \(f\) の複雑さは、典型的には次のように表される[1][2]。

$$
\Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2
$$

ここで \(T\) は葉の数、\(w_j\) は葉 \(j\) のスコア、\(\gamma\) は葉を増やすことへのペナルティ、\(\lambda\) は葉スコアへのL2正則化である。さらに実装上は、`alpha` / `reg_alpha` によるL1正則化も提供される[3]。

分割利得は、左葉・右葉・分割前の葉のスコア差から \(\gamma\) を引いた形で評価される[2]。したがって `gamma` を大きくすると「少し良くなるだけの分割」は採用されにくくなる。`max_depth`、`min_child_weight`、`subsample`、`colsample_bytree` も正則化そのものではないが、モデルの複雑さや分散を抑える制御として働く[3][7]。

### 3. 欠損値処理

XGBoostでは、欠損値を必ず平均値や中央値で埋めてから学習する必要はない。原論文のsparsity-aware algorithmは、各分割候補について欠損値を既定方向に流し、その方向をデータから学ぶ[1]。つまり、ある特徴量で値が欠損している行を左に送る方が目的関数上よければ左、右の方がよければ右、という判断を分割ごとに持てる。

ただし、「欠損値を扱える」ことは「欠損の意味を考えなくてよい」ことではない。欠損が測定不能、未入力、対象外、意図的な未回答、システム障害などのどれに近いかで、特徴量設計や検証の解釈は変わる。Kaggleや実務では、XGBoostの既定処理に任せる案、明示的に欠損フラグを作る案、ドメイン知識に基づいて代入する案をCVで比較するのが現実的である。既存ノートでは[[欠損値の種類と原因]]と[[欠損値処理の実践]]がこの判断に対応する。

Python APIでは `XGBRegressor` や `XGBClassifier` に `missing` パラメータがあり、欠損として扱う値を指定できる。既定は `numpy.nan` である[4]。

### 4. 木の構築方法

XGBoostには `exact`、`approx`、`hist` などの木構築方法がある[8]。

| `tree_method` | 概要 | 実務での読み方 |
|---|---|---|
| `exact` | 全候補分割を調べる貪欲法 | 小規模では理解しやすいが遅く、分散・外部メモリ対応に制約がある |
| `approx` | 分位点スケッチを使う近似法 | 原論文の近似分割に近い考え方 |
| `hist` | ヒストグラムを使う高速な近似法 | 現代の実務でよく使う既定候補 |

公式Tree Methodsドキュメントでは、`hist` はスケッチを一度行い、その後はヒストグラム上で分割を評価するため高速だと説明されている[8]。最近のXGBoostではGPU利用は `device="cuda"` のように指定する流れになっているため、古い記事の `gpu_hist` 前提の説明はバージョン差に注意して読む必要がある[3]。

### 5. 主要パラメータ

| パラメータ | 役割 | 調整の直感 |
|---|---|---|
| `objective` | 回帰・二値分類・多クラス分類・ランキングなどの学習目的 | 問題設定に合わせて最初に決める |
| `eval_metric` | 検証で見る指標 | コンペ・業務目的の指標と合わせる |
| `n_estimators` / `num_boost_round` | 追加する木の本数 | 多めにしてearly stoppingで止めることが多い |
| `learning_rate` / `eta` | 各木の寄与を縮小する係数 | 小さくすると安定しやすいが木の本数が必要 |
| `max_depth` | 木の最大深さ | 大きいほど複雑で過学習しやすい |
| `min_child_weight` | 子ノードに必要なヘッセ合計の最小値 | 大きいほど細かい分割を避ける |
| `gamma` / `min_split_loss` | 分割に必要な最小損失減少 | 大きいほど分割が保守的になる |
| `subsample` | 各ラウンドで使う行の割合 | 過学習抑制とランダム性の導入 |
| `colsample_bytree` など | 木・レベル・ノード単位の列サンプリング | 多数の特徴量があるときに有効 |
| `reg_lambda` / `lambda` | L2正則化 | 葉スコアを縮める |
| `reg_alpha` / `alpha` | L1正則化 | 葉スコアをより疎にしうる |
| `tree_method` | 木の構築アルゴリズム | まず `hist` を候補にし、制約や精度で見直す |
| `early_stopping_rounds` | 検証スコアが改善しないとき停止 | 木の本数の過剰調整を防ぐ |

XGBoost公式パラメータ文書は、パラメータをgeneral parameters、booster parameters、learning task parametersに分けて説明している[3]。AWS SageMakerの日本語ドキュメントも、SageMaker XGBoostで使う主要ハイパーパラメータのサブセットを整理しており、公式XGBoostパラメータへの参照を置いている[7]。

### 6. Kaggleでの実務的な使い方

XGBoostは強力だが、コンペでの性能はモデル単体では決まらない。少なくとも次をセットで確認する。

1. データ分割がpublic/private LBや時系列・グループ構造を再現しているか。
2. 欠損値、カテゴリ変数、外れ値、リーク疑い特徴量がfold内で同じ手順で処理されているか。
3. `learning_rate` と木の本数をearly stoppingで管理しているか。
4. `max_depth`、`min_child_weight`、`subsample`、`colsample_bytree`、`reg_lambda` を過学習制御として見ているか。
5. 重要度やSHAPを読む前に、CVの安定性とholdoutでの再現性を確認しているか。

この観点では、XGBoostのノートだけでなく、[[train validation testの役割]]、[[cross validationの基礎]]、[[CV設計とprivate LB再現]]、[[評価指標の選び方]]、[[過学習の見つけ方]]を合わせて読む方が実装上の失敗を減らせる。

## 信頼できるソースの読み方

このテーマでは、最上位の根拠は原論文と公式ドキュメントである。XGBoostは実装依存の細部が多いため、古いブログ記事のパラメータ名やGPU指定をそのまま使うと、現行バージョンとずれる可能性がある。したがって、数式・設計思想はChen and Guestrinの論文と公式チュートリアル、実際のパラメータ名・既定値・対応機能は公式Parameters / Python API / Tree Methodsを確認するのがよい[1][2][3][4][8]。

日本語資料は、AWSやIBMなどのベンダー公式ドキュメントを優先して確認した。ただし、これらはSageMakerやIBM SPSS / watsonxなど特定製品上のXGBoost説明であり、XGBoost本体の完全な仕様書ではない。日本語で概観をつかみ、最終的なパラメータ仕様はXGBoost公式に戻る、という読み方が安全である[7][9]。

## 日本語ソースで確認した点

AWS SageMaker AIの日本語ドキュメントでは、SageMaker XGBoostアルゴリズムがオープンソースのDMLC XGBoostパッケージ実装であること、主要ハイパーパラメータのサブセットが整理されていることを確認した[7]。また、SageMakerのモデル調整ドキュメントでは、`objective`、`eval_metric`、探索するハイパーパラメータ範囲を分けて考える説明があり、実務上のチューニング整理に使える[10]。

IBMの日本語ドキュメントでは、XGBoostを勾配ブースティングの先進的な実装として紹介し、弱い分類器を繰り返し学習させて強い分類器に追加するブースティングの説明と、製品UI上で一般的なパラメータだけを表示する方針を確認した[9]。ただし、IBM資料は製品ノードの利用説明なので、本記事ではアルゴリズム仕様の根拠にはしていない。

## 限界と未解決問題

- XGBoostはテーブルデータで強いが、すべての問題で最良とは限らない。高次元疎データ、時系列、画像、テキスト、因果推論、分布外汎化では別のモデルや検証設計が必要になる。
- 欠損値の既定方向学習は便利だが、欠損メカニズムそのものを説明するものではない。欠損が目的変数やデータ収集過程と結びつく場合、CV設計や特徴量作成でリークが起きうる。
- パラメータの既定値やGPU指定はバージョンで変わる。記事・ノート・コンペ解法を読むときは、XGBoostのバージョンとAPIを確認する必要がある。
- 重要度指標は分割回数・gain・coverなどで意味が異なる。モデルの説明には、検証設計、相関特徴量、リーク、SHAPなどを含めて慎重に読む必要がある。

## 次に学ぶべき概念

- Gradient Boosting Machine
- 決定木とCART
- バイアス・バリアンス分解
- 正則化
- 勾配・ヘッセ行列
- early stopping
- ハイパーパラメータ探索
- LightGBM
- CatBoost
- SHAP

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[CatBoostの基礎]]
- [[GBDTモデル比較]]
- [[LightGBMの基礎]]
- [[Optunaでの探索設計]]
- [[baselineの作り方]]

今後の作成候補:

- モデル・チューニングサブMOC
- XGBoostの基礎の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「モデル・チューニング」にこのノートを配置済み。
- 保存先: `50_モデル・チューニング/XGBoostの基礎.md`
- 将来、同カテゴリのノートが増えた場合は モデル・チューニングサブMOC を作る。

## 参考文献

[1] Tianqi Chen and Carlos Guestrin. (2016). "XGBoost: A Scalable Tree Boosting System." Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. DOI: https://doi.org/10.1145/2939672.2939785 / PDF: https://www.kdd.org/kdd2016/papers/files/rfp0697-chenAemb.pdf

[2] XGBoost Developers. "Introduction to Boosted Trees." XGBoost Documentation. https://xgboost.readthedocs.io/en/stable/tutorials/model.html

[3] XGBoost Developers. "XGBoost Parameters." XGBoost Documentation. https://xgboost.readthedocs.io/en/stable/parameter.html

[4] XGBoost Developers. "Python API Reference." XGBoost Documentation. https://xgboost.readthedocs.io/en/stable/python/python_api.html

[5] XGBoost Developers. "XGBoost Documentation." https://xgboost.readthedocs.io/en/stable/

[6] Jerome H. Friedman. (2001). "Greedy Function Approximation: A Gradient Boosting Machine." The Annals of Statistics, 29(5), 1189-1232. DOI: https://doi.org/10.1214/aos/1013203451

[7] Amazon Web Services. "XGBoost のハイパーパラメータ - Amazon SageMaker AI." https://docs.aws.amazon.com/ja_jp/sagemaker/latest/dg/xgboost_hyperparameters.html

[8] XGBoost Developers. "Tree Methods." XGBoost Documentation. https://xgboost.readthedocs.io/en/stable/treemethod.html

[9] IBM. "xgboostasnodeプロパティ." IBM watsonx / SPSS Modeler Documentation. https://www.ibm.com/docs/ja/watsonx/w-and-w/2.1.x?topic=properties-xgboostasnode

[10] Amazon Web Services. "XGBoost モデルを調整する - Amazon SageMaker AI." https://docs.aws.amazon.com/ja_jp/sagemaker/latest/dg/xgboost-tuning.html

## 更新ログ

- 2026-04-30: 初版作成。XGBoost原論文、公式ドキュメント、AWS/IBM日本語公式資料を確認し、正則化・欠損処理・主要パラメータを整理した。
