---
title: "LightGBMの基礎"
description: "勾配ブースティング、leaf-wise成長、カテゴリ特徴量対応、主要ハイパーパラメータ、Kaggleでの実践的な使い方を整理する。"
aliases:
  - "LightGBMの基礎"
  - "LightGBM入門"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - 分野/機械学習
  - 分野/Kaggle
  - 技術/LightGBM
research_question: "LightGBMをKaggleの表形式データで使う前に、勾配ブースティング、leaf-wise、カテゴリ対応、主要ハイパーパラメータをどう理解すればよいか。"
source_policy: "LightGBM原論文、勾配ブースティング原論文、LightGBM公式ドキュメントとPython API、日本語ではMicrosoft LearnのLightGBM/SynapseML資料を優先して確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# LightGBMの基礎

## このノートの問い

LightGBMは、表形式データの分類・回帰・ランキングでよく使われるGBDT実装である。特にKaggleでは、シンプルな前処理と強いCV設計を組み合わせるだけで強いベースラインになりやすい。

このノートでは、LightGBMを「速いライブラリ」としてではなく、勾配ブースティング、leaf-wiseな木の成長、カテゴリ特徴量の扱い、主要ハイパーパラメータ、Kaggleでの使い方という観点から整理する。

## 先に要点

- LightGBMはGradient Boosting Decision Treeの実装であり、前の木の誤差を次の木で補う加法モデルとして理解するとよい[1][2]。
- 原論文では、大規模・高次元データでの学習効率を上げるため、GOSSとEFBという2つの技術が提案されている[2]。
- LightGBMの木は、多くの木実装のlevel-wiseではなく、損失を最も下げるleafを優先して分割するleaf-wise、またはbest-first成長を採る[3]。
- leaf-wiseは同じ葉数なら低い損失を得やすい一方、小さいデータでは深い枝が伸びて過学習しやすいので、`num_leaves`、`min_data_in_leaf`、`max_depth`で制御する[3][5][6]。
- カテゴリ特徴量は、one-hotだけでなく整数コード化したカテゴリとして指定でき、LightGBMはカテゴリ分割を効率的に探索する。ただし負値は欠損扱い、高cardinalityでは過学習やメモリに注意する[3][4][7]。
- Kaggleでは、まず[[train validation testの役割]]、[[cross validationの基礎]]、[[CV設計とprivate LB再現]]を固め、LightGBMは「CVで改善を確認しやすい強い表形式ベースライン」として使う。

## 背景

勾配ブースティングは、弱い予測器を逐次的に足し合わせ、損失関数を下げる方向へモデルを更新する方法である。FriedmanのGradient Boosting Machineは、関数空間での最急降下としてブースティングを定式化した代表的な方法論である[1]。

LightGBMは、このGBDTを高速・省メモリに実装したライブラリで、分類、回帰、ランキングなどを扱う[2][5]。原論文は、既存のGBDTでは各特徴量の分割候補を評価するために大量のデータ走査が必要になり、大規模データで効率が問題になると説明し、その対策としてGradient-based One-Side SamplingとExclusive Feature Bundlingを提案した[2]。

Kaggleの表形式コンペでは、ニューラルネットワークよりもGBDT系が強い場面が多い。これは「行と列」で表される特徴量、欠損、カテゴリ、非線形な相互作用を、特徴量エンジニアリングと木モデルの分割で扱いやすいからである。ただしKaggleで重要なのは、モデル名そのものより、リークしないCV、評価指標に合った目的関数、public/private leaderboardとのズレを読む力である。

## 基本概念

**勾配ブースティング**

勾配ブースティングは、木を1本で完結させず、複数の木を足し合わせて予測する。一般に、反復 \(m\) 回目のモデルは

$$
F_m(x) = F_{m-1}(x) + \nu h_m(x)
$$

のように書ける。ここで \(h_m(x)\) は新しく追加する木、\(\nu\) は `learning_rate` である。`learning_rate` を小さくすると一歩ごとの更新は控えめになり、通常はより多い `num_iterations` / `n_estimators` が必要になる[1][5][6]。

**LightGBMの高速化の考え方**

LightGBMは、連続値をbinに離散化してヒストグラムで分割候補を評価する。公式Featuresは、ヒストグラム構築後の探索がデータ数ではなくbin数に依存し、連続値を小さなbin表現に置き換えるためメモリも減ると説明している[3]。このため、`max_bin` は速度、メモリ、精度のトレードオフに関わる。

原論文のGOSSは、勾配の大きいサンプルを多く残し、勾配の小さいサンプルをサンプリングすることで、情報ゲイン推定の効率化を狙う[2]。EFBは、同時に非ゼロになりにくい疎な特徴量を束ね、高次元特徴量の扱いを軽くする技術である[2]。

**leaf-wise / best-first**

level-wiseの木は深さごとに全体を広げる。一方、LightGBMはleaf-wise、つまり現在の葉のうち損失低下が最大の葉を選んで分割する[3]。同じ葉数なら、leaf-wiseはlevel-wiseより損失を下げやすいことがあるが、枝が非対称に深く伸びるため、少数データやノイズの多い特徴量に合わせすぎる危険がある[3]。

**カテゴリ特徴量**

LightGBMは、カテゴリ特徴量を整数コードとして受け取り、カテゴリ集合を左右に分ける分割を探索できる[3][4]。公式Advanced Topicsは、one-hot encodingより良い精度になることが多いとし、カテゴリ特徴量には`categorical_feature`を使うと説明している[4]。Python APIでは、pandas DataFrameを使う場合、unorderedなpandas categorical列を`categorical_feature='auto'`でカテゴリとして扱える[7]。

## 主要論点

### 1. まず「目的関数」と「評価指標」を分けて考える

LightGBMの`objective`は学習で最小化する損失、`metric`は検証時に見る指標である。公式Parametersは、回帰、二値分類、多クラス分類、ランキングなどのobjectiveを列挙している[5]。Kaggleでは、コンペの提出指標に合わせて`metric`を決めるが、必ずしも同じ名前のobjectiveがあるとは限らない。

典型例は以下である。

| タスク | よく使うobjective | よく見るmetric | 注意 |
|---|---|---|---|
| 二値分類 | `binary` | AUC, binary_logloss, average_precision | 閾値後のF1やaccuracyだけで学習を判断しない |
| 多クラス分類 | `multiclass` | multi_logloss, multi_error | `num_class`を設定する |
| 回帰 | `regression`, `regression_l1`, `huber` | RMSE, MAE, RMSLE相当 | 外れ値と目的変数変換に注意 |
| ランキング | `lambdarank`, `rank_xendcg` | NDCG, MAP | query/group情報が必要 |

評価指標の読み方は[[評価指標の選び方]]、二値分類指標は[[AUROCの読み方]]、[[AUPRCの読み方]]、[[F1-scoreの読み方]]、[[precisionとrecall]]と合わせて読む。

### 2. `num_leaves`はLightGBMの複雑さを決める中心パラメータ

LightGBMはleaf-wiseなので、木の複雑さは深さだけでなく葉数で見る必要がある。公式Parametersは、`num_leaves`を1本の木の最大葉数と定義し、デフォルトを31としている[5]。公式チューニングガイドは、`num_leaves`を大きくすると精度が上がることがある一方、過学習しやすいと説明している[6]。

実務では、最初は次のように考える。

- 小さめのデータ、ノイズが多いデータ: `num_leaves`を小さくし、`min_data_in_leaf`を大きくする。
- 大きめのデータ、非線形性が強いデータ: `num_leaves`を広げる余地がある。
- `max_depth`を指定しても、木の成長方式自体はleaf-wiseのままである[3][5]。

`num_leaves <= 2^max_depth`という対応を目安にしつつ、LightGBMでは`num_leaves`を主、`max_depth`を補助的な上限として扱うと理解しやすい[6]。

### 3. `learning_rate`と`n_estimators`はセットで調整する

`learning_rate`は各反復で追加される木の寄与を縮小するパラメータで、`num_iterations` / scikit-learn APIの`n_estimators`は追加する木の数である[5][7]。小さい`learning_rate`と大きい`n_estimators`は、Kaggleでよく使われる安定寄りの組み合わせである。

ただし、木を増やしすぎると過学習する。そこで、validation foldを渡してearly stoppingを使い、性能が改善しなくなった反復で止める。LightGBMのPython APIは、early stopping callbackを使った場合に`best_iteration_`を保持する[7]。Kaggleではfoldごとの`best_iteration`を見て、推論時に各foldモデルの予測を平均することが多い。

### 4. 正則化とサンプリングは「CVのズレ」を見ながら使う

LightGBM公式チューニングガイドは、過学習対策として、小さい`num_leaves`、`min_data_in_leaf`、`min_sum_hessian_in_leaf`、bagging、feature subsampling、`lambda_l1`、`lambda_l2`、`min_gain_to_split`、`max_depth`などを挙げている[6]。

Kaggleでは、train scoreだけが良くvalid scoreが伸びないなら[[過学習の見つけ方]]を参照し、以下を試す。

| 目的 | パラメータ | 読み方 |
|---|---|---|
| 木を単純にする | `num_leaves`, `max_depth` | 枝の複雑さを下げる |
| 葉を安定させる | `min_data_in_leaf`, `min_sum_hessian_in_leaf` | 少数サンプルだけの葉を作りにくくする |
| 特徴量依存を弱める | `feature_fraction` / `colsample_bytree` | 各木で使う特徴量を減らす |
| 行サンプルを揺らす | `bagging_fraction`, `bagging_freq` / `subsample`, `subsample_freq` | 各木で使う行を減らす |
| 分割を厳しくする | `min_gain_to_split` | gainが小さい分割を抑える |
| 重みを縮める | `lambda_l1`, `lambda_l2` | 葉の値を正則化する |

### 5. カテゴリ特徴量は「整数化すれば終わり」ではない

LightGBMのカテゴリ対応は便利だが、意味のない整数コードを数値特徴量として扱うのとは違う。`categorical_feature`で明示するか、pandasのcategorical dtypeを使って自動認識させる必要がある[4][7]。

注意点は次の通りである。

- カテゴリ値は非負の整数で、できれば0から連続した整数にする[4][7]。
- 負の値は欠損扱いになるため、Kaggleで`-1`が「欠損コード」なら意図と合うか確認する[4][7]。
- cardinalityが大きい特徴量では、カテゴリとして扱うより、頻度、target encoding、embedding、または数値扱いがよい場合がある。公式Advanced Topicsも、高cardinalityでは数値扱いや低次元表現がよく働くことがあると説明している[4]。
- target encodingはCV foldの外側情報を漏らしやすいので、必ずfold内でfitする。

カテゴリ特徴量の探索や分布確認は[[データ型を理解する]]、[[カテゴリ変数の可視化]]、[[EDAの基本手順]]と接続して考える。

### 6. 欠損値はLightGBMが扱えるが、意味の確認は必要

LightGBMはデフォルトで欠損値処理を有効にし、NA/NaNを欠損として扱う[4]。これは表形式データでは強い利点だが、欠損の意味を無視してよいという意味ではない。欠損が「未測定」「該当なし」「ユーザーが入力しなかった」「後工程でしか分からない情報」なのかで、特徴量としての読み方もリーク危険も変わる。

欠損の原因や処理方針は[[欠損値の種類と原因]]、[[欠損値処理の実践]]と合わせて確認する。

### 7. Kaggleでの基本パターン

KaggleでLightGBMを使うときは、最初から巨大なチューニング空間を探索するより、CVの信頼性を先に固める。

```python
import lightgbm as lgb
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

params = {
    "objective": "binary",
    "learning_rate": 0.03,
    "n_estimators": 5000,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(train))
test_pred = np.zeros(len(test))

for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y), 1):
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

    model = LGBMClassifier(**params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="auc",
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)],
    )

    oof[va_idx] = model.predict_proba(X_va)[:, 1]
    test_pred += model.predict_proba(test[X.columns])[:, 1] / cv.n_splits

print("OOF AUC:", roc_auc_score(y, oof))
```

この形で重要なのは、OOF予測を作ること、test予測はfoldモデルの平均にすること、前処理をfold内でfitすることである。Kaggleのpublic LBは一部データだけで計算されるため、OOF CVとpublic LBのズレを見ながら、CV設計そのものを疑う必要がある。これは[[CV設計とprivate LB再現]]の中心論点である。

## 信頼できるソースの読み方

このテーマでは、最も強いソースはLightGBM原論文、勾配ブースティング原論文、LightGBM公式ドキュメントである。原論文はGOSS/EFBと設計思想を確認するために使い、日常的な実装判断は最新の公式Parameters、Features、Advanced Topics、Python APIを優先する[2][3][4][5][7]。

ブログやKaggle notebookは、実装例やコンペ慣習を知るには役立つが、パラメータ仕様やカテゴリ特徴量の制約は公式ドキュメントで確認する必要がある。特にLightGBMはバージョンでAPIの書き方が変わるため、古い記事の`early_stopping_rounds`例やパラメータ名をそのまま使わないほうがよい。

日本語資料は、Microsoft LearnのSynapseML/LightGBM関連資料を確認した。これはSpark/Fabric文脈であり、KaggleのPython APIそのものではないが、LightGBMが分類・回帰・ランキングに使われ、調整可能なパラメータを持つGBDTフレームワークである点を日本語で確認できる[8][9]。

## 日本語ソースで確認した点

Microsoft Learn日本語版では、LightGBMがオープンソースの分散型・高性能な勾配ブースティングフレームワークであり、分類、回帰、ランキングに使えることが説明されている[8]。また、Fabric/SynapseML文脈では、`LightGBMClassifier`、`LightGBMRegressor`、`LightGBMRanker`を使った分類・回帰・ランキングの例が示されている[8]。

日本語のハイパーパラメータ調整資料として、Microsoft LearnはFLAMLを用いたLightGBMモデルの調整例を示し、`learningRate`、`numLeaves`、反復回数などを調整対象として扱っている[9]。ただし、これはSpark/Fabric向けの説明なので、Kaggleのscikit-learn APIでの実装はLightGBM公式Python APIを優先して確認した[7]。

## 限界と未解決問題

- LightGBMが常に最良とは限らない。高cardinalityカテゴリ、テキスト、画像、系列、巨大な疎特徴量では、CatBoost、XGBoost、線形モデル、ニューラルネットワーク、特徴量表現の工夫が勝つことがある。
- public leaderboardへの過剰適合はLightGBMでも起きる。パラメータ探索を重ねるほど、CVやpublic LBに偶然合った設定を選ぶ危険が増える。
- `feature_importances_`は便利だが、因果効果や本当の重要性を示すものではない。相関特徴量が多いと解釈が歪む。
- GPU/CUDA設定、分散学習、ranking、monotone constraints、custom objectiveは、このノートでは扱いきれていない。
- カテゴリ特徴量の最適な扱いはデータ依存であり、「LightGBMのnative categoricalが常にone-hotやtarget encodingより良い」と断定しない。

## 次に学ぶべき概念

- XGBoostの基礎
- CatBoostの基礎
- GBDTの正則化
- Optunaによるハイパーパラメータ探索
- OOF予測とスタッキング
- target encodingとリーク
- permutation importance
- SHAPの読み方
- ranking objectiveとNDCG
- Kaggleのpublic/private leaderboard過適合

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[CatBoostの基礎]]
- [[GBDTモデル比較]]
- [[Optunaでの探索設計]]
- [[XGBoostの基礎]]
- [[baselineの作り方]]

今後の作成候補:

- モデル・チューニングサブMOC
- LightGBMの基礎の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「モデル・チューニング」にこのノートを配置済み。
- 保存先: `50_モデル・チューニング/LightGBMの基礎.md`
- 将来、同カテゴリのノートが増えた場合は モデル・チューニングサブMOC を作る。

## 参考文献

[1] Jerome H. Friedman. (2001). "Greedy function approximation: A gradient boosting machine." The Annals of Statistics, 29(5). DOI: https://doi.org/10.1214/aos/1013203451

[2] Guolin Ke, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye, Tie-Yan Liu. (2017). "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." NeurIPS 2017. Official proceedings PDF: https://proceedings.neurips.cc/paper/6907-a-highly-efficient-gradient-boosting-decision-tree.pdf

[3] LightGBM contributors. "Features - LightGBM documentation." Official documentation. https://lightgbm.readthedocs.io/en/latest/Features.html

[4] LightGBM contributors. "Advanced Topics - LightGBM documentation." Official documentation. https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html

[5] LightGBM contributors. "Parameters - LightGBM documentation." Official documentation. https://lightgbm.readthedocs.io/en/latest/Parameters.html

[6] LightGBM contributors. "Parameters Tuning - LightGBM documentation." Official documentation. https://lightgbm.readthedocs.io/en/latest/Parameters-Tuning.html

[7] LightGBM contributors. "lightgbm.LGBMClassifier - LightGBM Python API." Official documentation. https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMClassifier.html

[8] Microsoft Learn. "Microsoft Fabric で SynapseML を使用した LightGBM モデルを使用する." Official documentation. https://learn.microsoft.com/ja-jp/fabric/data-science/how-to-use-lightgbm-with-synapseml

[9] Microsoft Learn. "Fabric でハイパーパラメーター調整を実行する." Official documentation. https://learn.microsoft.com/ja-jp/fabric/data-science/how-to-tune-lightgbm-flaml

## 更新ログ

- 2026-04-30: 初版作成。LightGBM原論文、公式ドキュメント、日本語Microsoft Learn資料を確認し、既存ノートへのリンクとMOC更新候補を整理。
