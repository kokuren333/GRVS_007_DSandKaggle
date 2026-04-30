---
title: "hyperparameter tuningの基礎"
description: "grid search、random search、Optuna、early stoppingを使い、CV過学習に注意しながら探索する方法を整理する。"
aliases:
  - "hyperparameter tuningの基礎"
  - "ハイパーパラメータチューニングの基礎"
  - "ハイパーパラメータ最適化の基礎"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - 分野/機械学習
  - 分野/Kaggle
research_question: "grid search、random search、Optuna、early stoppingをどう使い分け、CV過学習に注意しながらハイパーパラメータを探索すればよいか。"
source_policy: "方法論論文、scikit-learn・Optuna・LightGBM公式ドキュメント、CV過学習の査読論文、日本語のOptuna公式翻訳・Microsoft Learn・教育資料を確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# hyperparameter tuningの基礎

## このノートの問い

grid search、random search、Optuna、early stoppingは、どれも「モデルをどう設定するか」を探索する道具である。ただし、探索を増やすほど必ず汎化性能が上がるわけではない。CV平均を最大化する作業は、検証foldそのものへの過学習を起こしうる。

このノートでは、Kaggleや表形式データ分析を想定し、探索空間の作り方、grid search / random search / Optunaの使い分け、early stoppingの扱い、CV過学習を避けるための読み方を整理する。

## 先に要点

- ハイパーパラメータは、学習データから直接推定される重みではなく、モデルや学習手続きの挙動を事前に決める設定値である。scikit-learnは、estimator作成時に渡す値として説明している[1]。
- grid searchは候補の全組み合わせを調べるので、候補が少なく、重要な軸が分かっているときに強い。一方、次元が増えると組み合わせ数が爆発する[1]。
- random searchは探索回数を `n_iter` のような予算で固定でき、重要でないパラメータを追加してもgrid searchほど効率が落ちにくい。Bergstra and Bengioは、多くの問題で一部のハイパーパラメータだけが効くため、random searchがgrid searchより効率的になりやすいことを示した[2]。
- Optunaは、define-by-run API、サンプラー、prunerを備えたハイパーパラメータ最適化フレームワークで、条件付き探索空間や有望でない試行の打ち切りを扱いやすい[4][5]。
- early stoppingは、検証スコアが改善しなくなった時点で学習を止め、過学習抑制または計算時間削減を狙う方法である。ただし、どのvalidationを監視するかを誤るとCVスコアを楽観的にする[6][7]。
- CVで最も良い候補を選ぶと、そのCVスコアには「たまたまfoldに合った」成分が混ざる。Cawley and Talbotは、モデル選択基準そのものへの過学習と、それに伴う性能評価の選択バイアスを警告している[3]。

## 背景

機械学習では、モデル本体が学習するパラメータと、人間または探索アルゴリズムが決めるハイパーパラメータを分けて考える。たとえば線形モデルの係数は学習パラメータだが、正則化強度、木の深さ、学習率、ブースティング回数、subsample率、early stoppingのpatienceはハイパーパラメータである。

Kaggleでは、モデルを一つ選んで終わりではなく、特徴量、CV設計、評価指標、モデル種、ハイパーパラメータ、seed、アンサンブルを何度も試す。そのため、チューニングは精度改善の重要な工程になる。しかし、試行回数が増えるほど、ローカルCVやpublic leaderboardに偶然合った設定を採用しやすくなる。

したがって、hyperparameter tuningは「最大CVスコアを出す魔法」ではなく、限られた計算予算で、再現性のある改善を探す実験設計である。探索手法だけでなく、探索空間、CV分割、metric、ログ、最終評価の分離まで含めて考える必要がある。

## 基本概念

**ハイパーパラメータ**

ハイパーパラメータは、学習前に設定する値であり、学習アルゴリズムの複雑さ、正則化、最適化、サンプリング、停止条件を制御する。scikit-learnは、`C`、`kernel`、`gamma`、`alpha` などを例に、estimatorのコンストラクタへ渡す値として説明している[1]。

**探索空間**

探索空間は、どのパラメータを、どの範囲・分布・刻みで試すかの定義である。たとえば LightGBM なら、`learning_rate`、`num_leaves`、`max_depth`、`min_child_samples`、`feature_fraction`、`bagging_fraction`、`lambda_l1`、`lambda_l2` などが候補になる。

探索空間は広ければよいわけではない。広すぎる空間では、同じ試行回数でも有望領域に十分な密度で届かない。Probstらは、アルゴリズムごとにチューニングで得られる改善量や重要なハイパーパラメータが異なるため、重要な軸に集中することが実務上重要だと示している[8]。

**目的関数**

目的関数は、あるハイパーパラメータ設定を評価して、最小化または最大化したい値を返す関数である。Kaggleなら、通常はCV平均スコアを返す。ただし、fold別スコアのばらつき、学習時間、メモリ、推論時間、モデルサイズも実用上の制約として記録する。

**CV過学習**

CV過学習は、trainデータへの過学習ではなく、検証手続きそのものへの過学習である。多くの候補を試してCV平均が最大のものを選ぶと、候補の中には偶然そのfold分割に強い設定が混ざる。Cawley and Talbotは、この問題がアルゴリズム間の性能差と同程度の大きさになりうるため、経験的評価では無視できないと論じている[3]。

## 主要論点

### 1. 最初にmetric、CV、予算、探索ログを固定する

チューニング前に決めるべきものは、探索アルゴリズムではなく評価設計である。

| 決めるもの | 例 | 理由 |
|---|---|---|
| metric | RMSE、MAE、logloss、AUC、F1 | 目的が変わると最適な設定も変わる |
| CV分割 | KFold、StratifiedKFold、GroupKFold、TimeSeriesSplit | private LBや本番を近似する対象を固定する |
| 予算 | 30 trials、100 trials、2時間、GPU 1枚 | 試行回数の違いで比較が歪む |
| seed | splitter seed、model seed、sampler seed | 偶然の改善を見分ける |
| ログ | params、fold score、best_iteration、学習時間 | 後から比較と再現ができる |

同じモデルを比較するなら、同じCV分割・同じmetric・同じ探索予算にそろえる。random seedやfoldを変えながら、良かった結果だけ採用すると、CV過学習と同じ構造になる。

### 2. grid searchは「少数の重要軸を確認する道具」

grid searchは、指定した候補値の全組み合わせを評価する。scikit-learnの `GridSearchCV` は、与えたパラメータ値の組み合わせを網羅的に調べる方法として提供されている[1]。

使いやすい場面は次の通り。

- 候補が少ない。
- 重要なパラメータが2から3個程度に絞れている。
- 離散値を確実に全部試したい。
- 論文・上位解法・公式例から妥当な候補範囲が分かっている。

たとえば、`max_depth = [3, 5, 7]`、`learning_rate = [0.03, 0.05, 0.1]`、`lambda_l2 = [0, 1, 10]` なら27通りで済む。しかし、6個のパラメータを各5段階にすると \(5^6 = 15625\) 通りになる。各候補で5-fold CVを行うなら、学習は78125回になる。

grid searchの実務的な位置づけは、「粗い地図を作る」ことである。重要そうな軸だけで荒く試し、どの範囲が有望かを見たら、random searchやOptunaに移るほうが計算効率がよい。

### 3. random searchは「広い空間を予算内で見る基準線」

random searchは、候補を分布からランダムにサンプリングして評価する。scikit-learnの `RandomizedSearchCV` は、探索候補数を `n_iter` で指定でき、連続分布からのサンプリングも扱える[1]。

Bergstra and Bengioの重要な主張は、ハイパーパラメータ空間では全ての軸が同じくらい重要ではなく、問題ごとに効く軸が少数に偏ることが多い、という点である。このときgrid searchは重要でない軸にも等間隔に計算を使うが、random searchは同じ予算で重要軸上の異なる値を多く試しやすい[2]。

実務では、次のように使う。

- `learning_rate` や正則化係数は対数スケールでサンプルする。
- `num_leaves`、`max_depth`、`min_child_samples` は制約関係を意識する。
- `n_iter` を先に決め、探索範囲を広げすぎない。
- top候補だけでなく、悪かった範囲も記録する。
- best scoreだけでなく、fold標準偏差と学習時間を見る。

random searchは、Optunaを使う前の強い基準線にもなる。Optunaで少し良い結果が出ても、同じ予算のrandom searchと比較しないと、自動最適化の効果なのか試行回数の効果なのか分からない。

### 4. Optunaは「条件付き探索」と「枝刈り」を扱いやすい

Optunaは、目的関数内で `trial.suggest_float` や `trial.suggest_int` を呼び、実行時に探索空間を定義する define-by-run 型のフレームワークである。AkibaらのKDD論文は、define-by-run API、探索・pruning戦略、軽量から分散まで扱える構成をOptunaの設計基準として説明している[4]。

Optunaが有効になりやすいのは、次のような場面である。

- モデル種ごとに探索空間を変えたい。
- `booster` や `model_type` に応じて条件付きパラメータを出したい。
- 探索結果を保存し、途中再開したい。
- 有望でないtrialをpruningしたい。
- 可視化でパラメータ重要度や探索履歴を見たい。

Optunaのprunerは、trialが報告した中間値をもとに、そのtrialを続けるか打ち切るかを判断する。公式ドキュメントでは、`Trial.report()` で中間値を報告し、`Trial.should_prune()` で枝刈り判定を行う流れが説明されている[5]。

ただし、Optunaを使えばCV過学習が消えるわけではない。むしろ試行を増やしやすいので、同じCVに対して何百trialも最適化すれば、そのCV分割に合った設定を選びやすくなる。Optunaの目的関数には、必ず本番に近いCV設計を入れ、必要なら探索用CVと最終確認用hold-outを分ける。

### 5. early stoppingは「推定する木の本数」でもあり「正則化」でもある

early stoppingは、検証スコアが一定期間改善しないときに学習を止める方法である。Precheltは、validation errorを使って過学習が始まる時点を検出し、収束前に止めることで汎化または学習時間を改善する技法として整理した[7]。

LightGBM公式の `early_stopping` は、validation scoreが `stopping_rounds` 内に改善しない場合に停止し、best iterationを保存するcallbackとして説明されている[6]。KaggleでGBDTを使う場合、`n_estimators` を大きめに置き、foldごとにearly stoppingで `best_iteration` を決める運用が多い。

注意点は、early stopping用validationもモデル選択に使われている点である。

- foldごとにvalidを監視してearly stoppingするなら、validスコアは停止条件にも評価にも使われる。
- `early_stopping_rounds` 自体もハイパーパラメータである。
- best iterationをCVで決めた後、全trainで再学習するときに何round回すかを明示する必要がある。
- 時系列やgroup分割では、early stopping用のvalidationが本番構造を守っているか確認する。

実務では、各foldの `best_iteration` の中央値または平均を見て、最終モデルのround数を決める。foldによってbest iterationが大きく違う場合、学習率が高すぎる、CV分割が不安定、特定foldが難しい、リークがある、といった疑いを持つ。

### 6. CV過学習を防ぐには「探索」と「最終評価」を分ける

CV過学習を完全に消すことは難しいが、弱める方法はある。

| 対策 | 内容 | 向いている場面 |
|---|---|---|
| 探索予算を制限する | trial数、候補数、提出回数を先に決める | ほぼ全て |
| coarse-to-fineにする | 広く粗く見てから範囲を狭める | GBDT、NN |
| nested CVを使う | innerで選択、outerで性能推定 | 論文・報告・小規模データ |
| hold-outを温存する | tuningに使わない最終確認データを残す | データが十分ある場合 |
| repeated CVで確認する | seedやfoldを変えて改善の安定性を見る | スコア差が小さい場合 |
| fold別に見る | 平均だけでなく悪いfoldを分析する | Kaggle全般 |
| public LBに寄せすぎない | 提出で得た情報を探索に入れすぎない | Kaggle |

Cawley and Talbotの論点は、モデル選択基準が有限サンプルでノイズを持つ以上、その基準を最適化すること自体が過学習になりうる、というものである[3]。この観点では、チューニング後のCV最高値は「最終性能」ではなく、「その探索手続きで得た最良候補の内側スコア」と読むべきである。

### 7. Kaggleでの実践手順

Kaggleでの現実的な流れは次のようになる。

1. まず強いCVを作る。`[[cross validationの基礎]]` と `[[CV設計とprivate LB再現]]` の観点で、random / stratified / group / time splitを決める。
2. デフォルトまたは軽い手動設定でベースラインを作る。
3. 少数パラメータでgrid searchし、効く軸と大まかな範囲を見る。
4. random searchで広めに試し、探索空間が妥当か確認する。
5. Optunaで条件付き探索やpruningを使い、同じ予算のrandom searchと比較する。
6. best候補だけでなく、上位数個を別seedまたは別foldで再評価する。
7. public LBは提出形式と大崩れ確認に使い、採用判断はCV中心にする。
8. 最終モデルでは、fold別best iteration、OOF、学習時間、推論時間を記録する。

特に、`[[data leakageの基本]]`、`[[過学習の見つけ方]]`、`[[LightGBMの基礎]]`、`[[XGBoostの基礎]]` と合わせて読むと、探索で上がったスコアが本当に汎化改善なのかを疑いやすくなる。

## 信頼できるソースの読み方

このテーマでは、実装上の正確さは公式ドキュメントを優先した。`GridSearchCV`、`RandomizedSearchCV`、探索手続きの構成要素はscikit-learn公式を基準にした[1]。Optunaの設計思想はKDD論文を主根拠にし、pruningなどのAPI挙動はOptuna公式ドキュメントで確認した[4][5]。LightGBMのearly stoppingは、バージョンにより引数が変わるため公式APIページを参照する[6]。

方法論としては、random searchの効率性はBergstra and Bengio、CV過学習・選択バイアスはCawley and Talbot、ハイパーパラメータの重要度差はProbstらを強い根拠として扱った[2][3][8]。これらは「どのツールを使うか」ではなく、「なぜ探索が難しいか」「なぜCV最高値を過信できないか」を支える文献である。

避けるべき読み方は、OptunaやBayesian optimizationを使えば常にrandom searchより良い、と断定することである。探索空間が悪い、CVが壊れている、試行予算が少ない、目的関数がノイズだらけ、という条件では、どの最適化器でも信頼できる結論は出にくい。

## 日本語ソースで確認した点

日本語では、Optuna日本語ドキュメントで、Optunaが機械学習向けの自動ハイパーパラメータ最適化フレームワークであり、define-by-run APIにより動的に探索空間を構築できることを確認した[9]。ただし、この日本語版は翻訳対象リビジョンや継続更新について注意書きがあるため、APIの最新挙動は英語公式ドキュメントも併読する。

Microsoft Learn日本語版では、Databricks / MLflow文脈でOptunaを使う手順、目的関数内で探索空間を定義し、複数trialで最適化する流れを確認した[10]。これはエンタープライズ実装例として有用だが、CV過学習やKaggleのleaderboard過適合の中心根拠にはしない。

KIKAGAKUの日本語教材では、ハイパーパラメータがモデルの挙動を制御する値であり、交差検証と組み合わせて調整するという初学者向け整理を確認した。日本語資料は用語確認と導入説明として有用だが、random searchの効率性、CV選択バイアス、early stoppingの理論的注意点は英語論文・公式資料で補った。

## 限界と未解決問題

- Bayesian optimization、TPE、Gaussian process、Hyperband、ASHA、multi-fidelity optimizationの詳細は、このノートでは扱い切れていない。
- OptunaのデフォルトsamplerやAPIはバージョンで変わる可能性がある。実装時は利用中のOptunaバージョンの公式ドキュメントを確認する必要がある。
- Kaggleではpublic LBへの過適合もチューニングの一部として起こるが、このノートでは主にローカルCVへの過学習を扱った。
- neural networkのearly stoppingでは、optimizer、learning rate scheduler、checkpoint、validation frequency、batch sizeが絡むため、GBDTより設計が複雑になる。
- CVスコア差が非常に小さい場合、チューニングによる改善なのかseed差なのかを分けるには、repeated CVや複数seed評価が必要になる。

## 次に学ぶべき概念

- nested cross validation
- Bayesian optimization
- Tree-structured Parzen Estimator (TPE)
- Hyperband / Successive Halving
- pruning in Optuna
- multi-fidelity optimization
- search space design
- log-uniform distribution
- out-of-fold prediction
- CVスコアの不確実性
- public LB overfitting
- model selection bias
- learning curve / validation curve
- early stopping patience
- experiment tracking / MLflow

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[CatBoostの基礎]]
- [[GBDTモデル比較]]
- [[LightGBMの基礎]]
- [[Optunaでの探索設計]]
- [[XGBoostの基礎]]

今後の作成候補:

- モデル・チューニングサブMOC
- hyperparameter tuningの基礎の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「モデル・チューニング」にこのノートを配置済み。
- 保存先: `50_モデル・チューニング/hyperparameter tuningの基礎.md`
- 将来、同カテゴリのノートが増えた場合は モデル・チューニングサブMOC を作る。

## 参考文献

[1] scikit-learn developers. "3.2. Tuning the hyper-parameters of an estimator." scikit-learn User Guide. https://scikit-learn.org/stable/modules/grid_search.html

[2] Bergstra, J., & Bengio, Y. (2012). "Random Search for Hyper-Parameter Optimization." *Journal of Machine Learning Research*, 13, 281-305. https://jmlr.org/papers/v13/bergstra12a.html

[3] Cawley, G. C., & Talbot, N. L. C. (2010). "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation." *Journal of Machine Learning Research*, 11, 2079-2107. https://www.jmlr.org/papers/v11/cawley10a.html

[4] Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). "Optuna: A Next-generation Hyperparameter Optimization Framework." *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2623-2631. https://doi.org/10.1145/3292500.3330701

[5] Optuna developers. "optuna.pruners." Optuna Documentation. https://optuna.readthedocs.io/en/stable/reference/pruners.html

[6] Microsoft Corporation. "lightgbm.early_stopping." LightGBM Documentation. https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.early_stopping.html

[7] Prechelt, L. (1998). "Early Stopping - But When?" *Neural Networks: Tricks of the Trade*, Lecture Notes in Computer Science, 55-69. https://doi.org/10.1007/3-540-49430-8_3

[8] Probst, P., Boulesteix, A.-L., & Bischl, B. (2019). "Tunability: Importance of Hyperparameters of Machine Learning Algorithms." *Journal of Machine Learning Research*, 20(53), 1-32. https://jmlr.org/papers/v20/18-444.html

[9] Optuna contributors. "Optuna: ハイパーパラメータ最適化フレームワーク." Optuna日本語ドキュメント. https://docs-ja.optuna.org/

[10] Microsoft Learn. "Optuna を使用したハイパーパラメーターの調整 - Azure Databricks." https://learn.microsoft.com/ja-jp/azure/databricks/machine-learning/automl-hyperparam-tuning/optuna

## 更新ログ

- 2026-04-30: 初版作成。grid search、random search、Optuna、early stopping、CV過学習、関連ノート、MOC更新候補を整理した。
