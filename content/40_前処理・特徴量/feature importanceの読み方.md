---
title: "feature importanceの読み方"
description: "gain、split、permutation importance、SHAPの違いを整理し、特徴量重要度を因果効果として誤読しないための見方をまとめる。"
aliases:
  - "feature importanceの読み方"
  - "特徴量重要度の読み方"
  - "特徴量重要度"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - topic/機械学習
  - topic/モデル解釈
research_question: "gain、split、permutation importance、SHAPは何を測っており、どのように読めば因果効果と誤解せずに使えるか。"
source_policy: "勾配ブースティング系ライブラリの公式ドキュメント、Permutation ImportanceとSHAPの原著・方法論論文、解釈可能機械学習の教科書的資料、日本語の公式・書籍情報を優先して確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# feature importanceの読み方

## このノートの問い

gain、split、permutation importance、SHAP は、どれも「特徴量が重要か」を見せる道具に見える。しかし実際には、木の分割でどれだけ使われたか、損失やスコアがどれだけ落ちるか、個別予測をどのように加法分解するか、という別々の量を測っている。このノートでは、それぞれの定義と読み方を整理し、feature importance を「その特徴量を操作すれば目的変数が変わる」という因果効果として誤読しないための実務的な見方をまとめる。

## 先に要点

- feature importance は単一の概念ではない。LightGBM の `split` は特徴量が分割に使われた回数、`gain` はその特徴量を使った分割の利得合計であり、同じモデルでも順位が変わりうる[1]。
- XGBoost でも `weight`、`gain`、`cover`、`total_gain`、`total_cover` は別々の定義を持つ。プロットを見る前に「何の importance_type か」を確認する必要がある[2]。
- permutation importance は、ある特徴量をシャッフルしてモデルスコアがどれだけ下がるかを測る。任意のモデルに使えるが、評価データ、評価指標、相関特徴量、モデル自体の性能に強く依存する[3]。
- SHAP は個別予測を基準値からの特徴量寄与に分解する方法で、グローバル重要度はしばしば各特徴量の絶対 SHAP 値平均として要約される。ただし、それは「予測への寄与」の要約であって、介入効果そのものではない[5][6]。
- 重要度は「そのモデルが、そのデータ分布と検証設定のもとで、どの特徴量に依存していたか」を読む道具である。特徴量が原因であること、施策で動かせば結果が改善すること、外部環境でも同じ順位になることは保証しない[3][4][7]。
- Kaggle では、feature importance はリーク検出、モデルの癖の確認、特徴量エンジニアリングの方向づけに役立つ。一方で、施策判断や因果説明には [[相関と因果の違い]] の観点で別に検証する必要がある。

## 背景

Kaggle やテーブルデータ分析では、LightGBM、XGBoost、CatBoost、Random Forest などの木系モデルを使ったあとに `feature_importances_` や importance plot を見ることが多い。上位に来た特徴量を見ると「この特徴量が目的変数を動かしている」と言いたくなる。しかし、モデル解釈で得られる重要度は、基本的には予測関数のふるまいを要約したものであり、データ生成過程の因果構造を直接復元するものではない。

たとえば「解約直前の問い合わせ回数」が解約予測で高い重要度を持つことはありえる。だが、問い合わせ回数を減らせば解約が減るとは限らない。問い合わせは不満の原因ではなく、不満の結果または兆候かもしれない。予測に効く特徴量と、介入すべき原因は一致することもあるが、同じものとして扱うと施策を誤る。

したがって、feature importance を読むときは、まず「どの重要度か」を確認し、次に「どのデータ・どの指標・どのモデルに対する依存度か」を確認し、最後に「因果の主張にしていないか」を点検するのが安全である。

## 基本概念

### split / weight

`split` importance は、特徴量が木の分割条件として使われた回数である。LightGBM の公式ドキュメントは、`split` を「その特徴量がモデル内で使われた回数」、`gain` を「その特徴量を使った分割の利得合計」と説明している[1]。XGBoost では同種の「使われた回数」は `weight` と呼ばれる[2]。

`split` は直感的で高速に出せるが、分割回数が多いことと予測性能への貢献が大きいことは同じではない。細かい分割に何度も使われる特徴量は上位に出やすい一方、少数回しか使われなくても大きな損失減少をもたらす特徴量は過小評価されることがある。

### gain

`gain` importance は、その特徴量を使った分割によって目的関数がどれだけ改善したかを集計する。LightGBM では `gain` は「その特徴量を使った split の total gains」、XGBoost では `gain` は「その特徴量が使われた分割の平均 gain」、`total_gain` は合計 gain として定義される[1][2]。

`gain` は「分割の質」に近い量なので、Kaggle の木系モデルでは `split` より実感に合うことが多い。ただし、学習データ上の木構造から計算されるため、過学習やリーク特徴量の影響をそのまま受ける。高 cardinality の特徴量や、目的変数に近すぎる特徴量があると、モデルがそれを便利に使って高い gain を出すことがある。

### permutation importance

Permutation importance は、学習済みモデル \(m\)、評価データ \(D\)、スコア \(s\) を決めたうえで、特徴量 \(j\) の列をランダムにシャッフルし、スコア低下を重要度とする方法である。scikit-learn は、特徴量の値をシャッフルしたときのモデルスコア低下として定義し、任意の fitted estimator に使えるモデル検査手法だと説明している[3]。

大きいほど「その特徴量の情報を壊すと、この評価データ上でモデル性能が落ちる」と読める。式で書けば、スコアが大きいほど良い指標の場合、反復回数 \(K\) に対して次のように要約できる。

$$
i_j = s - \frac{1}{K}\sum_{k=1}^{K}s_{k,j}
$$

ここで \(s_{k,j}\) は、特徴量 \(j\) を \(k\) 回目にシャッフルしたデータでのスコアである[3]。

### SHAP

SHAP は、協力ゲーム理論の Shapley value を使って、個別予測を「基準値 + 各特徴量の寄与」に加法分解する枠組みである。Lundberg and Lee は、複数の説明手法を additive feature attribution methods として統一し、望ましい性質を満たす解として SHAP を提示した[5]。TreeSHAP 系の研究では、木モデルに対する高速計算と、個別説明を集約したグローバル理解が整理されている[6]。

SHAP のグローバルな feature importance は、多くの場合、各特徴量について \(|\mathrm{SHAP}|\) をサンプル平均した値としてプロットされる。SHAP 公式ドキュメントの bar plot も、グローバル重要度を各特徴量の平均絶対 SHAP 値として示す[7]。これは「その特徴量が予測値をどれだけ動かしたか」の平均的な大きさであり、方向を見るには beeswarm、dependence plot、個別 SHAP 値を見る必要がある。

## 主要論点

### 1. まず「何を測った重要度か」を読む

同じ feature importance という名前でも、測っている対象は違う。

| 種類 | 何を測るか | 強いところ | 注意点 |
|---|---|---|---|
| split / weight | 分割に使われた回数 | 木がどの特徴量を頻繁に使ったかがすぐ分かる | 回数であり、性能貢献の大きさではない |
| gain / total_gain | 分割による目的関数改善 | 木モデル内での損失改善に近い | 学習データ・木構造・過学習・リークの影響を受ける |
| permutation importance | 特徴量を壊したときのスコア低下 | 任意のモデル、任意の評価指標に使える | 相関特徴量、評価データ、指標、乱数に依存する |
| SHAP importance | 個別予測への寄与の大きさの集約 | ローカル説明とグローバル要約をつなげやすい | 寄与の大きさであり、因果効果ではない |

`split` と `gain` の順位が違うときは、「よく使われる特徴量」と「使われたときに大きく効く特徴量」が違うと考える。たとえば、ID に近いカテゴリ特徴が多くの枝で使われる場合は `split` が高くなりやすい。一方で、少数の上位分割で強く効く特徴量は `gain` が高くなりやすい。

### 2. permutation importance は「汎化性能への依存」を見やすい

Permutation importance は validation や test 上で計算できるため、木の内部統計だけを見る重要度よりも、[[汎化性能とは何か]] に近い問いを立てやすい。scikit-learn は、ホールドアウトセットで permutation importance を計算すると、検査対象モデルの汎化性能に貢献している特徴量を見やすいと説明している[3]。

ただし、scikit-learn は同時に、低性能なモデルで低重要度に見える特徴量が、良いモデルでは重要になりうるため、重要度を見る前にモデルの予測性能を評価すべきだと警告している[3]。つまり、permutation importance は「特徴量そのものの本質的価値」ではなく、「この学習済みモデルが、この評価データとスコアでどれだけその特徴量に依存しているか」である。

### 3. 相関特徴量があると重要度は分散・希釈される

相関した特徴量が複数あると、importance の読み方は難しくなる。scikit-learn は、強く相関した特徴量では、一方をシャッフルしてもモデルがもう一方から情報を得られるため、両方の permutation importance が低く見えることがあると説明している[3]。Molnar も、相関特徴量があると permutation によって非現実的なデータ点が作られたり、重要度が相関特徴量間で分割されたりすると整理している[4]。

実務では、次のように読む。

- 似た特徴量群があるなら、個別順位だけでなくグループ単位で見る。
- 重要度が低いから不要と即断せず、相関先に情報が移っていないか確認する。
- 欠損フラグ、集計特徴、ターゲットエンコーディング、時系列ラグのような派生特徴では、元特徴量と派生特徴量のどちらに重要度が出ているかを見る。
- 相関が強い特徴群を削ると、残った代表特徴の重要度が上がることがある。

この点は [[相関の読み方]] と接続して考えるとよい。相関は「同じ情報を共有している」可能性を示すが、importance はその情報をモデルがどう使ったかを示す。

### 4. impurity / gain 系は高 cardinality や過学習に注意する

木の内部統計に基づく重要度は高速で便利だが、訓練データへの当てはまりを強く反映する。scikit-learn は、木の impurity-based importance が高 cardinality 特徴量を過大評価しうること、また訓練統計に基づくため汎化性能を反映しないことがあると警告している[3]。これは LightGBM や XGBoost の `gain` と完全に同じ定義ではないが、「木の内部で分割しやすい特徴量が、汎化に効く特徴量とは限らない」という注意は共通している。

Kaggle では、異常に高い `gain` や `split` を示す特徴量があれば、まずリークを疑う。たとえば目的変数を事後的に反映した特徴、fold の切り方で漏れた集計値、未来情報を含む時系列特徴は、importance では非常に強く見えることがある。importance はリークを見抜く診断にも使えるが、リークがある状態の importance を「現実に重要な要因」と読むのは危険である。

### 5. SHAP は「方向」と「局所性」を合わせて読む

SHAP の利点は、単なる順位だけでなく、個別予測ごとの寄与を持つ点にある。平均絶対 SHAP 値の棒グラフだけを見ると permutation importance と似たランキングに見えるが、SHAP は各サンプルで「この特徴量が予測を上げたか下げたか」を確認できる。

一方で、平均絶対 SHAP 値は符号を消す。ある特徴量が、低い値では予測を下げ、高い値では予測を上げる場合、絶対値平均では「重要」と出るが、方向は分からない。方向や非線形性を見るには、SHAP beeswarm、dependence plot、PDP/ALE などを併用する必要がある。

また、SHAP 値は特徴量間の依存関係や背景データの扱いに依存する。Janzing らは、特徴関連度の定量化は因果的な問題を含むと論じ、特徴量を「存在しない状態」にする操作の意味づけが単純ではないことを指摘している[8]。したがって、SHAP の見た目が説得的でも、「この特徴量を操作すれば SHAP の向きに結果が変わる」とは言えない。

### 6. feature importance は因果効果ではない

Feature importance が高いとは、主に「モデルが予測に使った」「壊すとスコアが落ちた」「予測値への寄与が大きかった」という意味である。因果効果は「その特徴量へ介入したとき、結果がどう変わるか」という別の問いである。両者は次のように違う。

| 観点 | feature importance | 因果効果 |
|---|---|---|
| 問い | モデルは何に依存して予測したか | \(X\) を介入で変えると \(Y\) はどう変わるか |
| 主な評価 | 予測スコア、損失、予測値寄与 | 介入、反事実、平均処置効果など |
| 必要な前提 | 学習済みモデル、評価データ、指標 | 識別仮定、交絡調整、実験または準実験設計 |
| 誤読例 | 重要度が高いから原因だ | 予測に効くから施策対象にすべきだ |

たとえば、年齢が疾病リスク予測で高い重要度を持つことは自然だが、年齢は通常の施策で操作できない。郵便番号が購買予測で高い重要度を持つ場合も、それは地域、所得、店舗距離、広告配信履歴などの代理変数かもしれない。Feature importance は「どこに情報があるか」を示すが、「どこを動かすべきか」は別途、因果推論・実験・ドメイン知識で判断する。

## 信頼できるソースの読み方

このテーマでは、まずライブラリ公式ドキュメントを確認する。`gain`、`split`、`weight`、`cover` のような名称は実装ごとに意味が違うため、LightGBM や XGBoost の公式定義を一次資料として扱うのが安全である[1][2]。

Permutation importance については、scikit-learn の公式ドキュメントが実装上の定義、ホールドアウトで計算する意義、相関特徴量での注意をまとめている[3]。Molnar の解釈可能機械学習の資料は、相関特徴量、条件付き重要度、グループ単位の読み方を確認する補助資料として使える[4]。

SHAP については、Lundberg and Lee の原著、TreeSHAP の論文、SHAP 公式ドキュメントを分けて読む。原著は理論的な位置づけ、TreeSHAP 論文は木モデルでの高速計算とローカル説明からグローバル理解への接続、公式ドキュメントは実装上のプロット解釈を確認するために使う[5][6][7]。

最後に、feature importance を因果効果と混同しないためには、解釈可能機械学習の資料だけでなく、因果推論の考え方も必要になる。特に「特徴量を消す・シャッフルする・未知にする」という操作が、現実の介入と同じではない点を押さえる。

## 日本語ソースで確認した点

日本語では、Microsoft Learn の ML.NET ドキュメントが「順列特徴量の重要度」を、各特徴が予測に対して行う相対的な貢献度として説明し、モデル予測の解釈に使う方法を紹介している[9]。これは実装者向けの公式資料として、PFI の基本的な位置づけを確認するのに使える。

また、技術評論社の『機械学習を解釈する技術』の目次では、Permutation Feature Importance、Grouped Permutation Feature Importance、SHAP、そして「特徴量重要度は因果関係として解釈できるか？」が独立した論点として扱われている[10]。本文そのものをここでは参照していないが、日本語で学ぶ導線として、PFI・PD・ICE・SHAP と因果誤読の注意が同じ文脈で整理されていることを確認した。

日本語の無料一次資料だけで、gain、split、PFI、SHAP、因果誤読までを一貫して厳密に扱う資料は限られる。そのため、定義と注意点は英語の公式ドキュメント・論文を主根拠とし、日本語資料は用語確認と学習導線として補助的に扱った。

## 限界と未解決問題

- Feature importance の順位は、モデル、前処理、特徴量セット、fold、評価指標、サンプル分布で変わる。1回の学習結果だけで安定した知見とみなすのは危険である。
- 相関特徴量や派生特徴量が多い場合、個別特徴量の順位は解釈しにくい。グループ単位の PFI、特徴量クラスタ、代表特徴への整理が必要になることがある。
- SHAP の背景データや特徴量依存の扱いは、説明の意味を変える。実装のデフォルトを理解せずに図だけを読むと誤解しやすい。
- 高い importance は、リーク、欠損パターン、収集プロセス、選択バイアス、代理変数を反映していることがある。重要度が高いほど、むしろデータ生成過程を確認する価値が高い。
- 施策判断には、feature importance だけでなく、A/B テスト、自然実験、DAG、交絡調整、ドメイン知識が必要である。

## 次に学ぶべき概念

- Permutation Feature Importance
- SHAP value
- TreeSHAP
- Partial Dependence Plot
- Accumulated Local Effects
- Individual Conditional Expectation
- Model reliance
- Grouped permutation importance
- データリーク
- 因果推論における介入と反事実

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[SHAPでモデルを読む]]
- [[data leakageの基本]]
- [[カテゴリ変数の可視化]]
- [[カテゴリ変数エンコーディング]]
- [[テキスト特徴量の入口]]

今後の作成候補:

- 前処理・特徴量サブMOC
- feature importanceの読み方の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「前処理・特徴量」にこのノートを配置済み。
- 保存先: `40_前処理・特徴量/feature importanceの読み方.md`
- 将来、同カテゴリのノートが増えた場合は 前処理・特徴量サブMOC を作る。

## 参考文献

[1] Microsoft/LightGBM. "lightgbm.plot_importance." LightGBM documentation. https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.plot_importance.html

[2] XGBoost Developers. "Python API Reference." XGBoost documentation. https://xgboost.readthedocs.io/en/stable/python/python_api.html

[3] scikit-learn developers. "Permutation feature importance." scikit-learn User Guide. https://scikit-learn.org/stable/modules/permutation_importance.html

[4] Molnar, C. "Permutation Feature Importance." Interpretable Machine Learning. https://christophm.github.io/interpretable-ml-book/feature-importance.html

[5] Lundberg, S. M., & Lee, S.-I. (2017). "A Unified Approach to Interpreting Model Predictions." Advances in Neural Information Processing Systems 30. https://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions

[6] Lundberg, S. M., Erion, G., Chen, H., et al. (2020). "From local explanations to global understanding with explainable AI for trees." Nature Machine Intelligence, 2, 56-67. https://doi.org/10.1038/s42256-019-0138-9

[7] SHAP documentation. "bar plot." https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/bar.html

[8] Janzing, D., Minorics, L., & Blobaum, P. (2020). "Feature relevance quantification in explainable AI: A causal problem." Proceedings of AISTATS 2020, PMLR 108. https://proceedings.mlr.press/v108/janzing20a.html

[9] Microsoft Learn. "順列特徴量の重要度を使用してモデル予測を解釈する." https://learn.microsoft.com/ja-jp/dotnet/machine-learning/how-to-guides/explain-machine-learning-model-permutation-feature-importance-ml-net

[10] 技術評論社. "機械学習を解釈する技術." https://gihyo.jp/book/2021/978-4-297-12226-3

## 更新ログ

- 2026-04-30: 初版作成。gain、split、permutation importance、SHAP の違いと因果効果との区別を整理した。
