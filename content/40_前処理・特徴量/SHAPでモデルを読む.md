---
title: "SHAPでモデルを読む"
description: "SHAP値で特徴量の寄与、相互作用、外れた予測を読み、特徴量改善やリーク検出に活かすための実践メモ。"
aliases:
  - "SHAPでモデルを読む"
  - "SHAP値"
  - "SHAPによるモデル解釈"
tags:
  - vault/データサイエンスとkaggle
  - 種別/リサーチノート
  - 分野/機械学習
  - 分野/Kaggle
research_question: "SHAP値で特徴量の寄与、相互作用、外れた予測を分析し、特徴量改善やリーク検出にどう活かせばよいか。"
source_policy: "SHAP原論文、Tree SHAP論文、SHAP公式ドキュメント、特徴依存・Permutation importance・データリークに関する査読論文または公式資料を優先し、日本語ではIBMのデータ漏洩解説と国内のSHAP実装解説を補助的に確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# SHAPでモデルを読む

## このノートの問い

SHAP値を、単なる「特徴量重要度ランキング」ではなく、モデルが各行をどう予測したか、どの特徴量の組み合わせで挙動が変わるか、どの予測が外れているかを読む道具として使う。特に Kaggle やテーブルデータ分析で、特徴量改善、不要特徴量の整理、外れた予測の原因探索、target leakage の検出にどうつなげるかを整理する。

## 先に要点

- SHAP は、各予測に対して「基準値から予測値までの差」を特徴量ごとの寄与に分解する手法である。原論文は、加法的な特徴量寄与の枠組みで望ましい性質を満たす一意な解として SHAP を位置づけた[1]。
- 1行ごとの説明では waterfall plot や force plot、全体傾向では beeswarm plot、特徴量ごとの形では scatter/dependence plot、木モデルの相互作用では SHAP interaction values を使うと読みやすい[4][5]。
- 平均絶対 SHAP 値は「その学習済みモデルがそのデータ上でどの特徴量に大きく反応したか」であり、特徴量そのものの因果効果や業務上の重要度ではない[1][7]。
- リーク特徴量は、CV や holdout 上で異常に強い SHAP 寄与、予測時には存在しない情報、時間的に未来の情報、fold ごとに不自然に安定した強い寄与として現れやすい。scikit-learn も、予測時に使えない情報をモデル構築に使うことを data leakage として警告している[9]。
- 相関した特徴量が多いと、寄与の分配は不安定になりやすい。Kernel SHAP などは独立性仮定や背景データの選び方に影響され、特徴量依存が強い場合には誤解を招くことがある[6]。
- SHAP はモデルデバッグの道具であって、最後の判断基準ではない。必ず CV、holdout、Permutation importance、アブレーション、時系列・group split、業務知識と合わせて読む[7][9]。

## 背景

Kaggle では LightGBM、XGBoost、CatBoost、Random Forest などの木系モデルを使うことが多い。これらは高精度だが、線形回帰の係数のように単純には読めない。そこで、予測後に「どの特徴量が、どの方向に、どのサンプルで効いたか」を確認する後付け解釈が必要になる。

SHAP が便利なのは、個別予測の分解と全体傾向の集約を同じ値から見られる点である。1行ごとの SHAP 値を集めれば全体の beeswarm や bar plot になり、1特徴量だけを見れば dependence plot になり、木モデルでは interaction values によって特徴量ペアの相互作用も見られる[2][4][5]。

ただし、SHAP は「モデルの説明」であって「現実世界の説明」ではない。モデルがリーク特徴量を使っていれば、SHAP はそのリークを正直に強い寄与として表示する。モデルが相関代理変数を使っていれば、SHAP はその代理変数の寄与を表示する。したがって、SHAP はモデルを信じるためではなく、モデルの怪しい使い方を見つけるために読む。

## 基本概念

**SHAP値**

SHAP値は、あるサンプル \(x\) の予測 \(f(x)\) を、背景データに対する期待予測 \(E[f(X)]\) と特徴量ごとの寄与 \(\phi_j\) に分ける。

$$
f(x) = E[f(X)] + \sum_{j=1}^{p} \phi_j
$$

ここで \(\phi_j > 0\) なら、その特徴量はそのサンプルの予測を基準値より押し上げ、\(\phi_j < 0\) なら押し下げる。分類モデルでは、説明対象が確率なのか log odds なのか、`model_output` やリンク関数によって単位が変わるため、図を読む前に確認する必要がある[4]。

**局所説明と大域説明**

局所説明は「この1件の予測をなぜそうしたか」を見る。waterfall plot は、基準値から最終予測まで、各特徴量がどの順に押し上げ・押し下げたかを表示する[5]。大域説明は、局所説明を多くの行で集約して「モデル全体がどんな特徴量に反応しているか」を見る。beeswarm plot は、各点を1サンプルとして、横軸に SHAP 値、色に特徴量値を置くため、重要度、方向、分布、外れた寄与を同時に読める[5]。

**相互作用**

SHAP interaction values は、特徴量の主効果と特徴量ペアの相互作用を分けて表す。SHAP 公式ドキュメントでは、相互作用行列の対角成分が主効果、非対角成分が特徴量ペアの相互作用として説明されている[4]。たとえば「年齢が高いときだけ血圧の寄与が大きい」「価格帯が高い物件だけ面積の寄与が変わる」といった読み方に使える。

**背景データ**

SHAP値は、欠けた特徴量をどう周辺化するか、つまり背景データをどう置くかに依存する。TreeExplainer でも、特徴量依存をどう扱うかを `interventional`、`tree_path_dependent` などで選ぶ設計になっている[4]。背景データが train 全体なのか、fold の train 部分なのか、推論対象に近いサンプルなのかによって説明が変わる。

## 主要論点

### 1. まず平均絶対SHAP値で「モデルが見ているもの」を見る

最初は `mean(abs(shap_value))` の bar plot や beeswarm plot で、モデルが大きく反応している特徴量を確認する。これは、従来の impurity-based importance よりも個別予測に基づく読み方ができる一方、あくまで学習済みモデルの挙動を要約した値である[1][2]。

実務では次の順で見るとよい。

1. 上位特徴量が、予測時に本当に利用可能か確認する。
2. 上位特徴量が、ドメイン知識から見て自然か確認する。
3. CV fold ごとに上位特徴量が極端に入れ替わらないか確認する。
4. train と validation で SHAP 分布が大きく違わないか確認する。
5. 上位特徴量を落としたときに CV がどう変わるかアブレーションする。

ここで「スコアが高いから強い特徴量」ではなく、「モデルが強く使っているから、まず疑う特徴量」と読むのが重要である。

### 2. beeswarmで方向と分布を見る

beeswarm plot では、横軸が SHAP 値、色が特徴量値、点の密度がサンプル密度を表す[5]。高い値が赤、低い値が青のように表示される場合、赤い点が右に集まるなら「値が高いほど予測を押し上げる」、赤い点が左に集まるなら「値が高いほど予測を押し下げる」と読める。

Kaggle で特に見るべき形は次の通り。

| 形 | 読み方 | 次の作業 |
|---|---|---|
| 色が左右にきれいに分かれる | 単調な効果が強い | binning、log変換、単調制約を検討 |
| 同じ特徴量値なのに縦方向・横方向に広い | 相互作用が疑わしい | dependence plot で color を別特徴量にする |
| 少数の点だけ極端なSHAP値 | 外れた予測・外れ値・リーク候補 | 該当行を抽出して原データ確認 |
| 欠損が一方向に強い | 欠損自体が情報を持つ | 欠損フラグ、欠損発生理由を確認 |
| ID・日付・集計特徴量が最上位 | リークまたはsplit不整合の疑い | group/time split と予測時利用可能性を確認 |

### 3. dependence plotで特徴量改善の方向を探す

SHAP の scatter/dependence plot は、横軸に特徴量値、縦軸にその特徴量の SHAP 値を置く。公式ドキュメントでは、これは古典的な partial dependence plot を拡張したように、特徴量値に対するモデル依存を表示するものと説明されている[5]。

特徴量改善に使うときは、次のように読む。

- しきい値が見える: ある値を境に SHAP が急に変わるなら、binning やクリップ、ドメイン上の境界を検討する。
- 曲線が強い: 線形モデルでは表現しにくい非線形なので、木モデルに任せるか、log、sqrt、比率、rank などの変換を試す。
- 同じ x で SHAP が上下に割れる: color に別特徴量を指定し、相互作用を探す。
- 端の値だけ寄与が大きい: 外れ値処理、winsorize、欠損・異常コードの確認を行う。
- validation だけ形が違う: 分布シフト、fold設計、リーク、前処理差分を疑う。

この読み方は、[[分布を見る可視化]]、[[外れ値の見つけ方]]、[[外れ値処理とモデルへの影響]] と合わせると使いやすい。

### 4. interaction valuesで「組み合わせ」を読む

TreeExplainer は木モデル向けに高速な SHAP 計算を提供し、SHAP interaction values も扱える[2][4]。相互作用は、単独では弱い特徴量が、別の特徴量の条件下で強く効く場合に重要になる。

典型例は次の通り。

- 年齢 × 疾患歴: 高齢層でだけ疾患歴の寄与が強くなる。
- 地域 × 価格帯: 都市部と地方で面積や駅距離の寄与方向が変わる。
- ユーザー履歴 × 時間帯: ある時間帯だけ過去行動の効果が強くなる。
- 欠損フラグ × 元特徴量: 欠損していること自体と値の大きさが別々に効く。

相互作用を見つけたら、特徴量を増やす前に CV で再現性を確認する。相互作用はモデルが偶然拾った split 固有の癖でも起きるため、fold ごとの dependence plot や interaction ranking を比較する。

### 5. 外れた予測は「誤差 × SHAP」で読む

外れた予測を読むときは、予測誤差が大きい行だけを抽出して waterfall plot を見る。分類なら false positive、false negative、確信度が高い誤分類、回帰なら残差の絶対値が大きい行を優先する。

見るべき点は次の通り。

- 正解に反する方向へ強く押した特徴量は何か。
- その特徴量値は原データとして妥当か。
- 同じ特徴量が、正解例ではどう効いているか。
- その行は train/validation/test の分布から外れていないか。
- 予測時点で存在しない情報が混ざっていないか。

この作業は [[評価指標の選び方]]、[[precisionとrecall]]、[[F1-scoreの読み方]]、[[AUROCの読み方]]、[[AUPRCの読み方]] と組み合わせると、どの誤りを優先して改善するかを決めやすい。

### 6. リーク検出では「強すぎる説明」を疑う

Data leakage は、予測時には利用できない情報をモデル構築に使ってしまうことで、検証性能を過度に楽観的にする問題である[9]。IBM の日本語解説でも、ターゲット漏洩やトレーニング・テスト汚染により、検証上は高精度でも本番では性能が落ちると説明されている[10]。

SHAPでリークを疑うサインは次の通り。

| サイン | 例 | 確認方法 |
|---|---|---|
| 予測時に存在しない特徴量が上位 | 支払い完了後の情報、退会後の日数、未来集計 | 予測時点を1行ずつ定義する |
| IDや連番が強い | user_id、record_id、file_name | group split、ID除外、hash/頻度特徴の確認 |
| target encoding が強すぎる | 全データで作ったカテゴリ平均 | out-of-fold encoding に直す |
| validation でだけ異常に効く | foldに固有の時期・施設・商品 | fold別 SHAP とスコアを比較 |
| 欠損フラグが不自然に強い | ラベル確定後だけ埋まる列 | 欠損発生タイミングを確認 |

SHAP はリークを自動で断定しない。しかし「この特徴量を使ってモデルが勝っている」という痕跡は出す。怪しい特徴量を落として CV が大きく落ちるなら、その特徴量は強い。さらに、その特徴量が予測時に使えないならリークである。ここは [[CV設計とprivate LB再現]]、[[train validation testの役割]]、[[過学習の見つけ方]] と必ず合わせて確認する。

### 7. SHAPを特徴量選択に使うときの注意

SHAP 上位だけを残す特徴量選択は便利だが、危険もある。相関した特徴量では寄与が分散・代替されるため、片方だけが低く見えることがある。Aas らは、特徴量依存がある場合、Shapley値近似が現実的でないデータ点を含み、誤解を招くことがあると指摘している[6]。scikit-learn の permutation importance でも、相関特徴量では重要度が低く見える問題が説明されている[7]。

実践では、次のように使う。

- 低SHAP特徴量を一括削除する前に、特徴量グループ単位で落とす。
- fold ごとの SHAP ranking を見る。
- permutation importance と ablation を併用する。
- 予測性能だけでなく、推論コスト、欠損率、安定性、作成コストも見る。
- リーク疑いの高SHAP特徴量は「残す候補」ではなく「監査対象」にする。

## 信頼できるソースの読み方

SHAP の理論的な根拠は、Lundberg and Lee の NeurIPS 論文を基準に読む[1]。この論文は、SHAP を加法的特徴量寄与の統一枠組みとして定義し、局所精度や一貫性などの性質を議論している。

木モデルでの実装・相互作用・グローバル理解は、TreeExplainer 系の論文と公式ドキュメントを合わせて読む[2][4]。Nature Machine Intelligence 論文は、局所説明を多数集約してモデル全体を理解する使い方、相互作用、モニタリングへの応用を扱っている[2]。公式ドキュメントは、現在の API、`feature_perturbation`、`model_output`、plot の読み方を確認するために使う[4][5]。

限界については、特徴量依存を扱う Aas らの論文を重視する[6]。SHAP の可視化がきれいでも、相関・依存・背景データの選び方で寄与の意味が変わることを確認するためである。

リークや特徴量重要度の読み替えは、scikit-learn の公式資料を基準にする[7][9]。特に permutation importance は、holdout 上で「その特徴量を壊すとスコアがどれだけ落ちるか」を見るため、SHAP とは別角度の検証になる[7]。

## 日本語ソースで確認した点

日本語では、IBM の「機械学習におけるデータ漏洩とは」を確認した。ターゲット漏洩、トレーニングとテストの汚染、将来情報、不適切な前処理、異常に高い性能など、SHAPでリーク候補を疑う観点と整合する説明がある[10]。

SHAPそのものの日本語解説としては、国内の実装解説記事を補助的に確認した。S-Analysis の記事は、SHAPを「モデルの予測結果に対する各変数の寄与を見る手法」として説明し、回帰モデルや画像データでの可視化例を示している[8]。ただし、実装ブログは環境やライブラリ版に依存するため、APIの正確性は SHAP 公式ドキュメントで確認する。

日本語ソースは、用語確認と初学者向け説明の補助として使い、主要主張は原論文・公式ドキュメント・査読論文・公式資料に寄せた。

## 限界と未解決問題

- SHAP は因果効果ではない。ある特徴量の SHAP 値が大きくても、その特徴量を操作すれば予測対象が変わるとは限らない。これは [[相関と因果の違い]] と同じ問題である。
- 背景データの選び方で値が変わる。train 全体、fold train、代表サンプル、推論対象に近い集団のどれを使うかを記録する必要がある。
- 相関特徴量では寄与の分配が不安定になる。代理変数、重複特徴量、集計特徴量が多い Kaggle では特に注意する。
- 高次相互作用は可視化しきれない。ペア相互作用で見えるものは一部であり、複数特徴量の条件付き挙動は別途検証が必要である。
- SHAP計算は重い場合がある。大規模データではサンプリング、TreeExplainer、近似計算、代表サンプルの選び方を検討する。
- 説明がもっともらしいことと、モデルが本番で安定することは別である。必ず CV、private LB、holdout、時系列検証で確認する。

## 次に学ぶべき概念

- Shapley value
- Tree SHAP / TreeExplainer
- Kernel SHAP
- background dataset / masker
- SHAP beeswarm plot
- SHAP dependence plot
- SHAP interaction values
- permutation importance
- partial dependence plot
- individual conditional expectation
- target leakage / data leakage
- out-of-fold target encoding
- adversarial validation
- feature ablation
- model monitoring

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[data leakageの基本]]
- [[feature importanceの読み方]]
- [[カテゴリ変数の可視化]]
- [[カテゴリ変数エンコーディング]]
- [[テキスト特徴量の入口]]

今後の作成候補:

- 前処理・特徴量サブMOC
- SHAPでモデルを読むの実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「前処理・特徴量」にこのノートを配置済み。
- 保存先: `40_前処理・特徴量/SHAPでモデルを読む.md`
- 将来、同カテゴリのノートが増えた場合は 前処理・特徴量サブMOC を作る。

## 参考文献

[1] Lundberg, S. M., & Lee, S.-I. (2017). "A Unified Approach to Interpreting Model Predictions." *Advances in Neural Information Processing Systems 30*. https://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions

[2] Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). "From local explanations to global understanding with explainable AI for trees." *Nature Machine Intelligence*, 2, 56-67. DOI: https://doi.org/10.1038/s42256-019-0138-9

[3] Shapley, L. S. (1953). "A Value for n-Person Games." In *Contributions to the Theory of Games II*. Princeton University Press. https://www.rand.org/pubs/papers/P0295.html

[4] SHAP developers. "shap.TreeExplainer." SHAP latest documentation. https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html

[5] SHAP developers. "beeswarm plot / scatter plot / waterfall plot." SHAP documentation. https://shap.readthedocs.io/en/stable/example_notebooks/api_examples/plots/beeswarm.html / https://shap.readthedocs.io/en/stable/generated/shap.plots.scatter.html / https://shap.readthedocs.io/en/latest/generated/shap.plots.waterfall.html

[6] Aas, K., Jullum, M., & Løland, A. (2021). "Explaining individual predictions when features are dependent: More accurate approximations to Shapley values." *Artificial Intelligence*, 298, 103502. DOI: https://doi.org/10.1016/j.artint.2021.103502

[7] scikit-learn developers. "Permutation feature importance." scikit-learn User Guide. https://scikit-learn.org/stable/modules/permutation_importance.html

[8] S-Analysis. "機械学習モデルを解釈するSHAP." https://data-analysis-stats.jp/機械学習/機械学習モデルを解釈するshap/

[9] scikit-learn developers. "Common pitfalls and recommended practices: Data leakage." scikit-learn User Guide. https://scikit-learn.org/stable/common_pitfalls.html#data-leakage

[10] IBM. "機械学習におけるデータ漏洩とは." IBM Think. https://www.ibm.com/jp-ja/think/topics/data-leakage-machine-learning

## 更新ログ

- 2026-04-30: 初版作成。SHAP値による寄与、相互作用、外れた予測、特徴量改善、リーク検出の読み方を整理。
