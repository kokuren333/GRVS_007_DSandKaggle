---
title: "seed averagingと安定性"
description: "乱数seed違いのモデルを平均する理由、安定性、計算コスト、CV改善幅の読み方をKaggle実務向けに整理する。"
aliases:
  - "seed averagingと安定性"
  - "seed average"
  - "multi-seed averaging"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - 分野/Kaggle
  - 分野/機械学習評価
research_question: "乱数seed違いのモデルを平均する理由、安定性、計算コスト、CV改善幅をどう整理すればよいか。"
source_policy: "アンサンブルと分散低減は原論文・公式ドキュメントを優先し、seed変動とCV不確実性は査読論文・MLSys/ACL系文献を確認する。日本語ではIBMとGoogle Developersの日本語公式・準公式解説で用語と一般説明を確認する。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# seed averagingと安定性

## このノートの問い

Kaggleやテーブルデータ実務で、同じ特徴量・同じハイパーパラメータのモデルを乱数seedだけ変えて複数回学習し、予測を平均することがある。なぜそれでCVやLBが改善するのか。どの程度「安定化」すると考えてよいのか。計算コストに見合うのか。CV改善幅をどこまで信用すべきか。

## 先に要点

- seed averagingは、同じ学習手順から出る「少し違うモデル」の予測を平均し、個々のseedに由来するばらつきをならす単純なアンサンブルである。平均化型アンサンブルは、個別モデルの弱点や分散を相殺して汎化・頑健性を改善しうる[1][2]。
- 効きやすいのは、ニューラルネット、LightGBM/CatBoostなどのサンプリング・特徴量サブサンプリング・初期化・データ順序に乱数が入るモデルである。LightGBMやCatBoostの公式ドキュメントにも、bagging、feature_fraction、random_seedなどの乱数に関わるパラメータが明示されている[8][9]。
- ただし、seed averagingは主に分散を下げる方法であり、CV設計ミス、data leakage、train/testの分布差、特徴量のバイアスは平均しても直らない。全モデルが同じ方向に外すなら、平均も同じ方向に外す。
- 計算コストはほぼseed数倍になる。5 seedsなら学習時間・推論時間・保存容量はおおむね5倍で、並列化できる場合だけ実時間を短縮できる。
- CV改善幅は「平均CVが少し上がった」だけでは弱い。fold差、seed差、OOF予測の差、public LBとの差を見て、改善幅がノイズより十分大きいかを確認する。K-fold CVの分散推定には原理的な難しさがあり、単純な標準誤差を過信しない[6]。

## 背景

機械学習の学習結果は、データ、特徴量、ハイパーパラメータだけで決まるとは限らない。ニューラルネットでは重み初期化、ミニバッチ順序、dropout、データ拡張が変わる。GBDT系でもbagging、feature subsampling、カテゴリ処理、GPU実装の非決定性などが効くことがある。Bouthillierらは、機械学習ベンチマークではデータサンプリング、データ拡張、初期化、ハイパーパラメータ選択などの揺れを考慮すべきだと論じている[4]。

Kaggleでは、最終提出の安定性を上げるために、fold averaging、model averaging、seed averaging、stackingがよく使われる。seed averagingはその中でも実装が簡単で、既存の学習コードをseedループにするだけで試せる。一方で、同じモデルを何本も学習するため、性能改善が小さい場合は計算コストに見合わない。

## 基本概念

**seed averaging**

固定した特徴量、CV分割、モデル種類、ハイパーパラメータに対して、乱数seedだけを変えて複数のモデル \(f_1,\ldots,f_M\) を学習し、予測を平均する方法である。回帰なら

$$
\hat{y}(x)=\frac{1}{M}\sum_{m=1}^{M} f_m(x)
$$

分類なら、通常はクラスラベルではなく確率を平均する。

$$
\hat{p}(y=c \mid x)=\frac{1}{M}\sum_{m=1}^{M} p_m(y=c \mid x)
$$

**なぜ平均で安定するのか**

各モデルの誤差を「共通して間違う成分」と「seedによって揺れる成分」に分けて考えると、平均で減るのは後者である。誤差同士の相関が低いほど平均化の効果は大きい。完全に同じ予測を出すモデルを何本平均しても意味はない。Breimanのbaggingは、学習器が不安定なときにブートストラップ標本で作った複数モデルを集約して精度を改善する考え方を示した古典的研究であり、seed averagingも「少し違う学習結果を集約する」という点で同じ発想に近い[1]。

**fold averagingとの違い**

fold averagingは、CVの各foldで学習したモデルを平均する方法である。各モデルは学習データの一部が違う。seed averagingは、同じfold・同じ学習データでも乱数だけを変える。実務では「5fold x 3seeds = 15 models」のように組み合わせる。

**deep ensembleとの関係**

Lakshminarayananらのdeep ensemblesは、複数ニューラルネットの予測を組み合わせることで精度と不確実性推定を改善する手法として提案された[3]。Kaggleのseed averagingは、厳密な不確実性推定というより、同一設計の複数実行を平均してスコアと提出の揺れを下げる実務的な使い方が中心である。

## 主要論点

### 1. seed averagingで改善する理由

第一の理由は、個別seedの偶然の当たり外れをならすことである。Bethardは、random seedの安全な使い方として、複数モデルのアンサンブルやseed感度の測定を挙げる一方、単一seedを固定して再現性があるかのように扱うことや、seedだけを変えた分布を手法比較の根拠にすることには注意を促している[5]。

第二の理由は、平均化が予測をなめらかにすることである。分類確率の平均では、あるseedだけが極端に自信過剰な予測をしたとき、その影響が薄まる。特にlogloss、Brier score、AUC、RMSEのように確率や連続値の細かな順位・距離が効く指標では、ラベル多数決より確率平均のほうが自然である。

第三の理由は、Kaggleの最終提出では「最高seed」より「平均的に強い提出」のほうがprivate LBで崩れにくい場合があることだ。public LBやCVでたまたま良いseedを選ぶと、seed選択そのものが検証データに過適合する。平均はそのリスクを下げる。

### 2. 安定性は何で測るか

seed averagingの安定性は、単に平均CVが上がったかではなく、次の観点で見る。

| 観点 | 見るもの | 判断 |
|---|---|---|
| seed間のばらつき | 同じfold設計でseed別CVを並べる | seed差が大きいほど平均化の余地がある |
| fold間のばらつき | fold別スコア、worst fold | fold差が大きいならseedよりCV設計・データ分布を疑う |
| OOF予測の相関 | seed間のOOF予測相関 | 相関が低いほど平均効果が出やすい |
| public LBとの関係 | CV改善とpublic改善の方向 | publicだけ良いならpublic過適合を疑う |
| metric単位の改善 | 改善幅が実務上意味あるか | ノイズ以下なら採用根拠が弱い |

Bengio and Grandvaletは、K-fold CVの分散には普遍的な不偏推定量が存在しないことを示しており、foldスコアから単純に「標準誤差」を作って小差を断定する読み方には限界がある[6]。したがって、Kaggleでは「平均CV +0.0003」だけでなく、seed別・fold別の分布、LBとの整合、提出回数、特徴量差分の再現性を合わせて判断する。

### 3. CV改善幅の読み方

seed averagingの改善幅は、問題、metric、モデルの不安定性、予測相関によって変わる。一般式として、同じ分散 \(\sigma^2\)、平均相関 \(\rho\) の予測誤差を \(M\) 本平均したとき、平均誤差の分散は概念的に次の形で下がる。

$$
\mathrm{Var}(\bar{\epsilon})=
\sigma^2\left(\rho+\frac{1-\rho}{M}\right)
$$

\(\rho=0\) に近ければ本数を増やす効果が大きく、\(\rho=1\) に近ければほぼ効果がない。実際のモデルは独立ではなく相関が高いので、2本から5本に増やす改善は見えても、10本、20本では逓減しやすい。

CV改善幅を読むときの実務的な基準は次の通り。

- 1 seedから3 seedsで毎回同じ方向に改善するなら、seed averagingの効果はかなり見込みやすい。
- 3 seedsから5 seedsの改善が小さいなら、そこで止める候補になる。
- 改善幅がfold間標準偏差やseed別スコア差より小さいなら、採用理由は「性能向上」より「提出安定化」として扱う。
- public LBだけ改善し、CVが改善しないなら、seed平均の効果ではなくpublic subsetへの偶然適合かもしれない。
- CV設計が怪しい状態でseed数を増やしても、private再現性は上がらない。まず[[CV設計とprivate LB再現]]を確認する。

### 4. 計算コスト

seed averagingの最大の欠点はコストである。学習コストはおおむね

$$
\mathrm{cost} \approx \mathrm{folds} \times \mathrm{seeds} \times \mathrm{single\ training\ cost}
$$

となる。5fold x 5seedsなら25回学習である。推論も25モデル分になり、Notebook提出、メモリ、モデル保存、推論時間に効く。

コストを抑えるには、次の順で考える。

| 選択 | 向いている場面 | 注意 |
|---|---|---|
| まず1seedで特徴量・CVを固める | 探索段階 | seed平均で探索すると遅すぎる |
| 最終候補だけ3seeds | 多くのKaggle実務 | 改善幅と安定性を測る最低限の候補 |
| 重要提出だけ5seeds以上 | 上位争い、seed差が大きい課題 | 改善は逓減しやすい |
| fold数を減らしてseedを増やす | 学習が重いNNなど | CV推定の代表性が落ちることがある |
| 蒸留・軽量化 | 本番推論が重い場合 | Kaggle最終提出だけなら不要なことも多い |

### 5. モデル別の効きやすさ

| モデル | seed averagingの効きやすさ | 理由 |
|---|---|---|
| ニューラルネット | 高いことが多い | 初期化、ミニバッチ順序、dropout、augmentationが効く |
| LightGBM | 中程度 | bagging、feature_fraction、extra_treesなどを使うとseed差が出る[8] |
| CatBoost | 中程度 | random_seed、bootstrap、random_strength、rsmなど乱数関連要素がある[9] |
| Random Forest | 既に内部で平均化済み | n_estimatorsを増やすほうが自然な場合がある |
| 線形モデル | 低いことが多い | 決定的最適化ならseed差がほぼない |
| k-meansなど初期化依存モデル | 目的次第 | 初期値依存の安定化には意味があるが、教師あり予測とは文脈が違う |

LightGBMでは、bagging_freqとbagging_fractionにより反復ごとにデータをサンプリングでき、feature_fractionにより木ごとに特徴量をランダム選択できる[8]。CatBoostでは、random_seedのほか、bootstrap_type、subsample、random_strength、rsmなどが乱数やランダム化に関係する[9]。このようなランダム性があるほど、seed averagingの効果を観測しやすい。

### 6. やってはいけない読み方

- 「最高seed」を選んで提出する。これはseed探索によるCV/public LB過適合になりやすい。
- CV splitを固定せず、split差とseed差を混ぜて「seed平均の効果」と呼ぶ。splitを変えるならrepeated CVとして別に扱う。
- 1回だけのpublic LB改善を根拠に本数を増やす。public subsetへの偶然適合を増幅する可能性がある。
- seed averagingでCV設計の失敗を補おうとする。group漏れ、時系列漏れ、重複漏れは平均では直らない。
- 改善幅をmetricの桁だけで判断する。AUC +0.0005が大きい課題もあれば、RMSE -0.0005が無意味な課題もある。

## 信頼できるソースの読み方

このテーマでは、seed averagingそのものをKaggle文脈で厳密に扱う査読論文は多くない。そのため、根拠を次の層に分けて読む。

1. 平均化アンサンブルの基礎: Breimanのbagging論文とscikit-learnのensemble公式ドキュメントを使う[1][2]。
2. 深層学習での複数seed・複数モデル平均: deep ensemblesとrandom seedに関する論文を使う[3][5]。
3. seed差とベンチマークの不確実性: BouthillierらのMLSys論文を使い、単一seed比較の危険性を見る[4]。
4. CV改善幅の不確実性: Bengio and Grandvaletとscikit-learnのCV公式ドキュメントを使い、CV推定を過信しない[6][7]。
5. 実装上の乱数要素: LightGBM/CatBoost公式パラメータを確認する[8][9]。
6. 日本語での概念確認: IBMのアンサンブル学習解説で、分散低減・バイアス分散の説明を日本語で確認する[10]。

## 日本語ソースで確認した点

日本語では、seed averagingだけを査読水準で整理した資料は見つけにくい。今回は、IBM日本語版のアンサンブル学習解説で、アンサンブル学習が複数モデルの組み合わせにより誤差や分散を下げる考え方として説明されていることを確認した[10]。ただし、IBMの解説は一般向けであり、Kaggleのseed averagingにおけるCV改善幅やprivate LB再現性を直接保証する資料ではない。

実装・評価の詳細は、日本語一般記事よりも、scikit-learn、LightGBM、CatBoostなどの公式ドキュメントと、アンサンブル・CV・seed変動に関する英語論文を優先して読むほうが安全である。

## 限界と未解決問題

- seed averagingの期待改善幅は、コンペ、metric、モデル、特徴量、CV設計、seed数で大きく変わる。普遍的に「何%改善する」とは言えない。
- CVスコアの小差は、fold差、seed差、モデル選択バイアス、public LB過適合と混ざる。K-fold CVの分散推定自体にも理論的な制限がある[6]。
- seed averagingは推論コストを増やす。Kaggle最終提出では許容できても、本番APIや低遅延システムでは採用しにくい。
- 平均化は分散低減には効くが、誤った特徴量、リーク、分布シフト、ラベルノイズ、評価指標のミスマッチには効かない。
- seed数を増やすほど再現性が上がるように見えるが、検証データに対してseed数・重み・提出を調整し続けると、結局は検証過適合になる。

## 次に学ぶべき概念

- ensemble learning
- bagging
- soft voting / probability averaging
- deep ensemble
- random seed sensitivity
- repeated cross validation
- out-of-fold prediction
- model selection bias
- CV variance
- public LB overfitting
- calibration
- prediction correlation
- model distillation

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[CatBoostの基礎]]
- [[GBDTモデル比較]]
- [[LightGBMの基礎]]
- [[Optunaでの探索設計]]
- [[XGBoostの基礎]]

今後の作成候補:

- モデル・チューニングサブMOC
- seed averagingと安定性の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「モデル・チューニング」にこのノートを配置済み。
- 保存先: `50_モデル・チューニング/seed averagingと安定性.md`
- 将来、同カテゴリのノートが増えた場合は モデル・チューニングサブMOC を作る。

## 参考文献

[1] Breiman, L. (1996). "Bagging Predictors." *Machine Learning*, 24, 123-140. https://doi.org/10.1007/BF00058655

[2] scikit-learn developers. "1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking." scikit-learn User Guide. https://scikit-learn.org/stable/modules/ensemble.html

[3] Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles." *NeurIPS 2017*. https://papers.neurips.cc/paper/7219-simple-and-scalable-predictive-uncertainty-estimation-using-deep-ensembles

[4] Bouthillier, X., Delaunay, P., Bronzi, M., et al. (2021). "Accounting for Variance in Machine Learning Benchmarks." *Proceedings of Machine Learning and Systems*, 3. https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html

[5] Bethard, S. (2022). "We need to talk about random seeds." arXiv:2210.13393. https://doi.org/10.48550/arXiv.2210.13393

[6] Bengio, Y., & Grandvalet, Y. (2004). "No Unbiased Estimator of the Variance of K-Fold Cross-Validation." *Journal of Machine Learning Research*, 5, 1089-1105. https://jmlr.org/papers/v5/grandvalet04a.html

[7] scikit-learn developers. "3.1. Cross-validation: evaluating estimator performance." scikit-learn User Guide. https://scikit-learn.org/stable/modules/cross_validation.html

[8] LightGBM developers. "Parameters." LightGBM documentation. https://lightgbm.readthedocs.io/en/latest/Parameters.html

[9] CatBoost developers. "Common parameters." CatBoost documentation. https://catboost.ai/docs/en/references/training-parameters/common

[10] IBM. "アンサンブル学習とは." IBM Think Japan. https://www.ibm.com/jp-ja/think/topics/ensemble-learning

## 更新ログ

- 2026-04-30: 初版作成。seed averagingの理由、安定性、計算コスト、CV改善幅の読み方、関連ノートとMOC更新候補を整理した。
