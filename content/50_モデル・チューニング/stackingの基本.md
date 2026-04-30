---
title: "stackingの基本"
description: "out-of-fold予測、メタモデル、リーク防止、fold整合性を軸に、Kaggleや表形式データでstackingを安全に設計するための基本を整理する。"
aliases:
  - "stackingの基本"
  - "スタッキングの基本"
  - "stacked generalization"
  - "out-of-fold stacking"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - 分野/機械学習
  - 分野/Kaggle
research_question: "out-of-fold予測、メタモデル、リーク防止、fold整合性を理解し、stackingを安全に設計するには何を守るべきか。"
source_policy: "Wolpertの原論文、Breimanのstacked regressions、Super Learner論文、scikit-learnとmlxtend公式ドキュメントを主根拠にし、日本語では技術評論社のKaggle専門書ページとCiNiiの論文書誌情報を確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# stackingの基本

## このノートの問い

stackingは、複数のベースモデルの予測を新しい特徴量として使い、別のメタモデルで最終予測を作るアンサンブル手法である[1][2]。ただし、ベースモデルが学習に使った同じ行への予測をそのままメタモデルに渡すと、メタモデルは「本番では得られないほど良すぎる予測」を学習してしまう。このノートでは、out-of-fold予測、メタモデル、リーク防止、fold整合性を軸に、安全なstacking設計を整理する。

## 先に要点

- stackingの基本は、ベースモデルの予測値をメタモデルの入力にすることである。Wolpertは、元の学習器の推測を「第二の空間」の入力として使い、正解を出力として学習する枠組みを提案した[1]。
- 安全なstackingでは、学習データ上のメタ特徴量はout-of-fold（OOF）予測で作る。各行の予測は、その行を学習に使っていないベースモデルから得る[4][5]。
- scikit-learnの`StackingClassifier`は、最終推定器をベース推定器のcross-validated predictionsで学習し、ベース推定器自体は最終的に全学習データでfitする設計になっている[4]。
- `prefit`済みモデルの訓練データ内予測でメタモデルを学習すると、同じデータでベースモデルとメタモデルを二重に学習するため、過学習リスクが非常に高い[4]。
- stackingのfoldは、通常のCV評価用foldと同じ設計思想で決める。分類なら層化、同一ユーザー・患者・商品があるならgroup、時系列なら時間順序とgapを守る[6][7]。
- Kaggleではstackingは「精度を上げる魔法」ではなく、OOF特徴量を増やす特徴量エンジニアリングでもある。CVとprivate LBを壊さないため、fold、前処理、seed、評価指標、test予測の作り方を記録する必要がある[9]。

## 背景

stackingの原型は、Wolpertの "Stacked Generalization" である。Wolpertは、ある学習器の予測の癖を、別の空間で学習することで一般化誤差を下げる枠組みを示した[1]。Breimanの "Stacked Regressions" は、複数の予測器を線形結合し、その係数をcross-validation dataと制約付きleast squaresで決める方法としてstackingを具体化した[2]。

統計学側では、van der Laan, Polley, HubbardのSuper Learnerが、V-fold cross-validationを使って候補学習器の重みを選ぶ予測法としてstackingに近い考え方を理論化している[3]。これらに共通する要点は、「ベースモデルの訓練データ内の当たり具合」ではなく、「その行を見ていないモデルの予測」を使って次段の学習器を作ることである。

Kaggleや表形式データでは、LightGBM、XGBoost、CatBoost、線形モデル、ニューラルネット、ルールベース特徴などの予測を組み合わせる用途でstackingがよく使われる。技術評論社の『Kaggleで勝つデータ分析の技術』の目次でも、アンサンブル章の中に「スタッキングの概要」「特徴量作成の方法としてのスタッキング」「スタッキングの実装」「スタッキングのポイント」が置かれており、分析コンペの実践技法として位置づけられている[9]。

## 基本概念

### ベースモデルとメタモデル

ベースモデルは、元の特徴量 \(X\) から予測 \(\hat{y}^{(m)}\) を作る第1段のモデルである。メタモデルは、複数のベースモデルの予測を並べたメタ特徴量

$$
Z_i = \left(\hat{y}^{(1)}_i, \hat{y}^{(2)}_i, \ldots, \hat{y}^{(M)}_i\right)
$$

から最終予測を作る第2段のモデルである。分類では`predict_proba`、回帰では連続予測値、ランキングではスコアや順位を使うことが多い。

### out-of-fold予測

out-of-fold予測とは、K-fold CVの各foldで、検証側に置かれた行だけに対して、そのfoldの学習側でfitしたモデルが出した予測を集めたものである。scikit-learnの`cross_val_predict`は、各サンプルがちょうど1つのtest setに属し、その予測は対応するtraining setでfitされた推定器から計算されると説明している[5]。

OOF予測は、次の形で作る。

1. 学習データをfoldに分ける。
2. fold \(k\) について、fold \(k\) 以外でベースモデルをfitする。
3. fitしたモデルでfold \(k\) の行を予測する。
4. 全fold分を結合し、各行に「自分を学習に使っていないモデルの予測」を1つずつ持たせる。
5. そのOOF予測をメタ特徴量としてメタモデルをfitする。

### test予測

本番・Kaggle testに対するベースモデル予測は、学習データ全体でfitしたベースモデル、または各foldでfitしたベースモデルのtest予測平均で作る。scikit-learnの`StackingClassifier`は、最終推定器をcross-validated predictionsで学習しつつ、`estimators_`はfull `X`でfitされると説明している[4]。mlxtendの`StackingCVRegressor`も、OOF予測で第2段の入力を作り、訓練後は第1段の回帰器を全データでfitして予測に使うと説明している[8]。

## 主要論点

### 1. OOFで作らないstackingはリークしやすい

ベースモデルを全学習データでfitし、その同じ学習データへの予測をメタモデルの入力にすると、メタモデルはベースモデルの訓練データ内性能を学習する。これは本番の未知データに対する予測分布と違うため、CVでは強く見えてもprivate LBや実運用で崩れやすい。

scikit-learnはdata leakageを、予測時に利用できない情報がモデル構築に使われ、cross-validationなどの性能推定を楽観的にする問題として説明している[6]。stackingでは、「その行の正解を見て訓練されたベースモデルの予測」をメタモデルに渡すことが、まさにこの構造に近い。

危険な例:

```text
base_model.fit(X_train, y_train)
z_train = base_model.predict_proba(X_train)
meta_model.fit(z_train, y_train)
```

安全な基本形:

```text
z_train = out_of_fold_predict(base_model, X_train, y_train, folds)
meta_model.fit(z_train, y_train)
base_model.fit(X_train, y_train)  # test予測用
z_test = base_model.predict_proba(X_test)
```

複数モデルを使う場合も、各モデルごとに同じfold定義でOOF列を作り、行順を崩さず横に連結する。

### 2. メタモデルは強すぎないほうがよいことが多い

メタモデルの役割は、ベースモデルの予測の補完関係を学ぶことである。Breimanのstacked regressionsでは、cross-validation dataを使って異なる予測器の線形結合係数を決める[2]。Super Learnerも、候補学習器の組み合わせをV-fold cross-validationで選ぶ[3]。この系譜では、メタモデルは「ベースモデルの予測をどう混ぜるか」を学ぶ層であり、過度に複雑にするとOOFの偶然やfold特有の癖まで拾いやすい。

Kaggle実務では、メタモデルの第一候補は次のように保守的にする。

| タスク | メタモデル候補 | 理由 |
|---|---|---|
| 二値分類 | Logistic Regression, RidgeClassifier, LightGBM小さめ | 確率列の重みづけとして解釈しやすい |
| 多クラス分類 | Multinomial Logistic Regression, LightGBM小さめ | クラス間の相関を扱える |
| 回帰 | Ridge, Lasso, ElasticNet, LightGBM小さめ | 予測値の線形結合から始めやすい |
| 順位・検索 | 線形モデル、LambdaMART系を慎重に | group単位metricとの整合が必要 |

メタモデルが強すぎると、ベースモデルの予測そのものよりも、foldのノイズ、seed差、ラベルの偶然に合わせる危険が増える。OOF列の数が少なく、学習データが小さい場合は特に、正則化つき線形モデルや単純平均を基準線にする。

### 3. fold整合性がstackingの品質を決める

stackingでは、foldは単なるCVスコア計算用ではなく、メタ特徴量を作るための設計単位である。`cross_val_predict`の説明どおり、各行の予測はその行を含まないtraining setでfitされたモデルから来る必要がある[5]。したがって、foldの設計が壊れると、OOF特徴量も壊れる。

守るべき整合性:

| 観点 | 守ること | 壊れたときの問題 |
|---|---|---|
| 行順 | OOF配列を元データのindexに戻す | ラベルと予測がずれる |
| fold定義 | 全ベースモデルで同じfoldを使う | メタ特徴量間の比較が不安定になる |
| group | 同一groupをtrain/validにまたがせない | 既知group記憶でスコアが盛られる |
| 時系列 | 未来でfitして過去を予測しない | 未来情報リークになる |
| 前処理 | fold内のtrainだけでfitする | scaler、encoding、特徴選択がvalidを見る |
| seed | fold seedとmodel seedを記録する | 再現不能、LB選択の根拠が消える |

とくに、target encoding、欠損補完、標準化、特徴選択、oversampling、pseudo labelingを使う場合は、OOF生成ループの中に前処理を入れる。前処理だけ全データでfitしてからOOFを作ると、ベースモデルのfitはfold内でも、特徴量側でvalid情報が漏れる[6]。

### 4. 分類では予測ラベルより確率を使うことが多い

二値分類や多クラス分類のstackingでは、`predict`のクラスラベルより、`predict_proba`や`decision_function`のほうが情報量が多い。scikit-learnの`StackingClassifier`も、`stack_method='auto'`では`predict_proba`、`decision_function`、`predict`の順に使えるメソッドを探す[4]。

ただし、確率列にも注意がある。

- 二値分類では、クラス0確率とクラス1確率は和が1なので、両方を入れると完全に冗長になる。scikit-learnは二値分類で`predict_proba`を使う場合、最初の列を落とす仕様を説明している[4]。
- loglossやAUCなど、評価指標によってメタ特徴量として使う値のスケールが変わる。確率校正が悪いモデルは、AUCでは強くてもloglossのstackingで悪さをすることがある。
- クラス不均衡では、StratifiedKFoldやStratifiedGroupKFoldでOOFのクラス比率を安定させないと、メタモデルがfoldごとの比率差を学びやすい。

### 5. test予測の作り方をOOF設計と対応させる

OOFでメタモデルを学習した後、test側にも同じ列構成のメタ特徴量が必要になる。代表的な作り方は2つある。

| 方法 | 作り方 | 長所 | 注意点 |
|---|---|---|---|
| full fit方式 | 各ベースモデルを全trainでfitし、testを予測 | 単純、scikit-learnのstackingに近い | foldごとのばらつきは平均されない |
| fold average方式 | 各foldでfitしたベースモデルのtest予測を平均 | Kaggleでよく使う、seed/fold平均効果がある | 保存ファイルとfold管理が増える |

どちらでも、メタモデルが学習したOOF列とtest列の意味が対応している必要がある。たとえばOOFでは5foldの平均ではなく各行1回の予測なのに、testでは5fold平均になる。この差は避けられないが、各foldで学習データ量がほぼ同じ、分割が本番を近似している、過度なfold依存がない、という条件で実務的に受け入れる。

### 6. stackingはCV改善だけで採用しない

stackingはベースモデルの誤差相関が低いときに効きやすい。似た特徴量、似たモデル、似たseedだけを積むと、メタモデルが学ぶ新情報は少ない。逆に、線形モデルとGBDT、異なる特徴量セット、異なる目的変数変換、外部データあり/なし、異なる損失関数のモデルを混ぜると、補完関係が出やすい。

採用前に見るべきもの:

- 各ベースモデルのOOFスコア。
- OOF予測同士の相関。
- fold別のstacking改善幅。
- メタモデルの係数やfeature importance。
- CV改善がpublic LBだけに寄っていないか。
- メタモデルが特定foldだけを極端に改善していないか。

stackingでCVが上がっても、fold設計がprivate LBを再現していなければ意味が薄い。これは [[CV設計とprivate LB再現]] と同じ問題である。

## 信頼できるソースの読み方

stackingの概念の一次資料としては、Wolpertの "Stacked Generalization" とBreimanの "Stacked Regressions" が強い[1][2]。Wolpertは一般化誤差を下げる枠組みとしてstackingを提示し、Breimanは回帰でcross-validation dataを使って結合係数を学ぶ具体的な手続きに落とし込んだ。

理論的な位置づけを補う資料としては、Super Learner論文が有用である。多くの候補学習器を、V-fold cross-validationを通じて組み合わせる考え方は、stackingを単なるコンペ技法ではなく、損失最小化とモデル選択の枠組みとして読む助けになる[3]。

実装の挙動は、scikit-learn公式ドキュメントを優先する。`StackingClassifier`、`cross_val_predict`、data leakageのcommon pitfallsは、OOF予測、`prefit`の危険、Pipelineで前処理をfold内に閉じる必要性を確認するために重要である[4][5][6]。mlxtend公式は、Kaggle実務に近い「OOFで第2段入力を作り、最後に第1段を全データでfitする」説明が明確である[8]。

ブログやNotebookは実装例として役に立つが、fold設計、前処理、データ分割、評価指標がコンペ固有である。一般原則を書くときは、論文と公式ドキュメントを主根拠にし、Kaggle実践資料は補助として扱う。

## 日本語ソースで確認した点

日本語では、技術評論社の『Kaggleで勝つデータ分析の技術』公式ページで、アンサンブル章にスタッキングの概要、特徴量作成としてのスタッキング、実装、ポイント、hold-outデータへの予測値を用いたアンサンブルが含まれることを確認した[9]。この本はKaggle Competitions Masterを含む著者陣による日本語の実践書であり、stackingがKaggleの文脈で重要な技法として扱われていることの確認に使える。

また、CiNii ResearchでWolpertの "Stacked Generalization" の書誌情報とDOIを確認した[10]。日本語で読める一次的・体系的なstacking解説は英語資料より少ないため、手続きの正確性はscikit-learn、mlxtend、原論文で補った。

## 限界と未解決問題

- stackingが常に単一モデルや単純平均より良いとは限らない。ベースモデルの誤差が強く相関している場合、改善幅は小さい。
- OOF予測でメタモデルを学習しても、fold設計が本番分布を再現していなければ、private LBや実運用では崩れる。
- メタモデルのハイパーパラメータを同じOOFで過度に探索すると、OOFへの過適合が起きる。厳密にはouter validationや別holdoutが必要になる。
- 時系列、group、ranking、multi-label、階層データでは、OOFの作り方をタスク単位に合わせる必要がある。単純なKFold stackingは危険な場合がある。
- Kaggleではtest予測を見ながらアンサンブル重みを調整しがちだが、public LBに合わせ続けるとprivateで崩れる可能性がある。

## 次に学ぶべき概念

- out-of-fold prediction
- blending
- weighted averaging
- Super Learner
- nested cross validation
- cross-fitting
- target encodingのOOF設計
- calibrationとstacking
- GroupKFold / StratifiedGroupKFold
- TimeSeriesSplitとgap付きCV
- adversarial validation
- public LB overfitting

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[CatBoostの基礎]]
- [[GBDTモデル比較]]
- [[LightGBMの基礎]]
- [[Optunaでの探索設計]]
- [[XGBoostの基礎]]

今後の作成候補:

- モデル・チューニングサブMOC
- stackingの基本の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「モデル・チューニング」にこのノートを配置済み。
- 保存先: `50_モデル・チューニング/stackingの基本.md`
- 将来、同カテゴリのノートが増えた場合は モデル・チューニングサブMOC を作る。

## 参考文献

[1] Wolpert, D. H. (1992). "Stacked generalization." *Neural Networks*, 5(2), 241-259. https://doi.org/10.1016/S0893-6080(05)80023-1

[2] Breiman, L. (1996). "Stacked regressions." *Machine Learning*, 24, 49-64. https://doi.org/10.1007/BF00117832

[3] van der Laan, M. J., Polley, E. C., & Hubbard, A. E. (2007). "Super Learner." *Statistical Applications in Genetics and Molecular Biology*, 6(1), Article 25. https://doi.org/10.2202/1544-6115.1309

[4] scikit-learn developers. "StackingClassifier." scikit-learn API Reference. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html

[5] scikit-learn developers. "cross_val_predict." scikit-learn API Reference. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html

[6] scikit-learn developers. "Common pitfalls and recommended practices: Data leakage." scikit-learn User Guide. https://scikit-learn.org/stable/common_pitfalls.html#data-leakage

[7] scikit-learn developers. "Cross-validation: evaluating estimator performance." scikit-learn User Guide. https://scikit-learn.org/stable/modules/cross_validation.html

[8] Raschka, S. "StackingCVRegressor: stacking with cross-validation for regression." mlxtend User Guide. https://rasbt.github.io/mlxtend/user_guide/regressor/StackingCVRegressor/

[9] 技術評論社. 「Kaggleで勝つデータ分析の技術」公式書籍ページ. https://gihyo.jp/book/2019/978-4-297-10843-4

[10] CiNii Research. "Stacked generalization." https://cir.nii.ac.jp/crid/1361137046382402944

## 更新ログ

- 2026-04-30: 初版作成。OOF予測、メタモデル、リーク防止、fold整合性、test予測の作り方を中心に整理。
