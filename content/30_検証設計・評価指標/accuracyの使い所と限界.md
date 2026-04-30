---
title: "accuracyの使い所と限界"
description: "正解率が直感的で便利な一方、不均衡データでは多数派予測だけで高く見える理由を、混同行列と代替指標とともに整理する。"
aliases:
  - "accuracyの使い所と限界"
  - "正解率の使い所と限界"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - 分野/機械学習
  - 分野/Kaggle
research_question: "正解率が直感的である一方、不均衡データで危険な理由を混同行列とともに整理する。"
source_policy: "分類モデル評価の公式ドキュメント、混同行列とbalanced accuracyの公式定義、不均衡分類の査読論文、日本語の公式・企業解説を優先した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# accuracyの使い所と限界

## このノートの問い

accuracy、つまり正解率は「全体のうち何件当たったか」を表すため、分類モデルの性能を最初に把握するには直感的である。しかし、陽性が1%しかないような不均衡データでは、陽性を一度も検出しないモデルでも99%の正解率を出せる。このノートでは、混同行列を使って accuracy の式を分解し、どの場面では使いやすく、どの場面では危険になるのかを整理する。

## 先に要点

- accuracy は、分類結果全体に占める正解数の割合であり、二値分類では \((TP+TN)/(TP+TN+FP+FN)\) で表せる[1][4]。
- 混同行列は、実際のクラスと予測クラスの組み合わせを数える表で、accuracy だけでは見えない FP、FN、TP、TN の内訳を確認するための基本道具である[2][5]。
- クラス比率がほぼ均衡し、FP と FN のコストが近い場合、accuracy は粗いモデル比較や学習進行の目安として使いやすい[4]。
- 不均衡データでは、多数派クラスを常に予測するだけで高い accuracy が得られるため、少数派クラスを検出できているかを隠しやすい[4][8][9]。
- 不均衡分類では、accuracy 単独ではなく、混同行列、recall、precision、F1、balanced accuracy、PR曲線や Average Precision を併せて見る必要がある[3][6][7]。
- Kaggle ではコンペ指定の評価指標が最終目標になる。accuracy が指定されていない場合、ローカル検証で accuracy だけを追うと、leaderboard 指標と改善方向がずれることがある。

## 背景

分類問題では、モデルが出したラベル \(\hat{y}\) と正解ラベル \(y\) を比較して性能を測る。accuracy はその中でも最も単純で、「100件中90件当たったから0.90」という形で説明しやすい。scikit-learn の `accuracy_score` も、正しく分類されたサンプルの割合、または `normalize=False` の場合は正解数を返す関数として定義されている[1]。

ただし、分類の失敗は1種類ではない。病気検査で「病気なのに陰性」と判定する FN と、「健康なのに陽性」と判定する FP では、現実のコストがまったく違うことがある。スパム判定、不正検知、故障検知、レア疾患、異常検知に近い Kaggle タスクでは、少数派を見逃すことが致命的になりやすい。accuracy は FP と FN をどちらも「1件の誤り」として足し合わせるため、この違いを表現できない。

## 基本概念

### 混同行列

二値分類では、実際のラベルと予測ラベルの組み合わせを次の4種類に分ける。

| | 予測: 陽性 | 予測: 陰性 |
|---|---:|---:|
| 実際: 陽性 | TP | FN |
| 実際: 陰性 | FP | TN |

scikit-learn の `confusion_matrix` は、行を真のクラス、列を予測クラスとして、\(C_{i,j}\) が「実際は \(i\)、予測は \(j\)」のサンプル数になるように定義している[2]。二値分類でラベル順が `[0, 1]` なら、`C[0,0]` が TN、`C[0,1]` が FP、`C[1,0]` が FN、`C[1,1]` が TP になる[2]。

### accuracy

accuracy は、混同行列の対角成分、つまり正しく分類できた件数を全件数で割る。

$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

多クラス分類では、混同行列の対角線上にある「各クラスを正しく当てた数」の合計を、全サンプル数で割ると考えればよい。直感的で、モデルや非技術者への説明にも使いやすい。

### precision、recall、balanced accuracy

accuracy の限界を補うには、少なくとも次の3つを区別する。

| 指標 | 式 | 見ているもの |
|---|---:|---|
| Recall / TPR | \(TP/(TP+FN)\) | 実際の陽性をどれだけ拾えたか |
| Precision / PPV | \(TP/(TP+FP)\) | 陽性と予測したものがどれだけ正しかったか |
| Balanced accuracy | \(\frac{1}{2}(TPR+TNR)\) | 陽性側と陰性側の正解率を同じ重みで平均したもの |

scikit-learn は balanced accuracy を「各クラスの recall の平均」として定義し、不均衡データで通常の accuracy が過大評価される問題を避けるための指標として説明している[3]。Brodersen らも、クラスごとの性能を均衡して扱う指標として balanced accuracy とその不確実性を議論している[7]。

## 主要論点

### 1. accuracy が向いている場面

accuracy は、次の条件が大きく崩れていないときに使いやすい。

- クラス比率が極端に偏っていない。
- FP と FN の損失がだいたい同程度である。
- まず大まかな分類性能を見たい。
- 競技や業務の目的指標が accuracy そのものである。

たとえば、犬・猫・鳥の画像分類で各クラスがほぼ同数あり、どの誤分類も同程度に困るなら、accuracy は「全体としてどれくらい分類できているか」を素直に表す。Google Machine Learning Crash Course も、バランスの取れたデータセットでは accuracy を粗いモデル品質の測定値として使える一方、他の指標と組み合わせるべきだと説明している[4]。

### 2. 不均衡データで accuracy が危険な理由

陽性が1%、陰性が99%のデータを考える。常に陰性と予測するモデルの混同行列は次のようになる。

| | 予測: 陽性 | 予測: 陰性 |
|---|---:|---:|
| 実際: 陽性 | 0 | 10 |
| 実際: 陰性 | 0 | 990 |

このとき accuracy は次の通り。

$$
\text{Accuracy} = \frac{0 + 990}{0 + 990 + 0 + 10} = 0.99
$$

99%という数字だけ見ると優秀に見える。しかし、陽性を1件も検出していないため、recall は \(0/(0+10)=0\) である。Google の日本語解説も、1%しか現れないクラスがあるデータで常に負を予測するモデルは、役に立たないにもかかわらず99%の accuracy を得る例を挙げている[4]。

この失敗は、accuracy が TN を大量に数えるために起きる。陰性多数のタスクでは TN が大きくなりやすく、少数派である陽性の FN が相対的に見えにくくなる。Chawla らの SMOTE 論文や He and Garcia のレビューは、現実の不均衡分類では「正常」や「多数派」が多く、「異常」や「関心のある例」が少ないこと、さらに少数派の誤分類コストが大きい場合が多いことを指摘している[8][9]。

### 3. 混同行列を見ると、何が隠れていたかが分かる

accuracy だけでは「正解数」と「不正解数」しか分からない。混同行列を見ると、誤りが FP に偏っているのか、FN に偏っているのかが分かる。

例として、同じ accuracy 90% の2モデルを比べる。

| モデル | TP | FN | FP | TN | accuracy | recall | precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 80 | 20 | 80 | 820 | 0.90 | 0.80 | 0.50 |
| B | 20 | 80 | 20 | 880 | 0.90 | 0.20 | 0.50 |

どちらも accuracy は90%だが、A は陽性の80%を拾い、B は20%しか拾えていない。病気検出や不正検知のように FN が重いタスクなら、A と B は同じ性能とは言えない。IBM の混同行列解説も、混同行列は予測値と実際値を比較し、他のモデル性能指標を計算するための基礎になると説明している[5]。

### 4. accuracy はしきい値にも依存する

二値分類モデルが確率を出す場合、最終的なラベルは「0.5以上なら陽性」のようなしきい値で決まる。しきい値を上げれば FP は減りやすいが FN は増えやすい。しきい値を下げれば recall は上がりやすいが precision は下がりやすい[4]。

したがって、accuracy はモデルそのものだけでなく、しきい値選択の結果でもある。Kaggle や実務では、確率モデルを作った後に、検証データ上で F1 最大化、recall 制約、precision 制約、期待損失最小化などの目的に合わせてしきい値を調整することがある。accuracy だけを最大化すると、業務上ほしい FP/FN バランスから外れる場合がある。

### 5. ROC AUC と PR 系指標も混同しない

不均衡データでは、accuracy の代わりに ROC AUC を見れば十分だと思いがちだが、それも常に正しいわけではない。Saito and Rehmsmeier は、強い不均衡データでは ROC プロットの見た目が分類性能の信頼性を誤解させることがあり、陽性予測の中に本当に陽性がどれだけ含まれるかを見る Precision-Recall 曲線の方が有用な場合があると論じている[6]。

実務的には、次のように使い分ける。

| 状況 | 見たい指標 |
|---|---|
| 全体の粗い正解率を知りたい | accuracy |
| クラス不均衡がある | 混同行列、balanced accuracy、macro recall |
| 陽性の見逃しが重い | recall、FN数、TPR |
| 陽性アラートの信頼性が重要 | precision、FP数、PPV |
| precision と recall のバランスを取りたい | F1、Fβ |
| 少数陽性をランキングで拾いたい | PR曲線、Average Precision、Precision@K |

## 信頼できるソースの読み方

このテーマでは、ライブラリ公式ドキュメントと評価指標の論文を分けて読むのがよい。scikit-learn 公式ドキュメントは、`accuracy_score`、`confusion_matrix`、`balanced_accuracy_score` の実装上の定義と軸の取り方を確認する一次資料として強い[1][2][3]。Google Machine Learning Crash Course は、初学者向けだが、しきい値、FP/FN、データ不均衡、指標選択の説明がまとまっている[4]。

不均衡データの一般論は、Chawla らの SMOTE 論文、He and Garcia のレビュー、Saito and Rehmsmeier の PR/ROC 論文が参考になる[6][8][9]。これらは「accuracy が悪い」という単純な話ではなく、クラス比率、誤分類コスト、評価曲線、サンプリング、モデル学習を分けて考えるための土台になる。

## 日本語ソースで確認した点

日本語では、Google Developers の Machine Learning Crash Course 日本語版で、accuracy が \((TP+TN)/(TP+TN+FP+FN)\) と定義され、不均衡データでは別指標を検討すべきことを確認した[4]。同ページは「精度」という訳語を使うが、日本語の機械学習文脈では precision も「精度」と呼ばれることがあるため、このノートでは混乱を避けて accuracy を「正解率」、precision を「適合率」と呼ぶ。

IBM Think 日本語版では、混同行列が予測値と実際値を比較する表であり、TP、FP、FN、TN を通じて適合率や再現率などを計算できることを確認した[5]。ただし、式や実装上の軸定義は scikit-learn 公式を優先して確認した。

## 限界と未解決問題

- accuracy が使えるかどうかは、クラス比率だけでなく、FP と FN の損失、予測の利用方法、しきい値調整の自由度に依存する。
- 多クラス分類では、どのクラスを少数派として重視するかによって macro、weighted、micro 平均の読み方が変わる。
- Kaggle の公開 leaderboard はコンペの一部データで計算されるため、accuracy に限らず、ローカル検証とのずれや public leaderboard への過適合を別途考える必要がある。
- サンプリング、class weight、threshold tuning は評価指標とセットで設計する必要がある。テストデータや検証foldにサンプリング処理を漏らすと、評価が壊れる。

## 次に学ぶべき概念

- 混同行列
- Precision / Recall / Specificity / FPR
- F1スコアと Fβスコア
- Balanced accuracy
- Macro平均、micro平均、weighted平均
- ROC曲線と ROC AUC
- Precision-Recall曲線と Average Precision
- しきい値調整
- class weight と sample weight
- 不均衡データのサンプリングとデータリーク
- Stratified K-Fold
- Kaggle の評価指標と public/private leaderboard

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[AUPRCの読み方]]
- [[AUROCの読み方]]
- [[CV設計とprivate LB再現]]
- [[F1-scoreの読み方]]
- [[calibrationの基礎]]

今後の作成候補:

- 検証設計・評価指標サブMOC
- accuracyの使い所と限界の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「検証設計・評価指標」にこのノートを配置済み。
- 保存先: `30_検証設計・評価指標/accuracyの使い所と限界.md`
- 将来、同カテゴリのノートが増えた場合は 検証設計・評価指標サブMOC を作る。

## 参考文献

[1] scikit-learn developers. "accuracy_score." scikit-learn 1.8.0 documentation. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html

[2] scikit-learn developers. "confusion_matrix." scikit-learn 1.8.0 documentation. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html

[3] scikit-learn developers. "Metrics and scoring: quantifying the quality of predictions." scikit-learn User Guide. https://scikit-learn.org/stable/modules/model_evaluation.html

[4] Google for Developers. "分類: 精度、再現率、適合率、関連指標." Machine Learning Crash Course. https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall?hl=ja

[5] IBM. "混同行列とは？" IBM Think. https://www.ibm.com/jp-ja/think/topics/confusion-matrix

[6] Saito, T., & Rehmsmeier, M. (2015). "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets." *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

[7] Brodersen, K. H., Ong, C. S., Stephan, K. E., & Buhmann, J. M. (2010). "The Balanced Accuracy and Its Posterior Distribution." *Proceedings of the 20th International Conference on Pattern Recognition*, 3121-3124. https://doi.org/10.1109/ICPR.2010.764

[8] Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). "SMOTE: Synthetic Minority Over-sampling Technique." *Journal of Artificial Intelligence Research*, 16, 321-357. https://doi.org/10.1613/jair.953

[9] He, H., & Garcia, E. A. (2009). "Learning from Imbalanced Data." *IEEE Transactions on Knowledge and Data Engineering*, 21(9), 1263-1284. https://doi.org/10.1109/TKDE.2008.239

## 更新ログ

- 2026-04-30: 初版作成。accuracy の定義、混同行列、不均衡データでの限界、代替指標、関連ノートとMOC更新候補を整理。
