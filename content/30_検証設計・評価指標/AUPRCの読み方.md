---
title: "AUPRCの読み方"
description: "陽性が少ない分類問題でAUPRCが重要になる理由、baseline prevalenceとの比較、AUROCとの違いを整理する。"
aliases:
  - "AUPRCの読み方"
  - "PR AUCの読み方"
  - "Average Precisionの読み方"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - 分野/機械学習
  - 分野/Kaggle
research_question: "陽性が少ない問題でAUPRCが重要になる理由、baseline prevalenceとの比較、AUROCとの違いをどう読むべきか。"
source_policy: "分類評価指標の方法論論文、scikit-learn公式ドキュメント、TensorFlow/IBMの公式日本語資料、日本語の実務ブログを確認し、定義と実装差は公式資料・論文を優先した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# AUPRCの読み方

## このノートの問い

陽性が少ない二値分類で、なぜ AUPRC、PR AUC、Average Precision が重視されるのか。特に、AUPRC を baseline prevalence、つまりデータ中の陽性率と比較して読む理由、AUROC との違い、Kaggle や実務検証での注意点を整理する。

## 先に要点

- AUPRC は Precision-Recall 曲線の下側面積で、しきい値を動かしたときに「陽性と予測したものの正しさ」と「実際の陽性をどれだけ拾えたか」の両立を見る指標である[4][6]。
- 陽性が少ない問題では、ランダムまたは全件陽性に近い基準線の precision はおおむね陽性率 \(P/(P+N)\) になる。AUPRC はまずこの baseline prevalence と比べて読む[3][4]。
- 陽性率が1%の問題で AUPRC 0.05 は、数値だけ見ると低く見えるが、ランダム基準 0.01 の約5倍である。一方、陽性率50%の問題で AUPRC 0.50 はほぼ基準線であり、強いモデルとは言いにくい[3][4]。
- AUROC は TPR と FPR を見るため、負例が大量にあると、偽陽性件数が実務上多くても FPR は小さく見えることがある。AUPRC は FP が precision の分母に直接入るので、陽性予測の質を読みやすい[2][3]。
- AUROC と AUPRC はどちらも順位スコアをしきい値全体で評価するが、同じ情報を見ていない。AUROC は「正例を負例より上に置けるか」、AUPRC は「上位から拾った陽性候補の中身がどれだけ濃いか」を見る[1][2][3]。
- scikit-learn の `average_precision_score` は、台形則のPR曲線下面積ではなく、再現率の増加分で precision を重み付けする Average Precision である。線形補間のAUPRCより楽観的になりにくい実装として扱われている[5]。

## 背景

Kaggle や実務の二値分類では、陽性が少ない問題が多い。クレジットカード不正、異常検知、離脱予測、疾患スクリーニング、クリック・購買予測、レアな品質不良などでは、興味がある陽性は全体の数%以下になることがある。TensorFlow の不均衡データチュートリアルでも、Kaggle のクレジットカード不正検出データを例に、284,807件中492件、つまり約0.17%だけが陽性であると示している[7]。

このような問題で「モデルが陽性を検出できるか」を見たいとき、Accuracy はほとんど役に立たない場合がある。全件を陰性と予測しても99%以上のAccuracyになることがあるからである。AUROC も広く使われるが、陽性が非常に少ないと、ROC曲線上ではよく見えるモデルでも、実際に陽性と予測した候補の中に大量の偽陽性が混ざることがある[3]。

AUPRC はこの場面で、「陽性と予測した候補の質」を直接見るために使われる。特に、上位スコアから順に人手確認する、営業リストを作る、アラートを出す、異常候補を調査する、といった運用では、陽性と予測したものの中で本当に陽性がどれだけあるか、つまり precision が重要になる。

## 基本概念

### Precision と Recall

二値分類の混同行列を \(TP, FP, TN, FN\) とすると、precision と recall は次で定義される[4][6]。

$$
\mathrm{Precision} = \frac{TP}{TP + FP}
$$

$$
\mathrm{Recall} = \frac{TP}{TP + FN}
$$

Precision は「陽性と予測したもののうち、本当に陽性だった割合」である。Recall は「実際の陽性のうち、どれだけ拾えたか」である。しきい値を高くすると、陽性と予測する件数は減りやすく、precision は上がりやすいが recall は下がりやすい。しきい値を低くすると、陽性を広く拾えるため recall は上がりやすいが、偽陽性も増えて precision は下がりやすい[6]。

### PR曲線とAUPRC

PR曲線は、分類スコアのしきい値を動かしながら、recall と precision の組を描く曲線である[4][6]。一般的には横軸を recall、縦軸を precision として読む。曲線が右上に張り付くほど、広く陽性を拾っても陽性候補の純度が高い。

AUPRC はこの PR 曲線の下側面積である。ただし実装上は、単純な台形則で面積を出す場合と、Average Precision のように段差状のPR曲線を重み付き平均で要約する場合がある。scikit-learn の `average_precision_score` は次の式で定義される[5]。

$$
\mathrm{AP} = \sum_n (R_n - R_{n-1}) P_n
$$

ここで \(P_n\) と \(R_n\) は n番目のしきい値での precision と recall である。scikit-learn は、この AP は線形補間による台形AUPRCとは異なり、線形補間が楽観的になりうる点を明記している[5]。Kaggle や論文で「AUPRC」「PR AUC」「AP」「Average Precision」が混在している場合は、必ず評価式を確認する。

### baseline prevalence

PR曲線の基準線は、陽性率、すなわち prevalence で決まる[3][4]。

$$
\mathrm{prevalence} = \frac{P}{P + N}
$$

これは、全件を陽性として出す、またはランダムな順位で上から拾うと、陽性候補の中に含まれる陽性の割合がデータ全体の陽性率に近づく、という直感に対応する。scikit-learn の `precision_recall_curve` 公式ドキュメントも、最初の precision/recall は `precision=class balance, recall=1.0` であり、全件を陽性と予測する分類器に対応すると説明している[4]。

したがって、AUPRC は絶対値だけでは読めない。陽性率が1%なら基準線は0.01、陽性率が20%なら基準線は0.20である。前者で AUPRC 0.10 はかなり大きな上積みだが、後者で 0.10 は基準線より悪い。

## 主要論点

### 1. AUPRCは「陽性候補の濃さ」を見る

陽性が少ない問題では、モデルのスコア上位を調べても、その大半が陰性であることが起こりやすい。AUPRC は、しきい値を下げて陽性候補を広げたとき、precision がどれだけ保たれるかを見る。つまり、「どこまで候補を増やしても調査価値が残るか」を読む指標である[3][6]。

たとえば不正検知で上位1,000件を人手確認するなら、実務上は AUROC の高さよりも、上位候補の precision や Precision@K が重要になる。AUPRC はこの上位候補の純度と recall のトレードオフを、しきい値全体で要約する。

### 2. baseline prevalenceとの差分または倍率で読む

AUPRC は、必ず陽性率と並べて読む。陽性率が \(\pi\) のとき、ランダム基準はおおむね \(\pi\) である[3][4]。

| 陽性率 | AUPRC | 読み方 |
|---:|---:|---|
| 0.01 | 0.05 | ランダム基準の約5倍。絶対値は低く見えても、希少陽性では意味がある可能性がある |
| 0.01 | 0.50 | 非常に強い候補濃縮。ただし評価分割やリークを疑って確認する |
| 0.20 | 0.25 | 基準線からの上積みは小さい。運用点のprecision/recallを別途見る |
| 0.50 | 0.50 | ほぼランダム基準。AUPRC単体では改善が見えない |

論文やコンペの結果表では、AUPRC の横に「positive rate」「chance level」「prevalence」を置くと読みやすい。scikit-learn の `PrecisionRecallDisplay` にも、陽性ラベルの prevalence を chance level として表示する仕組みがある[6]。

### 3. AUROCは悪い指標ではないが、陽性予測の質を直接は見ない

AUROC は、ランダムに選んだ正例がランダムに選んだ負例より高いスコアを持つ確率として解釈できる[1]。順位性能の全体像を見るには有用であり、Davis and Goadrich は ROC 空間とPR空間の間に深い関係があることも示している[2]。

ただし、AUROC の横軸は \(FPR = FP/(FP+TN)\) である。負例が非常に多いと、FPR が小さくても FP の件数は大きくなりうる。たとえば負例が1,000,000件なら、FPR 0.1% でも FP は1,000件である。陽性候補を実際に処理する現場では、この1,000件の偽陽性がコストになる。

Saito and Rehmsmeier は、強い不均衡データでは ROC プロットの視覚的解釈が分類性能の信頼性を誤って見せることがあり、PR曲線は陽性予測中の真陽性割合を評価するため、将来の分類性能をより正確に読める場合があると論じている[3]。したがって、陽性が少なく、陽性アラートや候補リストを作る問題では、AUROCだけで判断しない。

### 4. AUPRCはデータの陽性率に依存するため、データセット間比較に注意する

AUPRC の基準線は prevalence とともに動く[3]。このため、陽性率が違うデータセット間で AUPRC を直接比較すると読み違えることがある。

たとえば、陽性率1%のテストで AUPRC 0.10 のモデルと、陽性率20%のテストで AUPRC 0.30 のモデルを単純比較して「0.30の方が強い」とは言えない。前者は基準線の10倍、後者は1.5倍である。比較するなら、同じテスト分布、同じラベル定義、同じサンプリング方法で比べる。また、研究報告では prevalence を明記する。

### 5. AP、AUPRC、PR AUCを混同しない

実務では、AUPRC、PR AUC、Average Precision がほぼ同じ意味で使われることがある。しかし、実装上は同じとは限らない。scikit-learn の `average_precision_score` は、再現率の増分で precision を重み付けするAPであり、台形則による `auc(recall, precision)` とは違う[5]。

Kaggle の Evaluation ページやライブラリ関数が `average_precision_score` を使うのか、台形AUCを使うのか、補間をどう扱うのかでスコアが変わる可能性がある。ローカル検証では、コンペ公式の評価式に合わせる。

### 6. AUPRCが高くても、運用しきい値は別に決める

AUPRC はしきい値全体の要約であり、実際にどのしきい値でアラートを出すかは決めてくれない。運用では、次のような制約を別途置く。

- 1日あたり確認できる件数は何件か。
- precision を最低何%以上にしたいか。
- recall を最低何%以上にしたいか。
- 偽陽性と偽陰性のコストはどちらが重いか。
- スコア分布や陽性率は本番で変わるか。

たとえば「上位500件だけ調査する」なら Precision@500 や Recall@500 を併記する。「見逃しを5%以下にしたい」なら recall 制約下で precision を見る。AUPRC はモデル選択の要約として便利だが、最終判断では運用点の混同行列が必要である。

## 信頼できるソースの読み方

このノートでは、AUROC と PR 曲線の関係について Davis and Goadrich の方法論論文、ROC の基本解釈について Fawcett のROC入門、強い不均衡データでPR曲線が有用になる理由について Saito and Rehmsmeier の論文を優先した[1][2][3]。

実装上の定義は scikit-learn 公式ドキュメントを優先した。特に、PR曲線の最初の点が class balance に対応すること、Average Precision が台形則のAUPRCと異なること、chance level が陽性ラベルの prevalence であることは、scikit-learn の実装に直結するため重要である[4][5][6]。

日本語での確認には、TensorFlow公式日本語チュートリアル、IBM SPSS の日本語ドキュメント、BASEプロダクトチームブログを使った[7][8][9]。公式翻訳や製品ドキュメントは用語・実務例の確認に使い、評価指標の数学的主張は論文と scikit-learn 公式資料で補強した。

## 日本語ソースで確認した点

TensorFlow公式日本語チュートリアルでは、Kaggle のクレジットカード不正検出データを使い、陽性が約0.17%しかない極端な不均衡データを扱っていることを確認した[7]。これは、AUPRC を prevalence と一緒に読む必要がある典型例である。

IBM SPSS の日本語ドキュメントでは、PR曲線はデータサンプルのスキューが非常に大きい場合に有用であり、クラス分布のスキューが大きいデータではROC曲線に代わる手段になると説明されている[8]。また、単純な線形補間がPR曲線推定を楽観的にしうる点も確認した[8]。

BASEプロダクトチームブログでは、不均衡データで同じしきい値・同じ再現率に見えても、クラス比が変わると precision が低下すること、ROC曲線だけでなくPR曲線も確認すると性能解釈の示唆が得られることを実装例つきで確認した[9]。これは日本語の実務補助資料として有用だが、本文の中心根拠は公式資料と査読論文に置いた。

## 限界と未解決問題

- AUPRC は陽性率に依存するため、異なるテスト分布やリサンプリング済みデータのスコアを直接比較しにくい。
- AUPRC は順位スコアの要約であり、実際のしきい値、調査件数、アラート件数、業務コストを自動では決めない。
- AP と台形AUPRCの違い、補間方法、同点スコアの扱い、sample weight の有無で値が変わる可能性がある。
- テストセットの陽性率が本番 prevalence と違う場合、AUPRC や precision の見え方も変わる。ケースコントロール型に負例をサンプリングした評価データでは特に注意する。
- AUROC と AUPRC のどちらが「正しい」かは、タスク目的による。全体の順位分離を見たいならAUROCも有用であり、陽性候補の純度を見たいならAUPRCが重要になる。
- 強いAUPRCが出た場合でも、データリーク、重複、時系列分割ミス、目的変数由来特徴量を確認する必要がある。

## 次に学ぶべき概念

- 混同行列
- Precision / Recall / Specificity / FPR
- ROC曲線とAUROC
- Average Precision と台形PR AUCの違い
- Precision@K / Recall@K
- prevalence と prior probability
- threshold tuning
- calibration と probability score
- stratified cross validation
- 不均衡データのサンプリングとデータリーク

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[AUROCの読み方]]
- [[CV設計とprivate LB再現]]
- [[F1-scoreの読み方]]
- [[accuracyの使い所と限界]]
- [[calibrationの基礎]]

今後の作成候補:

- 検証設計・評価指標サブMOC
- AUPRCの読み方の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「検証設計・評価指標」にこのノートを配置済み。
- 保存先: `30_検証設計・評価指標/AUPRCの読み方.md`
- 将来、同カテゴリのノートが増えた場合は 検証設計・評価指標サブMOC を作る。

## 参考文献

[1] Fawcett, T. (2006). "An introduction to ROC analysis." *Pattern Recognition Letters*, 27(8), 861-874. https://doi.org/10.1016/j.patrec.2005.10.010

[2] Davis, J., & Goadrich, M. (2006). "The Relationship Between Precision-Recall and ROC Curves." *Proceedings of the 23rd International Conference on Machine Learning*, 233-240. https://doi.org/10.1145/1143844.1143874

[3] Saito, T., & Rehmsmeier, M. (2015). "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets." *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

[4] scikit-learn developers. "precision_recall_curve." scikit-learn 1.8.0 documentation. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html

[5] scikit-learn developers. "average_precision_score." scikit-learn 1.8.0 documentation. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html

[6] scikit-learn developers. "Precision-Recall." scikit-learn 1.8.0 documentation. https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html

[7] TensorFlow. "不均衡データの分類." TensorFlow Core Tutorials. https://www.tensorflow.org/tutorials/structured_data/imbalanced_data?hl=ja

[8] IBM. "ROC 分析." IBM SPSS Statistics documentation. https://www.ibm.com/docs/ja/spss-statistics/cd?topic=features-roc-analysis

[9] BASEプロダクトチームブログ. (2024). "不均衡データにおけるROC曲線とPR曲線について." https://devblog.thebase.in/entry/2024/12/23/110000

## 更新ログ

- 2026-04-30: 初版作成。AUPRCをbaseline prevalenceと比較する読み方、AUROCとの違い、AP/PR AUCの実装差を整理。
