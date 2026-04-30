---
title: "precisionとrecall"
description: "偽陽性と偽陰性のトレードオフから、検出タスク・スクリーニングタスクでのprecisionとrecallの意味を整理する。"
aliases:
  - "precisionとrecall"
  - "適合率と再現率"
  - "精度と再現率"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - 分野/機械学習
  - 分野/評価指標
research_question: "偽陽性と偽陰性のトレードオフを整理し、検出タスクやスクリーニングタスクでの意味を理解する。"
source_policy: "機械学習・情報検索の公式ドキュメント、標準的教科書、PR/ROC評価論文、検診・診断性能の公的資料、日本語の国立がん研究センター資料を優先した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# precisionとrecall

## このノートの問い

precision（適合率）とrecall（再現率）は、二値分類・検出・検索・スクリーニングで「陽性と判定したものの正しさ」と「本当に陽性であるものをどれだけ拾えたか」を分けて見る指標である。特に知りたいのは、偽陽性（false positive; FP）と偽陰性（false negative; FN）のどちらをどの程度許容するかによって、モデルのしきい値や運用判断がどう変わるかである。

## 先に要点

- precision は「陽性と予測したもののうち、本当に陽性だった割合」で、$TP/(TP+FP)$ と定義される。偽陽性を増やしたくない検出タスクでは重要になる[1]。
- recall は「本当に陽性であるもののうち、陽性として拾えた割合」で、$TP/(TP+FN)$ と定義される。見逃しを減らしたい検出・スクリーニングでは重要になる[1]。
- しきい値を下げると、多くの場合、陽性判定が増えて recall は上がりやすいが、偽陽性も増えて precision は下がりやすい。逆にしきい値を上げると precision は上がりやすいが、偽陰性が増えて recall は下がりやすい[1][2]。
- 情報検索では precision は「返した結果のうち関連がある割合」、recall は「関連文書全体のうち返せた割合」として古くから使われてきた[3]。
- 不均衡データでは ROC 曲線だけでは陽性クラスの実用的な質を読み誤ることがあるため、Precision-Recall 曲線や Average Precision を併用するとよい[4][5]。
- 医療スクリーニングの文脈では recall に近い概念は感度（sensitivity）であり、偽陰性を減らす指標である。一方、precision に近い概念は陽性的中度・PPVであり、陽性判定の中に本当の陽性がどれだけ含まれるかを表す[6][7]。
- スクリーニングでは見逃しを減らすことだけを追うと偽陽性が増え、不要な精密検査、心理的負担、身体的負担が増える。国立がん研究センターも、感度を上げることだけに注目すると偽陽性者が多く発生すると説明している[8]。

## 背景

分類モデルを accuracy だけで見ると、どの種類の間違いが起きているかが見えにくい。たとえば、陽性が1%しかないデータで全件を陰性と予測すれば accuracy は99%になるが、陽性を1件も検出できない。このような場面では、混同行列の $TP, FP, FN, TN$ に分解して、precision と recall を別々に読む必要がある。

検出タスクやスクリーニングタスクでは、陽性クラスは「不正取引」「疾患あり」「要対応レビュー」「故障予兆」「スパム」「危険投稿」など、見逃すと損失が大きい対象であることが多い。ただし、陽性判定を増やしすぎると、正常な取引を止める、健康な人に精密検査を促す、レビュー担当者の作業量を増やす、といった別の損失が生じる。このため precision と recall は単なる数式ではなく、業務上のコスト配分を表す指標として読む。

## 基本概念

混同行列は次の4要素で整理する。

| 実際 | 予測陽性 | 予測陰性 |
|---|---:|---:|
| 実際に陽性 | TP（真陽性） | FN（偽陰性） |
| 実際に陰性 | FP（偽陽性） | TN（真陰性） |

precision と recall は次のように定義される[1]。

$$
\mathrm{Precision} = \frac{TP}{TP + FP}
$$

$$
\mathrm{Recall} = \frac{TP}{TP + FN}
$$

precision は、モデルが「陽性」と言った集合の純度を見る。したがって、precision が低いとは、陽性アラートや検索結果の中にノイズが多いという意味である。スパム検出で通常メールをスパム扱いする、異常検知で正常設備を停止対象にする、推薦で関係のない候補を大量に出す、といった失敗は precision の低さとして現れやすい。

recall は、実際に陽性だった集合の捕捉率を見る。したがって、recall が低いとは、拾うべき対象を見逃しているという意味である。不正取引を見逃す、疾患ありの人を陰性と判定する、危険投稿を通してしまう、といった失敗は recall の低さとして現れやすい。

F1 は precision と recall の調和平均であり、両方を1つにまとめるときに使われる。

$$
F1 = \frac{2 \cdot \mathrm{Precision} \cdot \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}
$$

ただし、F1 は偽陽性と偽陰性のコストを同じ重さで扱うような指標である。実務では、見逃しが致命的なのか、誤警報が致命的なのかを先に決めた上で、precision、recall、F1、$F_\beta$、PR曲線を選ぶべきである。

## 主要論点

### 1. しきい値は「偽陽性と偽陰性の交換比率」を決める

多くの分類モデルは、最初から0/1のラベルを出すのではなく、陽性らしさのスコアや確率を出す。そのスコアにしきい値を置くことで、陽性・陰性を決める。しきい値を下げれば陽性判定が増えるため、拾える陽性は増えやすい。一方で、陰性を陽性扱いする数も増えやすい。つまり recall を上げようとすると FP が増え、precision が下がることがある[1][2]。

逆に、しきい値を上げると、かなり確信があるものだけを陽性にするため FP は減りやすい。しかし、本当は陽性だがスコアが中程度の対象を落とすため FN が増え、recall が下がることがある。precision と recall のトレードオフは、モデルそのものだけでなく、運用しきい値の問題でもある。

### 2. 検出タスクでは「アラート後の処理能力」も precision を決める

異常検知、不正検出、レビュー対象抽出では、recall を高めて多く拾うことが魅力的に見える。しかし、アラートを人が確認する場合、precision が低いと確認作業の大半が空振りになる。たとえば1000件のアラートのうち本当の陽性が20件なら precision は2%であり、担当者は980件の偽陽性を処理しなければならない。

この場合、モデル評価では「recall 80%」だけでなく、「1日あたり何件のアラートを人が処理できるか」「その上位K件に本当の陽性がどれだけ入るか」を見る。情報検索の文脈では Precision@K や Average Precision が使われるが、検出タスクでも「上位から順に調査する」運用なら同じ発想が使える[3][5]。

### 3. スクリーニングでは recall だけでなく PPV も見る

医療・公衆衛生のスクリーニングでは、recall に対応する考え方は感度である。感度は疾患のある人を陽性として拾う割合であり、偽陰性を減らす指標である[6][7]。一方、precision に近い概念は陽性的中度・PPVであり、検査陽性者のうち本当に疾患がある人の割合を表す[7][9]。

スクリーニングは健康な人を大量に含む集団に適用されるため、疾患の有病率が低いと、感度・特異度が高くても PPV は低くなりうる。国立がん研究センターのがん検診プロセス指標でも、陽性反応適中度は受診者のリスク特性に影響され、がん罹患率の低い層が多いと低くなると説明されている[9]。

### 4. 偽陰性をゼロに近づける設計は、偽陽性の害を増やしうる

スクリーニングでは見逃しを減らすことが重要だが、感度だけを最大化する設計は危険である。国立がん研究センターは、がん検診で感度を上げて見落としを抑えることだけに注目すると、がんではないのにがん疑いとされる偽陽性者が多く発生すると説明している[8]。大腸がん検診ガイドラインの説明でも、検診の不利益として偽陰性率、偽陽性率、過剰診断、偶発症、放射線被曝、感染、心理的・身体的負担などが挙げられている[10]。

機械学習の検出タスクでも同じである。偽陰性を減らすためにしきい値を下げれば、偽陽性対応のコストが増える。逆に、偽陽性を減らすためにしきい値を上げれば、見逃しが増える。したがって「どちらが大事か」ではなく、「偽陽性1件と偽陰性1件の損失をどう見積もるか」を明示する必要がある。

### 5. 不均衡データでは PR 曲線を読む

陽性が少ない不均衡データでは、ROC AUC が高くても、実際の陽性アラートの精度が低いことがある。Saito and Rehmsmeier は、不均衡データの二値分類評価では ROC plot より Precision-Recall plot の方が有益な場合があると論じている[4]。Davis and Goadrich も、PR曲線とROC曲線の関係を整理し、不均衡な陽性クラスの性能比較ではPR空間の解釈が重要になることを示した[5]。

Kaggleや実務の検出タスクでは、ROC AUC、PR AUC、Average Precision、Precision@K、Recall@K、混同行列を併用するのが安全である。特に「上位何件を人が見るか」が決まっている場合、全しきい値の平均的な曲線だけでなく、実際に運用するKやしきい値での precision/recall を確認する。

## 信頼できるソースの読み方

この分野では、ソースを用途別に読む。

- 定義と実装: scikit-learn 公式ドキュメントを優先する。実際のPython実装で使う関数名、引数、平均方法、PR曲線の仕様に直結するためである[1]。
- 概念史と情報検索: Manning, Raghavan, Schuetze の情報検索教科書を、precision/recall の検索評価としての標準的説明として読む[3]。
- 不均衡データと曲線評価: Saito and Rehmsmeier、Davis and Goadrich の論文を、ROCとPRの使い分けの根拠として読む[4][5]。
- スクリーニング・診断性能: CDC、NCBI Bookshelf、国立がん研究センターの資料を、感度・特異度・PPV・偽陽性・偽陰性の実務上の意味を確認する資料として読む[6][7][8][9][10]。

注意点として、precision と PPV は数式上は同じ $TP/(TP+FP)$ だが、文脈が異なる。機械学習では予測ラベルの評価、医療では検査陽性者に疾患がある確率として読まれる。また recall と感度も数式上は同じ $TP/(TP+FN)$ だが、スクリーニングでは「一定期間後に発見された偽陰性」など、疾患確認の定義が評価値に影響する[8]。

## 日本語ソースで確認した点

日本語では、国立がん研究センターの資料で、がん検診の感度、偽陰性、見落とし、特異度、偽陽性、不利益の関係を確認した。特に、感度を上げて見落としを抑えることだけに注目すると偽陽性が多く発生する、偽陽性は心理的負担や精密検査の負担につながる、という説明は、precision/recall のトレードオフをスクリーニングの文脈で理解するうえで重要である[8]。

また、がん検診の都道府県別プロセス指標では、陽性反応適中度が「要精検者のうち、がんが発見された人の割合」と説明され、低い場合は不必要な陽性判定、つまり偽陽性が多い可能性があるとされている。さらに、陽性反応適中度は受診者のリスク特性に影響されるため、モデルの precision と同様、母集団の陽性率を無視して読んではいけない[9]。

大腸がん検診ガイドライン公開に関する国立がん研究センターの説明では、検診の利益と不利益のバランスを考慮すること、不利益に偽陰性率・偽陽性率・過剰診断・偶発症などが含まれることを確認した[10]。これは、機械学習モデルでも単一指標を最大化するのではなく、運用上の害と便益を一緒に評価する必要があることと対応する。

## 限界と未解決問題

- precision/recall はラベルが正しいことを前提にする。教師データの陽性・陰性ラベルにノイズがあると、評価値も歪む。
- しきい値を検証データで選んだ場合、同じ検証データで最終性能を報告すると楽観的になることがある。しきい値選択用と最終評価用を分けるか、交差検証で扱う必要がある。
- precision は陽性率に強く依存する。別の母集団、別の時期、別の地域にモデルを適用すると、同じ感度・特異度でも precision が変わる。
- F1 は偽陽性と偽陰性の業務コストを自動的には反映しない。コストが非対称なら $F_\beta$、期待損失、意思決定曲線、制約付き最適化などを検討する。
- スクリーニングでは、偽陽性・偽陰性だけでなく、過剰診断、フォローアップ遵守、検査間隔、対象集団の選定、資源制約も評価対象になる。

## 次に学ぶべき概念

- 混同行列
- specificity（特異度）
- false positive rate（偽陽性率）
- false negative rate（偽陰性率）
- ROC曲線とAUC
- Precision-Recall曲線とAverage Precision
- Precision@K / Recall@K
- F1 と $F_\beta$
- しきい値最適化
- クラス不均衡
- 陽性的中度（PPV）と陰性的中度（NPV）
- 有病率・事前確率
- 校正（calibration）
- コスト感度学習

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[AUPRCの読み方]]
- [[AUROCの読み方]]
- [[CV設計とprivate LB再現]]
- [[F1-scoreの読み方]]
- [[accuracyの使い所と限界]]

今後の作成候補:

- 検証設計・評価指標サブMOC
- precisionとrecallの実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「検証設計・評価指標」にこのノートを配置済み。
- 保存先: `30_検証設計・評価指標/precisionとrecall.md`
- 将来、同カテゴリのノートが増えた場合は 検証設計・評価指標サブMOC を作る。

## 参考文献

[1] scikit-learn developers. "precision_recall_curve." scikit-learn 1.8.0 documentation. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html

[2] scikit-learn developers. "Precision-Recall." scikit-learn documentation example. https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html

[3] Manning, C. D., Raghavan, P., & Schuetze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. Book DOI: https://doi.org/10.1017/CBO9780511809071 ; online edition: https://nlp.stanford.edu/IR-book/html/htmledition/irbook.html

[4] Saito, T., & Rehmsmeier, M. (2015). "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets." *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

[5] Davis, J., & Goadrich, M. (2006). "The Relationship between Precision-Recall and ROC Curves." *Proceedings of the 23rd International Conference on Machine Learning*, 233-240. https://doi.org/10.1145/1143844.1143874

[6] Centers for Disease Control and Prevention. "Diagnostic Sensitivity and Specificity." CDC Lab Training job aid, 2022. https://www.cdc.gov/labtraining/docs/job_aids/additional_resources/sensitivity_and_specificity_final_5_23_2022_508.pdf

[7] International Agency for Research on Cancer. "Performance measures." In *Assessment of cancer screening: a primer*. NCBI Bookshelf. https://www.ncbi.nlm.nih.gov/books/NBK550207/

[8] 国立がん研究センター. 「青森県のがん検診での見落としに関する報道について」. 2017. https://www.ncc.go.jp/jp/information/pr_release/2017/0713/index.html

[9] 国立がん研究センター がん情報サービス. 「がん検診の都道府県別プロセス指標」. https://ganjoho.jp/reg_stat/statistics/stat/screening/process-indicator.html

[10] 国立がん研究センター. 「科学的根拠に基づくわが国の大腸がん検診を提言 『有効性評価に基づく大腸がん検診ガイドライン』2024年度版公開」. 2024. https://www.ncc.go.jp/jp/information/pr_release/2024/1127/index.html

## 更新ログ

- 2026-04-30: 初版作成。precision/recallの定義、偽陽性・偽陰性のトレードオフ、検出タスクとスクリーニングタスクでの読み方を整理。
