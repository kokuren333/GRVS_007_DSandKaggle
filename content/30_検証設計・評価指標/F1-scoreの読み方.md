---
title: "F1-scoreの読み方"
description: "precisionとrecallの調和平均としてF1-scoreを読み、不均衡分類での利点と限界を整理する。"
aliases:
  - "F1-scoreの読み方"
  - "F1スコアの読み方"
  - "F値の読み方"
tags:
  - vault/データサイエンスとkaggle
  - 種別/リサーチノート
  - 分野/機械学習
  - 分野/Kaggle
research_question: "precisionとrecallの調和平均としてF1を理解し、不均衡分類での利点と限界をどう読むか。"
source_policy: "分類評価指標の定義はscikit-learn公式とGoogle公式教材を優先し、F尺度の背景は情報検索の古典文献、限界はPR曲線・MCC比較の査読論文で補強した。日本語ではGoogle公式日本語版と大学教材を確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# F1-scoreの読み方

## このノートの問い

precision（適合率）とrecall（再現率）の調和平均としてF1-scoreを読むとき、何が「高い」と言えて、何を見落とすのか。特に、陽性クラスが少ない不均衡分類で、accuracyよりF1が役に立つ場面と、F1だけでは危ない場面を整理する。

## 先に要点

- F1-scoreはprecisionとrecallの調和平均で、二値分類では \(F_1 = 2TP/(2TP+FP+FN)\) と書ける。TN（真陰性）は式に入らないため、「陽性をどれだけ正確に拾えたか」に寄った指標である[1]。
- 調和平均なので、precisionとrecallの片方だけが高くてもF1は高くなりにくい。例えばprecisionが0.90でもrecallが0.10なら、F1は約0.18に落ちる[1][2]。
- 陽性が希少な不均衡分類では、全部を陰性と予測するだけでaccuracyが高く見えることがある。F1はFPとFNを明示的に罰するため、accuracyより有用な比較軸になりやすい[2]。
- ただしF1はTNを見ない。陰性クラスを正しく捨てられているか、全体のクラス比、誤分類コスト、確率の校正、しきい値依存性はF1単体では読めない[6][7]。
- Kaggleや実務では、F1だけでなく混同行列、precision、recall、PR曲線、Average Precision、MCC、業務上のFP/FNコストを併せて読むのが安全である[3][5][7]。

## 背景

分類モデルの評価では、accuracyが直感的で使いやすい。しかし、不均衡分類では「多数派だけを予測するモデル」が高accuracyに見えることがある。Googleの分類教材でも、陽性が1%しかないデータで常に陰性と予測するとaccuracyは99%になるが、陽性検出器としては役に立たない例が示されている[2]。

F1-scoreは、この問題に対して「陽性と予測したものの正しさ」と「実際の陽性を拾えた割合」を同時に見るための要約値である。もともとは情報検索におけるprecision/recall評価の流れで使われてきたF尺度に由来し、検索結果や分類結果の有効性を一つの数値で要約するために広く使われるようになった[3]。

## 基本概念

混同行列の4要素を先に置く。

| 記号 | 意味 | 例 |
|---|---|---|
| TP | 実際に陽性で、陽性と予測した数 | 不正取引を不正と検出 |
| FP | 実際は陰性だが、陽性と予測した数 | 正常取引を不正と誤検出 |
| FN | 実際は陽性だが、陰性と予測した数 | 不正取引を見逃す |
| TN | 実際に陰性で、陰性と予測した数 | 正常取引を正常と判定 |

precision（適合率）は、陽性と予測したもののうち本当に陽性だった割合である[1][2]。

$$
\mathrm{Precision} = \frac{TP}{TP + FP}
$$

recall（再現率）は、実際の陽性のうち陽性として拾えた割合である[1][2]。

$$
\mathrm{Recall} = \frac{TP}{TP + FN}
$$

F1-scoreはprecision \(P\) とrecall \(R\) の調和平均である[1][2]。

$$
F_1 = 2 \cdot \frac{P \cdot R}{P + R}
$$

混同行列で書くと、次の形になる[1][2]。

$$
F_1 = \frac{2TP}{2TP + FP + FN}
$$

調和平均は小さい値に強く引っ張られる。したがってF1は「precisionとrecallの両方がそこそこ良い」状態を高く評価し、片方だけを極端に上げたモデルを抑制する。

## 主要論点

### 1. F1は「正例を拾う評価」であり、全体正解率ではない

F1の式にはTNが入らない。これは欠陥というより、F1が「陽性検出」に焦点を絞った指標だからである。スパム検出、不正検知、疾患スクリーニング、レアな異常検知のように、陽性クラスの発見が主目的なら読みやすい。一方で、「正常を正常と判定する能力」も同じくらい重要な問題では、F1だけでは評価が偏る[1][6][7]。

### 2. 不均衡分類でaccuracyより読みやすい理由

陽性が少ないデータでは、accuracyは多数派クラスの予測に支配されやすい。F1はTNを含まないため、多数派の陰性を大量に正解しただけでは上がらない。FPとFNの両方が増えるとF1は下がるので、陽性検出の質をaccuracyより直接見やすい[2]。

ただし「不均衡なら常にF1が正しい」という意味ではない。PR曲線の研究では、強い不均衡ではROCプロットよりprecision-recallプロットのほうが将来の陽性予測性能を読みやすい場面があるとされる[5]。F1はそのPR空間上の一点、つまり特定のしきい値での要約値にすぎない。

### 3. F1はしきい値に依存する

確率を出す分類器では、どの確率以上を陽性とするかでTP、FP、FNが変わる。Googleの教材も、precision、recall、accuracyなどは固定しきい値で計算され、しきい値を変えると値が変わると説明している[2]。したがってF1を報告するときは、しきい値の決め方も評価設計の一部になる。

KaggleでF1が評価指標なら、モデルの確率出力そのものより、提出ラベルを作るしきい値調整がスコアに強く効くことがある。逆にlog lossやBrier scoreのような確率評価では、F1最大化のための0/1ラベル最適化だけでは足りない。

### 4. macro、micro、weightedで意味が変わる

多クラス分類や多ラベル分類では、クラスごとのF1をどう平均するかで読み方が変わる。scikit-learnでは `average='micro'`, `macro`, `weighted`, `samples` などが用意されている[1]。

| 平均方法 | 読み方 | 注意点 |
|---|---|---|
| macro F1 | 各クラスのF1を同じ重みで平均 | 少数クラスの悪さが見えやすい |
| weighted F1 | 各クラスのsupportで重み付け平均 | 多数派クラスに引っ張られやすい |
| micro F1 | 全クラスのTP/FP/FNを合算して計算 | 全体件数の影響が強い |

不均衡分類で「少数クラスを拾えているか」を見たいなら、macro F1や対象クラス別F1を確認する。weighted F1だけを見ると、少数クラスの失敗が隠れることがある。

### 5. F1の限界は「TNなし」「コストなし」「校正なし」

F1はFPとFNを同じ枠で罰するが、実務上のコストが同じとは限らない。疾患スクリーニングではFNの見逃しが重く、迷惑メールの自動削除ではFPが重いかもしれない。F1はこの非対称な損失を直接表現しない[2][6]。

また、F1は確率の良さを評価しない。0.51で陽性と出したモデルと0.99で陽性と出したモデルが、同じラベルを出せば同じF1になる。確率を意思決定に使うなら、log loss、Brier score、calibration curveなども見るべきである。

Chicco and Jurmanは、F1とaccuracyが不均衡データで過度に楽観的な結果を示す場合があり、MCCはTP、TN、FP、FNすべてを使うため、二値分類の混同行列評価でより情報量が多いと論じている[7]。この主張は「F1を使うな」というより、「F1だけで完結させるな」と読むのが実務的である。

## 信頼できるソースの読み方

この分野では、定義と実装の確認にはscikit-learn公式ドキュメントが強い。実際にKaggleやPython分析で使う関数の引数、`zero_division`、平均化方法、二値・多クラス・多ラベルでの扱いを確認できる[1]。

概念説明にはGoogle Machine Learning Crash Courseが使いやすい。accuracy、precision、recall、F1、しきい値、誤分類コスト、不均衡データを教育用に整理しており、日本語版もある[2]。

F尺度の背景にはvan Rijsbergenの情報検索の古典的教科書を参照した。現在の機械学習文脈でのF1と完全に同じ実装説明ではないが、precision/recallを統合する評価の歴史的背景として重要である[3]。

不均衡分類でのPR曲線の読み方はSaito and Rehmsmeier、F1の限界や代替指標はPowersおよびChicco and Jurmanを確認した[5][6][7]。これらはF1を「便利な単一指標」として使うだけでなく、何を無視しているかを検討するための根拠になる。

## 日本語ソースで確認した点

日本語ではGoogle Machine Learning Crash Courseの日本語版で、適合率・再現率・F1スコアの定義、しきい値依存性、不均衡データではaccuracyを避けるべき場面があることを確認した[2]。

また、東京電機大学の情報検索教材では、再現率と適合率のトレードオフ、F値が両者の調和平均であること、目的によって適合率重視か再現率重視かが変わることを確認した[8]。大学教材であり査読論文ではないため、定義確認と日本語用語確認の補助ソースとして扱った。

## 限界と未解決問題

- F1は陽性クラス中心の指標なので、陰性クラスの正解を無視してよい問題かを先に確認する必要がある。
- F1は固定しきい値の指標であり、モデルのランキング性能や確率校正を直接評価しない。
- FPとFNの業務コストが違う場合、F1最大化が意思決定上の最適化と一致するとは限らない。
- 多クラス分類では、macro/micro/weightedの選択で結論が変わる。平均F1だけでなく、クラス別F1とsupportを見る必要がある。
- 極端に陽性が少ないデータでは、validation splitの揺れだけでF1が大きく動くことがある。stratified split、group split、時系列splitなど、検証設計も同時に見る。

## 次に学ぶべき概念

- 混同行列
- precisionとrecallのトレードオフ
- しきい値調整
- Precision-Recall曲線
- Average Precision / PR AUC
- ROC曲線とROC AUC
- macro F1 / micro F1 / weighted F1
- Matthews correlation coefficient（MCC）
- balanced accuracy
- log lossと確率校正
- class imbalanceへの対処
- stratified cross validation

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[AUPRCの読み方]]
- [[AUROCの読み方]]
- [[CV設計とprivate LB再現]]
- [[accuracyの使い所と限界]]
- [[calibrationの基礎]]

今後の作成候補:

- 検証設計・評価指標サブMOC
- F1-scoreの読み方の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「検証設計・評価指標」にこのノートを配置済み。
- 保存先: `30_検証設計・評価指標/F1-scoreの読み方.md`
- 将来、同カテゴリのノートが増えた場合は 検証設計・評価指標サブMOC を作る。

## 参考文献

[1] scikit-learn developers. "f1_score." scikit-learn 1.8.0 documentation. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html

[2] Google for Developers. "分類: 精度、再現率、適合率、関連指標." Machine Learning Crash Course. https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall?hl=ja

[3] van Rijsbergen, C. J. (1979). *Information Retrieval* (2nd ed.). Butterworths. University of Glasgow online edition. https://www.dcs.gla.ac.uk/Keith/Preface.html

[4] Davis, J., & Goadrich, M. (2006). "The Relationship Between Precision-Recall and ROC Curves." ICML '06. https://doi.org/10.1145/1143844.1143874

[5] Saito, T., & Rehmsmeier, M. (2015). "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets." *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

[6] Powers, D. M. W. (2011). "Evaluation: From Precision, Recall and F-Measure to ROC, Informedness, Markedness & Correlation." *Journal of Machine Learning Technologies*, 2(1), 37-63. https://doi.org/10.9735/2229-3981

[7] Chicco, D., & Jurman, G. (2020). "The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation." *BMC Genomics*, 21, 6. https://doi.org/10.1186/s12864-019-6413-7

[8] 東京電機大学 山田研究室. "情報検索とは - 情報アクセスと知的処理." https://www.mlab.im.dendai.ac.jp/~yamada/ir/basic/retrieval.html

## 更新ログ

- 2026-04-30: 初版作成。F1-scoreの定義、不均衡分類での利点、しきい値依存性、TNを見ない限界、関連指標を整理した。
