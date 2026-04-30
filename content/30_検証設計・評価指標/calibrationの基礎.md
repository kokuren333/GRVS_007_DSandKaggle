# calibrationの基礎

## このノートの問い

分類モデルが出す「0.8」や「80%」という予測確率は、本当に同じような予測を集めたときの実際の発生率 80% に対応しているのか。calibration curve、Brier score、Platt scaling、isotonic regression を使って、予測確率の読み方・評価・補正方法を整理する。

## 先に要点

- calibration は、予測確率を「順位」ではなく「確率」として読めるかを問う。よく校正された二値分類器では、予測確率 0.8 付近のサンプルのうち、およそ 80% が陽性になる [1]。
- calibration curve、または reliability diagram は、予測確率をビンに分け、各ビンの平均予測確率と実際の陽性率を比べる図である [1]。
- Brier score は、二値分類では予測確率 \(p_i\) と実測ラベル \(y_i \in \{0,1\}\) の平均二乗誤差として読める [2][3]。
- ただし Brier score は calibration だけを測る値ではない。Murphy の分解では reliability、resolution、uncertainty が混ざるため、Brier score が低いことだけで「校正がよい」とは断定しない [1][4]。
- Platt scaling は、未校正スコアを sigmoid 関数に通して確率へ写すパラメトリックな後処理で、SVM の出力を確率化する文脈で広まった [5]。
- isotonic regression は、単調増加だけを仮定するノンパラメトリックな補正で、十分な calibration 用データがあると柔軟だが、少数データでは過学習しやすい [1][6]。
- Kaggle や実務では、モデル学習に使ったデータで calibration を合わせると楽観的になる。ベースモデル学習用データ、calibration 用データ、最終評価用データを分けるか、cross-validation ベースの手順を使う [1]。

## 背景

分類モデルの出力には、少なくとも二つの読み方がある。一つは「このサンプルは他のサンプルより陽性らしい」という順位スコアとしての読み方で、ROC AUC や Average Precision は主にこの性質を見る。もう一つは「このサンプルの発生確率は約 30% である」という確率としての読み方で、意思決定・期待値計算・リスク表示ではこちらが重要になる。

たとえば、広告クリック率、ローン default 確率、疾患リスク、Kaggle の log loss コンペでは、確率の絶対値が意味を持つ。0.51 と 0.99 は同じ陽性予測でも、後続の意思決定ではまったく違う。calibration は、この絶対値の信頼性を確認するための考え方である。

## 基本概念

### calibration

二値分類でモデルが \(p(x)=0.8\) を出したサンプル群を集めたとき、そのうち陽性ラベル \(Y=1\) の割合が約 0.8 なら、その確率帯ではよく校正されていると考える [1]。理想化すれば、次の関係を期待している。

$$
P(Y=1 \mid \hat{p}(X)=p) = p
$$

現実には同じ確率値が大量に出るとは限らないため、予測確率をビンに区切って近似的に調べる。

### calibration curve

calibration curve は、横軸に各ビンの平均予測確率、縦軸にそのビン内の実際の陽性率を置く [1]。対角線に近いほど、その範囲では予測確率と発生率が対応している。

- 点が対角線より下: 予測確率が実際の発生率より高く、過信気味。
- 点が対角線より上: 予測確率が実際の発生率より低く、控えめ。
- 端のビンにサンプルが少ない: 曲線の見た目が不安定になりやすい。

scikit-learn では `calibration_curve` や `CalibrationDisplay` がこの計算・可視化に対応している [1]。

### Brier score

二値分類でよく使う Brier score は次の形である [2][3]。

$$
\mathrm{BS} = \frac{1}{n}\sum_{i=1}^{n}(\hat{p}_i-y_i)^2
$$

完全に正しい確率を出せば 0 に近づき、外れた確率ほど大きくなる。0/1 ラベルに対する平均二乗誤差なので、回帰問題の MSE と同じ感覚で読める。ただし、Brier score は「確率の校正」「クラスを分ける力」「データ自体の不確実性」を同時に含む [1][4]。

### Platt scaling

Platt scaling は、未校正モデルのスコア \(f_i\) を sigmoid 関数で確率へ写す方法である [1][5]。

$$
P(y_i=1 \mid f_i)=\frac{1}{1+\exp(Af_i+B)}
$$

\(A\) と \(B\) は calibration 用データで推定する。モデルの歪みが sigmoid 型に近い場合、少ないパラメータで安定して補正しやすい。一方、歪みが複雑な場合は表現力が足りない。

### isotonic regression

isotonic regression は、スコアが高いほど確率も高いという単調性だけを仮定して、階段状の単調増加関数を学習する [1][6]。Platt scaling より柔軟で、任意の単調な歪みを補正しやすいが、その分 calibration 用データが少ないと過学習しやすい。scikit-learn 公式ドキュメントも、校正サンプルがかなり少ない場合の isotonic は推奨しにくいと注意している [1]。

## 主要論点

### 1. calibration curve は診断図であり、単独のスコアではない

calibration curve は、どの確率帯で過信・過小評価が起きているかを見るのに向く。たとえば 0.1 から 0.3 の低確率域は合っているが、0.8 以上の高確率域だけ過信している、といった局所的な問題を見つけられる [1]。

ただし、ビンの切り方で見た目が変わる。等幅ビンではサンプルが端に少なくなりやすく、等頻度ビンでは横軸の間隔が不均一になる。曲線を見るときは、ビンごとの件数や予測確率のヒストグラムも合わせて確認する。

### 2. Brier score は便利だが「校正だけ」の指標ではない

Brier score は、確率予測の平均二乗誤差として実装しやすく、scikit-learn でも `brier_score_loss` として提供されている [2]。しかし、Brier score が低いモデルは、校正がよいだけでなく、陽性と陰性をよく分離できている可能性もある。

Murphy の分解では、Brier score は reliability、resolution、uncertainty に分けて考えられる [4]。このため、calibration の診断では Brier score だけで順位付けせず、calibration curve、log loss、AUC、目的に応じた意思決定指標を併用する。

### 3. Platt scaling は低データ量で使いやすいが、形の仮定がある

Platt scaling はパラメータが少ないため、calibration 用データが限られる場合にも比較的安定しやすい [1][5]。SVM のように距離スコアは出るが確率としては読みにくいモデルの後処理として有名である。

一方、補正関数を sigmoid に固定するため、モデルの確率歪みが局所的・非対称・複雑な場合には補正しきれない。強いクラス不均衡では、スコア分布や calibration 用データの陽性件数にも注意が必要になる。

### 4. isotonic regression は柔軟だが、calibration セットを食う

isotonic regression は、単調性だけを守る階段関数を学習するため、sigmoid では表せない歪みも補正できる [1][6]。Niculescu-Mizil and Caruana は、Platt scaling と isotonic regression の比較を通じて、isotonic は強力だがデータ不足では過学習しやすいと整理している [6]。

Kaggle で isotonic を使う場合は、out-of-fold 予測を作ってから校正する、calibration セットを別に持つ、public leaderboard だけで補正を決めない、といった検証設計が重要になる。

### 5. 多クラス分類では「各クラスを校正すれば終わり」ではない

二値分類の Platt scaling や isotonic regression は、そのままでは一次元スコアの補正である。多クラス分類では one-vs-rest 的に各クラスを補正し、最後に確率和が 1 になるよう正規化する方法が使われる [1][7]。ただし、各クラスを独立に校正すると、クラス間の相対関係や確率和の扱いが追加の論点になる。

深層学習の多クラス分類では、logit に温度 \(T\) をかける temperature scaling もよく使われる。Guo らは、現代的なニューラルネットワークが高精度でも過信しうることを示し、temperature scaling を実用的な後処理として評価した [8]。

## 信頼できるソースの読み方

このノートでは、機械学習の実装上の定義は scikit-learn 公式ドキュメントを最優先した。`calibration_curve`、`CalibratedClassifierCV`、`brier_score_loss` は実務でそのまま使う API なので、式だけでなく、データ分割や isotonic の過学習注意まで公式説明で確認した [1][2]。

概念の由来は、Brier score の原論文、Murphy の分解、Platt scaling の原典、Niculescu-Mizil and Caruana、Zadrozny and Elkan、Guo らの論文を確認した [3][4][5][6][7][8]。これらは古典的または広く引用される一次資料であり、calibration の説明では二次ブログより優先してよい。

日本語では、機械学習の calibration を体系的に説明する公的資料は多くない。そこで、確率予報で「50% と予報したものが実際に約 50% 起きるか」を説明している気象庁公式ページを、calibration の直感を確認する日本語資料として使った [9]。また、Platt 論文や Zadrozny and Elkan 論文の書誌確認には CiNii/NDL の日本語メタデータも補助的に見た [10]。

## 日本語ソースで確認した点

気象庁の季節予報の精度説明では、確率で発表した予報が適切かどうかを、予報確率と実際の出現率の対応で説明している。たとえば 50% と予報したケースを集めたとき、実際にも約 50% 出現すれば、その確率は適切だったと読める [9]。これは機械学習の calibration curve と同じ発想であり、分野は気象予報だが、確率予測の校正を日本語で理解する助けになる。

CiNii Research と NDL Search では、Platt scaling の原典や Zadrozny and Elkan の校正関連論文の書誌情報を確認できた [10]。ただし、これらは日本語解説ではなく書誌メタデータなので、技術的な中身は原論文・公式ドキュメントに戻って読むのが安全である。

## 限界と未解決問題

- calibration curve はビン分けに依存するため、曲線の滑らかさや端の点を過剰解釈しない。
- Brier score は calibration 単独の指標ではない。モデル比較では、分解または補助指標が必要になる [1][4]。
- Platt scaling と isotonic regression は post-hoc calibration であり、元モデルの特徴量リークや分布シフトは直せない。
- calibration 用データと評価用データの分布が違うと、補正した確率も再びずれる。
- 多クラス・マルチラベル・ランキング問題では、二値分類の直感をそのまま移すと誤解しやすい。
- rare event では、陽性件数が少ないため高確率域の校正評価が不安定になりやすい。

## 次に学ぶべき概念

- reliability diagram
- expected calibration error, ECE
- maximum calibration error, MCE
- log loss と proper scoring rule
- Brier score decomposition
- temperature scaling
- beta calibration
- out-of-fold prediction
- class imbalance と rare event prediction
- decision curve analysis / cost-sensitive learning

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[AUPRCの読み方]]
- [[AUROCの読み方]]
- [[CV設計とprivate LB再現]]
- [[F1-scoreの読み方]]
- [[accuracyの使い所と限界]]

今後の作成候補:

- 検証設計・評価指標サブMOC
- calibrationの基礎の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「検証設計・評価指標」にこのノートを配置済み。
- 保存先: `30_検証設計・評価指標/calibrationの基礎.md`
- 将来、同カテゴリのノートが増えた場合は 検証設計・評価指標サブMOC を作る。

## 参考文献

[1] scikit-learn developers. "1.16. Probability calibration." scikit-learn User Guide. https://scikit-learn.org/stable/modules/calibration.html

[2] scikit-learn developers. "brier_score_loss." scikit-learn API Reference. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html

[3] Brier, G. W. (1950). "Verification of Forecasts Expressed in Terms of Probability." Monthly Weather Review, 78(1), 1-3. https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2

[4] Murphy, A. H. (1973). "A New Vector Partition of the Probability Score." Journal of Applied Meteorology, 12(4), 595-600. https://doi.org/10.1175/1520-0450(1973)012%3C0595:ANVPOT%3E2.0.CO;2

[5] Platt, J. C. (1999). "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods." Advances in Large Margin Classifiers. NDL Search: https://ndlsearch.ndl.go.jp/books/R100000136-I1572824500548904064

[6] Niculescu-Mizil, A., & Caruana, R. (2005). "Predicting Good Probabilities with Supervised Learning." ICML 2005, 625-632. https://doi.org/10.1145/1102351.1102430

[7] Zadrozny, B., & Elkan, C. (2002). "Transforming Classifier Scores into Accurate Multiclass Probability Estimates." KDD 2002, 694-699. https://doi.org/10.1145/775047.775151

[8] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). "On Calibration of Modern Neural Networks." Proceedings of Machine Learning Research, 70, 1321-1330. https://proceedings.mlr.press/v70/guo17a.html

[9] 気象庁. 「季節予報の精度」. https://www.jma.go.jp/jma/kishou/know/kisetsu_riyou/accuracy/index.html

[10] CiNii Research. "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods." https://cir.nii.ac.jp/crid/1570009750059312000

## 更新ログ

- 2026-04-30: 初版作成。calibration curve、Brier score、Platt scaling、isotonic regression の基礎と、Kaggle・実務での検証上の注意を整理。
