---
title: "feature engineeringの全体像"
description: "集計、変換、エンコーディング、交互作用、時系列特徴、テキスト特徴など、予測に効く情報を作る考え方を整理する。"
aliases:
  - "feature engineering"
  - "特徴量エンジニアリング"
  - "特徴量作成"
tags:
  - vault/データサイエンスとkaggle
  - 種別/リサーチノート
  - topic/特徴量エンジニアリング
  - topic/Kaggle
research_question: "集計、変換、エンコーディング、交互作用、時系列特徴、テキスト特徴など、予測に効く情報をどう作り、どう評価すればよいか。"
source_policy: "機械学習の総論論文、scikit-learn・Featuretoolsなどの公式資料、特徴量関連の査読論文、日本語の公的・職能団体資料を優先した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# feature engineeringの全体像

## このノートの問い

feature engineering、つまり特徴量エンジニアリングとは、元データをそのままモデルへ渡すのではなく、予測対象に関係しそうな情報を数値ベクトルとして取り出し、モデルが学習しやすい形へ変換する作業である。このノートでは、Kaggleや実務の表形式データを念頭に、集計、変換、エンコーディング、交互作用、時系列特徴、テキスト特徴を、ばらばらなテクニックではなく「予測時点で使える情報を、検証に耐える形で表現する設計」として整理する。

## 先に要点

- feature engineeringは、モデルの入力表現を作る作業であり、機械学習では「表現・評価・最適化」のうち表現を担う。Domingosは、実務的な機械学習では特徴量設計が性能を大きく左右すると述べている[1]。
- 良い特徴量は、目的変数を直接見ずに予測時点で利用でき、train/validation/testの分割に沿って再現でき、モデルの仮定と相性がよい。検証データの情報を前処理に混ぜるとデータリークになり、評価が楽観的になる[2]。
- 数値変換、カテゴリエンコーディング、テキストベクトル化、交互作用特徴は、scikit-learnでは`Pipeline`や`ColumnTransformer`で列ごとに管理できる。これは前処理を学習データ内でfitし、検証データにはtransformだけを適用するためにも重要である[2][3]。
- 集計特徴は、顧客、商品、店舗、セッションなどの単位で「過去の回数・合計・平均・直近性・ばらつき」を作る発想である。FeaturetoolsのDeep Feature Synthesisは、集計プリミティブと変換プリミティブを重ねて関係データから特徴を自動生成する方法として整理されている[4][5]。
- カテゴリ特徴はone-hot、ordinal、target encoding、hashing、embeddingなどに変換する。高カーディナリティではtarget encodingやhashingが効く場合があるが、target encodingはfold外計算や平滑化を誤るとリークしやすい[6][7]。
- 時系列特徴は「未来を使わない」ことが最優先である。ラグ、移動平均、ローリング集計、経過時間、周期特徴は有効だが、集計窓が予測時点を越えると検証が壊れる。tsfreshのように多数の時系列特徴を抽出し、関連性検定で絞る発想もある[8]。
- テキスト特徴は、文字列をそのままではなく、Bag-of-Words、n-gram、TF-IDF、hashing、embeddingなどの数値表現にする。scikit-learnはCountVectorizer、TfidfVectorizer、HashingVectorizerを公式に提供している[9]。
- 日本語資料では、統計局Data StaRtがデータサイエンスを「データから予測モデルを組み立てる」帰納的アプローチとして説明しており、DS協会/IPAのスキル資料もデータ理解・加工・分析設計をデータサイエンス実務の技能として位置づけている[10]。

## 背景

機械学習モデルは、最終的には行列やテンソルとして表された入力からパターンを学ぶ。したがって、元データがCSV、ログ、取引履歴、商品説明文、時系列センサー値、ユーザー行動履歴であっても、モデルの前には「行ごとの特徴量」と「目的変数」の関係として表現し直す必要がある。

Kaggleの表形式コンペでは、強いモデルを使うだけではなく、CV設計に合った特徴量を作れるかが大きい。たとえば同じ購入履歴でも、「ユーザーの累計購入回数」「直近30日の購入金額」「商品カテゴリ別の購入比率」「前回購入からの経過日数」「説明文に含まれる単語のTF-IDF」は、それぞれ違う仮説を表す。feature engineeringは、この仮説を機械学習モデルが読める列に変換する作業である。

ただし、特徴量は増やせばよいものではない。多すぎる特徴は過学習、計算量増大、解釈困難、CVとLBの乖離を招く。特に時系列、グループ集計、target encoding、テキスト統計では、検証foldや予測時点の外側の情報を混ぜやすい。したがって、特徴量作成は[[EDAの基本手順]]、[[データ型を理解する]]、[[cross validationの基礎]]と一体で考える。

## 基本概念

### 特徴量とは何か

特徴量は、モデルが1サンプルを読むための説明変数である。数学的には、元データから入力ベクトル \(x = (x_1, x_2, \ldots, x_p)\) を作る写像

$$
\phi: \text{raw data} \rightarrow \mathbb{R}^p
$$

を設計する作業と見なせる。feature engineeringは、この\(\phi\)を人間の仮説、ドメイン知識、EDA、検証結果に基づいて改善することである。

### 変換特徴

変換特徴は、1つまたは少数の列から新しい列を作る。代表例は、対数変換、標準化、正規化、クリッピング、ビニング、日付分解、周期変換、欠損フラグである。数値の分布が歪んでいるとき、\(\log(1+x)\)やBox-Cox/Yeo-Johnsonのような変換が線形モデルや距離ベースモデルに効く場合がある。scikit-learnの前処理機能は、標準化、正規化、カテゴリ符号化、多項式特徴などを公式に提供している[3]。

### 集計特徴

集計特徴は、複数行を別の単位へまとめる。顧客別、商品別、店舗別、セッション別、月別などで、`count`、`sum`、`mean`、`median`、`std`、`min`、`max`、`nunique`、直近値、累積値を作る。関係データやログデータでは、1行だけでは弱い情報が、集計によって強い行動履歴になる。

FeaturetoolsのDeep Feature Synthesisでは、`count`や`mean`などの集計プリミティブと、`month`や`hour`などの変換プリミティブを積み重ねることで、関係テーブルから深い特徴を作ると説明されている[4]。元論文でも、関係データに対して数学関数を逐次適用して特徴を生成する方法として提案されている[5]。

### エンコーディング

カテゴリ、テキスト、ID、時刻、欠損状態は、モデルが扱える数値へ変換する必要がある。scikit-learnの前処理ドキュメントは、カテゴリ特徴をone-hotやordinalなどで符号化する方法を示している[3]。カテゴリの整数コードをそのまま数値として渡すと、順序や距離が存在しないのに「大きい・小さい」をモデルが読んでしまうことがある。

### 交互作用特徴

交互作用特徴は、複数の特徴が同時に成り立つときだけ意味を持つ情報を表す。数値なら \(x_1x_2\)、カテゴリなら「都道府県 × 商品カテゴリ」、日付なら「曜日 × 時間帯」などである。scikit-learnの`PolynomialFeatures`は、多項式特徴と交互作用項を生成し、特徴数が次数と元特徴数に応じて急増し高次数では過学習しやすいと注意している[3]。

### 時系列特徴

時系列特徴では、時刻順序が制約になる。ラグ、移動平均、累積集計、直近イベントからの経過時間、季節性、曜日、祝日、月末月初、前回差分などが代表例である。tsfresh論文は、時系列特徴抽出が時間のかかる作業であり、多数の特徴を抽出して仮説検定で関連するものを選ぶPythonパッケージを提案している[8]。

### テキスト特徴

テキスト特徴では、自由記述をトークン、文字n-gram、単語n-gram、TF-IDF、ハッシュ、埋め込みへ変換する。scikit-learnは、テキストを機械学習で使うには単語出現やTF-IDFなどの数値特徴へ変換する必要があり、CountVectorizer、TfidfVectorizer、HashingVectorizerを提供している[9]。表形式コンペでも、商品名、レビュー、説明文、カテゴリパス、URL、エラーメッセージのような文字列列が予測に効くことがある。

## 主要論点

### 1. 特徴量は「予測時点で使える情報」だけで作る

特徴量作成で最も重要なのは、予測時点の情報境界である。たとえば、売上を翌週予測するなら、翌週以降の売上、全期間平均、テスト期間を含むカテゴリ頻度、検証foldの目的変数を含むtarget encodingは使えない。scikit-learnは、テストデータを前処理のfitに使うことをデータリークとして説明し、前処理は学習データでfitし、テストデータにはtransformだけを適用すべきだとしている[2]。

この観点では、特徴量のメモに「この列はいつ利用可能か」「どの単位で集計したか」「fold内で計算したか」を残すとよい。特にKaggleでは、CVが良いのにprivate LBで落ちる原因として、特徴量のリーク、グループ重複、時系列の未来参照、public LBへの過適合がよく起こる。

### 2. 集計特徴は「粒度」を先に決める

集計特徴は強力だが、粒度を誤ると意味が崩れる。顧客別平均、商品別平均、店舗別平均、月別平均は、それぞれ違う問いに答えている。さらに、学習fold全体で作る平均なのか、過去期間だけで作る平均なのか、同じ予測対象を含めてよいのかでリーク可能性が変わる。

典型的な集計特徴は次のように整理できる。

| 種類 | 例 | 何を表すか | 注意点 |
|---|---|---|---|
| 頻度 | 顧客の購入回数、商品レビュー数 | 活動量、人気度、信頼性 | testを含めた頻度が許されるか確認 |
| 金額集計 | 合計、平均、中央値、最大 | 購買力、価格帯、規模 | 未来期間を含めない |
| ばらつき | 標準偏差、四分位範囲 | 安定性、異常度 | 件数が少ない群は不安定 |
| 比率 | カテゴリ別比率、成功率 | 構成、傾向 | 分母ゼロと平滑化 |
| 直近性 | 最終購入からの日数 | recency | 予測基準日を明確にする |
| 累積 | 過去累積回数、累積売上 | 履歴の蓄積 | 時系列順に計算する |

### 3. カテゴリエンコーディングはカーディナリティとモデルで選ぶ

カテゴリ特徴の選択肢は、カテゴリ数、未知カテゴリ、モデル、データ量で変わる。カテゴリ数が少ないならone-hotが扱いやすい。順序が本当にあるならordinalも使える。カテゴリ数が多い場合は、頻度エンコーディング、target encoding、hashing、embeddingなどを検討する。

target encodingは、高カーディナリティ特徴を目的変数の統計量で置き換えるため、強力な場合がある。Pargentらのベンチマークは、正則化付きtarget encodingが高カーディナリティ特徴で有効になり得ることを示している[6]。ただし、目的変数を使うため、各foldの学習部分だけで統計量を計算し、検証部分へ適用するout-of-fold設計が必要である。

hashingは、カテゴリやテキストの語彙を固定次元へ写す。Weinbergerらのfeature hashing論文は、大規模な特徴をハッシュで低次元表現へ写す方法を扱っている[7]。辞書を持たずに未知カテゴリへ対応しやすい一方、衝突が起こり、元カテゴリ名の解釈性は落ちる。

### 4. 交互作用特徴は仮説があるところから作る

交互作用特徴は、特徴数を急増させる。全組み合わせを作るより、「この組み合わせで意味が変わる」という仮説から始めるほうがよい。たとえば、賃料予測なら「駅距離 × 都心区分」、購買予測なら「ユーザーセグメント × 商品カテゴリ」、広告クリック予測なら「曜日 × 時間帯」が候補になる。

線形モデルでは交互作用特徴が効きやすい。木系モデルや勾配ブースティングは分岐の組み合わせで非線形な相互作用を表現できるが、明示的な交互作用や集計特徴が効く場合もある。交互作用を作ったら、CVで「平均だけでなくfoldごとの改善」を確認する。

### 5. 時系列特徴はrollingの窓とgapを明示する

時系列特徴では、`shift`してから`rolling`する、予測基準日時より前だけを集計する、validation期間とのgapを置く、学習・検証の時刻順を守る、という手順が重要になる。たとえば「過去7日平均」を作るなら、当日売上を含むのか、前日までなのか、予測時刻に当日途中の売上が見えるのかを定義する必要がある。

時系列特徴の例は次の通り。

| 特徴 | 例 | 注意点 |
|---|---|---|
| ラグ | 1日前、7日前、同月前年 | 欠損が発生する |
| rolling | 過去7日平均、過去30日最大 | 現在値を含めるか定義 |
| expanding | 過去累積平均、累積件数 | 初期期間が不安定 |
| 差分 | 前日差、前年比 | 周期と単位を合わせる |
| 経過時間 | 前回購入からの日数 | 前回イベントがない場合を処理 |
| 周期 | 曜日、月、祝日、sin/cos | カテゴリ扱いか周期変換か選ぶ |

### 6. テキスト特徴は「短いカテゴリ文字列」と「自然文」を分ける

商品名、住所、URL、カテゴリパス、レビュー本文は、同じ文字列型でも性質が違う。短いラベルならカテゴリとしてone-hotやtarget encodingにすることもある。自由文なら、Bag-of-Words、文字n-gram、単語n-gram、TF-IDF、埋め込みを検討する。

日本語テキストでは、単語分割、表記ゆれ、全角半角、数字、固有名詞、助詞、ストップワードが問題になる。英語向けの単語n-gramだけをそのまま使うより、文字n-gramや形態素解析を含めて比較するとよい。URLや商品コードのような文字列では、文字n-gramや正規表現由来の特徴が効く場合がある。

### 7. 特徴量評価は「単体の相関」だけで決めない

単体の相関や重要度は有用だが、それだけで特徴量の良し悪しは決められない。相関が低くても、他の特徴との交互作用で効くことがある。逆に相関が高すぎる特徴はリークかもしれない。特徴量評価では、次を組み合わせる。

- CVスコアの改善
- foldごとの改善の一貫性
- permutation importanceやSHAPなどの重要度
- 学習時間・推論時間・メモリ増加
- public/private LBやhold-outでの再現性
- 業務上・コンペ仕様上の利用可能性

## 信頼できるソースの読み方

この分野では、単一の「feature engineering標準」だけを読むより、用途別にソースを分けるのがよい。

- 機械学習の総論: Domingosの論文は、特徴表現が機械学習の中心課題の一つであることを把握するための総論として読む[1]。
- 実装仕様: scikit-learn公式ドキュメントは、`Pipeline`、`ColumnTransformer`、カテゴリ符号化、テキスト特徴、交互作用特徴、データリーク対策の実装上の一次資料として読む[2][3][9]。
- 自動特徴量生成: Featuretools公式ドキュメントとDeep Feature Synthesis論文は、関係データでの集計・変換・特徴スタッキングを理解する資料として読む[4][5]。
- 特定手法のエビデンス: target encoding、feature hashing、tsfreshの論文は、強いが誤用しやすい手法の根拠と限界を確認するために読む[6][7][8]。
- 日本語ソース: 統計局Data StaRtとDS協会/IPA資料は、日本語でデータサイエンス実務の位置づけを確認するには有用だが、個別のKaggle特徴量手法は英語の公式ドキュメントや論文で補う[10]。

## 日本語ソースで確認した点

統計局Data StaRtでは、データサイエンスを統計学と情報学の融合分野とし、実際のデータから予測モデルを組み立てる帰納的アプローチとして説明している[10]。これは、feature engineeringを「データから予測に効く表現を作る」作業として位置づける理解と整合する。

データサイエンティスト協会とIPAの資料では、データサイエンス領域のスキルやタスクが、データ理解、加工、分析、実装、活用の流れとして整理されている[10]。feature engineeringという英語名の個別テクニック集ではなく、データ加工・分析設計・モデル構築をつなぐ実務技能として扱うのが妥当である。

一方、日本語の公的資料だけでは、target encoding、feature hashing、時系列特徴抽出、テキストベクトル化、KaggleのCV設計の細部までは不足しやすい。そのため、このノートでは日本語資料で概念の位置づけを確認し、実装・手法の細部は英語の公式ドキュメントと査読論文で補った。

## 限界と未解決問題

- 特徴量の有効性はデータセット、評価指標、モデル、CV設計に強く依存する。一般に効く特徴はあっても、常に効く特徴はない。
- 木系モデル、線形モデル、ニューラルネット、近傍法では、同じ特徴量の効き方が違う。あるモデルで不要な変換が、別のモデルでは必須になることがある。
- target encodingや集計特徴は、リーク対策を含めた設計が難しい。CV外で良く見える特徴が、本番やprivate LBで落ちることがある。
- 自動特徴量生成は候補探索を広げるが、予測時点、業務意味、解釈性、計算量、特徴数増加の制御は人間が確認する必要がある。
- テキストや時系列では、表形式特徴だけでなく、専用モデルや埋め込み表現のほうが良い場合もある。feature engineeringは、深層学習や表現学習と対立するものではなく、問題設定に応じて併用するものとして考える。

## 次に学ぶべき概念

- [[データ型を理解する]]
- [[EDAの基本手順]]
- [[cross validationの基礎]]
- [[train validation testの役割]]
- [[欠損値処理の実践]]
- [[外れ値処理とモデルへの影響]]
- [[相関の読み方]]
- [[過学習の見つけ方]]
- [[評価指標の選び方]]
- one-hot encoding
- target encodingとout-of-fold設計
- feature hashing
- PolynomialFeaturesとfeature crosses
- rolling / expanding window特徴
- TF-IDFとn-gram
- permutation importance
- feature selection
- data leakage

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[Kaggle 1ヶ月学習ロードマップ]]
- [[Kaggleコンペ開始時のチェックリスト]]
- [[データサイエンスとKaggleの全体像]]

今後の作成候補:

- 全体像・ロードマップサブMOC
- feature engineeringの全体像の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「全体像・ロードマップ」にこのノートを配置済み。
- 保存先: `10_全体像・ロードマップ/feature engineeringの全体像.md`
- 将来、同カテゴリのノートが増えた場合は 全体像・ロードマップサブMOC を作る。

## 参考文献

[1] Domingos, P. (2012). "A few useful things to know about machine learning." Communications of the ACM, 55(10), 78-87. https://doi.org/10.1145/2347736.2347755

[2] scikit-learn developers. "Common pitfalls and recommended practices: Data leakage." scikit-learn User Guide. https://scikit-learn.org/stable/common_pitfalls.html

[3] scikit-learn developers. "Preprocessing data." scikit-learn User Guide. https://scikit-learn.org/stable/modules/preprocessing.html ; "PolynomialFeatures." scikit-learn API Reference. https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html

[4] Featuretools developers. "Deep Feature Synthesis." Featuretools documentation. https://docs.featuretools.com/en/latest/getting_started/afe.html

[5] Kanter, J. M., & Veeramachaneni, K. (2015). "Deep feature synthesis: Towards automating data science endeavors." 2015 IEEE International Conference on Data Science and Advanced Analytics. https://doi.org/10.1109/DSAA.2015.7344858

[6] Pargent, F., Pfisterer, F., Thomas, J., & Bischl, B. et al. (2022). "Regularized target encoding outperforms traditional methods in supervised machine learning with high cardinality features." Computational Statistics, 37, 2671-2692. https://doi.org/10.1007/s00180-022-01207-6

[7] Weinberger, K., Dasgupta, A., Attenberg, J., Langford, J., & Smola, A. (2009). "Feature hashing for large scale multitask learning." Proceedings of ICML 2009. https://doi.org/10.1145/1553374.1553516

[8] Christ, M., Braun, N., Neuffer, J., & Kempa-Liehr, A. W. (2018). "Time Series FeatuRe Extraction on basis of Scalable Hypothesis tests (tsfresh - A Python package)." Neurocomputing, 307, 72-77. https://doi.org/10.1016/j.neucom.2018.03.067

[9] scikit-learn developers. "Feature extraction: Text feature extraction." scikit-learn User Guide. https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction

[10] 総務省統計局. "Data StaRt データ・スタート | データサイエンス." https://www.stat.go.jp/dstart/point/lecture/07.html ; 一般社団法人データサイエンティスト協会. "IPAと共同で『データサイエンティストのためのスキルチェックリスト/タスクリスト概説』第三版を公開." https://www.datascientist.or.jp/news/n-news/post-4108/

## 更新ログ

- 2026-04-30: 初版作成。feature engineeringの全体像を、集計、変換、エンコーディング、交互作用、時系列特徴、テキスト特徴、リーク対策、既存ノートリンク、MOC更新候補として整理した。
