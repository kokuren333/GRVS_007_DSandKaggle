---
title: "CV設計とprivate LB再現"
description: "KaggleでローカルCVがprivate leaderboardを再現するかを疑うために、分布差、group、時系列、重複、リーク、public LB過適合の観点を整理する。"
aliases:
  - "CV設計とprivate LB再現"
tags:
  - vault/データサイエンスとkaggle
  - 種別/リサーチノート
  - 分野/Kaggle
  - 分野/機械学習評価
research_question: "KaggleでCVがprivate leaderboardを再現するかを疑うとき、分布差、group、時系列、重複をどう整理すればよいか。"
source_policy: "交差検証・リーク・分布差は原論文とscikit-learn公式を優先し、Kaggle固有のpublic/private leaderboard運用はKaggle公式・Kaggle専門書・実践記事で補った。日本語ソースはscikit-learn日本語訳とKaggle実践記事を確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# CV設計とprivate LB再現

## このノートの問い

KaggleでローカルCVのスコアが良いのにprivate leaderboardで崩れるとき、どこを疑うべきか。特に、train/valid/testの分布差、同一groupのまたぎ、時系列の未来情報、重複・近傍重複、public leaderboardへの過適合を、CV設計の観点からどう点検するかを整理する。

## 先に要点

- CVは「未知データ性能の推定」だが、ランダムKFoldが正しいのは、検証foldが本番・private LBの発生過程を近似している場合に限られる。古典的な実験研究でも、CVはモデル選択に有用だが、分割方法やデータ条件に依存する推定手法である[1]。
- private LBを再現したいなら、まず「privateが何からサンプリングされているか」を推定し、CVのvalid foldをその代替にする。random split、StratifiedKFold、GroupKFold、TimeSeriesSplitの選択は、モデルの好みではなくデータ生成過程の仮説で決める[2][3]。
- 同一ユーザー、患者、商品、セッション、画像系列、テキスト原文などがtrainとvalidにまたがると、モデルは未知例への汎化ではなく既知groupの識別を評価してしまう。groupがprivateで未出になるなら、GroupKFold系を疑う[3]。
- 時系列・将来予測では、未来の行を使って過去を評価するCVは楽観的になりやすい。TimeSeriesSplitやpurged/gap付き分割の発想が必要になる[4]。
- 前処理、target encoding、特徴選択、重複除去、pseudo labeling、外部データ結合をfold外でfitすると、CVは簡単に壊れる。scikit-learn公式も、テストデータに`fit`しないこととPipeline利用をリーク対策の基本としている[5]。
- public LBは便利な外部確認だが、繰り返し提出でpublic部分に適合できる。publicがprivateの小さい代理でしかない以上、提出ログは「検証データ」ではなく「最終確認に近い弱いシグナル」として扱う[8]。

## 背景

Kaggleの多くのコンペでは、参加者はtest全体に対する予測を提出し、競技中はpublic leaderboardのスコアだけを見る。最終順位は、競技後に明らかになるprivate leaderboardで決まる形式が多い。Kaggle公式は、ホストがデータセット、リアルタイムleaderboard、事前定義metric、自動採点を使って競技を設計できると説明している[7]。一方で、publicとprivateが同じ分布から来るとは限らず、時系列コンペでは期間が違い、groupコンペでは未知groupが多く、合成データコンペではtrainとtestの生成過程が違うこともある。

したがって、Kaggleでいう「CVが強い」は、単に平均スコアが高いことではない。private LBに近い誤差を出す検証系を作れている、という意味でなければならない。言い換えると、CV設計はモデル評価の技術であると同時に、「private testの発生過程をどう仮定するか」というデータ理解の問題である。

## 基本概念

**CV**

交差検証は、データを複数のfoldに分け、各foldを一度ずつ検証データとして使うことで性能推定を安定させる方法である。Kohaviの実験研究は、分類器の精度推定とモデル選択において、10-fold stratified CVが実務的に有効な選択になりやすいことを示した[1]。ただし、これは「分割が将来の評価対象を代表している」ことを保証しない。

**private LB再現**

private LB再現とは、ローカルCVの絶対値、モデル間順位、改善幅、悪化幅がprivate leaderboardと同じ方向に動く状態を指す。完全一致ではなく、モデルAがCVで+0.01改善したときprivateでも改善しやすい、という相関の問題として扱う。

**分布差**

Dataset shiftは、学習時とテスト時で入力・出力の同時分布が異なる問題である。共変量シフトはその一種で、入力分布だけが変わる場合を指す[6]。Kaggleでは、train/testの期間、地域、ユーザー層、取得装置、ラベル付けルール、合成生成ルールが違うと、CVがprivateを再現しにくくなる。

**group**

groupとは、同一ユーザー、患者、商品、店舗、試合、動画、文書、分子、画像元など、複数行を結びつける単位である。scikit-learnのGroupKFoldは、同一groupが複数foldにまたがらないようにする分割器である[3]。privateで未知groupを予測するなら、random KFoldではなくgroup単位の外挿を評価する必要がある。

**時系列**

時系列では、訓練時点より未来の情報を使って評価すると過度に楽観的になる。scikit-learnのTimeSeriesSplitは、過去をtrain、より後の時点をtestにする分割器であり、通常のシャッフル分割が不適切な場面に使う[4]。

**重複・近傍重複**

重複は、同一行、同一画像、同一テキスト、同一IDだけではない。わずかにリサイズされた画像、同一商品の別レコード、同一原文の翻訳・抜粋、同一セッション内の連続行、同じ患者の複数検査も近傍重複として扱う。trainとvalidに近傍重複がまたがると、CVはprivateより良く見えやすい。

## 主要論点

### 1. まずprivate testの仮説を書く

CV設計の出発点は、分割器ではなくprivate testの仮説である。次の問いを先に書く。

| 疑う観点 | 点検する問い | CV設計の候補 |
|---|---|---|
| IIDに近い | train/testは同じ発生過程からランダム抽出か | StratifiedKFold、RepeatedKFold |
| class比率差 | privateで目的変数比率が変わるか | StratifiedKFold、fold別比率監視、sample weight検討 |
| group外挿 | privateに未知ユーザー・未知商品・未知患者が多いか | GroupKFold、StratifiedGroupKFold |
| 時間外挿 | privateが未来期間か | TimeSeriesSplit、期間holdout、gap付き分割 |
| 重複 | train/testやfold間に同一・近傍重複があるか | group化して分割、重複単位でholdout |
| 分布差 | trainとtestの特徴量分布が違うか | adversarial validation、期間・group別CV |
| public過適合 | publicだけ上がる変更を採用していないか | CV優先の提出選択、提出ログ監査 |

この表で重要なのは、複数の疑いが同時に成り立つ点である。たとえば「時系列かつ同一ユーザーが繰り返し出る」なら、単純なTimeSeriesSplitだけではgroup漏れが残る。逆にGroupKFoldだけでは未来情報が混ざるかもしれない。

### 2. random KFoldでprivateが再現しない典型例

random KFoldは、各行が独立同分布に近く、同一groupや時間順序を無視してもよい場合には強い基準になる。しかしKaggleでは、行が独立でないことが多い。

- 同じ顧客の購買履歴が複数行ある。
- 同じ患者の検査値が時点違いで複数行ある。
- 同じ商品・店舗・地域がtrainとtestに分かれる。
- 同じ画像ソースからcropやaugmentationされたファイルがある。
- テキストが同じニュース、同じ質問、同じテンプレートから派生している。

この場合、random KFoldは「見たことのあるgroupの別行を当てる能力」を測ってしまう。privateが未知group中心なら、CVは高くprivateは低い。GroupKFoldやStratifiedGroupKFoldは、こうしたgroupまたぎを抑えるための標準的な選択肢である[3]。

### 3. 時系列では未来を使っていないかを疑う

時系列コンペでは、random splitがほぼ常に危険になる。未来の季節性、価格水準、イベント後の状態、ラベル確定後に作られた特徴がtrain foldに入り、過去のvalidを予測すると、privateでは再現しない。TimeSeriesSplitは、後の時点を検証に置くことでこの問題を緩和する[4]。

ただし、TimeSeriesSplitだけで十分とは限らない。ラベル確定に遅延がある場合、直前期間の特徴が実質的に未来情報を含むことがある。金融、広告、需要予測、医療イベント予測では、trainとvalidの間にgapを置く、同一entityをgroup化する、rolling windowで複数期間を検証する、といった追加設計が必要になる。

### 4. 分布差は「スコア差」ではなく「foldごとの失敗の形」で見る

Dataset shiftは、train/testの分布が違う問題であり、現実の予測タスクでは普通に起こる[6]。Kaggleでは、CV平均だけを見ると分布差を見落としやすい。fold別スコア、fold別誤差の分布、重要特徴量、予測値分布、目的変数比率を比較する。

実務的には、次のように疑う。

- foldごとのスコア分散が大きいなら、privateもサンプルの引き方で揺れやすい。
- ある期間・地域・groupだけ悪いなら、random CV平均はprivateを隠す。
- trainとtestを識別するadversarial validationが高精度なら、特徴量分布差がある。
- public LBとCVの順位が一貫しないなら、public部分のサンプルが小さい、または分布が違う可能性がある。

この段階では、CVを一つに決め打ちしない。random CV、group CV、time CV、public LBの相関を並べ、どの検証がprivateの発生過程に近いかを判断する。

### 5. リークはCVスコアを最も簡単に壊す

scikit-learn公式は、データリークを「予測時には利用できない情報がモデル構築に使われること」と説明し、楽観的な性能推定につながるとする[5]。Kaufmanらも、データマイニングにおけるリークを、ターゲットに関する本来使えない情報が混入する問題として定式化している[9]。

Kaggleで特に多いのは次の経路である。

| リーク経路 | 例 | 対策 |
|---|---|---|
| 前処理リーク | scaler、imputer、PCA、feature selectionを全データでfit | Pipeline化し、各foldのtrainだけでfit |
| target encodingリーク | 全trainの目的変数平均でカテゴリを符号化 | out-of-fold encoding |
| 重複リーク | 同一画像・同一ユーザーがtrain/validにまたがる | 重複単位をgroupにする |
| 時間リーク | 予測時点より後に確定する列を使う | 予測時点を列ごとに定義する |
| public LBリーク | publicの上下だけで特徴・重み・seedを選ぶ | 提出回数と採用理由をログ化する |

CVがprivateを再現しないときは、モデルの複雑さより先に、上の表を潰すほうが速い。

### 6. public LBは「もう一つのCV」ではない

Kaggle専門書では、testはpublic部分とprivate部分に分かれ、publicは競技中に見えるがprivateは終了後に最終順位を決める、という構造が説明されている[8]。この構造では、public LBを何度も見るほどpublicに合わせた意思決定ができる。これは明示的な不正でなくても、特徴追加、seed選択、アンサンブル重み、提出選択をpublicに合わせ続けるだけで起こる。

public LBは次の用途に限定するのが安全である。

- 提出形式とmetric実装が大きく間違っていないか確認する。
- CVで大幅に良い変更がpublicで完全に逆方向に行くとき、分布差やリークを疑う。
- 最終提出候補を、CV重視枠とpublic重視枠に分ける。
- publicでしか良くない変更は、採用理由を明文化する。

「CVは悪いがpublicが良い」は、privateで勝つ根拠として弱い。publicがprivateと同じ分布で、かつサンプル数が十分で、かつ提出適合が少ないという条件が必要だからである。

## 信頼できるソースの読み方

このテーマでは、次の優先順位で読む。

1. 交差検証の一般論は、Kohaviのような古典的実験研究とscikit-learn公式ドキュメントを基準にする[1][2]。
2. group・時系列・層化分割の実装上の挙動は、scikit-learnの分割器ドキュメントを確認する[3][4]。
3. リークは、scikit-learn公式のcommon pitfallsと、Kaufmanらのリーク論文を合わせて読む[5][9]。
4. 分布差は、Dataset Shift in Machine Learningの定義を基準にする[6]。
5. Kaggle固有のleaderboard運用は、Kaggle公式とKaggle専門書・実践記事で補う[7][8][10]。

避けるべき読み方は、「上位解法がこのCVを使っていたから正しい」と短絡することである。同じGroupKFoldでも、group列の選び方が違えば評価対象が変わる。Kaggle notebookやDiscussionは有用だが、コンペ固有のデータ生成過程とセットで読む必要がある。

## 日本語ソースで確認した点

日本語では、scikit-learnの交差検証ドキュメントの日本語訳で、KFold、Group系分割、時系列分割の基本説明を確認した。特に時系列では、通常のKFoldやShuffleSplitがサンプルの独立同分布を仮定し、時系列データでは不適切な相関を作る可能性があるという説明が、今回の「未来情報を混ぜない」論点と一致する[10]。

また、Kaggle実践向けの日本語記事では、GroupKFoldは同じ顧客・被験者のようなgroupが異なるfoldに入ると検証が甘くなる場面で使う、という説明を確認した[11]。これは公式ドキュメントの「非重複group」制約を、Kaggleの検証設計に落とし込む補助情報として扱った。

日本語ソースは、実装時の用語確認と初学者向け説明としては有用だが、最終的な主張の根拠は公式ドキュメント、論文、Kaggle公式情報に寄せた。

## 限界と未解決問題

- private testの正確な分布は、通常は競技終了まで分からない。CV設計は推定であり、完全な再現ではない。
- public/private splitの方法はコンペごとに異なる。ランダム分割、時系列分割、特殊なholdout、二段階評価などを、個別のEvaluationページとDiscussionで確認する必要がある。
- group列が明示されない場合、何をgroupとみなすかは仮説になる。ID、ファイル名、時刻、テキスト類似度、画像ハッシュ、外部メタデータから推定するしかない。
- adversarial validationは分布差を検出する助けになるが、差があることと、どのCVがprivateを再現するかは別問題である。
- public LBのshake-upは、サンプルサイズ、metricの分散、提出過適合、private分布差が混ざるため、単一原因に還元しにくい。

## 次に学ぶべき概念

- StratifiedKFold
- GroupKFold
- StratifiedGroupKFold
- TimeSeriesSplit
- purged cross validation
- gap付き時系列分割
- out-of-fold target encoding
- adversarial validation
- dataset shift / covariate shift
- data leakage / target leakage
- duplicate detection / perceptual hash
- public LB overfitting
- fold別エラー分析
- seed averagingとCV分散

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[AUPRCの読み方]]
- [[AUROCの読み方]]
- [[F1-scoreの読み方]]
- [[accuracyの使い所と限界]]
- [[calibrationの基礎]]

今後の作成候補:

- 検証設計・評価指標サブMOC
- CV設計とprivate LB再現の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「検証設計・評価指標」にこのノートを配置済み。
- 保存先: `30_検証設計・評価指標/CV設計とprivate LB再現.md`
- 将来、同カテゴリのノートが増えた場合は 検証設計・評価指標サブMOC を作る。

## 参考文献

[1] Kohavi, R. (1995). "A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection." *Proceedings of the Fourteenth International Joint Conference on Artificial Intelligence*, 1137-1143. https://www.ijcai.org/Proceedings/95-2/Papers/016.pdf

[2] scikit-learn developers. "Cross-validation: evaluating estimator performance." scikit-learn User Guide. https://scikit-learn.org/stable/modules/cross_validation.html

[3] scikit-learn developers. "GroupKFold" and "StratifiedGroupKFold." scikit-learn API Reference. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html / https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html

[4] scikit-learn developers. "TimeSeriesSplit." scikit-learn API Reference. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html

[5] scikit-learn developers. "Common pitfalls and recommended practices: Data leakage." scikit-learn User Guide. https://scikit-learn.org/stable/common_pitfalls.html#data-leakage

[6] Quiñonero-Candela, J., Sugiyama, M., Schwaighofer, A., & Lawrence, N. D. (Eds.). (2008). *Dataset Shift in Machine Learning*. MIT Press. https://doi.org/10.7551/mitpress/9780262170055.001.0001

[7] Kaggle. "Learn about hosting Kaggle Competitions." https://www.kaggle.com/c/about/host

[8] Massaron, L., Tunguz, B., & Banachewicz, K. "Designing Good Validation / Snooping on the leaderboard." *The Kaggle Book, Second Edition*. Packt. https://subscription.packtpub.com/book/data/9781835083208/9/ch09lvl1sec63/snooping-on-the-leaderboard

[9] Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). "Leakage in data mining: Formulation, detection, and avoidance." *ACM Transactions on Knowledge Discovery from Data*, 6(4), Article 15. https://doi.org/10.1145/2382577.2382579

[10] runebook.dev. "Cross-validation: evaluating estimator performance - scikit-learn 日本語訳." https://runebook.dev/ja/docs/scikit_learn/modules/cross_validation

[11] monda. "kaggleでよく使う交差検証テンプレ(Keras向け)." Zenn, 2021. https://zenn.dev/monda/articles/kaggle-cv-template/

## 更新ログ

- 2026-04-30: 初版作成。KaggleでCVがprivate LBを再現しない原因を、分布差、group、時系列、重複、リーク、public LB過適合の観点で整理。
