---
title: "private leaderboardの意味"
description: "Kaggleで最終順位を決めるprivate leaderboardとCVの関係、public leaderboardに合わせすぎる危険を整理する。"
aliases:
  - "private LB"
  - "Private Leaderboard"
  - "public/private leaderboard"
tags:
  - vault/データサイエンスとkaggle
  - 種別/リサーチノート
  - 分野/Kaggle
  - 分野/機械学習評価
research_question: "最終順位を決めるprivate LBとCVの関係、public LBに合わせすぎる危険をどう理解すればよいか。"
source_policy: "Kaggleのpublic/private leaderboard運用は公式ページ、Kaggle実務書、日本語Kaggle解説で確認し、public LBへの過適合は機械学習コンペのleaderboard論文と適応的データ解析の論文で補強した。CVの扱いはscikit-learn公式とモデル選択バイアス論文を優先した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# private leaderboardの意味

## このノートの問い

Kaggleでいう private leaderboard、private LB は何を意味し、なぜ最終順位を決めるのか。特に、手元の cross validation、CV と private LB はどう関係し、競技中に見える public LB に合わせすぎると何が危険なのかを整理する。

## 先に要点

- private LB は、競技中には見えない評価用データ部分で計算される順位表であり、多くのKaggleコンペでは最終順位や受賞判定に使われる[1][2]。
- public LB は提出直後のフィードバックとして便利だが、テストデータの一部だけで計算される暫定評価なので、最終性能の推定値としてはノイズと偏りを含む[2][8]。
- CV は、private LBそのものを当てる魔法ではなく、「未知データに対する性能」を手元の訓練データから推定するための設計である。正しいCVとは、private側に近いデータ生成過程を手元で再現する検証設計のことだと考える[4]。
- public LB を見ながら特徴量、seed、重み、モデル選択を繰り返すと、public LB の背後にあるholdoutへ適応していく。機械学習コンペのleaderboard研究でも、反復提出とフィードバックはholdoutへの過適合を起こしうる問題として扱われている[6][7]。
- 「CVよりpublic LBが良いから採用する」を続けると、public subsetにだけ合った選択が増え、private LBで大きく順位を落とす shake down の原因になる。public LBは最終判断ではなく、CV設計の異常検知として読むほうが安全である[5][8]。

## 背景

Kaggleでは、参加者がテストデータ全体に対する予測を提出する。しかし競技中に見えるスコアは、多くの場合、そのテストデータの一部だけで計算される。この見える順位表が public leaderboard で、残りの隠された評価部分で計算されるのが private leaderboard である[1][2]。

この仕組みの目的は、参加者に進捗フィードバックを与えながら、最終順位をpublic subsetへの合わせ込みだけで決めないようにすることにある。日本語のKaggle入門解説でも、public LBは暫定順位であり、private LBがコンペ終了後に発表されて最終順位を確定する、と説明されている[8]。Kaggler Ja Wikiも、評価用データがpublic用とprivate用に分かれ、publicに過学習しているとprivateで大きく落ちうると整理している[9]。

そのため、Kaggleで「LBが良い」と言うときは、public LBなのかprivate LBなのかを分けて読む必要がある。競技中に見えるpublic LBは、モデル選択に使える外部シグナルではあるが、最終評価そのものではない。

## 基本概念

**public leaderboard**

public LBは、競技中に参加者が見られる暫定スコア・暫定順位である。提出のたびにスコアが返るため、提出ファイル形式、評価指標の実装、ざっくりしたモデル性能を確認する用途に向く。ただし、計算対象はテストデータ全体ではなく一部であることが多い[1][8]。

**private leaderboard**

private LBは、競技終了後に開示される最終評価用の順位表である。多くの通常コンペでは、受賞やメダルに関わる最終順位はprivate LB側で決まる[2][8]。privateという名前は「非公開の順位表」というより、「競技中に評価結果が見えないテスト部分」を指す、と理解するとよい。

**CV**

CVは、訓練データを複数のfoldに分け、あるfoldを検証用、残りを学習用として性能を推定する方法である。scikit-learn公式は、同じデータで学習とテストを行うと未知データで役に立たない過学習を招くため、holdoutやcross-validationを使うと説明している[4]。

KaggleでのCVは、単なる平均スコア計算ではない。private LBで起きる評価条件を手元で近似するための設計である。たとえば、同じユーザー、患者、商品、時系列区間がtrainとvalidにまたがると本番より楽な検証になるなら、GroupKFoldや時系列splitを検討する必要がある。

**public LB overfitting**

public LB overfittingとは、public LBのスコア改善を見ながら反復的にモデルや提出を選ぶことで、public subsetにだけ適合してしまう状態である。Blum and Hardtは、機械学習コンペでは参加者がleaderboard上で提出を繰り返し評価するため、leaderboardを支えるholdout dataへ過適合しうると論じている[6]。Dworkらの適応的データ解析の議論も、同じholdoutに対する反復的・適応的な利用が統計的妥当性を弱めることを示している[7]。

## 主要論点

### 1. private LBは「見えない本番評価」に近い

private LBは、競技中にモデル選択へ直接使えない。だからこそ、最終順位を決める評価として機能する。public LBだけで最終順位を決めると、参加者は見える評価部分に合わせて試行錯誤できてしまう。private LBは、その合わせ込みをある程度抑えるための隠し評価である[2][6]。

ただし、private LBも万能な「真の汎化性能」ではない。private subsetも有限サンプルであり、コンペ固有のテストデータである。実世界での運用性能とはさらにズレる可能性がある。それでもKaggleというゲームのルール上は、private LBが最終評価の基準になる。

### 2. CVはprivate LBを直接予言するものではない

CVとprivate LBの関係は、「CVが高ければprivateも必ず高い」ではない。より正確には、CVはprivate LBに近い評価条件を手元で模倣できているほど、モデル選択に役立つ。

たとえば、private testが未来期間のデータなら、ランダムKFoldは未来情報を混ぜた楽観的な検証になりやすい。private testが未知ユーザー中心なら、同じユーザーの履歴がtrainとvalidにまたがるCVは実力を過大評価する。この場合、CVの平均値よりも、分割単位、foldごとのばらつき、worst fold、OOF予測の分布を見るほうが重要になる。

### 3. public LBに合わせすぎると、public subsetを検証データとして消費してしまう

public LBは、外部holdoutから返ってくる小さなフィードバックである。一度だけ見るなら有用だが、何十回も見て意思決定に使うと、だんだん検証データとしての独立性が失われる。scikit-learn公式も、テストセットを見ながらハイパーパラメータを調整すると、テストセットの知識がモデルに漏れ、汎化性能の評価ではなくなると注意している[4]。

Kaggleでは、これは次のような形で起こる。

| 行動 | 危険 |
|---|---|
| CVで悪いがpublic LBで良い特徴量を採用し続ける | public subset固有の偶然を拾う |
| seedを大量に変えてpublicが一番良い提出を選ぶ | seed選択がpublic subsetに適応する |
| ensemble重みをpublic LBだけで調整する | public用の重みに寄る |
| CV差より小さいpublic改善を追い続ける | 評価ノイズを実力差と誤認する |
| 最終提出をpublic順位だけで選ぶ | privateで順位が崩れやすい |

この状態では、public LBは「もう一つのCV」ではなく、「何度も覗いた検証データ」になっている。public LBの改善が本当の改善かどうかは、CV、fold別スコア、別split、シンプルなbaselineとの差で確認する必要がある。

### 4. 「CVが悪いのにpublicが良い」は採用理由ではなく調査対象

CVとpublic LBが食い違うとき、初心者ほどpublic LBを信じたくなる。しかし、最終順位はprivate LBで決まるため、public LBだけに合う変更は危険である[8][9]。

CVが悪くpublicが良い場合、考えるべき仮説は次の通り。

| 仮説 | 見るもの |
|---|---|
| CV splitが本番を再現していない | group、時系列、重複、層化、評価指標 |
| public subsetが小さくノイズが大きい | public改善幅とCVの標準偏差 |
| publicとprivateの分布が違う | fold別分布、train/test分布、adversarial validation |
| 特徴量や前処理にリークがある | Pipeline、OOF化、target encoding、重複除去 |
| 提出選択がpublicに寄っている | 提出ログ、採用理由、public重視/ CV重視の比較 |

つまり、public LBがCVと違うこと自体は情報である。ただし、それは「publicが正しい」という意味ではなく、「CV設計、分布、リーク、評価ノイズのどこかを疑え」というサインとして使う。

### 5. 最終提出はCV軸とpublic軸を分けて選ぶ

実務的には、最終提出候補を少なくとも2系統に分けるとよい。

| 提出候補 | 意味 |
|---|---|
| CV重視候補 | 手元検証で最も一貫して良い。private LB狙いの本命。 |
| public重視候補 | public LBで良いが、CV根拠は弱い。リスクを取る候補。 |
| 安定候補 | CV平均は最高でなくてもfold分散が小さい。shake downを避けたい候補。 |
| シンプル候補 | 複雑な特徴量やリーク疑いを減らしたbaseline寄り候補。 |

Kaggleの最終提出枠が限られている場合、全部をpublic順位順で埋めるのは危険である。CVで一貫して良い候補を少なくとも1つ残し、publicだけ良い候補は別枠で扱うほうが、private LBへの過適合を避けやすい。

## 信頼できるソースの読み方

このテーマでは、ソースの役割を分けて読む必要がある。

1. Kaggleの仕組みそのものは、Kaggle公式のコンペ開催・セットアップ説明と、Kaggle実務書を優先する[1][2][3]。
2. CVの一般的な妥当性、過学習、テストセットを使い回す危険は、scikit-learn公式とモデル選択バイアス論文で確認する[4][5]。
3. public LBへの過適合は、コンペleaderboardの理論論文と適応的データ解析の論文を読むと、単なるKaggle経験則ではなく、holdout再利用の問題として理解できる[6][7]。
4. 日本語での用語確認や初心者向け説明は、＠ITやKaggler Ja WikiのようなKaggle文脈を明示した資料で補う[8][9]。

個人ブログやコンペ参加記は、実例としては有用だが、一般原則の根拠にするなら、公式資料・論文・実務書で裏を取るのが安全である。

## 日本語ソースで確認した点

日本語ソースでは、＠ITのKaggle入門記事で、実施期間中にテストデータの一部で評価される暫定順位表がpublic LBであり、それ以外のデータで評価されるprivate LBがコンペ終了後に発表され、最終順位を確定するという説明を確認した[8]。

Kaggler Ja Wikiでは、評価用データが2つに分かれ、片方がpublic LB、残りがprivate LBとして最終順位に使われること、public LBに過学習するとprivateで大きく落ちうることを確認した[9]。

日本語ソースは、Kaggle初心者向けの用語確認として有用である。一方で、public LB過適合の理論的説明やCVの統計的注意点は、英語の公式資料・査読論文・PMLR論文で補強した。

## 限界と未解決問題

- Kaggleのpublic/private splitはコンペごとに異なる。ランダム分割、時系列分割、隠しテスト、二段階評価などがあり、一般論だけでは各コンペのprivate LBを再現できない。
- private LBも有限のholdoutであり、実運用の全分布を保証するものではない。特にデータ収集期間や母集団が限られる場合、private LBの勝者が実世界でも最善とは限らない。
- CV設計には仮説が必要である。group、時系列、重複、分布シフトをどう仮定するかは、データ説明、EDA、Discussion、外部知識に依存する。
- public LBを完全に無視するのも現実的ではない。提出形式や評価指標の実装ミス、CV設計のズレを見つけるためにはpublic LBが有用な場合がある。
- どの程度public LBを重視するかは、コンペのpublic割合、提出回数、metricのノイズ、チームのリスク許容度で変わる。

## 次に学ぶべき概念

- public/private leaderboard split
- CV設計
- GroupKFold
- TimeSeriesSplit
- out-of-fold prediction
- model selection bias
- leaderboard overfitting
- adaptive data analysis
- holdout reuse
- shake up / shake down
- data leakage
- adversarial validation
- ensemble weight tuning
- final submission selection

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[discussionの読み方]]
- [[notebook運用の基本]]
- [[public leaderboardの読み方]]
- [[submissionファイルの作り方]]
- [[コンペ終了後の振り返り]]

今後の作成候補:

- Kaggle運用サブMOC
- private leaderboardの意味の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「Kaggle運用」にこのノートを配置済み。
- 保存先: `60_Kaggle運用/private leaderboardの意味.md`
- 将来、同カテゴリのノートが増えた場合は Kaggle運用サブMOC を作る。

## 参考文献

[1] Kaggle. "Learn about hosting Kaggle Competitions." https://www.kaggle.com/c/about/host

[2] Konrad Banachewicz and Luca Massaron. "Designing Good Validation." *The Kaggle Book*, O'Reilly. https://www.oreilly.com/library/view/the-kaggle-book/9781801817479/Text/Chapter_6.xhtml

[3] Kaggle. "Competitions Setup Documentation." https://www.kaggle.com/docs/competitions-setup

[4] scikit-learn developers. "3.1. Cross-validation: evaluating estimator performance." scikit-learn User Guide. https://scikit-learn.org/stable/modules/cross_validation.html

[5] Cawley, G. C., & Talbot, N. L. C. (2010). "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation." *Journal of Machine Learning Research*, 11, 2079-2107. https://www.jmlr.org/papers/v11/cawley10a.html

[6] Blum, A., & Hardt, M. (2015). "The Ladder: A Reliable Leaderboard for Machine Learning Competitions." *Proceedings of the 32nd International Conference on Machine Learning*, PMLR 37:1006-1014. https://proceedings.mlr.press/v37/blum15.html

[7] Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O., & Roth, A. (2015). "The reusable holdout: Preserving validity in adaptive data analysis." *Science*, 349(6248), 636-638. https://doi.org/10.1126/science.aaa9375

[8] ＠IT. 「Kaggleはじめの一歩：Kaggle入門」2021-05-12. https://atmarkit.itmedia.co.jp/ait/articles/2105/12/news010.html

[9] Kaggler Ja Wiki. 「よくある質問」 https://kaggler-ja.wiki/%E3%82%88%E3%81%8F%E3%81%82%E3%82%8B%E8%B3%AA%E5%95%8F

## 更新ログ

- 2026-04-30: 初版作成。private LBとCVの関係、public LBに合わせすぎる危険、関連ノートとMOC更新候補を整理した。
