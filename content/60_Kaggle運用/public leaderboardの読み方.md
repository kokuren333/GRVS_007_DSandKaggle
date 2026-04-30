---
title: "public leaderboardの読み方"
description: "Kaggleなどのpublic leaderboardを、テストデータの一部に対する暫定評価、public LB過適合、shake、選択バイアスの観点から読むための整理。"
aliases:
  - "public leaderboardの読み方"
  - "public LBの読み方"
  - "public leaderboard"
tags:
  - vault/データサイエンスとkaggle
  - 種別/リサーチノート
  - 分野/Kaggle
  - 分野/モデル評価
research_question: "public LBがテストデータの一部にすぎないこと、過適合、shake、選択バイアスをどう整理して読むべきか。"
source_policy: "Kaggle公式資料、機械学習コンペのleaderboard研究、適応的データ分析とholdout再利用の論文、モデル選択バイアス論文、scikit-learn公式ドキュメント、日本語のKaggle入門・コミュニティ解説を組み合わせて確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# public leaderboardの読み方

## このノートの問い

Kaggleなどのデータ分析コンペで、コンペ中に見えるpublic leaderboardをどの程度信じてよいのか。特に、public LBがテストデータ全体ではなく一部の評価であること、public LBへの過適合、private LB公開時のshake、そして「publicで良かった提出を選ぶ」ことによる選択バイアスを整理する。

## 先に要点

- public leaderboardは、参加者に見える暫定的な外部評価であり、多くのKaggle形式のコンペではテストデータの一部で計算される。最終順位は、コンペ終了後に隠されていたprivate leaderboardで決まる形式が一般的である[1][2]。
- public LBは「テストデータの全体性能」ではなく「見えているholdout subset上のスコア」と読む。したがって、publicでの小さな改善は、真の汎化性能の改善ではなく、評価サンプルの揺らぎやpublic subsetへの偶然の適合かもしれない[3][4]。
- 提出を繰り返し、public LBの上下だけで特徴量、seed、アンサンブル、後処理、最終提出を選ぶと、public LB自体をvalidation setのように使うことになる。適応的に同じholdoutを何度も見ると、そのholdoutへ過適合しうることは、leaderboard研究と適応的データ分析の研究で明示されている[3][4]。
- shakeとは、public LBとprivate LBで順位やスコアが大きく変わる現象である。原因はpublicへの過適合だけではなく、public/privateのサンプル差、評価指標の分散、時系列・group・分布シフト、提出選択バイアスも含む[2][5]。
- 実務上は、public LBを「方向確認」「提出形式確認」「CVとの相関確認」に使い、最終判断はローカルCV、privateに近い検証設計、再現性ログ、事前に決めた提出選択ルールに置くのが安全である[5][6]。

## 背景

コンペのleaderboardは、参加者のモチベーションを上げ、手法改善のフィードバックを与える便利な仕組みである。一方で、leaderboardは評価データの情報を少しずつ参加者へ返す装置でもある。Kaggleのように提出回数に制限があっても、参加者は「どの変更でpublic scoreが上がったか」を観察し、その情報を次の実験へ反映できる。

この状況は、通常のtrain/validation/testの役割でいうと、test setを何度も見ながらモデル選択している状態に近づく。scikit-learn公式ドキュメントも、同じtest setに合わせてハイパーパラメータを調整すると、test setの情報がモデルへ漏れ、汎化性能の評価ではなくなると説明している[6]。public LBは直接ラベルを見せないが、スコアという圧縮された情報を返すため、繰り返し使えば選択バイアスが入る。

## 基本概念

**public leaderboard**  
コンペ中に参加者へ公開される暫定順位表。Kaggle入門記事や日本語コミュニティ解説では、public LBは評価用データの一部に対するスコア、private LBは残りのデータに対する最終スコアとして説明されることが多い[2][7]。ただし、割合や分割方法はコンペごとに異なるため、必ず各コンペのEvaluationページやRulesを見る。

**private leaderboard**  
コンペ終了後に公開され、最終順位を決める順位表。publicとは別の評価部分に基づくため、publicで上位でもprivateで下がることがある[2][7]。

**shake / shake up / shake down**  
public順位とprivate順位の差。private公開後に順位が上がることをshake up、下がることをshake downと呼ぶ実務的な言い方がある[2]。shakeは「publicで見えていた評価が、最終評価の完全な代理ではなかった」ことの表れである。

**public LB overfitting**  
public LBの反応を見ながらモデルや提出を選び続けた結果、public subsetには良いがprivate subsetには効かない選択をしてしまうこと。Blum and Hardtは、機械学習コンペのleaderboardでは参加者が適応的に提出を繰り返すため、leaderboard背後のholdout dataへ過適合しうると論じている[3]。

**選択バイアス**  
多数の候補から「たまたまpublicで良かったもの」を選ぶと、選ばれた提出のpublic scoreは楽観的になりやすい。Cawley and Talbotは、有限サンプル上のモデル選択基準には分散があり、その基準を最適化するとモデル選択そのものに過適合し、性能評価に選択バイアスが入ると示した[8]。public LBで提出を選ぶ行為にも同じ構造がある。

## 主要論点

### 1. public LBは「外部テスト」ではなく「見えているholdout」

public LBは、訓練データとは別の評価なので、ローカルCVだけでは気づけない提出形式ミス、評価指標の誤解、極端な分布差を知らせてくれる。しかし、public LBはコンペ中に何度も見える。何度も見える評価は、意思決定に使った瞬間から「完全に未使用のtest」ではなくなる。

したがって、public LBの正しい読み方は「privateの小さなサンプル版」ではなく、「privateに似ている可能性があるが、参加者が観測できてしまうholdout」である。publicの改善がprivateでも再現するかは、サンプル数、評価指標の分散、public/private分布の一致、提出回数、選択ルールに依存する。

### 2. publicが上がる変更には3種類ある

public LBの改善は、次の3種類に分けて読むと混乱が減る。

| publicで起きたこと | ありうる意味 | 次に見るもの |
|---|---|---|
| CVもpublicも改善 | 本当に良い変更の可能性が高い | fold別スコア、seed差、簡略モデルでの再現 |
| CVは横ばいだがpublicだけ改善 | public subsetへの偶然適合か、CV設計の不足 | CV設計、group/time split、提出ログ |
| CVは改善したがpublicは悪化 | public subsetの分散、分布差、評価実装差 | metric実装、public/private比率、CVとLBの相関 |

特に2行目を積み重ねると危険である。publicだけで改善した変更を採用し続けると、提出選択がpublic subsetのノイズに引っ張られる。

### 3. shakeは「運」だけではない

shakeには偶然も含まれるが、すべてを運で片付けると学習できない。shakeの候補原因は分解して考える。

- public subsetのサンプル数が小さく、スコア推定の分散が大きい。
- publicとprivateで期間、ユーザー、施設、商品、地域、ラベル品質などの分布が違う。
- group漏れや重複により、ローカルCVがprivateを再現していない。
- public LBの反応を見て提出や後処理を選び、publicに過適合した。
- 評価指標が順位差を増幅しやすい。小さなスコア差でも順位が大きく動く。
- 最終提出選択が「public最高点」になっており、選択バイアスが強い。

このうち対策可能なのは、CV設計、提出ログ、選択ルール、リーク確認である。shakeそのものは消せないが、shake downしやすい行動は減らせる。

### 4. public LBを使うなら、役割を限定する

public LBの用途を事前に決めると、過適合を抑えやすい。

- 提出ファイル形式と評価metricの実装確認。
- ローカルCVとpublic LBの大まかな相関確認。
- 大きなリーク、評価方向の取り違え、前処理バグの検知。
- final候補を2つ選べる場合の補助情報。ただし「public最高点だけ」を選ぶのは避ける。

逆に、public LBだけを根拠に特徴量を採用する、seedを選ぶ、後処理閾値を合わせる、アンサンブル重みを細かく調整する、といった使い方はpublic LB overfittingになりやすい。

### 5. 選択バイアスは「最後の提出選び」で強く出る

たとえば100個の候補提出からpublic最高点を選ぶと、その提出は「真に良い」だけでなく「public subsetでたまたま上振れした」可能性が高い。これは、有限サンプル上の評価基準を最適化したために、その評価値が楽観的になるというモデル選択バイアスの一種である[8]。

対策は、最終提出の選び方を事前に決めること。

- CV平均が最も良い提出を1つ、publicが良いがCVも許容範囲の提出を1つ、のように役割を分ける。
- publicが良い提出でも、CV悪化、fold分散増加、seed不安定があれば採用しない。
- submit後に条件を変えない。たとえば「publicで上がったから採用」ではなく「CVで採用条件を満たしたものだけsubmitする」に寄せる。
- 実験ログに、変更理由、CV、public、採用可否、採用理由を残す。

## 信頼できるソースの読み方

このテーマでは、Kaggleの画面説明だけでは足りない。信頼度の高い順に、次のように読む。

1. Kaggle公式資料と各コンペのEvaluation/Rules  
   public/privateの割合、提出回数、最終提出の選び方、評価指標はコンペごとに違う。一般論より各コンペの公式記述を優先する[1]。
2. leaderboard研究  
   Blum and Hardtは、leaderboardが適応的提出を受けるため、holdoutへの過適合が起きる構造を扱っている[3]。
3. 適応的データ分析・holdout再利用の研究  
   Dworkらは、解析者が過去の結果を見て次の解析を選ぶ適応的プロセスでは、holdout再利用が統計的妥当性を損ないうることを論じた[4][9]。
4. モデル選択バイアスの研究  
   Cawley and Talbotは、有限サンプルのモデル選択基準を最適化することで選択バイアスが生じると示しており、public最高点選びの危険性を理解する基礎になる[8]。
5. 実装ドキュメント  
   scikit-learnのcross-validation説明は、同じtest setを使って調整すると評価が汎化性能を報告しなくなる点を明示しており、Kaggleのpublic LBをvalidation化しない理由を補強する[6]。
6. 日本語解説  
   初学者向けの用語確認には有用。ただし、個別コンペの比率や運用は一般化しすぎず、公式ページで確認する。

## 日本語ソースで確認した点

＠ITのKaggle入門記事では、Leaderboardの仕組みとして、コンペ期間中はテストデータの一部で評価されたPublic Leaderboardが更新され、残りでPrivate Leaderboardがコンペ終了後に発表され、最終順位はPrivateで確定すると説明している。また、Private公開後に順位が上がることをShake Up、下がることをShake Downと呼ぶ説明も確認できる[2]。

Kaggler Ja Wikiでも、評価用データがpublic leaderboard用とprivate leaderboard用に分かれ、publicに過学習しているとprivateで順位が大きく落ちることがある、という実務上の注意が説明されている[7]。

日本語ソースは用語と実務感の確認に有用だが、過適合・holdout再利用・選択バイアスの根拠は、leaderboard研究、適応的データ分析、モデル選択バイアスの論文で補った。

## 限界と未解決問題

- Kaggleのpublic/private分割割合や分割方法はコンペごとに異なる。この記事では一般的な読み方を整理しており、個別コンペの公式Evaluationを置き換えない。
- private LBで上がったからといって、現実世界の将来データに強いとは限らない。privateも有限の評価セットである。
- public LB overfittingと、ローカルCV設計の失敗、分布シフト、単なる評価分散は観測結果だけでは分離しにくい。
- 「publicをどの程度使うべきか」は、提出回数、データサイズ、評価指標、チーム戦略、コンペのステージ制によって変わる。
- leaderboard研究は理論的には重要だが、実際のKaggle運用の詳細は非公開部分もあるため、参加者側では完全には検証できない。

## 次に学ぶべき概念

- holdout set
- adaptive data analysis
- reusable holdout
- leaderboard overfitting
- model selection bias
- multiple comparisons
- cross-validation
- nested cross-validation
- public/private split
- shake up / shake down
- dataset shift
- group leakage
- time-based validation
- adversarial validation
- final submission selection

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[discussionの読み方]]
- [[notebook運用の基本]]
- [[private leaderboardの意味]]
- [[submissionファイルの作り方]]
- [[コンペ終了後の振り返り]]

今後の作成候補:

- Kaggle運用サブMOC
- public leaderboardの読み方の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「Kaggle運用」にこのノートを配置済み。
- 保存先: `60_Kaggle運用/public leaderboardの読み方.md`
- 将来、同カテゴリのノートが増えた場合は Kaggle運用サブMOC を作る。

## 参考文献

[1] Kaggle. "Competitions Setup Documentation." https://www.kaggle.com/docs/competitions-setup

[2] ＠IT. 「Kaggleはじめの一歩：Kaggle入門」, 2021-05-12. https://atmarkit.itmedia.co.jp/ait/articles/2105/12/news010.html

[3] Blum, A., & Hardt, M. (2015). "The Ladder: A Reliable Leaderboard for Machine Learning Competitions." *Proceedings of Machine Learning Research*, 37, 1006-1014. https://proceedings.mlr.press/v37/blum15.html

[4] Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O., & Roth, A. (2015). "Generalization in Adaptive Data Analysis and Holdout Reuse." *NeurIPS 2015*. https://proceedings.neurips.cc/paper/2015/hash/bad5f33780c42f2588878a9d07405083-Abstract.html

[5] Konrad Banachewicz and Luca Massaron. "Designing Good Validation." *The Kaggle Book*. O'Reilly. https://www.oreilly.com/library/view/the-kaggle-book/9781801817479/Text/Chapter_6.xhtml

[6] scikit-learn developers. "Cross-validation: evaluating estimator performance." scikit-learn User Guide. https://scikit-learn.org/stable/modules/cross_validation.html

[7] Kaggler Ja Wiki. 「よくある質問」. https://kaggler-ja.wiki/%E3%82%88%E3%81%8F%E3%81%82%E3%82%8B%E8%B3%AA%E5%95%8F

[8] Cawley, G. C., & Talbot, N. L. C. (2010). "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation." *Journal of Machine Learning Research*, 11(70), 2079-2107. https://jmlr.org/papers/v11/cawley10a.html

[9] Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O., & Roth, A. (2015). "The reusable holdout: Preserving validity in adaptive data analysis." *Science*, 349(6248), 636-638. https://doi.org/10.1126/science.aaa9375

## 更新ログ

- 2026-04-30: 初版作成。public LBをテストデータの一部として読む観点、public LB過適合、shake、選択バイアスを整理。
