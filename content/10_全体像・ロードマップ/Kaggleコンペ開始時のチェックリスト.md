---
title: "Kaggleコンペ開始時のチェックリスト"
description: "Kaggleコンペを始める直後に、概要、評価指標、データ説明、提出形式、外部データ可否、discussion、baselineを順番に確認するための実務チェックリスト。"
aliases:
  - "Kaggleコンペ開始時のチェックリスト"
  - "Kaggle初動チェックリスト"
tags:
  - vault/データサイエンスとkaggle
  - 種別/リサーチノート
  - 分野/Kaggle
  - 分野/データサイエンス
research_question: "コンペ概要、評価指標、データ説明、提出形式、外部データ可否、discussion、baselineを最初に確認する手順をどう整理すればよいか。"
source_policy: "Kaggle公式ページ、Kaggle CLI公式ドキュメント、scikit-learn公式ドキュメントを優先し、日本語ではKaggle実践書・国内解説記事を補助的に確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# Kaggleコンペ開始時のチェックリスト

## このノートの問い

Kaggleコンペを始めた直後に、何をどの順番で確認すればよいか。特に、コンペ概要、評価指標、データ説明、提出形式、外部データ可否、discussion、baselineを、後で迷わないチェックリストとして整理する。

## 先に要点

- 最初に読む順番は、Overview、Evaluation、Data、Rules、Submission/sample submission、Discussion、Code/Notebookの順に固定するとよい。Kaggleのコンペはデータ、評価指標、提出方法、リアルタイムleaderboard、discussionなどを組み合わせて運用されるため、1ページだけ読んで始めると仕様漏れが起きやすい[1][2]。
- 評価指標は「何を提出するか」と直結する。分類ラベル、確率、連続値、順位、複数列のどれを評価するのかを確認し、ローカルCVでも同じ向き、同じ前処理、同じ後処理で測る[3][4]。
- Dataページでは、`train`、`test`、`sample_submission`、追加ファイル、列定義、ID列、目的変数、欠損、時系列・グループ・重複単位を確認する。Kaggle CLIでもcompetition filesを一覧できるため、ローカル作業ではファイル一覧をログに残す[3]。
- Rulesでは外部データ、手作業ラベル付け、チーム、コード提出、インターネット利用、共有可能範囲を確認する。Kaggle Terms上も、コンペは個別のCompetition Rulesに従って実施され、参加条件・データ・Metric・提出方法などを定めるものとされている[2]。
- Discussionは「答え探し」ではなく、仕様変更、ホスト回答、データ不具合、評価指標の解釈、リーク疑い、public/private gapの早期警報として読む。
- baselineは高精度モデルではなく、データ読み込み、CV、学習、推論、提出ファイル作成、提出、スコア記録が1回通る最小パイプラインである。提出できるbaselineを早く作ると、その後の改善差分を測れる[5][6]。

## 背景

Kaggleでは、同じ「コンペ参加」でも、通常のファイル提出、Notebook/Code提出、外部データ利用可否、日次提出上限、チーム制限、評価指標、public/private leaderboardの比率などがコンペごとに異なる。Kaggle CLIの公式ドキュメントでも、competitionsには一覧、ファイル確認、ダウンロード、提出、過去提出、leaderboard確認のコマンドが分かれている[3]。つまり、コンペ開始時の読み落としは、単なる理解不足ではなく、後のCV設計、特徴量、提出形式、ルール違反リスクに直結する。

このノートでは、モデル改善に入る前の「初動30-60分」で確認する項目に絞る。詳細な学習・特徴量・アンサンブルよりも、まず間違った問題を解かないことを優先する。

## 基本概念

**Overview**

コンペの目的、背景、主催者、予測対象、締切、賞金・メダル対象、提出形式への導線を読む場所。ここで「何を予測するのか」を1文で書けない場合、まだモデリングに入らない。

**Evaluation**

採点指標とスコアの向き、提出値の型、丸め・clip・閾値調整の必要性を確認する場所。scikit-learnの評価指標ドキュメントでも、分類・回帰・ランキングなどで必要な予測出力は異なる[4]。

**Data**

ファイル一覧、列説明、目的変数、ID、`sample_submission`、データ利用条件を確認する場所。Kaggle CLIでは `kaggle competitions files <COMPETITION>` でコンペファイルを確認できる[3]。

**Rules**

外部データ、コード共有、チーム、提出上限、ライセンス、禁止事項を確認する場所。Kaggle Termsは、コンペが個別ルールと選定基準に基づいて運営されることを説明している[2]。

**Discussion**

ホスト・Kaggle staffの回答、参加者の質問、データ不具合、リーク疑い、評価指標解釈、baseline共有を読む場所。人気投稿だけでなく、ホスト回答と新着の仕様変更を優先する。

**Baseline**

最初に通す最小実験。目的は「提出可能な再現パイプライン」を作ることであり、最初から上位スコアを狙うことではない。国内のKaggle実践書でも、タスク、データセット、外部データ、評価指標、リークを早期に整理する重要性が扱われている[7]。

## 主要論点

### 1. まずコンペ概要を1枚メモにする

開始直後に次を埋める。

| 項目 | 確認すること | メモ例 |
|---|---|---|
| 目的 | 何を予測するか | 住宅価格、疾患有無、将来売上、文書スコア |
| タスク型 | 回帰、二値分類、多クラス、ランキング、時系列、画像、NLPなど | 二値分類 |
| 目的変数 | train内の列名、testで隠される列 | `target` |
| 提出単位 | 行、ID、画像、文書、ユーザー、時点 | `id`ごとに1予測 |
| 締切 | 最終提出、チームマージ、ルール変更期限 | UTC/JSTに変換 |
| 制約 | Notebook-only、外部データ、インターネット、提出上限 | 1日5提出 |

ここで「評価される対象」と「提出する単位」がずれると、CVも特徴量も外れる。たとえばユーザー単位で未知ユーザーを予測する問題なのに行単位KFoldを使うと、ローカルCVが過大評価される。scikit-learnも、グループ構造があるデータでは同じグループをtrain/testにまたがせない分割が必要だと説明している[8]。

### 2. 評価指標を提出値から逆算する

Evaluationを読んだら、次を確認する。

| 確認項目 | 見るポイント |
|---|---|
| スコアの向き | 高いほどよいか、低いほどよいか |
| 提出値 | ラベル、確率、連続値、順位、複数列、JSONなど |
| 範囲制約 | 0-1、非負、整数、クラス名、上位K個など |
| 重み | サンプル重み、クラス重み、列平均、グループ平均 |
| ローカル実装 | 公式式と同じか、近似指標で代用していないか |
| 後処理 | clip、丸め、閾値、正規化、順位変換が必要か |

特に、AUCやlog lossでは確率やスコアを出すことが多く、accuracyやF1ではラベルや閾値後の値が関わる。scikit-learnのmetrics一覧でも、同じ分類問題でも `predict`、`predict_proba`、decision scoreなど、指標ごとに必要な入力が異なる[4]。既存ノートでは [[評価指標の選び方]]、[[AUROCの読み方]]、[[AUPRCの読み方]]、[[F1-scoreの読み方]]、[[precisionとrecall]] に接続する。

### 3. Dataページで「列」より先に「単位」を読む

Dataで最初に見るのは、列名一覧ではなく、1行が何を表すかである。1行がユーザー、商品、時点、画像、文書、ペア、セッションのどれかによって、CV設計とリーク確認が変わる。

最初のチェック項目は次。

- `train`、`test`、`sample_submission`、補助ファイルの有無
- `train.shape`、`test.shape`、`sample_submission.shape`
- ID列と提出IDの一致
- 目的変数列の型、分布、欠損
- testに存在しないtrain列、trainに存在しないtest列
- 時系列列、グループ列、ユーザー・商品・施設・患者などの反復単位
- 重複行、near duplicate、同一画像・同一テキストの可能性
- ファイルライセンスとデータ利用条件

Kaggle CLIでは、ファイル一覧、ダウンロード、提出、過去提出、leaderboard確認をコマンドで扱えるため、作業ログを残すなら公式CLIのcompetition commandsを使うとよい[3]。提出形式の詳細は [[submissionファイルの作り方]] に接続する。

### 4. Rulesで外部データ可否を先に確定する

外部データの扱いは、コンペの初日に確認する。後から「使っていたデータが禁止だった」と分かると、実験ログ全体の解釈が壊れる。

確認する項目は次。

| 項目 | 確認内容 |
|---|---|
| 外部データ | 使用可、条件付き可、禁止、事前公開のみ可、Kaggle Dataset化が必要など |
| インターネット | Notebook実行時のインターネットON/OFF、モデル重みの取得可否 |
| 事前学習モデル | 公開モデル、商用ライセンス、学習データ由来、利用時期 |
| 手作業ラベル | 人手でtestを見てラベル付けしてよいか |
| チーム | 最大人数、マージ期限、共有範囲 |
| 提出 | 1日提出回数、最終選択数、コード提出義務 |
| 共有 | Notebook、Discussion、外部GitHub、private sharingの扱い |

Kaggle Termsでは、コンペごとのルールが参加ガイドライン、使用データ、Metric、賞、提出方法、権利関係を含むものとして説明されている[2]。したがって、一般論ではなく対象コンペのRulesを一次情報として読む。

### 5. Discussionは「ホスト回答」から読む

Discussionの読み順は次にする。

1. HostまたはKaggle staffの固定投稿、FAQ、announcement
2. Rules、Data、Evaluationに関する質問
3. データ不具合、ラベル不整合、重複、リーク疑い
4. baseline、EDA、CV設計、public/private gap
5. 人気Notebookへの補足、上位解法の議論

最初からスコアの高いNotebookだけを読むと、なぜ効いたかよりも「写せる手順」に寄りやすい。Discussionでは、使える情報と使ってはいけない情報を分ける必要がある。リーク疑いは [[data leakageの基本]]、[[リーク特徴量の見つけ方]]、CV設計は [[CV設計とprivate LB再現]]、[[cross validationの基礎]] に接続する。

### 6. Baselineは「提出できる最小実験」にする

baselineの最小成果物は次。

- `README`または実験メモに、コンペ概要、Metric、提出形式、Rules要点を書く
- データ読み込みとshape確認
- `sample_submission`の読み込み
- CV分割の作成と保存
- 最小モデル、またはDummy baseline
- OOFスコアとfold別スコア
- test予測
- `submission.csv`作成
- 提出メッセージとpublic LBスコアの記録

Kaggle CLIでは `kaggle competitions submit <COMPETITION> -f <FILE_NAME> -m <MESSAGE>` の形で提出でき、過去提出やleaderboardも確認できる[3]。国内の初心者向け解説でも、公式ページを読み、Dataを確認し、Code/Notebookを参考にし、Submit Predictionsで提出してスコアを見る流れが説明されている[9]。ただし実務上は、Notebookのコピーより先に、自分のCVと提出ファイルチェックを固定する方が後の差分比較に強い。

## 信頼できるソースの読み方

このテーマでは、最上位の一次情報は対象コンペのOverview、Evaluation、Data、Rules、Discussion内のホスト回答である。Kaggle全体の公式情報としてはKaggle TermsとKaggle CLI公式ドキュメントを使う。評価指標やCV分割は、Kaggle固有の説明だけでなく、scikit-learn公式ドキュメントで指標の入力・出力、CVの前提を確認する。

日本語ソースは、Kaggleの画面仕様や個別コンペのルールを確定する一次情報にはしない。日本語では、Kaggle実践書、企業メディア、個人・Qiita・Zennの経験談を、チェックリストの抜け漏れ確認や初心者向け説明の補助として読む。特に外部データ可否や禁止事項は、日本語記事ではなく必ず対象コンペのRulesで確定する。

## 日本語ソースで確認した点

日本語では、技術評論社の『Kaggleで勝つデータ分析の技術』の目次から、タスク、評価指標、外部データ、リークがKaggle実践上の主要論点として扱われていることを確認した[7]。また、Udemyメディアは、初心者がOverviewでデータ概要・種類・提出方法・評価基準を確認し、Data、Code、Submit Predictionsへ進む流れを説明している[9]。Qiitaの実践記事では、コンペ開始時に公式ページの概要、データの形、評価指標、Discussion要約、baseline notebookを整理しておく実例が示されていた[10]。

ただし、Kaggle公式の日本語ドキュメントは主要な一次情報としては確認できなかったため、最終判断は英語のKaggle公式ページと対象コンペのRulesに戻す。

## 限界と未解決問題

- Kaggleの画面構成、Rules文言、CLI仕様は更新される。この記事は2026-04-30時点で確認した公式資料に基づくが、対象コンペのページを毎回読む必要がある。
- 外部データ可否はコンペごとに大きく違うため、このノートだけで判断してはいけない。
- Discussionには有益な情報と未検証の推測が混在する。ホスト回答、再現コード、公式ページとの整合を確認する。
- baselineの形はテーブル、画像、NLP、時系列、推薦で異なる。このノートは全分野共通の初動確認に留める。

## 次に学ぶべき概念

- 評価指標と目的関数の違い
- public leaderboardとprivate leaderboard
- cross validation設計
- data leakage
- sample submission
- baseline notebook
- external data rules
- code competition
- OOF予測
- Discussionの情報信頼度

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[Kaggle 1ヶ月学習ロードマップ]]
- [[feature engineeringの全体像]]
- [[データサイエンスとKaggleの全体像]]

今後の作成候補:

- 全体像・ロードマップサブMOC
- Kaggleコンペ開始時のチェックリストの実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「全体像・ロードマップ」にこのノートを配置済み。
- 保存先: `10_全体像・ロードマップ/Kaggleコンペ開始時のチェックリスト.md`
- 将来、同カテゴリのノートが増えた場合は 全体像・ロードマップサブMOC を作る。

## 参考文献

[1] Kaggle. "Competitions." https://www.kaggle.com/c/

[2] Kaggle. "Terms of Use." Effective Date: June 22, 2025. https://www.kaggle.com/terms

[3] Kaggle. "Competitions Commands." Kaggle CLI documentation. https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md

[4] scikit-learn developers. "Metrics and scoring: quantifying the quality of predictions." scikit-learn documentation. https://scikit-learn.org/stable/modules/model_evaluation.html

[5] scikit-learn developers. "Cross-validation: evaluating estimator performance." scikit-learn documentation. https://scikit-learn.org/stable/modules/cross_validation.html

[6] Kaggle. "Kaggle CLI Documentation." https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md

[7] 門脇大輔・阪田隆司・保坂桂佑・平松雄司. 『Kaggleで勝つデータ分析の技術』技術評論社, 2019. https://gihyo.jp/book/2019/978-4-297-10843-4

[8] scikit-learn developers. "GroupKFold." scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html

[9] Benesse/Udemyメディア. "Kaggleとは？メリットや使い方・始め方について徹底解説！" https://udemy.benesse.co.jp/data-science/what-is-kaggle.html

[10] y_y_nit. "Kaggle初心者が初銅メダルを取るまでの実践ガイド." Qiita, 2025-12-03. https://qiita.com/y_y_nit/items/6aa9e6ec03e540be7daf

## 更新ログ

- 2026-04-30: 初版作成。Kaggle公式、Kaggle CLI公式、scikit-learn公式、日本語補助ソースを確認し、コンペ開始時のチェックリストとして整理。
