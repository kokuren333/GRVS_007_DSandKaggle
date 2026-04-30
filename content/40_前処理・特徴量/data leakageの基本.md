---
title: "data leakageの基本"
description: "機械学習で本来予測時に使えない情報が学習・検証に混ざる data leakage を、ターゲットリーク、時間リーク、集計リーク、重複リークに分けて整理する。"
aliases:
  - "データリーケージの基本"
  - "data leakage"
  - "データ漏洩 機械学習"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - 分野/機械学習
  - 分野/Kaggle
research_question: "本来予測時に使えない情報が学習に混ざる問題を、どう分類し、どう防ぐか。"
source_policy: "Kaufmanらの定式化論文、Kapoor & Narayananの再現性レビュー、scikit-learnとGoogleの公式ドキュメントを主根拠にし、日本語ではIBM JapanとCiNiiの記述で用語・論文情報を確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# data leakageの基本

## このノートの問い

機械学習やKaggleでいう data leakage は、「本来の予測時点では使えない情報」が特徴量作成、前処理、分割、検証のどこかで学習側に混ざり、検証スコアを現実よりよく見せる問題である[1][2]。このノートでは、初心者が見落としやすい形をターゲットリーク、時間リーク、集計リーク、重複リークに分けて整理する。

## 先に要点

- data leakage は、モデルが本番やコンペ提出時には見られない情報を開発中に見てしまうことで、CVやholdoutの性能推定を楽観的にする問題である[1][3]。
- ターゲットリークは、目的変数そのもの、目的変数の後でしか確定しない列、目的変数から作った統計量が特徴量に入る形で起きる[1][4]。
- 時間リークは、未来のレコード、未来に更新された値、予測時点より後の集計窓を使って過去を予測してしまう形で起きる[5]。
- 集計リークは、平均・標準化・欠損補完・target encoding・特徴選択などを、train/test分割前またはCV fold外のデータ込みで `fit` することで起きる[3][6][7]。
- 重複リークは、同一人物、同一商品、同一セッション、ほぼ同じ画像・文章などがtrainとvalidationの両方に入ることで、未知データへの性能ではなく「同じ対象の再認識」を測ってしまう問題である[2][8]。
- 対策の中心は、予測時点を明文化し、先に分割し、fold内だけで前処理を学習し、時系列やグループ単位の分割を使うことである[3][5][8]。

## 背景

Kaufman, Rosset, Perlich, Stitelman は、leakage を「データマイニング対象について、本来利用可能であるべきでない情報が導入されること」と定式化し、公開コンペや実務プロジェクトで重大な問題になってきたと述べている[1]。この定義で重要なのは、列名に `target` が入っているかどうかではなく、「予測の瞬間に本当に利用できるか」を基準にする点である。

Kapoor and Narayanan は、機械学習を使った科学研究で leakage が再現性危機の一因になっていると論じ、17分野・少なくとも294本の論文に leakage の影響が見つかったと報告している[2]。つまり data leakage はKaggle初心者のミスに限らず、研究・医療・社会科学・産業応用でも起こる構造的な落とし穴である。

Kaggleでは public LB や手元CVが異常によく見える一方、private LB や本番データで崩れる典型原因になりやすい。これは [[CV設計とprivate LB再現]]、[[train validation testの役割]]、[[cross validationの基礎]] と直結する。

## 基本概念

### 予測時点

leakage を判定する最重要の問いは、「この特徴量は、予測したい時点で観測済みか」である。たとえば退会予測で「退会処理日時」「最終請求失敗理由」「サポートが退会理由として分類したコード」を使うと、退会が起きた後の情報で退会を予測している可能性が高い。

予測時点を $t$、特徴量作成に使ってよい情報を $\mathcal{F}_t$ とすると、特徴量 $x$ は理想的には $x \in \mathcal{F}_t$ でなければならない。$t$ より後の情報や、正解ラベル $y$ から直接・間接に作られた情報が入ると leakage になる。

### 汎化性能との違い

[[汎化性能とは何か]] は未知データでどれだけ当たるかの概念だが、data leakage はその未知データ評価を壊す。[[過学習の見つけ方]] ではtrainとvalidationの差を見るが、leakageがあるとvalidationにも同じ漏れが入り、差が小さいまま高スコアになることがある。

## 主要論点

### 1. ターゲットリーク

ターゲットリークは、目的変数または目的変数に近すぎる代理変数が特徴量に入る問題である[1][4]。Google Machine Learning Crash Course は label leakage として、予測したいラベルが意図せず特徴量へ入ることを明示的に警告している[4]。

典型例:

- ローン返済不能予測で、返済不能後に記録される「督促回数」「回収ステータス」を使う。
- 病気診断予測で、診断確定後にしか出ない「治療開始フラグ」を使う。
- コンペの目的変数から作った平均、順位、フラグ、後処理結果を特徴量に戻す。

見分け方:

- 特徴量の作成日時がラベル確定日時より後ではないか確認する。
- 特徴重要度の上位に、業務的に強すぎる列や後工程の列がないか確認する。
- CVスコアが異常に高いときは、モデル改善より先に漏れを疑う。

### 2. 時間リーク

時間リークは、未来の情報を使って過去または現在を予測する問題である。scikit-learn の `TimeSeriesSplit` は、通常の交差検証では将来データで学習して過去を評価してしまう可能性があるため、時系列データでは不適切になりうると説明している[5]。

典型例:

- 売上予測で、月末までの売上合計を月初の予測特徴量に使う。
- ユーザー離脱予測で、予測日以降のログイン回数を集計する。
- 株価・需要・医療イベントの予測で、ランダムKFoldにより未来期間がtrain、過去期間がvalidationに混ざる。

対策:

- 「予測基準日」「特徴量の観測締切」「ラベル観測期間」を分けて設計する。
- 時系列holdout、rolling validation、`TimeSeriesSplit`、必要ならgap期間を使う[5]。
- 集計窓は `過去7日`, `過去30日` のように左側だけを見る形にする。

### 3. 集計リーク

集計リークは、データセット全体の統計量を使ってtrain側の特徴量を作ってしまう問題である。scikit-learn は、前処理や特徴選択を分割前の全データで `fit` すると test の情報が学習に混ざり、楽観的なスコアになると説明している[3]。

典型例:

- 全データで標準化の平均・分散を計算してからtrain/testに分ける。
- 全データで欠損値補完の中央値を計算する。
- 全データで相関や特徴選択を行ってからCVする。
- target encodingでカテゴリごとの目的変数平均を同じ行の目的変数込みで作る。

scikit-learn の `TargetEncoder` は、学習データに対するtarget encodingで過学習やtarget leakageを避けるため、`fit_transform` に内部cross-fittingを使うと説明している[6][7]。これは、カテゴリ平均のような便利な集計特徴が leakage を起こしやすいことを示す実装上の警告でもある。

対策:

- 先にtrain/validation/testへ分割する。
- 前処理はtrain foldだけで `fit` し、validation/testには `transform` だけを使う[3]。
- scikit-learn の `Pipeline` を使い、CVの各fold内で前処理を閉じる[3]。
- target encodingはout-of-foldで作り、testにはtrain全体から学習したエンコーダを適用する。

### 4. 重複リーク

重複リークは、同じ対象またはほぼ同じ情報を持つサンプルがtrainとvalidation/testにまたがる問題である。scikit-learn の `GroupKFold` は、同じグループが複数foldのtestに出ないようにする分割器であり、同一患者、同一顧客、同一商品、同一セッションなどの単位を分けたいときに使える[8]。

典型例:

- 同一患者の複数検査画像がtrainとvalidationに分かれる。
- 同じユーザーの行動ログがランダム分割で両方に入る。
- 同一商品に紐づく複数レビューがtrainとvalidationに分かれる。
- 画像・文章の重複、near-duplicate、データ拡張後の派生サンプルが別foldに入る。

この場合、スコアは「未知の対象への予測」ではなく「既に見た対象に似たサンプルの識別」を測っている可能性がある。Kaggleでは、コンペの評価単位が行単位なのか、ユーザー単位・患者単位・時点単位なのかを読み違えると、CVとprivate LBがずれやすい。

対策:

- `customer_id`, `patient_id`, `product_id`, `session_id`, `source_file` など、漏れてはいけない単位をgroupとして定義する。
- `GroupKFold`、`StratifiedGroupKFold`、group holdoutを使う[8]。
- 重複・near-duplicate検出をEDA段階で行う。これは [[EDAの基本手順]] と [[EDAで仮説を立てる]] の一部として扱う。

## 信頼できるソースの読み方

このテーマでは、一次的・強いソースは、leakage を定式化した査読論文、再現性問題を系統的に扱ったレビュー論文、ライブラリ公式ドキュメント、教育用の公式教材である。Kaufmanらの論文は「何をleakageと呼ぶか」の概念的な基準として強い[1]。Kapoor and Narayanan は、leakage が広い研究分野に影響する実証的背景として使える[2]。

実装上の判断では、scikit-learn 公式ドキュメントが有用である。前処理をtrainだけで `fit` する、pipelineでCV内に閉じる、時系列には `TimeSeriesSplit` を使う、重複単位には `GroupKFold` を使う、といった実務上の規則が具体化されている[3][5][8][9]。

IBMや一般解説記事は、用語の導入には便利だが、細かいCV設計やコンペごとの評価設計では公式ドキュメント・論文・コンペ説明を優先する。

## 日本語ソースで確認した点

日本語では IBM Japan が、機械学習文脈の「データ漏洩」はセキュリティ文脈の情報漏洩とは異なり、予測時には利用できない情報を学習中に使うことで、開発時には高精度に見えても実運用で失敗しうると説明している[9]。この説明は、英語圏の scikit-learn やGoogleの説明と整合する。

また、CiNii Research では Kaufman らの KDD 2011 版と ACM TKDD 2012 版の論文情報・DOIを確認できる[10]。日本語で読める専門的な体系資料は英語資料より少ないため、詳細な分類と対策は英語の査読論文・公式ドキュメントで補った。

## 限界と未解決問題

- leakage の境界は業務定義に依存する。予測時点でその情報が利用できる運用なら合法な特徴量でも、別の運用では leakage になる。
- Kaggleではテストデータの分布や評価期間を完全には知らされないことがあり、CV設計は推定を含む。
- 「強すぎる特徴量」がすべて不正とは限らない。現実に早期に観測できる強いシグナルもあるため、列の意味、取得時刻、運用可能性で判断する必要がある。
- 重複リークやnear-duplicateは、完全一致だけでは検出できない。画像、文章、音声、時系列では類似度ベースの監査が必要になる。
- target encoding、外部データ、疑似ラベル、事前学習済みモデルは便利だが、データ由来と評価対象の分離を説明できないと leakage の温床になる。

## 次に学ぶべき概念

- 時系列cross validation
- group k-fold / stratified group k-fold
- out-of-fold encoding
- target encoding
- nested cross validation
- adversarial validation
- feature store と point-in-time correctness
- private LB とpublic LBの差
- データ重複・near-duplicate検出
- モデルカード / model info sheet

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[SHAPでモデルを読む]]
- [[feature importanceの読み方]]
- [[カテゴリ変数の可視化]]
- [[カテゴリ変数エンコーディング]]
- [[テキスト特徴量の入口]]

今後の作成候補:

- 前処理・特徴量サブMOC
- data leakageの基本の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「前処理・特徴量」にこのノートを配置済み。
- 保存先: `40_前処理・特徴量/data leakageの基本.md`
- 将来、同カテゴリのノートが増えた場合は 前処理・特徴量サブMOC を作る。

## 参考文献

[1] Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). "Leakage in data mining: Formulation, detection, and avoidance." ACM Transactions on Knowledge Discovery from Data, 6(4), Article 15. https://doi.org/10.1145/2382577.2382579

[2] Kapoor, S., & Narayanan, A. (2023). "Leakage and the reproducibility crisis in machine-learning-based science." Patterns, 4(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

[3] scikit-learn developers. "10. Common pitfalls and recommended practices: Data leakage." scikit-learn documentation. https://scikit-learn.org/stable/common_pitfalls.html

[4] Google for Developers. "Production ML systems: Monitoring pipelines - Check for label leakage." Machine Learning Crash Course. https://developers.google.com/machine-learning/crash-course/production-ml-systems/monitoring

[5] scikit-learn developers. "TimeSeriesSplit." scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html

[6] scikit-learn developers. "TargetEncoder." scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html

[7] scikit-learn developers. "Target Encoder's Internal Cross fitting." scikit-learn examples. https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html

[8] scikit-learn developers. "GroupKFold." scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html

[9] IBM. "機械学習におけるデータ漏洩とは." IBM Think Japan. https://www.ibm.com/jp-ja/think/topics/data-leakage-machine-learning

[10] CiNii Research. "Leakage in data mining." https://cir.nii.ac.jp/crid/1361699995332168704

## 更新ログ

- 2026-04-30: 初版作成。ターゲットリーク、時間リーク、集計リーク、重複リークの4分類で整理。
