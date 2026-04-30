---
title: "EDAで仮説を立てる"
description: "EDAを可視化の眺め方で終わらせず、目的変数に効きそうな特徴、検証時の偏り、リーク候補を仮説として記録するための実務ノート。"
aliases:
  - "探索的データ分析で仮説を立てる"
  - "EDA仮説メモ"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
research_question: "可視化を眺めるだけでなく、目的変数に効きそうな特徴、検証で注意すべき偏り、リーク候補を仮説としてどう記録するか。"
source_policy: "EDA・検証設計・データリーケージ・バイアスに関する公式ドキュメント、査読論文、標準系文書、日本語の公式・専門解説を優先した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# EDAで仮説を立てる

## このノートの問い

Kaggle や実務の予測問題で EDA をするとき、ヒストグラム、箱ひげ図、散布図、相関行列、カテゴリ別集計を「見た」で終わらせず、次の三つを仮説として残すにはどうすればよいか。

1. 目的変数に効きそうな特徴、相互作用、セグメント
2. 検証スコアを歪めそうな偏り、分割条件、代表性の問題
3. 未来情報、後処理情報、重複、集計方法などのリーク候補

## 先に要点

- EDA は「きれいな図を作る工程」ではなく、データの構造、外れ値、仮定、簡潔なモデル候補を発見するための探索である[1]。
- 1枚の図からは、必ず「観察」「仮説」「次の検証」「リーク・偏りの疑い」を分けて書く。観察はデータに見える事実、仮説は後で外れるかもしれない説明である。
- 目的変数との関係を見る前に、予測時点で使える情報か、学習・検証・本番で同じ分布から来るかを確認する。テストデータや未来情報を前処理や特徴選択に混ぜると、検証スコアが楽観的になる[4][5]。
- 検証セットは、十分な大きさ、全体と本番データへの代表性、訓練データとの重複なし、という条件を満たす必要がある[3]。
- EDA メモは、特徴量エンジニアリング案だけでなく「この分割では過大評価になりそう」「この列はターゲット作成後に発生していそう」のような疑いも同じ重さで残す。

## 背景

CRISP-DM では、データ理解はビジネス理解の後、データ準備の前に置かれる。ここではデータ構造、関係、パターン、品質を、可視化・要約統計量・相関分析などで探索し、後続のデータ準備で予期しない問題を避けることが重視される[2]。つまり EDA は、モデル作成の前に「どの特徴を試すか」だけでなく「どんな評価が危ないか」を洗い出す段階である。

Kaggle では、公開データが固定されているため、訓練データ全体を見てから特徴量を作りたくなる。しかし、現実の予測問題では「その特徴は予測時点で存在するか」「同一ユーザーや同一イベントの重複が train/test にまたがっていないか」「時系列の未来情報を使っていないか」が重要になる。EDA の早い段階でこれを仮説として書かないと、後で高い CV スコアの理由が「信号」なのか「リーク」なのか区別しにくくなる。

## 基本概念

**観察**  
図表や集計から直接言えること。例: 「目的変数が高い群では `price` の中央値が高い」「欠損率が目的変数別に大きく違う」。

**仮説**  
観察に対する説明や次に試す予測上の見立て。例: 「高価格帯は目的変数に正の寄与を持つかもしれない」「欠損そのものが業務フローや対象集団を表すかもしれない」。

**検証上の注意**  
その仮説を試すときに、分割方法、重複、時系列、グループ構造、サンプル選択でスコアが歪む可能性。Google の MLCC は、テストセットに訓練データと重複する例が入ると、実質的にテストデータで学習したことになると説明している[3]。

**リーク候補**  
予測時点では使えないターゲット関連情報が特徴量や前処理に入り込む疑い。scikit-learn は、テストデータに対して `fit` や `fit_transform` を行うこと、全データで正規化や特徴選択を学習することを典型的なリークとして扱う[4]。Kaufman らは、リークをデータマイニング目標に照らして本来使えないターゲット情報が混入する問題として整理している[5]。

## 主要論点

### 1. 目的変数に効きそうな特徴を「仮説」に落とす

EDA では、目的変数との単純な相関だけでなく、非線形、閾値、カテゴリごとの差、欠損パターン、特徴同士の相互作用を見る。NIST の EDA 解説は、グラフィカルな手法を中心に、データへの洞察、構造、外れ値、仮定確認、簡潔なモデルの発見を目的としている[1]。

記録の形は次のようにする。

| 観察 | 仮説 | 次に試す特徴 | 反証方法 |
|---|---|---|---|
| `age` と目的変数の関係が直線ではなく、30歳前後で段差がある | 年齢は線形ではなく区間効果を持つ | `age_bin`, spline, tree系モデル | fold ごとに同じ段差が出るか確認 |
| 欠損率が目的変数の高い群で大きい | 欠損は単なるノイズでなく、入力経路や業務状態を表す | `is_missing_x` | 欠損発生時点が予測時点より前か確認 |
| カテゴリ A だけで強い効果がある | カテゴリと数値特徴の相互作用が効く | group-wise 集計、interaction | rare category とリーク集計を確認 |

重要なのは、特徴量案を「効きそう」とだけ書かないこと。なぜ効きそうか、どの分割で再現すべきか、どの条件なら捨てるかまで書く。

### 2. 検証で注意すべき偏りを EDA で先に見つける

検証の偏りは、モデルを組む前の EDA で見つかることが多い。たとえば、期間、地域、ユーザー、施設、商品、ラベル付け担当者ごとに目的変数率や特徴分布が違うなら、ランダム分割だけでは本番性能を見誤る可能性がある。

記録すべき偏りは次の通り。

- **時系列偏り**: 古いデータと新しいデータで分布や目的変数率が違う。ランダム KFold ではなく time split が必要かもしれない。
- **グループ漏れ**: 同一ユーザー、同一患者、同一商品、同一セッションが train/test に分かれると、未知データへの汎化ではなく個体識別を測る危険がある。
- **サンプル選択偏り**: 訓練データが、本番で予測する母集団を代表していない。NIST SP 1270 は、AI のバイアスが技術プロセス全体に埋め込まれ、有害な影響を生みうると整理している[6]。
- **ラベル生成の偏り**: ラベルが人手判断、既存ルール、観測可能な一部ケースに依存する。

データセットの作成経緯を記録することも重要である。Datasheets for Datasets は、データセットの動機、構成、収集、前処理、用途、制約を文書化することで、作成者と利用者のコミュニケーションを改善する考え方を示している[7]。

### 3. リーク候補は「怪しい列リスト」ではなく発生経路で書く

リークは列名だけでは判断できない。発生経路で分類すると見落としにくい。

| リーク経路 | EDAでの兆候 | 記録例 |
|---|---|---|
| 時点リーク | 予測対象イベントの後にしか確定しない列が強く効く | `paid_date` は目的変数確定後に発生する可能性。予測時点で利用不可なら除外 |
| 集計リーク | 全期間・全データで作った集計特徴が強い | target encoding は fold 内で学習する。test を含めた集計は禁止 |
| 前処理リーク | 欠損補完、標準化、PCA、特徴選択を全データで実施 | scaler/imputer/selector は train fold だけで fit |
| 重複リーク | train/test 間に同一またはほぼ同一レコードがある | ID、テキスト、画像ハッシュ、時刻近傍で重複確認 |
| 代理変数リーク | ラベル作成ルールや後処理結果を間接的に含む列がある | `status`, `reviewed_flag` はラベル付け後の業務状態か確認 |

scikit-learn の実務的な助言に従うなら、分割を先に行い、各 fold の学習データだけで前処理や特徴選択を `fit` し、検証データには `transform` のみを適用する。Pipeline はこのミスを減らすための基本手段である[4]。

### 4. EDAメモの最小フォーマット

Kaggle notebook や Obsidian に残すなら、各図の下に次を短く書く。

```text
観察:
仮説:
目的変数への効き方:
検証で注意する偏り:
リーク候補:
次のアクション:
反証条件:
```

例:

```text
観察: `last_login_days` が小さいほど target=1 が多い。
仮説: 直近ログインは購買意欲の代理変数かもしれない。
目的変数への効き方: 単調減少または閾値効果を想定。
検証で注意する偏り: train/test の期間が混ざると季節性を拾う可能性。
リーク候補: target 確定後のログインが含まれていないか要確認。
次のアクション: 時系列 split で `last_login_days` と `is_recent_login` を比較。
反証条件: fold ごとに効果方向が不安定、または予測時点で利用不可なら捨てる。
```

## 信頼できるソースの読み方

このテーマでは、優先順位を次のように置く。

1. **統計・EDAの公的解説**: NIST/SEMATECH e-Handbook のように、EDA の目的を仮定確認、外れ値検出、構造発見まで含めて説明する資料を基準にする[1]。
2. **機械学習ワークフローの公式ドキュメント**: CRISP-DM、Google MLCC、scikit-learn など、分割、前処理、評価の落とし穴を明示する資料を重視する[2][3][4]。
3. **リークの研究論文**: Kaufman らのように、リークを定義し、検出と回避の考え方を扱う査読論文を、用語の軸にする[5]。
4. **バイアス・データ文書化の標準系資料**: NIST SP 1270 や Datasheets for Datasets を、サンプル選択・データ作成過程・利用制約を記録する根拠として使う[6][7]。
5. **日本語ソース**: 日本語での用語確認、実務者向け説明、国内ガイドラインの位置づけに使う。ただし、実装上の細部は一次資料や公式ドキュメントで再確認する。

## 日本語ソースで確認した点

IBM 日本語版の EDA 解説では、EDA はデータセットの主要特徴を要約し、多くの場合可視化を使い、パターン発見、異常特定、仮説検証、仮定確認を助けるものとして説明されている[9]。JMP の日本語解説でも、EDA は統計的仮説を検証するより、探索・調査・学習のための方法として説明されており、「EDAは検定の代わり」ではなく「次に検証する問いを作る工程」と捉えるのがよい[10]。

また、日本の AI 事業者ガイドラインは、AI の開発・提供・利用においてリスクを継続的に扱う文脈を提供している[8]。Kaggle の練習問題では法令・ガバナンスまで毎回必要とは限らないが、人物・採用・金融・医療・教育などのデータでは、EDA の段階から偏り、代表性、説明可能性、利用目的の妥当性をメモする習慣が必要になる。

## 限界と未解決問題

- EDA で見つけたパターンは、多重比較や偶然で発生しうる。図を多く見るほど、後付けの説明が混じる。
- Kaggle の公開 LB は検証セットではなく、最終評価分布の一部にすぎない。LB に合わせた EDA 仮説は過適合しやすい。
- リークかどうかは、データ生成過程と予測時点の定義がないと判断できない。列名だけで断定しない。
- バイアスの有無は、単に目的変数率の差を見るだけでは足りない。利用目的、影響を受ける集団、ラベル作成過程、欠測・観測されない母集団を含めて検討する必要がある[6]。
- データセットの説明が不足している競技では、完全な判断ができない。その場合は「未確認の仮説」として残し、モデル選択時に過信しない。

## 次に学ぶべき概念

- train/validation/test split
- GroupKFold と時系列分割
- target encoding の out-of-fold 実装
- data leakage / target leakage
- covariate shift と dataset shift
- missingness mechanism: MCAR / MAR / MNAR
- feature importance と permutation importance
- ablation study
- データセット文書化 Datasheets for Datasets
- モデルカードと評価レポート

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[EDAの基本手順]]
- [[テーブルデータの行と列を読む]]
- [[データ型を理解する]]
- [[分布を見る可視化]]
- [[外れ値の見つけ方]]

今後の作成候補:

- データ理解・EDAサブMOC
- EDAで仮説を立てるの実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「データ理解・EDA」にこのノートを配置済み。
- 保存先: `20_データ理解・EDA/EDAで仮説を立てる.md`
- 将来、同カテゴリのノートが増えた場合は データ理解・EDAサブMOC を作る。

## 参考文献

[1] N. Alan Heckert and James J. Filliben. "NIST/SEMATECH e-Handbook of Statistical Methods; Chapter 1: Exploratory Data Analysis." NIST, 2003. https://www.nist.gov/publications/nistsematech-e-handbook-statistical-methods-chapter-1-exploratory-data-analysis

[2] IBM. "CRISP-DM Help Overview." IBM SPSS Modeler Documentation. https://www.ibm.com/docs/en/spss-modeler/19.0.0?topic=dm-crisp-help-overview

[3] Google for Developers. "Datasets: Dividing the original dataset." Machine Learning Crash Course, 2025. https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets

[4] scikit-learn developers. "Common pitfalls and recommended practices: Data leakage." scikit-learn User Guide. https://scikit-learn.org/stable/common_pitfalls.html#data-leakage

[5] Shachar Kaufman, Saharon Rosset, Claudia Perlich, and Ori Stitelman. "Leakage in data mining: Formulation, detection, and avoidance." ACM Transactions on Knowledge Discovery from Data, 6(4), Article 15, 2012. https://doi.org/10.1145/2382577.2382579

[6] Reva Schwartz, Apostol Vassilev, Kristen K. Greene, Lori Perine, Andrew Burt, and Patrick Hall. "Towards a Standard for Identifying and Managing Bias in Artificial Intelligence." NIST Special Publication 1270, 2022. https://doi.org/10.6028/NIST.SP.1270

[7] Timnit Gebru, Jamie Morgenstern, Briana Vecchione, Jennifer Wortman Vaughan, Hanna Wallach, Hal Daume III, and Kate Crawford. "Datasheets for Datasets." Communications of the ACM, 64(12), 86-92, 2021. https://doi.org/10.1145/3458723

[8] 経済産業省. 「AI事業者ガイドライン」資料掲載ページ, 2026年4月1日最終更新. https://www.meti.go.jp/shingikai/mono_info_service/ai_shakai_jisso/20260331_report.html

[9] IBM. 「探索的データ分析（EDA）とは」. https://www.ibm.com/jp-ja/think/topics/exploratory-data-analysis

[10] JMP. 「探索的データ分析」. https://www.jmp.com/ja_jp/statistics-knowledge-portal/exploratory-data-analysis.html

## 更新ログ

- 2026-04-30: 初版作成。EDAを、特徴仮説・検証偏り・リーク候補の記録プロセスとして整理。
