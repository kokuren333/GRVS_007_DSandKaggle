---
title: "baselineの作り方"
description: "Kaggleや表形式データ分析で、最初に単純で再現性のあるモデルとCVを作り、改善差分を測るためのbaseline notebookを設計する。"
aliases:
  - "baselineの作り方"
  - "ベースラインの作り方"
tags:
  - vault/データサイエンスとkaggle
  - 種別/リサーチノート
  - 分野/Kaggle
  - 分野/機械学習評価
research_question: "最初に単純で再現性のあるモデルとCVを作り、改善差分を測るためのbaseline notebookをどう設計すればよいか。"
source_policy: "scikit-learn公式ドキュメント、CVとモデル選択バイアスの代表論文、Google DevelopersとSIGNATEの日本語資料を優先し、Kaggle実践上の判断は公式・一次資料で確認できる範囲に限定する。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# baselineの作り方

## このノートの問い

最初に単純で再現性のあるモデルとCVを作り、改善差分を測るためのbaseline notebookをどう設計すればよいか。ここでいうbaselineは「勝てるモデル」ではなく、「以後の特徴量、前処理、モデル、後処理の変更が本当に効いたかを測るための実験台」である。

## 先に要点

- baseline notebookの最初の成果物は、提出ファイルではなく「固定されたCV分割、評価指標、前処理、単純モデル、ログ形式」である。学習データで学習して同じデータで評価すると過学習を見抜けないため、held-out評価やCVを先に設計する必要がある[1]。
- 最初のモデルは、分類なら `DummyClassifier`、ロジスティック回帰、浅い木系モデル、回帰なら `DummyRegressor`、線形回帰、Ridge/LightGBMの弱い設定など、失敗時に原因を追える単純なものから始める。scikit-learnのDummy系は、入力特徴量を無視する単純baselineとして公式に用意されている[2][3]。
- CVは「平均スコアを出す装置」ではなく、private testに近い未見データをどう模擬するかの設計である。IIDに近いならKFold/StratifiedKFold、同一ユーザー・患者・商品などの重複単位があるならGroup系、時系列なら時間順の分割を検討する[1]。
- 前処理は必ずfold内でfitする。scikit-learnは、標準化・欠損補完・特徴選択などを全データでfitするとdata leakageになり、CVが楽観的になると説明している[4][5]。
- 改善差分を見るには、CV平均だけでなく、fold別スコア、標準偏差、OOF予測、public LB、変更内容、乱数seed、ライブラリバージョンを残す。モデル選択をCVスコアに過度に合わせると、評価基準そのものに過適合して選択バイアスが出る[6][7]。
- baselineは1回作って終わりではない。新しい特徴量やモデルを足す前に、必ず「同じfold、同じmetric、同じ前処理境界、同じログ形式」で比較できる状態を保つ。

## 背景

KaggleやSIGNATEのようなコンペでは、まず手元のtrainデータを使ってモデルを作り、testデータへの予測を提出する。SIGNATEの初心者向けチュートリアルでも、データ確認、前処理、データ分割、モデル学習・検証、提出ファイル作成という流れが示されている[10]。この流れ自体は自然だが、最初のnotebookでCVやログが曖昧なままだと、後から「特徴量を足したら良くなった」のか「たまたま分割に合った」のかを区別できない。

baseline notebookの役割は、精度の上限を出すことではない。最小限の処理で、次の4つを固定することにある。

1. 何を予測するか。
2. 何で評価するか。
3. どの未見データを模擬するか。
4. 変更差分をどう記録するか。

Google Developersの日本語教材も、モデル評価には学習に使ったものとは異なるサンプルセットを使う必要があり、テストセットを繰り返し使うとその特殊性に暗黙的に適合しうると説明している[9]。これはKaggleのpublic LBにもそのまま当てはまる。public LBを何度も見て特徴量やseedを選ぶと、最終的なprivate LBではなくpublic部分に合わせた開発になりやすい。

## 基本概念

**baseline**

baselineは、改善差分を測るための基準線である。分類で全て多数派クラスを予測する、回帰で平均値だけを予測する、単純なロジスティック回帰を使う、といった「弱いが再現できる」モデルがbaselineになる。重要なのは強さよりも、同じ条件で何度でも再実行できること、失敗時に原因を分解できること、次の実験との差分が小さく保たれていることである。

**CV**

cross validationは、trainデータを複数のfoldに分け、各foldを一度ずつ検証側にして性能を推定する手法である。scikit-learnは、同じデータで学習と評価を行うことを方法論上の誤りとし、k-fold CVでは各回で \(k-1\) 個のfoldで学習し、残りのfoldで評価し、その平均を報告すると説明している[1]。

**OOF予測**

OOF、out-of-fold予測は、各行が検証foldだったときの予測を集めたものである。train全体に対して「その行を学習に使っていないモデルの予測」を持てるため、CVスコア計算、エラー分析、stacking、閾値調整の土台になる。ただし、OOF予測の作り方自体がleakしていると全ての後工程が壊れる。

**差分評価**

差分評価では、モデルAとモデルBを同じfold、同じmetric、同じ前処理境界で比較する。CV平均が少し上がっても、foldごとの増減が不安定なら、改善ではなく分散かもしれない。Kohaviの古典的研究は、10-fold stratified CVが多くの分類設定で実用的な選択肢になりやすいことを示したが、それは分割設計を考えなくてよいという意味ではない[8]。

## 主要論点

### 1. baseline notebookは「提出まで通る最小パイプライン」にする

最初のnotebookには、少なくとも次を入れる。

| ブロック | 目的 | 最低限残すもの |
|---|---|---|
| config | 再現性の固定 | seed、fold数、metric、target、ID列、出力名 |
| load | 入出力の確認 | train/test shape、target分布、欠損率、重複数 |
| split | 評価系の固定 | fold列、splitter名、group/time列の有無 |
| preprocess | fold内処理 | 欠損補完、カテゴリ処理、標準化、特徴選択のfit境界 |
| model | 単純モデル | Dummy、線形モデル、浅い木、弱いGBDTなど |
| evaluate | 差分測定 | fold別score、平均、標準偏差、OOF score |
| infer | 提出の再現 | test予測、submission保存、予測分布 |
| log | 実験比較 | 実験名、変更点、CV、LB、メモ |

最初から複雑な特徴量生成や大量のハイパーパラメータ探索を入れると、失敗したときに分割、前処理、モデル、metricのどこが悪いのか分からなくなる。baselineは、以後の変更点を1つずつ足せる形にしておく。

### 2. 最初はDummy baselineを必ず見る

分類では `DummyClassifier(strategy="prior")` や `strategy="most_frequent"`、回帰では `DummyRegressor(strategy="mean")` や `median` を試す価値がある。DummyClassifierは入力特徴量を無視し、より複雑な分類器と比較するための単純baselineとして説明されている[2]。DummyRegressorも、平均・中央値・分位点などの単純規則で予測するbaselineとして用意されている[3]。

Dummy baselineが意外に強い場合、次を疑う。

- 評価指標が多数派予測に甘い。
- targetが極端に不均衡である。
- 回帰で平均・中央値から大きく外れる情報を特徴量が持っていない。
- CV分割が本番分布を十分に表していない。
- モデル改善より先にmetricや閾値、サンプル重みを確認すべきである。

### 3. CV分割はデータ生成過程から決める

baselineで最も重要なのはモデルよりfoldである。scikit-learnのCVドキュメントは、IID仮定が実務では必ずしも成り立たず、時系列やgroup構造があるならそれに合ったCVを使うべきだと説明している[1]。

| データの状況 | 最初の候補 | 注意点 |
|---|---|---|
| 行がほぼ独立した分類 | StratifiedKFold | class比率をfoldごとに確認する |
| 行がほぼ独立した回帰 | KFold / RepeatedKFold | target分布が偏るならbinning stratifyも検討 |
| 同一ユーザー・患者・商品が複数行 | GroupKFold / StratifiedGroupKFold | groupがtrain/validをまたがないことを確認 |
| 時系列予測 | TimeSeriesSplit / 期間holdout | 未来情報、rolling特徴量、lag特徴量の境界を確認 |
| public/privateが分布違い | 複数CV案 + adversarial validation候補 | 1つのCVだけを信じすぎない |

Kaggleでは、最初のbaselineでfold列を作り、以後の全実験で同じfold列を使うのが実務上強い。fold列を毎回作り直すと、改善差分と分割差分が混ざる。乱数を使う場合は、splitterの `random_state` を固定して、同じ分割で比較できるようにする[5]。

### 4. 前処理はPipeline化してleakを防ぐ

標準化、欠損補完、カテゴリエンコーディング、特徴選択、PCA、ターゲットエンコーディングなどを全trainでfitしてからCVすると、valid foldの情報がtrain側に漏れる。scikit-learnのcommon pitfallsは、予測時には使えない情報をモデル構築に使うことをdata leakageと呼び、CVなどの性能推定を過度に楽観的にすると説明している[5]。

scikit-learnのPipelineは、変換器と推定器を連結し、CV中に同じサンプルで変換器と予測器を学習させることで、test側の統計量が学習済みモデルへ漏れるのを避けやすくする[4]。baseline notebookでは、最初からPipeline/ColumnTransformerを使うか、少なくともfold loop内に `fit` と `transform` の境界を明示する。

最小骨格は次のように考える。

```python
SEED = 42
N_SPLITS = 5
TARGET = "target"
ID_COL = "id"
METRIC = "roc_auc"

cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

for fold, (tr_idx, va_idx) in enumerate(cv.split(train, train[TARGET])):
    X_tr, y_tr = train.iloc[tr_idx][features], train.iloc[tr_idx][TARGET]
    X_va, y_va = train.iloc[va_idx][features], train.iloc[va_idx][TARGET]

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        LogisticRegression(max_iter=1000, random_state=SEED),
    )
    model.fit(X_tr, y_tr)
    oof[va_idx] = model.predict_proba(X_va)[:, 1]
```

この骨格では、imputerが各foldのtrain側だけでfitされる。カテゴリ変数があるならColumnTransformerを使い、数値列とカテゴリ列の処理を分ける。LightGBMやXGBoostを使う場合でも、欠損処理、target encoding、特徴選択のfit境界は同じように守る。

### 5. 改善差分は「平均 + ばらつき + 失敗fold」で見る

CV平均だけを見ていると、1つのfoldだけで大きく上がった変更を改善と誤認しやすい。baselineからの差分は次のように記録する。

| 実験 | 変更点 | CV mean | CV std | fold scores | public LB | 判断 |
|---|---|---:|---:|---|---:|---|
| exp001 | baseline logistic | 0.721 | 0.018 | 0.70/0.74/... | 0.715 | 基準 |
| exp002 | `age_bin`追加 | 0.728 | 0.030 | fold3のみ上昇 | 0.713 | 保留 |
| exp003 | 欠損flag追加 | 0.735 | 0.014 | 全fold微増 | 0.730 | 採用候補 |

Cawley and Talbotは、有限サンプル上のモデル選択基準を最適化すると、その基準自体に過適合し、評価上の差と同程度の劣化を招くことがあると論じている[6]。Varma and Simonも、CVでパラメータを最適化した分類器のCV誤差を、そのまま真の誤差推定として使うとバイアスが生じ、nested CVがそのバイアスを大きく減らすことを示した[7]。

Kaggle実務では完全なnested CVを毎回使うとは限らないが、少なくとも「CVに合わせて選んだ結果を、無条件に最終性能と読まない」姿勢が必要である。改善が小さい場合は、別seed、別fold、期間holdout、public LB、エラー分析で裏を取る。

### 6. baseline notebookに入れるべき診断

baselineで最低限見る診断は次の通り。

- train/testの行数、列数、ID重複。
- target分布、欠損率、カテゴリ数。
- foldごとのtarget分布、group分布、時系列範囲。
- Dummy baselineとの比較。
- OOF予測分布とtest予測分布。
- fold別エラーの大きい行。
- CVとpublic LBの方向性。
- submissionの行数、ID順、値域、欠損。

SIGNATEのチュートリアルでは、データ分割後に `X_train, y_train` を学習用、`X_valid, y_valid` を評価用として説明し、評価指標AUCを用いて検証データでスコアを計算している[10]。baseline notebookでは、この流れを1回のholdoutで終わらせず、fold化・ログ化・再実行可能化する。

## 信頼できるソースの読み方

このテーマでは、実装の細部はscikit-learn公式ドキュメントを優先して読む。CV、Pipeline、Dummy estimator、data leakage、random_stateの挙動はバージョン差やAPI仕様に依存するため、ブログより公式docsの現在版を参照するのが安全である[1][2][3][4][5]。

理論的な注意点は、代表論文で補う。KohaviはCVとbootstrapの古典的比較として、分類のモデル選択における10-fold stratified CVの実用性を考える基礎資料になる[8]。Cawley and Talbot、Varma and Simonは、CVを使ったモデル選択と性能推定を混ぜる危険を理解するための根拠になる[6][7]。

日本語資料は、入門者向けの語彙確認やコンペの実装フロー確認に使う。Google Developers日本語版はtrain/validation/testの役割と、検証・テストセットを繰り返し使うリスクを説明している[9]。SIGNATEのチュートリアルは、日本語のコンペ文脈で、データ分割、学習、検証、提出までの基本フローを確認する用途に向いている[10]。

## 日本語ソースで確認した点

Google Developers日本語版では、モデル評価にトレーニングとは異なるサンプルセットを使う必要があること、テストセットの結果を見てハイパーパラメータや特徴セットを更新し続けると、テストセットの特殊性に暗黙的に適合しうることを確認した[9]。これは、Kaggleでpublic LBをvalidation代わりに使いすぎる危険と同型である。

SIGNATE Cup 2024の日本語チュートリアルでは、データ確認、前処理、データ分割、モデル学習・検証、提出ファイル作成という一連のnotebook構成を確認した[10]。また、`random_state` を指定してランダムフォレストの結果を固定する説明、AUCを検証データで計算する説明も確認した[10]。ただし、同チュートリアルは初心者向けの一例であり、group CV、時系列CV、leak対策、モデル選択バイアスまでは扱わないため、本ノートでは公式docsと論文で補った。

## 限界と未解決問題

- baselineに最適なfold数は、データ量、metric、学習コスト、group数、時系列範囲によって変わる。5-foldや10-foldを機械的に選ぶのではなく、foldごとの分布と計算コストを見て決める。
- public/private splitの実際の作り方は、コンペごとに公開されないことが多い。CVはprivateの完全な再現ではなく、仮説に基づく近似である。
- target encoding、pseudo labeling、外部データ、重複除去、時系列lag特徴量は、baseline段階では入れすぎない方がよい。入れる場合はleak検査を独立した実験として扱う。
- CV改善が小さい場合、その差が実用的に意味のある改善か、乱数やfold分散かを判断する追加検証が必要になる。
- notebookだけで実験管理すると、変更差分が崩れやすい。実験数が増えたら、設定ファイル、スクリプト化、MLflow/W&B/CSVログなどへの移行を検討する。

## 次に学ぶべき概念

- [[cross validationの基礎]]
- [[CV設計とprivate LB再現]]
- [[train validation testの役割]]
- [[評価指標の選び方]]
- [[過学習の見つけ方]]
- [[欠損値処理の実践]]
- [[EDAの基本手順]]
- [[分類問題の基礎]]
- [[回帰問題の基礎]]
- out-of-fold prediction
- nested cross validation
- data leakage / target leakage
- GroupKFold / StratifiedGroupKFold
- TimeSeriesSplit / purged CV
- adversarial validation
- 実験ログ管理
- seed averaging

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[CatBoostの基礎]]
- [[GBDTモデル比較]]
- [[LightGBMの基礎]]
- [[Optunaでの探索設計]]
- [[XGBoostの基礎]]

今後の作成候補:

- モデル・チューニングサブMOC
- baselineの作り方の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「モデル・チューニング」にこのノートを配置済み。
- 保存先: `50_モデル・チューニング/baselineの作り方.md`
- 将来、同カテゴリのノートが増えた場合は モデル・チューニングサブMOC を作る。

## 参考文献

[1] scikit-learn developers. "Cross-validation: evaluating estimator performance." scikit-learn User Guide. https://scikit-learn.org/stable/modules/cross_validation.html

[2] scikit-learn developers. "DummyClassifier." scikit-learn API Reference. https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html

[3] scikit-learn developers. "DummyRegressor." scikit-learn API Reference. https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html

[4] scikit-learn developers. "Pipelines and composite estimators." scikit-learn User Guide. https://scikit-learn.org/stable/modules/compose.html

[5] scikit-learn developers. "Common pitfalls and recommended practices." scikit-learn User Guide. https://scikit-learn.org/stable/common_pitfalls.html

[6] Cawley, G. C., & Talbot, N. L. C. (2010). "On Over-Fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation." *Journal of Machine Learning Research*, 11, 2079-2107. https://www.jmlr.org/papers/v11/cawley10a.html

[7] Varma, S., & Simon, R. (2006). "Bias in error estimation when using cross-validation for model selection." *BMC Bioinformatics*, 7, 91. https://doi.org/10.1186/1471-2105-7-91

[8] Kohavi, R. (1995). "A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection." *Proceedings of the 14th International Joint Conference on Artificial Intelligence*, 1137-1143. https://doi.org/10.5555/1643031.1643047

[9] Google Developers. "データセット: 元のデータセットの分割." Machine Learning Crash Course. https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets?hl=ja

[10] SIGNATE. "SIGNATE Cup 2024 旅行パッケージの成約率予測 チュートリアル." https://signate.jp/competitions/1523/tutorials

## 更新ログ

- 2026-04-30: 初稿作成。baseline notebookの目的、Dummy baseline、CV分割、Pipelineによるleak対策、改善差分ログ、関連ノートとMOC更新候補を整理。
