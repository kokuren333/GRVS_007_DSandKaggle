---
title: "Optunaでの探索設計"
description: "Optunaで探索空間、目的関数、pruner、seed、CV folds、ログ管理を設計し、再現性のあるハイパーパラメータチューニングを行うための実践ノート。"
aliases:
  - "Optunaでの探索設計"
  - "Optuna探索設計"
tags:
  - vault/データサイエンスとkaggle
  - 種別/リサーチノート
  - 分野/Kaggle
  - 分野/機械学習
  - 技術/Optuna
research_question: "探索空間、目的関数、pruner、seed、CV folds、ログ管理をどう設計すれば、Optunaで再現性のあるチューニングができるか。"
source_policy: "Optuna本体はKDD論文と公式ドキュメントを最優先し、探索アルゴリズムはTPEとHyperbandの原典で補う。CVと乱数はscikit-learn公式ドキュメントを確認し、日本語情報はOptuna公式日本語ドキュメントを中心に扱う。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# Optunaでの探索設計

## このノートの問い

Optunaでハイパーパラメータ探索を行うとき、探索空間、目的関数、pruner、seed、CV folds、ログ管理をどう設計すれば、あとから同じ条件を検証できるか。特にKaggleのように、ローカルCV、public LB、private LBのずれを見ながら改善する場面を想定し、単に `study.optimize()` を回すのではなく、再現可能な実験としてチューニングを組み立てる。

## 先に要点

- Optunaの強みは、Pythonの条件分岐やループを使って探索空間を動的に定義できる define-by-run API、効率的なサンプリング、pruning、軽量から分散まで使える設計にある[1]。
- 探索空間は「広ければよい」ではなく、モデルの制約、データ量、CVの信頼性、計算予算に合わせて、連続値、対数スケール、整数、カテゴリ、条件付きパラメータを明示的に分ける[2]。
- 目的関数は、1 trialの中で同じCV folds、同じ前処理、同じ評価指標、同じseed規則を使い、返す値が「コンペや実運用で最適化したい量」と一致している必要がある[5][7]。
- prunerは計算削減の道具だが、途中値が最終スコアを十分に代表しないタスクでは有害になりうる。`trial.report()` と `trial.should_prune()` に渡す step と中間指標の意味を固定してから使う[4]。
- 再現性はOptunaのsampler seedだけでは足りない。CV splitter、モデル、NumPy/Python、GPU、特徴量生成、並列実行、study名、storage、コード版をまとめて固定・記録する[5][9]。
- ログ管理では、best paramsだけでなく、探索空間の定義、fold indices、trialごとのparams/value/state/duration、user attrs、失敗理由、Optunaと主要ライブラリのバージョンを残す[6]。
- Kaggleでは、Optunaの最適化対象をpublic LBに寄せすぎると過適合しやすい。まず [[CV設計とprivate LB再現]] と [[cross validationの基礎]] を固め、その上に探索を載せる。

## 背景

Kaggleやテーブルデータ分析では、LightGBM、XGBoost、CatBoostなどのモデルに対して、手作業で少数のパラメータを動かすだけでも性能が変わる。Optunaはこの作業を自動化できるが、探索条件が曖昧なまま回すと、「たまたま良いfold」「たまたま良いseed」「public LBへの過適合」「途中で変えた探索空間」が混ざり、なぜ良くなったのかを後で説明できなくなる。

Optunaの論文は、次世代のハイパーパラメータ最適化フレームワークの条件として、動的な探索空間、探索とpruningの効率、さまざまな実行環境に対応するアーキテクチャを挙げている[1]。つまりOptunaは、実験設計を肩代わりする道具ではなく、設計した実験を効率よく実行する道具として読むべきである。

## 基本概念

**Study / Trial**

Optunaでは、1つの最適化タスクが `Study`、その中の1回の評価が `Trial` である。`Study` はtrial履歴、best trial、user attributes、`trials_dataframe()` などを通じて、実験履歴を参照・保存する中心になる[6]。

**探索空間**

探索空間は、`trial.suggest_float()`、`trial.suggest_int()`、`trial.suggest_categorical()` などで定義する。`log=True` は学習率、正則化係数、木モデルの一部パラメータのように桁で効く量に使い、`step` は離散化したい量に使う。Optunaは条件分岐を含む探索空間をPythonコードとして書けるため、たとえば `booster == "gbtree"` のときだけ木の深さを探索する、といった設計ができる[2]。

**目的関数**

目的関数は、Optunaが最大化・最小化する値を返す関数である。Kaggleでは、1つのtrialで全foldを学習し、OOFスコアの平均または全OOF予測から計算したコンペ指標を返す形が扱いやすい。評価指標の選択そのものは [[評価指標の選び方]] と合わせて決める。

**Sampler**

samplerは次に試すパラメータを決める仕組みである。OptunaにはRandom、TPE、CMA-ES、QMC、NSGA-II/IIIなどがあり、パラメータ型や目的数によって対応が異なる[3]。TPEは良い試行と悪い試行の密度を分けて、期待改善が大きい候補を選ぶ代表的なベイズ最適化系手法である[8]。

**Pruner**

prunerは見込みの薄いtrialを途中で止める仕組みである。Optunaのprunerは、`Trial.report()` で報告された中間値をもとに `should_prune()` が判定する。MedianPruner、PercentilePruner、SuccessiveHalvingPruner、HyperbandPrunerなどが用意されている[4]。Hyperband系の発想は、ランダムに選んだ構成へ訓練epochやデータ量などの資源を段階的に配分し、有望な構成に多くの資源を渡すことにある[10]。

## 主要論点

### 1. 探索空間は「モデルの意味」と「計算予算」から決める

探索空間は、モデルが壊れない範囲、過学習しにくい範囲、計算時間内に十分なtrial数を試せる範囲に絞る。たとえば [[LightGBMの基礎]] の `num_leaves`、`max_depth`、`min_child_samples`、`learning_rate`、`n_estimators` は独立ではなく、木の複雑さと学習回数の組み合わせとして効く。`learning_rate` を極端に小さくするなら `n_estimators` やearly stoppingの上限も増やす必要がある。

よく使う分け方は次の通り。

| 種類 | Optunaでの指定 | 例 | 注意点 |
|---|---|---|---|
| 連続値 | `suggest_float` | `subsample`, `colsample_bytree` | 0から1の割合は線形でよいことが多い |
| 桁で効く値 | `suggest_float(..., log=True)` | `learning_rate`, `lambda_l1`, `lambda_l2` | 0を含められないので下限を決める |
| 整数 | `suggest_int` | `max_depth`, `min_child_samples` | 大きすぎる範囲はtrialを浪費する |
| カテゴリ | `suggest_categorical` | `booster`, `grow_policy` | カテゴリごとに有効な下位パラメータが変わる |
| 条件付き | Pythonの `if` | `booster == "dart"` のときだけDART設定 | trial数が少ないと枝ごとの観測が薄くなる |

最初から巨大な探索空間にしない。まず [[baselineの作り方]] で安定した基準モデルを作り、手動で妥当な範囲を確認し、その後にOptunaで「迷っている範囲」を探索する方が、試行の解釈が残りやすい。

### 2. 目的関数はCV設計を内包する

Kaggle向けの目的関数は、次の情報を固定してから書く。

| 固定するもの | 理由 |
|---|---|
| fold indices | trialごとにfoldが変わると、params差とsplit差が混ざる |
| 前処理のfit範囲 | validation情報がtrain側へ漏れるとCVが壊れる |
| 評価指標 | Optunaが最適化する値と提出判断の指標を一致させる |
| seed規則 | trial、fold、モデル内部乱数を後から再現する |
| early stopping規則 | fold間の比較条件をそろえる |

目的関数の典型形は、1 trial内で全foldを回し、OOF予測を作って、最後に1つのスコアを返す形である。foldごとのスコア平均を返す方法もあるが、AUC、F1、AUPRCのように全OOF予測から計算した方が提出時の評価に近い指標もある。ここは [[AUROCの読み方]]、[[AUPRCの読み方]]、[[F1-scoreの読み方]] と合わせて決める。

```python
def objective(trial):
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 16, 256, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 200),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "random_state": 42,
    }

    oof = np.zeros(len(y))
    fold_scores = []

    for fold, (tr_idx, va_idx) in enumerate(folds):
        model = make_model(params)
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        pred = model.predict_proba(X.iloc[va_idx])[:, 1]
        oof[va_idx] = pred

        score = roc_auc_score(y.iloc[va_idx], pred)
        fold_scores.append(score)
        trial.report(float(np.mean(fold_scores)), step=fold)

        if trial.should_prune():
            raise optuna.TrialPruned()

    trial.set_user_attr("fold_scores", fold_scores)
    return roc_auc_score(y, oof)
```

この例で重要なのは、`folds` を目的関数の外で一度だけ作ること、前処理をfold内でfitすること、fold別スコアを `user_attrs` に残すこと、pruningに使う中間値の意味を「foldが進むごとの暫定平均」と固定することである[4][6]。

### 3. prunerは中間値が信用できるときだけ使う

prunerは速いが、常に良いわけではない。たとえば5-fold CVでfold 1だけ難しい場合、fold 1の途中値でtrialを切ると、本当は残りfoldで安定する設定を捨てるかもしれない。epochが進むほど単調に改善しやすいニューラルネットや、boostingのiterationごとのvalidation metricには使いやすい。一方、foldごとのばらつきが大きいコンペでは、`n_startup_trials`、`n_warmup_steps`、`n_min_trials` を大きめにし、初期trialを十分に完走させる方が安全である[4]。

Kaggleの木モデルでは、まず `NopPruner` またはprunerなしで探索空間の挙動を確認し、その後にMedianPrunerやSuccessiveHalving/Hyperband系を試す。prunerを使ったstudyと使わないstudyは、同じ探索結果として混ぜず、study名を分ける。

### 4. seedは「sampler seed」だけでなく、実験全体の契約にする

Optuna公式FAQは、samplerに固定seedを渡せばOptunaの提案パラメータを決定的にできる一方、分散・並列最適化には本質的な非決定性があり、目的関数自体が非決定的なら最適化結果は再現できないと説明している[5]。日本語公式FAQでも同じ注意が確認できる[11]。

最低限、次を記録する。

| 対象 | 設計例 |
|---|---|
| Optuna sampler | `TPESampler(seed=42)` |
| CV splitter | `StratifiedKFold(..., shuffle=True, random_state=42)` |
| モデル | `random_state=42`、`seed=42`、`deterministic`系オプション |
| NumPy/Python | `np.random.seed(42)`、必要なら `random.seed(42)` |
| 並列性 | 再現重視なら `n_jobs=1` で探索、速度重視なら非決定性をログに残す |
| study | `study_name`、storage URL、Optuna version |
| folds | fold indicesをCSV/Parquet/JSONで保存 |

scikit-learnの乱数制御では、CV splitterに整数の `random_state` を渡すと同じsplitを再現しやすい一方、`None` や共有されたRandomStateは呼び出し順に影響される。比較可能なfoldを作るには、splitter側のrandom_stateを明示するのが実務上安全である[9]。

### 5. ログ管理はbest paramsだけでは足りない

Optunaの `Study` は `trials_dataframe()`、`user_attrs`、`set_user_attr()` で実験情報を残せる[6]。ただし、モデル本体やOOF予測、fold indices、特徴量リスト、実行コードのコミットIDは自動では残らない。Optuna公式FAQも、目的関数内で学習したモデルのような中間オブジェクトは通常のstorageには保存されないため、ArtifactStoreなどで別途保存する必要があると説明している[5]。

おすすめのログ構成は次の通り。

```text
experiments/
  optuna_lgbm_20260430_001/
    config.yaml
    folds.parquet
    study.db
    trials.csv
    best_params.json
    oof_best.parquet
    feature_list.txt
    versions.txt
    notes.md
```

`config.yaml` には探索空間、metric、direction、sampler、pruner、seed、CV方式、データパス、除外特徴量、目的変数、コンペ提出ルールを入れる。`trials.csv` には `study.trials_dataframe()` を出力する。foldごとのスコアやOOFパスは `trial.set_user_attr()` で残す。これにより、あとから「best trialが本当に安定していたか」「特定foldだけに勝っていないか」「探索空間を途中で変えていないか」を確認できる。

### 6. 探索結果は「最良値」ではなく「採用候補」として読む

ハイパーパラメータ探索は、CV上のノイズを利用してしまうことがある。特にtrial数が多いほど、偶然良いsplitに合ったparamsが上位に来る。したがって、採用時はbest trialだけでなく、上位N trialのパラメータ分布、fold別スコア、seed違い、public LBとの相関を見る。

実務上の採用手順は次のようにする。

1. Optunaで候補を出す。
2. 上位5から20 trialを抽出する。
3. 同じfoldで再学習してスコアを再確認する。
4. 必要なら別seedまたは別fold splitで再評価する。
5. public LBだけで採用せず、[[CV設計とprivate LB再現]] の仮説と矛盾しないか確認する。
6. 最終提出では、単一best trialだけでなく、安定した近傍paramsやseed平均も検討する。

## 信頼できるソースの読み方

このテーマでは、一次情報の優先順位を次のように置く。

1. Optunaの設計思想と機能: KDD論文とOptuna公式ドキュメントを優先する[1][2][3][4][5][6]。
2. 探索アルゴリズム: TPEはBergstraらの原典、HyperbandはJMLR論文を確認する[8][10]。
3. CVと乱数: scikit-learn公式ドキュメントを、実装上の引数と注意点の根拠にする[7][9]。
4. 日本語での確認: Optuna公式日本語ドキュメントを使い、翻訳で確認できる範囲と英語stable版との差を意識する[11]。

個人ブログやKaggle notebookは、実装パターンやコンペ固有の知見を得るには有用だが、Optuna APIの仕様、seedの再現性、prunerの意味を判断する根拠としては公式ドキュメントを優先する。

## 日本語ソースで確認した点

Optuna公式日本語ドキュメントでは、再現性のある最適化結果を得るにはsamplerの `seed` を固定すること、分散・並列モードでは非決定性が残ること、目的関数側が非決定的なら結果を再現できないことが説明されている[11]。また、日本語版のprunerリファレンスでも、`Trial.report()` で報告された中間値にもとづいて剪定判定が行われる点、prunerが現時点で単一目的最適化向けである点を確認できる[11]。

ただし、日本語版はdev版として表示されるページもあるため、実装時のAPI細部は英語stable版の公式ドキュメントで最終確認するのが安全である。

## 限界と未解決問題

- Optunaでseedを固定しても、GPU演算、ライブラリ内部の並列化、分散実行、データ読み込み順、外部特徴量生成が非決定的なら完全再現は難しい。
- prunerは計算資源を節約する一方、途中指標が最終指標を代表しないタスクでは探索を歪める。
- 探索空間を途中で広げたり狭めたりしたstudyは、同じ条件のtrial集合として解釈しにくい。変更する場合はstudyを分けるか、変更履歴を明示する。
- CVがprivate LBを再現していない場合、Optunaはその誤ったCVに最適化するだけである。探索の前にCV設計を疑う必要がある。
- best paramsはデータ、特徴量、fold、metric、ライブラリversionに依存する。別コンペや別データへそのまま移植できるとは限らない。

## 次に学ぶべき概念

- TPESampler
- MedianPruner
- HyperbandPruner
- Successive Halving
- define-by-run API
- conditional search space
- nested cross validation
- out-of-fold prediction
- seed averaging
- experiment tracking
- Optuna storage / RDBStorage
- ArtifactStore
- public LB overfitting
- multi-objective optimization

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[CatBoostの基礎]]
- [[GBDTモデル比較]]
- [[LightGBMの基礎]]
- [[XGBoostの基礎]]
- [[baselineの作り方]]

今後の作成候補:

- モデル・チューニングサブMOC
- Optunaでの探索設計の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「モデル・チューニング」にこのノートを配置済み。
- 保存先: `50_モデル・チューニング/Optunaでの探索設計.md`
- 将来、同カテゴリのノートが増えた場合は モデル・チューニングサブMOC を作る。

## 参考文献

[1] Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). "Optuna: A Next-generation Hyperparameter Optimization Framework." KDD 2019. DOI: https://doi.org/10.1145/3292500.3330701

[2] Optuna contributors. "Pythonic Search Space." Optuna official documentation. https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/002_configurations.html

[3] Optuna contributors. "optuna.samplers." Optuna official documentation. https://optuna.readthedocs.io/en/stable/reference/samplers/index.html

[4] Optuna contributors. "optuna.pruners" and "optuna.TrialPruned." Optuna official documentation. https://optuna.readthedocs.io/en/stable/reference/pruners.html / https://optuna.readthedocs.io/en/stable/reference/generated/optuna.TrialPruned.html

[5] Optuna contributors. "FAQ." Optuna official documentation. https://optuna.readthedocs.io/en/stable/faq.html

[6] Optuna contributors. "optuna.study.Study." Optuna official documentation. https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html

[7] scikit-learn developers. "Cross-validation: evaluating estimator performance." scikit-learn User Guide. https://scikit-learn.org/stable/modules/cross_validation.html

[8] Bergstra, J., Bardenet, R., Bengio, Y., & Kegl, B. (2011). "Algorithms for Hyper-Parameter Optimization." NeurIPS Proceedings. https://proceedings.neurips.cc/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html

[9] scikit-learn developers. "Common pitfalls and recommended practices: Controlling randomness." scikit-learn User Guide. https://scikit-learn.org/stable/common_pitfalls.html#controlling-randomness

[10] Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., & Talwalkar, A. (2018). "Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization." Journal of Machine Learning Research, 18(185), 1-52. https://www.jmlr.org/papers/v18/16-558.html

[11] Optuna contributors. "よくある質問" and "optuna.pruners." Optuna公式日本語ドキュメント. https://docs-ja.optuna.org/faq.html / https://docs-ja.optuna.org/reference/pruners.html

## 更新ログ

- 2026-04-30: 初版作成。Optuna公式ドキュメント、KDD論文、TPE/Hyperband原典、scikit-learn公式ドキュメント、Optuna公式日本語ドキュメントを確認し、探索空間、目的関数、pruner、seed、CV folds、ログ管理、関連ノート、MOC更新候補を整理した。
