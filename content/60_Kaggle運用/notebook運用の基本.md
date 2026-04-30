---
title: "notebook運用の基本"
description: "Kaggle notebookで再現性、versioning、commit、GPU設定、出力ファイル管理を行うための実務上の基本を整理する。"
aliases:
  - "Kaggle notebook運用"
  - "Kaggle Notebookの再現性"
tags:
  - vault/データサイエンスとkaggle
  - 種類/リサーチノート
  - 分野/Kaggle
  - 分野/再現性
research_question: "Kaggle notebookで再現性、versioning、commit、GPU設定、出力ファイル管理をどう運用すればよいか。"
source_policy: "Kaggleの操作仕様はKaggle公式ドキュメントと公式CLI/API資料を優先し、再現性とGPU決定性は査読論文およびPyTorch・TensorFlow・NVIDIA・scikit-learn公式資料で補強した。日本語ではGoogle Cloud公式日本語ブログと日本語実践記事を確認した。"
created: "2026-04-30"
updated: "2026-04-30"
status: publish
---

# notebook運用の基本

## このノートの問い

Kaggle notebookで、再現性、versioning、commit、GPU設定、出力ファイル管理をどのように扱えばよいか。特に、Kaggle上で実験を進めるときに「あとで同じ結果を説明できる」「提出ファイルや学習済みモデルを失わない」「GPUを使ったかどうかを確認できる」状態を作るための基本手順を整理する。

## 先に要点

- Kaggle notebookでは、作業中の一時的な実行と、保存されたversion、commit済みの実行結果を分けて考える。Kaggle CLIの `kaggle kernels push` はコードとメタデータをアップロードしてkernelを実行し、`kaggle kernels status` や `kaggle kernels output` で実行状態と出力を扱える[1]。
- 再現性は「同じnotebookをもう一度上から実行できること」と「乱数・ライブラリ・入力データ・GPU種別・出力ファイルを記録していること」の組み合わせで考える。Jupyter notebook研究でも、実行順の乱れ、未実行セル、依存関係の不足が再現性を下げる要因として報告されている[2]。
- commit前に、乱数seed、入力データのversion、使用ライブラリ、CV分割、GPU有無、出力ファイル一覧をnotebook末尾に表示しておくと、後から検証しやすい。
- GPUを選んでも、PyTorchやTensorFlow側でモデル・テンソル・データパイプラインをGPUに載せなければ計算は速くならない。さらにGPU計算は完全なbit単位再現を保証しない場合があり、PyTorch、TensorFlow、cuDNNはいずれも決定性と性能のトレードオフを明示している[3][4][5]。
- 出力ファイルは、提出用 `submission.csv`、OOF予測、test予測、モデル重み、学習ログ、設定JSONを `/kaggle/working` に明示的に保存する。Kaggle CLIではkernel出力の一覧取得とダウンロードができる[1]。

## 背景

Kaggle notebookは、ブラウザ上で動くホスト型のJupyter系実行環境である。Google Cloud日本語ブログも、Kaggle Kernelsを「無料で使えるKaggleのホステッドJupyterノートブック環境」と説明し、Python/R notebook、データ分析、機械学習、GPU利用の文脈で紹介している[6]。ただし、Kaggleの画面上で動かしたセルの状態は、そのまま実験記録になるわけではない。作業中に何度もセルを実行し、途中の変数が残った状態でスコアを見ていると、後から「最初から実行して同じ提出ファイルができるか」が分からなくなる。

そのため、Kaggle notebook運用では、コードを書く技術だけでなく、実験の境界を切る技術が重要になる。どのversionのnotebookで、どの入力datasetを使い、どのacceleratorで、どのseedと分割で、どの出力を作ったのかを残すことが、後の改善・共有・振り返りの土台になる。

## 基本概念

**version**

Kaggle上で保存されたnotebookの版。ブラウザUIではSave Version系の操作で管理され、API/CLIではkernelのpull/pushやmetadataによってローカルとの同期対象になる[1][7]。実務上は「実験のチェックポイント」と考える。

**commit**

notebookを新しいkernel実行として上から走らせ、結果を保存する操作として扱う。単なる作業中セル実行ではなく、最初から通るか、出力ファイルが揃うかを確認するための本番実行に近い。CLIの `kernels push` も、コードとmetadataをKaggleへ送り、実行を開始する操作として説明されている[1]。

**再現性**

ここでは、完全なbit一致ではなく「同じ入力、同じコード、同じ設定で、同等のCV・提出ファイル・出力物を再作成できること」と定義する。深層学習では、同じseedでもライブラリversion、CPU/GPU差、GPUアーキテクチャ差で完全一致しない場合がある[3][5]。

**出力ファイル**

Kaggle notebook実行後に回収したい成果物。典型例は `submission.csv`、`oof.npy`、`test_pred.npy`、`model.pkl`、`model.pt`、`config.json`、`metrics.json`、学習曲線画像、ログである。Kaggle CLIはkernelが生成したファイルの一覧取得とダウンロードを提供している[1]。

## 主要論点

### 1. commit前チェックリストをnotebook末尾に置く

Kaggle notebookは、探索中にセル順序が崩れやすい。Jupyter notebookの大規模調査では、未実行コード、順不同セル、依存関係、実行順の問題が再現性を妨げる典型例として扱われている[2]。したがって、commit前には次をnotebook末尾で必ず確認する。

```python
import os, json, random, platform
import numpy as np

print("python:", platform.python_version())
print("platform:", platform.platform())
print("cwd:", os.getcwd())
print("input:", os.listdir("/kaggle/input") if os.path.exists("/kaggle/input") else [])
print("working:", os.listdir("/kaggle/working") if os.path.exists("/kaggle/working") else [])
```

深層学習では、PyTorchなら `torch.__version__`, `torch.cuda.is_available()`, `torch.cuda.get_device_name(0)`、TensorFlowなら `tf.__version__`, `tf.config.list_physical_devices("GPU")` も表示する。commitの目的は「その時点で動いた気がするnotebook」ではなく、「上から実行して成果物が再生成されたversion」を作ることにある。

### 2. seed固定は必要だが、万能ではない

scikit-learnでは、多くのestimatorやsplitterが `random_state` を持ち、再実行時に一定結果を得るには `random_state=None` を避ける必要があると説明されている[8]。Kaggleの表形式コンペでは、`train_test_split`、`KFold`、`StratifiedKFold`、モデル本体、特徴量選択、samplingのseedを揃える。

一方、GPU深層学習ではseed固定だけで十分ではない。PyTorch公式は、release、commit、platform、CPU/GPU間で完全な再現は保証されず、決定的algorithmを使う設定は性能低下を伴うことがあると説明している[3]。TensorFlow公式も、`tf.keras.utils.set_random_seed()` と `tf.config.experimental.enable_op_determinism()` を組み合わせる方法を示す一方、同じsoftware environmentが重要だと述べている[4]。NVIDIA cuDNNも、同一GPU architecture内でも一部routineは再現性を保証せず、異なるarchitecture間ではbit単位再現を保証しないとしている[5]。

実務では、次のように扱う。

```python
SEED = 42

import random, numpy as np
random.seed(SEED)
np.random.seed(SEED)

# scikit-learn
# KFold(..., shuffle=True, random_state=SEED)
# RandomForestClassifier(..., random_state=SEED)
```

PyTorchやTensorFlowを使う場合は、公式の再現性設定を参照し、notebook内に「完全一致を狙う設定」なのか「速度優先の設定」なのかを明記する[3][4]。

### 3. GPU設定は「選択」「検出」「利用」を分けて確認する

Kaggleではnotebook設定からacceleratorを選ぶが、それだけでは学習コードがGPUを使ったことにはならない。CLIのmetadataや `--accelerator` optionではGPU/TPU種別を指定でき、利用可能accelerator名の例もKaggle CLI資料に列挙されている[1]。ただし、実際の学習ではframework側のdevice配置を確認する必要がある。

PyTorchなら、最低限次を確認する。

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
```

TensorFlowなら、次を確認する。

```python
import tensorflow as tf
print(tf.__version__)
print(tf.config.list_physical_devices("GPU"))
```

GPU使用時は、再現性より速度を優先するのか、速度を落としても決定性を上げるのかを実験ごとに決める。特に最終提出前の再実行では、GPU名、framework version、seed、決定性設定をnotebookに出しておく。

### 4. 出力ファイルは名前と粒度を決めて保存する

Kaggleの成果物管理では、出力を「あとで人間が判断する単位」に分けて保存する。`submission.csv` だけでは、なぜその提出になったかを追えない。少なくとも次を保存候補にする。

| ファイル | 目的 |
|---|---|
| `submission.csv` | 提出ファイル |
| `oof_pred.npy` または `oof.csv` | CVの再計算・分析 |
| `test_pred.npy` または `test_pred.csv` | ensemble用の中間成果 |
| `metrics.json` | fold別score、平均、標準偏差 |
| `config.json` | seed、fold、model parameter、feature set |
| `model_fold0.pt` など | 再推論・分析用モデル |
| `train.log` | 失敗時の検証 |

出力先は明示する。

```python
from pathlib import Path
import json

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

submission.to_csv(OUT / "submission.csv", index=False)

with open(OUT / "config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

print(sorted(p.name for p in OUT.iterdir()))
```

Kaggle CLIでは、`kaggle kernels files <KERNEL>` で生成ファイル一覧を確認し、`kaggle kernels output <KERNEL>` で最新runの出力を取得できる[1]。Notebook間で成果物を受け渡す場合も、出力をdataset的に扱える形にしておくと、EDA notebook、学習notebook、ensemble notebookを分けやすい。

### 5. ローカルgitとKaggle versionを役割分担する

Kaggleのversionは実行結果と結びつく点で便利だが、差分レビュー、branch管理、複数ファイル管理はgitの方が強い。Kaggle CLIは `kernels pull` でコードとmetadataを取得し、`kernels push` で更新・実行できる[1]。ローカルでは次を管理対象にする。

- `notebook.ipynb` または `main.py`
- `kernel-metadata.json`
- `README.md`
- `configs/*.json`
- `requirements.txt` または環境メモ

反対に、巨大なmodel weight、raw dataset、cache、Kaggleから再取得できるoutputはgitに入れない。Kaggle上のversionは「実行済み証跡」、gitは「人間が読む差分と設計意図」と分けると混乱しにくい。

### 6. Kaggle notebookでの最小運用フロー

1. notebook冒頭で、目的、入力dataset、metric、seed、CV設計を書く。
2. EDAと本番学習を混ぜすぎない。探索セルを残す場合も、commit時に上から通る形にする。
3. 乱数seed、fold、model parameter、feature listを1つの `config` にまとめる。
4. GPUを使う場合、accelerator設定だけでなくframework側のGPU検出とdevice配置を確認する。
5. fold別score、OOF、test予測、submission、config、ログを `/kaggle/working` に保存する。
6. commit後にoutput一覧を確認し、必要ならCLIでダウンロードする。
7. 良いversionには、スコア、変更点、失敗点を短いmarkdownで残す。

## 信頼できるソースの読み方

Kaggle固有の操作は、Kaggle公式ドキュメント、Kaggle公式CLI/API資料、Kaggle画面上の最新UIを最優先する。特にaccelerator名、実行時間、保存容量、UI名称は変わりうるため、古いブログだけで断定しない。CLI資料は、`kernels push`、`files`、`output`、`status` のような再現可能な操作を確認するのに向いている[1]。

再現性については、Kaggle固有のtipsよりも、Jupyter notebook再現性研究、scikit-learn公式、PyTorch公式、TensorFlow公式、NVIDIA cuDNN公式を優先する[2][3][4][5][8]。特にGPUの決定性は、KaggleではなくframeworkとGPUライブラリの問題として読む必要がある。

## 日本語ソースで確認した点

日本語では、Google Cloud公式ブログでKaggle Kernelsがホスト型Jupyter notebook環境として紹介され、Python/R、BigQuery連携、GPUを含むKaggle上の分析環境の位置づけを確認した[6]。また、日本語の実践記事では、Kaggle notebookの実行時間、保存領域、GPU、commitなどの運用メモが共有されているが、古い記事は現在の仕様とずれる可能性があるため、数値仕様の根拠としては公式ドキュメント・画面確認を優先する[9]。

## 限界と未解決問題

- KaggleのUI名、accelerator種別、quota、実行時間、保存容量は変更される可能性がある。この記事では2026-04-30時点で参照した公式資料と一般的な運用方針をもとにしている。
- Kaggle公式notebookページは動的表示が多く、画面操作の細部は実際のUI確認が必要である。
- GPU再現性は、seed固定だけで完全には解決しない。競技中は「完全一致」より「差が出ても結論が変わらない実験設計」を優先する場面が多い。
- Kaggle notebookのoutputを他notebookへ渡す方法は便利だが、どのversionのoutputを使ったかを記録しないと、逆に依存関係が見えにくくなる。

## 次に学ぶべき概念

- Kaggle API / Kaggle CLI
- `kernel-metadata.json`
- Jupyter notebookの実行順問題
- random seedと疑似乱数生成器
- GPU決定性と非決定的algorithm
- PyTorchの `torch.use_deterministic_algorithms`
- TensorFlowのoperation determinism
- `/kaggle/input` と `/kaggle/working`
- OOF予測とensemble用出力
- 実験管理とMLflow

## 関連ノート

- [[MOC｜データサイエンスとkaggle]]
- [[discussionの読み方]]
- [[private leaderboardの意味]]
- [[public leaderboardの読み方]]
- [[submissionファイルの作り方]]
- [[コンペ終了後の振り返り]]

今後の作成候補:

- Kaggle運用サブMOC
- notebook運用の基本の実例集

## MOC更新候補

- `MOC｜データサイエンスとkaggle` の「Kaggle運用」にこのノートを配置済み。
- 保存先: `60_Kaggle運用/notebook運用の基本.md`
- 将来、同カテゴリのノートが増えた場合は Kaggle運用サブMOC を作る。

## 参考文献

[1] Kaggle. "Kernels Commands." Kaggle CLI documentation. https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md

[2] João Felipe Pimentel, Leonardo Murta, Vanessa Braganholo, Juliana Freire. "Understanding and improving the quality and reproducibility of Jupyter notebooks." Empirical Software Engineering, 2021. DOI: https://doi.org/10.1007/s10664-021-09961-9

[3] PyTorch. "Reproducibility." PyTorch Documentation. https://docs.pytorch.org/docs/stable/notes/randomness.html

[4] TensorFlow. "tf.config.experimental.enable_op_determinism." TensorFlow API Documentation. https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_op_determinism

[5] NVIDIA. "Reproducibility (Determinism)." NVIDIA cuDNN Developer Guide. https://docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/developer-guide/index.html

[6] Google Cloud Japan Team. "Kaggle Kernels ノートブックで BigQuery データを分析." Google Cloud 公式ブログ, 2019-07-05. https://cloud.google.com/blog/ja/products/gcp/analyze-bigquery-data-with-kaggle-kernels-notebooks

[7] Kaggle. "Notebooks Documentation." Kaggle Documentation. https://www.kaggle.com/docs/notebooks

[8] scikit-learn developers. "Common pitfalls and recommended practices." scikit-learn documentation. https://scikit-learn.org/stable/common_pitfalls.html

[9] 161abcd. "kaggle notebookの技術仕様のメモ." Qiita, 2019-09-03. https://qiita.com/161abcd/items/99efd7a0226eddd18145

## 更新ログ

- 2026-04-30: 初版作成。Kaggle notebookの再現性、versioning、commit、GPU設定、出力ファイル管理を整理。
