# Reproduction guide / 実験再現手順

## 主な実験環境：Kaggle GPU

本研究の中心はKaggle NotebooksでのGPU実験（NVIDIA T4）。Python、PyTorch、Hugging Face Transformers、OpenCV、NumPy等を使用した。依存ライブラリの厳密なバージョンは現時点で固定していない。

| 環境 | 用途 |
|---|---|
| Kaggle GPU | GPT-2の学習・継続学習、Qwen2.5との比較、主要な合成画像・実石碑のOCR評価 |
| CPU | 合成学習データの生成、画像前処理、列検出の予備検証 |
| Mac / Apple Silicon | 学習済みGPT-2を用いた実石碑の列検出方式の追加比較。再学習なし |

## Kaggleでの実験の流れ

1. KaggleでNotebookを作成し、学習・OCR評価の場合はSettingsでGPUアクセラレータを選ぶ。
2. [データの準備](../data/README.md) を確認し、必要な学習・テストデータ、フォント、コード、チェックポイントをNotebookの入力に追加する。
3. CPUによる前処理・合成列の生成を行う。80万合成列の学習データは40万本×2の構成。
4. Kaggle GPUで学習・継続学習を実行する。Qwen2.5とGPT-2の比較は16,000ステップ、バッチ64、デコーダ学習率5e-5（GPT-2は1e-4も試験）。
5. 合成テストと実写真を別々に評価し、[実験結果](../examples/reports/README.md) と照合する。
6. 必要に応じて、学習済み重みを用いた[Macでの補助評価](../examples/mac_eval/README.md)を実施する。

[元のKaggle実験から書き出した11本のPythonコード](../scripts/experiments/README.md)を参照。元Notebookの入力設定、学習済み重み、原データなどは未掲載のため、現時点ではGitHubだけで全実験を再現できない。上記は実験の流れを示すもので、公開後にKaggleで再実行したことを意味しない。

## ローカルCPUで前処理だけを試す（補助デモ）

```bash
python -m pip install -r requirements-preprocessing.txt
python scripts/preprocess_image.py input.jpg output.png
```

これは切り出しとCLAHEの確認用で、学習やOCR評価ではない。
