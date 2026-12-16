# Source code

- [rawprep.py](rawprep.py)：提供された研究コード。石碑領域の検出とCLAHE。
- [segment.py](segment.py)：提供された研究コード。投影法の列・文字検出、刻線処理（比較基準）。
- synth.py：合成石碑・刻線抽出（未掲載）
- realread.py：マルチスケール列検出・読み順の組み立て（未掲載）

[scripts/preprocess_image.py](../scripts/preprocess_image.py) は公開用に追加した前処理の実行入口。元の研究コードの学習・評価ロジックを置き換えるものではない。segment.pyには範囲を受け取る試作関数もあるが、自動OCRの評価で手動指定を使用したという意味ではない。
