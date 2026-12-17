# Kuzushiji data

We used CODH’s Kuzushiji-Kanji (about 140,000 images of 3,832 kanji) and Kuzushiji-49 (49 hiragana classes) for training and evaluation.

| File | Contents |
|---|---|
| `k49_classmap.csv` | Maps class IDs to characters |
| `k49-train-labels.npz`, `k49-test-labels.npz` | Training and test labels |
| [samples](samples/) | Three white-on-black 64 × 64 glyphs per character for the [CPU examples](../synthetic/cpu_samples/README.md) |
| [LICENSE](LICENSE) | CC BY-SA 4.0 |

Each sample filename contains a character and an index. Kanji come from Kuzushiji-Kanji. Hiragana come from the Kuzushiji-49 test images, enlarged from 28 × 28 to 64 × 64.

## Full image downloads

| File | Official source |
|---|---|
| `k49-train-imgs.npz` | https://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-imgs.npz |
| `k49-test-imgs.npz` | https://codh.rois.ac.jp/kmnist/dataset/k49/k49-test-imgs.npz |
| `kkanji.tar` | https://codh.rois.ac.jp/kmnist/dataset/kkanji/kkanji.tar |

Follow the notebooks to reproduce the study’s training and test splits.

## Credit

[KMNIST](https://github.com/rois-codh/kmnist), created by CODH using the Kuzushiji Dataset from the National Institute of Japanese Literature and other collections. CC BY-SA 4.0.

T. Clanuwat et al., [Deep Learning for Classical Japanese Literature](https://arxiv.org/abs/1812.01718), 2018.
