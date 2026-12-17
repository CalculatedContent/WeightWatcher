# EE-Slope-MP frozen inputs

Each NPZ has a JSON index of [dataset, model, layer, U length, V length] and a flat float64 array of paired eigenvalue, U entropy and V entropy in descending singular value order. Each matrix consumes min(M,N) rows. Concatenate numbered chunks in lexical order and check index.json before opening with allow_pickle=False. These are derived spectral measurements from public checkpoints. No weights are stored here.

* facebook/ijepa_vith14_1k, f157467ea509bc356ff9f61fd3c0d840eec5e04e. All 193 dense and flattened patch matrices.
* VGG11 and VGG16 ImageNet-1K V1 from PyTorch, the three classifier weights.
* CalculatedContent/rg_optimizers runs 48641196478 for SETOL MNIST, 43711325491 for Fashion-MNIST, 48641625757 for Shakespeare SGDM, 45393623223 for AdamW and 48003391297 for Muon.
* CalculatedContent/rg_optimizers, 5467deb0166a9611c61da546b89362fea4a10b4d, wiki103_29m_sharp_mp, AdamW full seed 42, step 43452 modes.csv.gz. Join both sides by mode using the ww_entropy field.

Histogram entropy uses WeightWatcher's 100-bin absolute-entry convention in nats. All layers are represented, including ten-mode classifiers which do not qualify for Slope-MP fitting.
