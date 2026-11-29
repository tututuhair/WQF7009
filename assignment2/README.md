# WQF7009 Assignment 2

Brain MRI classification with VGG16, Layer-wise Relevance Propagation (LRP) and Grad-CAM. See the [starter implementation](https://github.com/deepfindr/xai-series/blob/master/05_lrp.py).

Run from this directory with Python 3.13, PyTorch, torchvision, Pillow and NumPy. The recorded run used PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128. The figure script uses Arial from the Windows fonts folder.

1. Create downloads/ and results/. Download the [assigned dataset archive](https://codeload.github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet/zip/refs/heads/master) into downloads/ as Brain-Tumor-Classification-DataSet-master.zip.
2. Run python prepare_data.py.
3. Run python train_evaluate.py --check-data to verify the data setup.
4. Run python train_evaluate.py to train and save the classifier head and test predictions. Torchvision downloads the VGG16 ImageNet weights on first use.
5. Run python explain_cases.py to generate and compare the two explanations in results/xai/.
