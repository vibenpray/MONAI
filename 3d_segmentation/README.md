# BraTS segmentation practice

I'm working through the [MONAI BraTS tutorial](https://github.com/Project-MONAI/tutorials/blob/main/3d_segmentation/brats_segmentation_3d.ipynb) to understand how the masks change between loading a scan and scoring a prediction.

[Open my notebook](brats_segmentation_3d.ipynb)

The part I wanted to check first was the label conversion. In the Medical Segmentation Decathlon version of Task01, an enhancing voxel also belongs to the core and the whole tumor. The notebook checks the four input values against all three output masks before reading any scans.

| Task01 value | Core | Whole tumor | Enhancing |
| --- | --- | --- | --- |
| 0 | 0 | 0 | 0 |
| 1 | 0 | 1 | 0 |
| 2 | 1 | 1 | 1 |
| 3 | 1 | 1 | 0 |

I also compare Dice after mapping predictions back to the original spacing. The optional ONNX cells run the same volume through both models and report how many thresholded predictions differ.

## Run the notebook

For a quick check without downloading scans, install the dependencies below and run `python check_notebook.py`. It runs the notebook with five synthetic volumes and 32³ patches in a temporary folder. It compares the PyTorch and ONNX logits before removing the temporary files.

1. Start in this folder with Python 3.12. Run `python -m pip install -r requirements.txt` and select that environment as the notebook kernel.
2. Extract [Medical Segmentation Decathlon](http://medicaldecathlon.com/) Task01 under `data/Task01_BrainTumour/`. The notebook expects `dataset.json`, `imagesTr/` and `labelsTr/` there. To reuse a download, point `MONAI_DATA_DIRECTORY` at the parent of `Task01_BrainTumour`.
3. Run the cells in order. The default is one epoch with 96³ patches. Local outputs are `segresnet.pth` and, optionally, `segresnet.onnx`.

This is a learning exercise based on the MONAI Consortium's [Apache-2.0 licensed tutorial](https://github.com/Project-MONAI/tutorials/blob/main/LICENSE). The checks here use synthetic NIfTI volumes. They don't measure performance on the full BraTS dataset.
