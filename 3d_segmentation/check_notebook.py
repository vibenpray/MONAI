import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import nibabel as nib
import numpy as np

matplotlib.use("Agg")
NOTEBOOK = Path(__file__).with_name("brats_segmentation_3d.ipynb")


def write_volumes(folder):
    folder.mkdir()
    rng = np.random.default_rng(42)
    pairs = []
    for i in range(5):
        pair = {"image": f"image{i}.nii.gz", "label": f"mask{i}.nii.gz"}
        image = rng.normal(size=(32, 32, 32, 4)).astype(np.float32)
        mask = rng.integers(0, 4, size=(32, 32, 32), dtype=np.uint8)
        nib.save(nib.Nifti1Image(image, np.eye(4)), folder / pair["image"])
        nib.save(nib.Nifti1Image(mask, np.eye(4)), folder / pair["label"])
        pairs.append(pair)

    metadata = {
        "name": "synthetic", "description": "Random volumes", "reference": "", "licence": "",
        "tensorImageSize": "4D", "modality": {}, "labels": {},
        "numTraining": len(pairs), "numTest": 0, "training": pairs,
    }
    (folder / "dataset.json").write_text(json.dumps(metadata), encoding="utf-8")


def check():
    from contextlib import chdir
    from unittest.mock import patch

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    with (
        TemporaryDirectory() as temp,
        chdir(temp),
        patch.dict(os.environ, MONAI_DATA_DIRECTORY=temp),
        patch("matplotlib.pyplot.show"),
    ):
        write_volumes(Path(temp) / "Task01_BrainTumour")
        scope = {}
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                exec(compile(source, cell["id"], "exec"), scope)
                scope["patch"] = (32, 32, 32)

        torch_out = scope["reference"].numpy()
        onnx_out = scope["exported"].numpy()
        assert torch_out.shape == (1, 3, 32, 32, 32)
        np.testing.assert_allclose(torch_out, onnx_out, atol=1e-3)


if __name__ == "__main__":
    check()
