"""Binary transport contract tests without SAM3, CUDA or checkpoint downloads."""
from types import SimpleNamespace

import numpy as np

from refiner.backend.sam3_transport import install_binary_transfer


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)
        self.dtype = self.values.dtype

    def squeeze(self, axis):
        return Tensor(np.squeeze(self.values, axis=axis))

    def float(self):
        return Tensor(self.values.astype(np.float32))

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class Predictor:
    _is_image_set = True

    def _prep_prompts(self, point_coords, point_labels, box, mask_input, normalize_coords):
        return mask_input, point_coords, point_labels, box

    def _predict(self, coords, labels, boxes, mask_input, multimask_output, return_logits=False):
        masks = np.array([[[[False, True], [True, False]]]])
        if return_logits:
            masks = np.where(masks, 2.5, -1.5)
        return Tensor(masks), Tensor([[0.9]]), Tensor([[[[2.5, -1.5]]]])

    def predict(self, point_coords=None, point_labels=None, box=None, mask_input=None,
                multimask_output=True, return_logits=False, normalize_coords=True):
        if not self._is_image_set:
            raise RuntimeError("An image must be set with .set_image(...) before mask prediction.")
        mask_input, unnorm_coords, labels, unnorm_box = self._prep_prompts(point_coords, point_labels, box, mask_input, normalize_coords)
        masks, iou_predictions, low_res_masks = self._predict(unnorm_coords, labels, unnorm_box, mask_input, multimask_output, return_logits=return_logits)
        masks_np = masks.squeeze(0).float().detach().cpu().numpy()
        iou_predictions_np = iou_predictions.squeeze(0).float().detach().cpu().numpy()
        low_res_masks_np = low_res_masks.squeeze(0).float().detach().cpu().numpy()
        return masks_np, iou_predictions_np, low_res_masks_np


def test_binary_transport_preserves_mask_values_and_scores():
    p = Predictor()
    ref = p.predict()
    assert install_binary_transfer(p, SimpleNamespace(bool=np.dtype(bool)))
    actual = p.predict()
    assert actual[0].dtype == np.bool_
    assert all(np.array_equal(x, y) for x, y in zip(ref, actual))


def test_binary_transport_preserves_logits():
    p = Predictor()
    ref = p.predict(return_logits=True)
    assert install_binary_transfer(p, SimpleNamespace(bool=np.dtype(bool)))
    actual = p.predict(return_logits=True)
    assert actual[0].dtype == np.float32
    assert all(np.array_equal(x, y) for x, y in zip(ref, actual))


def test_unknown_predictor_is_unchanged():
    class Unknown:
        def predict(self, box=None):
            return box
    p = Unknown()
    original = p.predict
    assert not install_binary_transfer(p, SimpleNamespace(bool=np.dtype(bool)))
    assert p.predict == original


def test_predictor_patch_is_instance_local():
    first, second = Predictor(), Predictor()
    assert install_binary_transfer(first, SimpleNamespace(bool=np.dtype(bool)))
    assert second.predict()[0].dtype == np.float32
