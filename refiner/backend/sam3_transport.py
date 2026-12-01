"""Compatibility-guarded binary mask transport for the SAM3 interactive predictor.

Only changes the representation of already-thresholded masks crossing GPU/CPU.
Never changes the model, prompt sequence, mask resolution or logits.
"""
from __future__ import annotations

import ast
import inspect
import logging
import textwrap
from types import MethodType

LOG = logging.getLogger(__name__)

EXPECTED = """
if not self._is_image_set:
    raise RuntimeError("An image must be set with .set_image(...) before mask prediction.")
mask_input, unnorm_coords, labels, unnorm_box = self._prep_prompts(point_coords, point_labels, box, mask_input, normalize_coords)
masks, iou_predictions, low_res_masks = self._predict(unnorm_coords, labels, unnorm_box, mask_input, multimask_output, return_logits=return_logits)
masks_np = masks.squeeze(0).float().detach().cpu().numpy()
iou_predictions_np = iou_predictions.squeeze(0).float().detach().cpu().numpy()
low_res_masks_np = low_res_masks.squeeze(0).float().detach().cpu().numpy()
return masks_np, iou_predictions_np, low_res_masks_np
"""


def install_binary_transfer(predictor, torch) -> bool:
    """Enable the verified transport optimization on this predictor instance.

    Unknown upstream versions (including inaccessible frozen source) use the
    unmodified public API. No third-party package files are changed.
    """
    try:
        original = predictor.predict
        node = ast.parse(textwrap.dedent(inspect.getsource(original))).body[0]
        if not isinstance(node, ast.FunctionDef) or not node.body:
            return False
        body = node.body
        if (isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body = body[1:]
        if ast.dump(ast.Module(body=body, type_ignores=[])) != ast.dump(ast.parse(EXPECTED)):
            LOG.info("SAM3 binary transport disabled: upstream predictor implementation differs")
            return False
        signature = inspect.signature(original)
        names = ["point_coords", "point_labels", "box", "mask_input", "multimask_output",
                 "return_logits", "normalize_coords"]
        defaults = [None, None, None, None, True, False, True]
        if (list(signature.parameters) != names or
                [p.default for p in signature.parameters.values()] != defaults or
                any(p.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
                    for p in signature.parameters.values())):
            return False
        if not callable(predictor._prep_prompts) or not callable(predictor._predict):
            return False

        def predict(self, point_coords=None, point_labels=None, box=None, mask_input=None,
                    multimask_output=True, return_logits=False, normalize_coords=True):
            if not self._is_image_set:
                raise RuntimeError("An image must be set with .set_image(...) before mask prediction.")
            mask_input, coords, labels, boxes = self._prep_prompts(
                point_coords, point_labels, box, mask_input, normalize_coords)
            masks, scores, low = self._predict(
                coords, labels, boxes, mask_input, multimask_output, return_logits=return_logits)
            if masks.dtype != torch.bool or return_logits:
                masks = masks.float()
            return (masks.squeeze(0).detach().cpu().numpy(),
                    scores.squeeze(0).float().detach().cpu().numpy(),
                    low.squeeze(0).float().detach().cpu().numpy())

        predictor.predict = MethodType(predict, predictor)
        return True
    except (OSError, TypeError, ValueError, AttributeError, SyntaxError, IndexError):
        LOG.info("SAM3 binary transport unavailable; using original predictor", exc_info=True)
        return False
