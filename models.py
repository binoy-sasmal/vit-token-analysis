"""
ViT model loading utilities for the token analysis pipeline.
"""
import torch
import timm


def _strip_prefix(state_dict, prefix):
    """Remove a key prefix from every entry in a state dict."""
    return {(k[len(prefix):] if k.startswith(prefix) else k): v
            for k, v in state_dict.items()}


def load_model(weights_path, model_name, num_classes=1000, img_size=224):
    """Load a pretrained ViT from a checkpoint file.

    Parameters
    ----------
    weights_path : str
        Path to a checkpoint (.pth or .tar). Accepts a raw state dict or a
        dict with a 'model_state' / 'state_dict' key.
    model_name : str
        timm model identifier, e.g. ``'vit_small_patch16_224'``.
    num_classes : int
        Number of output classes (default: 1000 for ImageNet).
    img_size : int
        Input image resolution (default: 224).

    Returns
    -------
    torch.nn.Module
        Model in eval mode with weights loaded.
    """
    model = timm.create_model(model_name, pretrained=False,
                              num_classes=num_classes, img_size=img_size)

    # weights_only=False: checkpoints may contain non-tensor metadata (args, epoch, etc.)
    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=False)

    state_dict = checkpoint.get('model_state',
                  checkpoint.get('state_dict',
                  checkpoint.get('model', checkpoint)))

    # Strip prefixes added by torch.compile or DDP
    state_dict = _strip_prefix(state_dict, '_orig_mod.')
    state_dict = _strip_prefix(state_dict, 'module.')

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model
