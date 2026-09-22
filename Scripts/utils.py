import traceback


def load_model_for(model_path, use_fp16, warmup):
    """Instantiate an UPSCALER when model_path is set, returning None on skip or error."""
    # Bypass super-resolution when no model specification is provided
    if not model_path:
        print("No model specified. Running without upscaling.")
        return None

    try:
        # Defer importing upscaler/PyTorch until a model actually needs to be loaded
        import upscaler
        model = upscaler.UPSCALER(model_path, use_fp16, warmup)

        # Treat failed model initialization as unavailable rather than returning a broken object
        if not model._loaded:
            return None
        return model
    except Exception as e:
        print(f"ERROR loading model: {e}")
        traceback.print_exc()
        return None