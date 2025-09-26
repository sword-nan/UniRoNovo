import importlib

from mass2stage.module.registry import fn_registry

def lazy_import_module_for_choice(choice: str):
    if choice.startswith("stage1"):
        importlib.import_module("mass2stage.module.stage1")
    elif choice.startswith("stage2"):
        importlib.import_module("mass2stage.module.stage2")
    else:
        raise ValueError(f"Unknown Module {choice}")

if __name__ == "__main__":
    import argparse
    import time
    from transformers import logging
    
    start = time.time()
    logging.set_verbosity_error()
    parser = argparse.ArgumentParser(description="Model Train")
    parser.add_argument("--module", type=str, help="Module")
    parser.add_argument("--choice", type=str, help="Operation Choice")
    parser.add_argument("--config", type=str, help="Configuration file path")
    args = parser.parse_args()
    lazy_import_module_for_choice(args.module)
    print(f"[main.py] 总耗时: {time.time() - start:.2f}s")
    fn_registry[args.choice](args.config)