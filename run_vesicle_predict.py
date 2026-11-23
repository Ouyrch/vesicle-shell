from pathlib import Path

from vesicle_shell.config import load_config, resolve_path
from vesicle_shell.predict import predict


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "vesicle_shell.yaml"


def main() -> None:
    config = load_config(CONFIG_PATH)
    input_dir = resolve_path(config["predict"]["input"], config)
    output_dir = resolve_path(config["predict"]["output_dir"], config)
    print(f"Prediction input:  {input_dir}")
    print(f"Prediction output: {output_dir}")
    outputs = predict(config)
    print(f"Prediction finished. Generated {len(outputs)} shell volumes.")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
