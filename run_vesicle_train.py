from pathlib import Path

from vesicle_shell.config import load_config
from vesicle_shell.train import train


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "vesicle_shell.yaml"


def main() -> None:
    config = load_config(CONFIG_PATH)
    best_checkpoint = train(config)
    print(f"Training finished. Best checkpoint: {best_checkpoint}")


if __name__ == "__main__":
    main()
