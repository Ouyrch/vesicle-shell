from pathlib import Path

from vesicle_shell.config import load_config
from vesicle_shell.data import audit_dataset, discover_pairs
from vesicle_shell.config import resolve_path
import json


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "vesicle_shell.yaml"


def main() -> None:
    config = load_config(CONFIG_PATH)
    data_config = config["data"]
    pairs = discover_pairs(
        resolve_path(data_config["image_dir"], config),
        resolve_path(data_config["label_dir"], config),
        label_suffix=data_config.get("label_suffix", "-seg32bit"),
    )
    reports = audit_dataset(
        pairs,
        sample_stride=int(data_config.get("audit_stride", 4)),
    )

    output_path = resolve_path(
        data_config["audit_output"],
        config,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")

    print(f"Audited {len(reports)} volume pairs")
    for report in reports:
        print(
            f"{report['name']}: shape={tuple(report['shape_zyx'])}, "
            f"foreground={report['foreground_fraction_sample']:.4%}"
        )
    print(f"Audit written to {output_path}")


if __name__ == "__main__":
    main()
