import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file


DIT_TENSOR_COUNT = 220
LENGTH_REGULATOR_TENSOR_COUNT = 29


def convert_dit_key(key: str) -> str:
    if key == "_inv_sigma_running":
        return ""
    if not key.startswith("estimator."):
        raise ValueError(f"unexpected CFM key: {key}")
    key = key.removeprefix("estimator.")
    key = key.replace("final_mlp.0.", "final_mlp.linear0.")
    key = key.replace("final_mlp.2.", "final_mlp.linear2.")
    key = key.replace("t_embedder.mlp.0.", "t_embedder.mlp.linear0.")
    key = key.replace("t_embedder.mlp.2.", "t_embedder.mlp.linear2.")
    return f"dit.{key}"


def convert_length_regulator_key(key: str) -> tuple[str, bool]:
    sequential_layers = {
        "0": "conv0",
        "1": "norm0",
        "3": "conv1",
        "4": "norm1",
        "6": "conv2",
        "7": "norm2",
        "9": "conv3",
        "10": "norm3",
        "12": "conv4",
    }
    if key.startswith("model."):
        _, index, suffix = key.split(".", 2)
        layer = sequential_layers[index]
        converted = f"model.{layer}.{suffix}"
        transpose_conv = layer.startswith("conv") and suffix == "weight"
    else:
        converted = key
        transpose_conv = False
    converted = converted.replace("f02style_mlp.0.", "f02style_mlp.linear0.")
    converted = converted.replace("f02style_mlp.2.", "f02style_mlp.linear2.")
    return f"length_regulator.{converted}", transpose_conv


def convert(input_path: Path, output_path: Path) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    checkpoint = torch.load(input_path, map_location="cpu", weights_only=False)
    net = checkpoint["net"]
    if set(net) != {"cfm", "length_regulator"}:
        raise ValueError(f"unexpected checkpoint model groups: {sorted(net)}")

    tensors = {}
    for key, tensor in net["cfm"].items():
        converted_key = convert_dit_key(key)
        if converted_key:
            tensors[converted_key] = tensor.detach().cpu().contiguous()

    for key, tensor in net["length_regulator"].items():
        converted_key, transpose_conv = convert_length_regulator_key(key)
        tensor = tensor.detach().cpu()
        if transpose_conv:
            tensor = tensor.permute(0, 2, 1)
        tensors[converted_key] = tensor.contiguous()

    dit_count = sum(key.startswith("dit.") for key in tensors)
    length_regulator_count = sum(
        key.startswith("length_regulator.") for key in tensors
    )
    if dit_count != DIT_TENSOR_COUNT:
        raise ValueError(f"expected {DIT_TENSOR_COUNT} DiT tensors, found {dit_count}")
    if length_regulator_count != LENGTH_REGULATOR_TENSOR_COUNT:
        raise ValueError(
            "expected "
            f"{LENGTH_REGULATOR_TENSOR_COUNT} length regulator tensors, "
            f"found {length_regulator_count}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        tensors,
        output_path,
        metadata={
            "source": input_path.name,
            "epoch": str(checkpoint["epoch"]),
            "iters": str(checkpoint["iters"]),
        },
    )
    print(f"saved {len(tensors)} tensors to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("checkpoints/step_000640.pth"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/mlx/yingmusic_step_000640.safetensors"),
    )
    args = parser.parse_args()
    convert(args.input, args.output)


if __name__ == "__main__":
    main()
