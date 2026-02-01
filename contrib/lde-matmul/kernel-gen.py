import json
import click


@click.command()
@click.option(
    "--manifest-input",
    type=click.File("r"),
    help="base file to expand",
)
@click.option(
    "--types",
    help="types to specialize kernels for",
    default=(
        "uint8_t",
        "uint32_t",
        "uint64_t",
        "int8_t",
        "int32_t",
        "int64_t",
        "float",
        "double",
    ),
    multiple=True,
)
@click.option(
    "--manifest-output",
    type=click.File("w+"),
    help="file path to write expanded output too",
)
def generate(
    types: tuple[str],
    manifest_input,
    manifest_output,
):
    """generate manifest entries for kernels"""

    manifest = json.load(manifest_input)

    # syrk
    for init_type in types:
        matrix = f"DenseMatrix<{init_type}>"
        manifest.append(
            {
                "opMnemonic": "syrk",
                "kernelFuncName": f"syrk_optimized__DenseMatrix_{init_type}",
                "resTypes": [matrix],
                "argTypes": [matrix, "bool"],
                "backend": "CPP",
                "libPath": "../../build/contrib/lde-matmul/libsyrk.so",
            }
        )

    # TODO: gemv (the type coverage between syrk and gemv is not the same so elided here)
    json.dump(manifest, manifest_output, indent=4, sort_keys=True)
    manifest_output.close()


if __name__ == "__main__":
    generate()
