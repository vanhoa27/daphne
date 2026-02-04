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
    "--operation",
    help="type of operation to generate the kernels for",
    default=("gemv", "syrk"),
    multiple=True,
)
@click.option(
    "--path",
    help="the relative path where the shared libraries of the kernels can be found",
    default=("../../build/contrib/lde-matmul"),
)
@click.option(
    "--manifest-output",
    type=click.File("w+"),
    help="file path to write expanded output too",
)
def generate(
    types: tuple[str],
    operation: list[str],
    path: str,
    manifest_input,
    manifest_output,
):
    """generate manifest entries for kernels"""

    manifest = json.load(manifest_input)

    # syrk
    for init_type in types:
        matrix = f"DenseMatrix<{init_type}>"
        if "syrk" in operation:
            manifest.append(
                {
                    "opMnemonic": "syrk",
                    "kernelFuncName": f"syrk_optimized__DenseMatrix_{init_type}",
                    "resTypes": [matrix],
                    "argTypes": [matrix, "bool"],
                    "backend": "CPP",
                    "libPath": f"{path}/libsyrk.so",
                }
            )
        if "gemv" in operation:
            manifest.append(
                {
                    "opMnemonic": "gemv",
                    "kernelFuncName": f"gemv_optimized__DenseMatrix_{init_type}__DenseMatrix_{init_type}__DenseMatrix_{init_type}",
                    "resTypes": [matrix],
                    "argTypes": [matrix, matrix],
                    "backend": "CPP",
                    "libPath": f"{path}/libgemv.so",
                }
            )

    # gemm 
    for init_type in types: 
        matrix = f"DenseMatrix<{init_type}>"
        manifest.append(
            {
                "opMnemonic": "matMul",
                "kernelFuncName": f"gemm_optimized__DenseMatrix_{init_type}",
                "resTypes": [matrix],
                "argTypes": [matrix, matrix, "bool", "bool"] ,
                "backend": "CPP",
                "libPath": "../../build/contrib/lde-matmul/libgemm.so",
            }
        )

    # gemm 
    for init_type in types: 
        matrix = f"DenseMatrix<{init_type}>"
        manifest.append(
            {
                "opMnemonic": "matMul",
                "kernelFuncName": f"gemm_optimized__DenseMatrix_{init_type}",
                "resTypes": [matrix],
                "argTypes": [matrix, matrix, "bool", "bool"] ,
                "backend": "CPP",
                "libPath": "../../build/contrib/lde-matmul/libgemm.so",
            }
        )

    # TODO: gemv (the type coverage between syrk and gemv is not the same so elided here)
    json.dump(manifest, manifest_output, indent=4, sort_keys=True)
    manifest_output.close()


if __name__ == "__main__":
    generate()
