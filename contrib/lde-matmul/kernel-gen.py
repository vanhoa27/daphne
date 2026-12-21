import json
import click

# Must match GEMM_TECHNIQUES in gemm/baseline/gemm.cpp. "optimized" stays first:
# with --kernel-ext ...:1 every entry shares one priority, and DAPHNE breaks ties
# in favour of the first registered kernel, so this order decides what an
# unhinted matMul runs. The docs call the tie-break unspecified; if it changes,
# the default has to move to its own manifest.
GEMM_TECHNIQUES = (
    "optimized",
    "naive",
    "naive_simd",
    "unrolled",
    "reordered",
    "ktiled",
    "tiled_omp",
    "blis_lhs_per_thread",
    "blis_lhs_shared",
)

# The tuned kernel lives in its own library. It comes after the baseline so it
# never becomes the unhinted default by registration order; switching the
# default is a deliberate change.
GEMM_TUNED_TECHNIQUES = ("tuned",)


@click.command()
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
    default=("gemv", "syrk", "gemm"),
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
    manifest_output,
):
    """generate manifest entries for kernels"""

    manifest = []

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
        if "gemm" in operation:
            for technique in GEMM_TECHNIQUES:
                manifest.append(
                    {
                        "opMnemonic": "matMul",
                        "kernelFuncName": f"gemm_{technique}__DenseMatrix_{init_type}",
                        "resTypes": [matrix],
                        "argTypes": [matrix, matrix, "bool", "bool"],
                        "backend": "CPP",
                        "libPath": f"{path}/libgemm.so",
                    }
                )
            for technique in GEMM_TUNED_TECHNIQUES:
                manifest.append(
                    {
                        "opMnemonic": "matMul",
                        "kernelFuncName": f"gemm_{technique}__DenseMatrix_{init_type}",
                        "resTypes": [matrix],
                        "argTypes": [matrix, matrix, "bool", "bool"],
                        "backend": "CPP",
                        "libPath": f"{path}/libgemm_tuned.so",
                    }
                )

    json.dump(manifest, manifest_output, indent=4, sort_keys=True)
    manifest_output.close()


if __name__ == "__main__":
    generate()
