[Русский](README.md) · **English**

# Sandpile data

The dataset was provided for a course project. Its terms for public redistribution were unspecified. The repository includes the [manifest](manifest.csv) and [analysis results](../output/tables). The original series stay local.

## Format

Each of the 39 CSV files contains a single column of 10,000 nonnegative integers without a header. We interpret each observation as the number of unstable sites. Zero denotes a step with no recorded activity. Row 1 corresponds to step 1. The duration of a step in seconds is unknown.

The dataset provides no site coordinates, avalanche labels, definitions of the filename suffixes, lattice dimensions or generator details. Filenames serve as identifiers. Based on their observed sparsity, we analyze the seven files with the `_ns` suffix separately.

## Preparing the data

Place the original files directly in `data/raw/` relative to the project root, for example `data/raw/BTW.csv`. Preserve the filenames and original bytes, including line endings. The loader checks the set of files, SHA-256 checksums and the contents of each series. Run `make test` to verify the dataset without rerunning the full analysis.

You can read the [executed notebook](../notebooks/01_sandpile_en.ipynb) and [paper](../output/pdf/sandpile-en.pdf) and run `make check` without the original CSVs.
