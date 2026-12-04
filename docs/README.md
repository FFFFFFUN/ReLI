# Documentation

The public workflow is organized around immutable, identity-bound artifacts.
Runtime paths and devices stay on the command line; scientific settings stay
in strict YAML configurations.

## Start here

1. [Environment Setup](environment.md)
2. [Datasets and Backbones](datasets-and-backbones.md)
3. [Preprocessing](preprocessing.md)
4. [Training](training.md)
5. [Index Construction](index-construction.md)
6. [Retrieval and Evaluation](retrieval-and-evaluation.md)

## Reference

- [Configuration Reference](configuration-reference.md)
- [Python API](python-api.md)
- [Paper-to-Code Map](paper-to-code-map.md)
- [External Baselines](external-baselines.md)
- [Troubleshooting](troubleshooting.md)

The top-level [README](../README.md) gives a compact end-to-end command
sequence. The files under [`configs/`](../configs/README.md) are executable
profiles containing the paper's scientific parameters. Extraction profiles
leave public repository revisions at `main` for immediate use; replace those
values with immutable commits when archiving a formal run.
