# Dataset credits and changes

The [MIT license](LICENSE) covers POPPER's original software. Third-party material retains its own terms.

[PyRefute](src/popper/data/pyrefute_600.json) contains 483 selected tasks. Its historical name refers to the target size. Each record retains the source and task identifier.

- **222 MBPP tasks** come from [Mostly Basic Python Problems](https://huggingface.co/datasets/google-research-datasets/mbpp) by Google Research, described by Austin et al. in [Program Synthesis with Large Language Models](https://arxiv.org/abs/2108.07732). The dataset is licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
- **261 tasks** come from [LeetCodeDataset](https://huggingface.co/datasets/newfacade/LeetCodeDataset), distributed by newfacade under the [Apache License 2.0](licenses/Apache-2.0.txt). The dataset provides tasks drawn from LeetCode.

The [preparation code](src/popper/envs/pyrefute.py) selects tasks, excludes overlapping examples, and adapts class methods to functions where applicable. The derived records include test inputs, expected outputs, deliberately altered implementations and example inputs that distinguish them from the reference. These additions and selections are POPPER's. The upstream authors do not endorse the resulting comparisons.

The [exploratory paper](paper/popper.md) reports the synthetic Z3Spec evaluation. PyRefute belongs to the wider protocol.
