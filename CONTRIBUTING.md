# Contributing

The README tables, `references.bib` and the taxonomy figure are generated, so edit the data files instead.

## Add a paper

1. Add an entry to the right category in [`data/papers.yaml`](data/papers.yaml). Papers appear in file order, roughly oldest first:

   ```yaml
   - name: LISA
     title: 'LISA: Reasoning Segmentation via Large Language Model'
     authors: [Xin Lai, Zhuotao Tian, Yukang Chen, Yanwei Li, Yuhui Yuan, Shu Liu, Jiaya Jia]
     venue: CVPR            # use arXiv for preprints
     year: 2024
     arxiv: '2308.00692'    # or url: for papers that are not on arXiv
     code: https://github.com/dvlab-research/LISA
     summary: One sentence on the key idea.
   ```

   Leave out `code` if nothing has been released. If the repository exists but holds no code, use `repo_without_code`.

2. Rebuild and test:

   ```bash
   pip install -e ".[dev]"
   python scripts/build.py
   python scripts/check_links.py
   pytest
   ```

3. Open a pull request with the data file and the regenerated files.

## Add or fix a benchmark result

Edit the CSV files in [`data/`](data). Take numbers from the method's own paper and fill in `source`. Check the split (val or test) and the metric (gIoU or cIoU), because papers often mix them.

## Scope

The list covers methods that use a large language or vision-language model to segment images or videos, along with the datasets and benchmarks used to evaluate them.
