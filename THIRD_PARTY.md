# Licences

| Part | Licence |
|---|---|
| Code by the author | MIT ([LICENSE](LICENSE)) |
| Paper (`paper/paper.pdf`), figures, question-and-answer items and result files | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Example sentences taken from WordNet 3.0, in the data and result files | [WordNet licence](licenses/WordNet-LICENSE.txt), Princeton University |
| WPR functions `symmetrize_and_selfloop` and `sparse_sinkhorn_sequence_topk` | [Apache 2.0](licenses/Apache-2.0.txt), from [aailab-kaist/WPR](https://github.com/aailab-kaist/WPR) at commit `da78884` |

The WPR functions are copied into `experiments/x1b_wpr_epsilon/modal_x1b.py` and
`experiments/x4_leash_comparison/wpr_verbatim.py`. The only change is that `import torch` is inside each function.

OTPO's weighting is our own implementation, following the released code at
[Mimasss2/OTPO](https://github.com/Mimasss2/OTPO), commit `fb909ae`. No OTPO source files are included.
No model weights are included; each model has its own licence on Hugging Face.
