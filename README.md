# Do optimal transport costs separate antonyms from paraphrases?

Code, data and saved results for the paper
**"Testing Whether Optimal Transport Costs in Preference Alignment Separate Antonyms from Paraphrases"**
by Tarun Kashyap: [read the paper](paper/paper.pdf). This is a preprint and has not been peer reviewed.

## The question

Some methods for aligning language models use optimal transport, with costs taken from the model's own embeddings or
hidden states. If such a cost is meant to keep changes in meaning small, then changing "the correct answer" to "the
incorrect answer" should cost more than changing it to "the right answer". We test whether it does.

## Main results

- A cost on last-layer hidden states ranks the antonym no higher than a paraphrase in 21% to 37% of dictionary
  sentences (random ordering: 48%) and in 6% to 23% of short answers to questions (random ordering: 39%).
- Other words of the same category are misranked far less often than antonyms.
- In our tests, none of WPR, OTPO and PLOT separates the two changes reliably.
- We did not find out whether this affects trained models: our training experiments were inconclusive.

## Folders

| Folder | Content | In the paper |
|---|---|---|
| `paper/` | The paper, and `paper_numbers.py`, which recomputes its main numbers | – |
| `experiments/x3_sentence_study` | Main study on six models | Section 4 |
| `experiments/x5_frequency_check` | Word-frequency control | Section 4 |
| `experiments/x7_reviewer_checks` | Simpler distances, cosine, OTPO position, PLOT, WPR on six models | Section 4 |
| `experiments/x8_realistic_prompts` | Answers to questions | Section 4 |
| `experiments/x4_leash_comparison` | Transport compared with KL divergence | Section 4 |
| `experiments/x9_free_analyses`, `x10_otpo_reg_and_sisters` | Extra analyses; OTPO at 0.1; words of the same category | Section 4, appendix |
| `experiments/x1_*`, `x1b_*`, `x2_plot`, `pilot_*` | Pilots and first method checks | Appendix |
| `experiments/training_test_*` | Inconclusive training experiments | Appendix |

Each experiment has a README with its decision rule, written before the run, and its result. These are working notes and
use some shorthand: a "trap" is a misranked antonym, a "flip" is an antonym substitution and the "leash" is the
divergence penalty. "X6" was a planned hand check of the labels that was dropped before any rating.

## Reproduce

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The numbers can be recomputed from the saved results without a GPU:

```bash
cd experiments
uv sync --python 3.12
uv run python ../paper/paper_numbers.py
```

The locked environment includes `mlx-lm`, which was used on a Mac with Apple silicon. The large runs used
[Modal](https://modal.com) with L4 GPUs; you need your own account, for example:

```bash
uv run modal run x3_sentence_study/modal_x3.py
```

The scripts also write progress files to `dashboard/data/`, which can be ignored.

## Use of AI tools

AI tools contributed substantially to this work, including the audit, experimentation, code, and analysis. The paper's section
"Use of AI Tools" gives the details. The author is responsible for all content. The labels come from a language inference model and were not checked by human annotators.

## Licence and citation

Code is MIT and the paper and new data are CC BY 4.0. Some parts have other licences: see [THIRD_PARTY.md](THIRD_PARTY.md).
To cite, see [CITATION.cff](CITATION.cff).
