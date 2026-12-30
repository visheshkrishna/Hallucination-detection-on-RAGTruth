# Hallucination detection on RAGTruth

Does a hallucination detector read the answer, or does it only recognise the type of task?

This project tests simple detectors on [RAGTruth](https://github.com/ParticleMedia/RAGTruth), a public dataset of 17,790 labelled responses from language models. It covers question answering, summarization and data-to-text.

## Main results

Full data: 15,090 training and 2,700 test responses.

| Model | Overall macro F1 | Within-task macro F1 | Missed | False alarms |
| --- | --- | --- | --- | --- |
| Always answer "clean" | 0.394 | 0.383 | 943 | 0 |
| Task-only rule | 0.718 | 0.426 | 364 | 321 |
| Response only | 0.739 | 0.602 | 344 | 286 |
| Response + comparison with source | 0.777 | 0.687 | 278 | 267 |
| Same + least supported sentence | 0.781 | 0.689 | 283 | 250 |

- **An overall score can mislead.** A rule that never reads the response scores 0.718. Dubanowska et al. (2025) already reported this problem on RAGTruth, and these results agree with theirs.
- **Comparing the response with its source helps.** Overall macro F1 rises by 0.038 (95% range 0.024 to 0.052).
- **Summaries are the weak point.** The comparison model catches 91.4% of hallucinations in data-to-text responses, but only 22.5% in summaries.
- **Checking the least supported sentence gave no clear gain.** The change was 0.004 (-0.002 to 0.010).

Smaller run: 1,200 training and 600 test responses.

| Model | Overall macro F1 | Within-task macro F1 | Missed | False alarms |
| --- | --- | --- | --- | --- |
| Task-only rule | 0.718 | 0.426 | 81 | 71 |
| Response only | 0.729 | 0.478 | 83 | 61 |
| Response + comparison with source | 0.748 | 0.602 | 62 | 78 |
| Sentence-BERT, by sentence | 0.648 | 0.498 | 64 | 141 |
| DeBERTa-v3 NLI, by sentence | 0.612 | 0.538 | 62 | 167 |
| Hybrid of all signals | 0.766 | 0.649 | 54 | 77 |

"Within-task" means macro F1 is calculated inside each task and then averaged.

## Set up

You need Python 3.10 or newer and about 5 GB of free disk space.

    python -m venv venv
    source venv/bin/activate          (Windows: venv\Scripts\activate)
    pip install -r requirements.txt

## Run the full-data experiments

    python step1_get_data.py --train 15090 --test 2700
    python step2_word_models.py
    python step4_is_it_real.py task_only response_only
    python step4_is_it_real.py response_only with_context
    python step5_worst_sentence.py

Rename the `results` folder to `results_full` before the next run, or it will be overwritten.

## Run the smaller experiments with language models

    python step1_get_data.py --seed 42
    python step2_word_models.py
    python step3_transformers.py
    python step4_is_it_real.py with_context hybrid

Step 3 takes about 30 minutes on a 4-core computer. If you change the seed, first delete `results/scores_train.npz` and `results/scores_test.npz`.

## Files

| File | What it does |
| --- | --- |
| `step1_get_data.py` | Downloads RAGTruth and picks the sample |
| `step2_word_models.py` | Runs the task-only rule and the word models |
| `step3_transformers.py` | Runs Sentence-BERT, DeBERTa-v3 NLI and the hybrid |
| `step4_is_it_real.py` | Tests whether the gap between two models could be chance |
| `step5_worst_sentence.py` | Tests the least-supported-sentence idea |

## Limits

- One dataset, one main run, and small language models used as released.
- The idea for step 5 came from errors in the same test set, so a fair test needs fresh data.
- RAGTruth also marks some statements that may be true but are not in the source.


## References

- Niu et al. (2024). [RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models](https://arxiv.org/html/2401.00396v2). ACL 2024.
- Dubanowska et al. (2025). [Representation-based Broad Hallucination Detectors Fail to Generalize Out of Distribution](https://aclanthology.org/2025.findings-emnlp.952.pdf). Findings of EMNLP 2025.
