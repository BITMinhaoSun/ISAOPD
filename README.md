<h1 align="center">
  <img src="assets/isa-owl-full.webp" width="192" alt="The ISA-Distill owl mixes evidence-seeking and fact-use scores above an open book."><br>
  ISA-Distill
</h1>

<p align="center"><strong>Same Trajectory, Different Knowledge: Information-State-Aware On-Policy Distillation for Search Agents</strong></p>

<p align="center">
  Minhao Sun<sup>1</sup> · Xian-Ling Mao<sup>1,†</sup> · Eric Tao<sup>2</sup> · Zi-Ao Ma<sup>1</sup> · Zhijing Wu<sup>1</sup><br>
  <sup>1</sup> Beijing Institute of Technology &nbsp; <sup>2</sup> Huawei &nbsp; <sup>†</sup> Corresponding author
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.01987">Paper</a> ·
  <a href="https://bitminhaosun.github.io/ISA-OPD/">Project page</a> ·
  <a href="https://huggingface.co/sunminhao/ISAOPD-Qwen2.5-3B">3B model weights</a> ·
  <a href="#results">Results</a> ·
  <a href="#citation">Citation</a>
</p>

The 3B checkpoint is available on Hugging Face. Our [core implementation](isa_sd/) is now public.
The full code will be released upon acceptance of the paper.

## Why does the student search?

Suppose a student is asked where A’s father was born. Its first search asks who A’s father is. A teacher that already knows the father’s identity can go straight to his birthplace and may give the student too little credit for that first search. **ISA-Distill** trains a search agent to seek evidence when a fact is missing and to use the fact when it can already recover it.

<p align="center">
  <a href="assets/intro.png"><img src="assets/intro.png" width="520" alt="The teacher can search for B’s birthplace immediately. The student first searches for the missing link between A and B."></a>
</p>

## How ISA-Distill works

<p align="center">
  <a href="assets/framework.png"><img src="assets/framework.png" width="100%" alt="A probe of the student’s pre-action state sets the weights for two teacher views. Both score the same sampled action to adjust its training credit."></a>
</p>

1. **Probe before the action.** Hide the value of a fact relevant to the next action. The frozen student samples answers from its saved context without retrieval. The likelihoods of those answers estimate how reliably it can recover the fact.
2. **Score the same action twice.** The fact-use view gives the teacher the fact. The evidence-seeking view gives it the information need with the value hidden. Both views score the action the student actually took.
3. **Weight the feedback.** High recoverability gives the fact-use score more weight. Low recoverability favors the evidence-seeking score. The weighted signal adjusts outcome-based credit on search-query and conclusion tokens during training. At inference, the student needs only the retrieval tool.

## Results

Across seven question-answering benchmarks, ISA-Distill improves macro-average exact match (EM) over EviSD by **1.3 percentage points at 3B** and **0.8 at 7B**. Each benchmark has equal weight in the average.

| Qwen2.5-Instruct | Method | NQ | TriviaQA | PopQA | HotpotQA | 2WikiMQA | MuSiQue | Bamboogle | Avg. EM (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | EviSD | 46.6 | 63.1 | 48.7 | 42.4 | 44.9 | 17.5 | 35.2 | 42.6 |
| 3B | ISA-Distill | 47.6 | 63.3 | 47.7 | 42.0 | 45.9 | 20.5 | 40.0 | **43.9** |
| 7B | EviSD | 48.9 | 66.5 | 48.6 | 46.6 | 48.6 | 21.6 | 49.6 | 47.2 |
| 7B | ISA-Distill | 50.3 | 67.1 | 48.8 | 47.1 | 49.9 | 22.4 | 50.4 | **48.0** |

**Where do the searches go?** At 7B, ISA-Distill uses fewer searches per single-hop question than EviSD (1.99 vs. 2.14) and more per multi-hop question (2.53 vs. 2.46). Across all evaluation questions, calls fall from 2.28 to 2.22 per question. [Explore the experiments](https://bitminhaosun.github.io/ISA-OPD/#results)

## Citation

<details>
<summary>BibTeX</summary>

```bibtex
@misc{sun2026sametrajectory,
  title = {Same Trajectory, Different Knowledge: Information-State-Aware On-Policy Distillation for Search Agents},
  author = {Minhao Sun and Xian-Ling Mao and Eric Tao and Zi-Ao Ma and Zhijing Wu},
  year = {2026},
  eprint = {2611.01987},
  archivePrefix = {arXiv},
  primaryClass = {cs.IR},
  doi = {10.48550/arXiv.2611.01987},
  url = {https://arxiv.org/abs/2611.01987}
}
```

</details>
