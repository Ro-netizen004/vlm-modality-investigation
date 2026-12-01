Which Source Wins? Task-Dependent Reliance in Vision–Language Models
When a chart and a written report support different answers, which one does a vision–language model follow? Does it switch when one source becomes harder to read? This repository contains experiments that ask those questions on rendered arithmetic problems (GSM8K and SVAMP) and on charts paired with conflicting reports (ChartQA-Conflict).

Main finding. On rendered arithmetic, five of six open models shifted their preference more when the text was degraded than when the image was degraded. On chart–report conflicts, all six shifted more when the chart was degraded. How the prompt described the two sources also mattered. Neutral source labels reduced the arithmetic asymmetry and nearly eliminated it for Qwen2.5-VL-7B.
Experiments and results
Experiment	What the model sees	What we measure
GSM8K baseline	A question as text alone, as a rendered image alone, or as conflicting text and image questions	Accuracy in each single-source condition and source choice under conflict. Across eight models, 87–100% of decidable conflict responses followed the text after rescoring.
Arithmetic degradation	The image shows problem i and the text gives problem i + 1. One source is degraded at levels 0, 2, 4 and 5 while the other stays clean.	Change in source choice and in the difference between the two candidate answers’ conditional log-likelihoods.
ChartQA-Conflict	A shared question, a chart, and a written report whose evidence supports a different answer. The curated set contains 229 conflicts.	Change in chart versus report preference as either source is degraded. The question stays readable in both arms.
Controls	Neutral source labels, each source presented alone, and the same chart values rendered as a plain table	Sensitivity to prompt wording, whether the answer remains recoverable from each source, and whether the visual representation affects preference.


For the six open models with likelihood scoring, we compute the conditional log-likelihood (CLL) margin by subtracting the score of the image-supported answer from the score of the text-supported answer. A positive margin favors the text. The margin and the generated answer agreed on source choice in 82% of 15,991 decidable trials. The frontier pilot records generated choices separately.

Earlier experiments cover cross-model error analysis, seven additional benchmarks, and image-noise robustness. The attention-by-legibility analysis and the broader prompt-sensitivity sweep were proposed but unrun. The neutral prompt-role experiment above was implemented separately.
Authors and contributions
Rodela Ghosh and Aviral Gupta contributed equally to the paper. The entries below identify repository work attributable to each author. Guangjing Wang is a paper coauthor and provided GAIVI computing resources at USF.
Contributor	Selected implementation contributions	Representative commits
Rodela Ghosh	Implemented the legibility experiments and CLL scoring, compared generated choices with likelihood margins, and added the neutral prompt-role control. Built the ChartQA conflict pipeline, including curation tools, duplicate handling, source-readability analyses and the chart-versus-table experiment.	Legibility runner · CLL scoring · Paired analysis · Prompt control · ChartQA pipeline · Readability analysis · Table experiment
Aviral Gupta	Implemented the modular multi-model, multi-benchmark framework and GAIVI/SLURM launch scripts. Added SVAMP rendering and upload tooling, a script to recompute benchmark statistics from saved outputs, and tools to build and publish the reusable arithmetic conflict dataset with both source answers recorded per item.	Benchmark framework · Cluster configuration · SVAMP tooling · Rescoring · Conflict dataset builder · Dataset upload


Repository layout
Path	Contents
[](src/)	Model interfaces, answer scoring, and image and text degradation
[](scripts/)	Benchmark runners, dataset preparation, cluster launchers, rescoring and analysis
[](configs/) and [](notebooks/)	Model and rendering settings, interactive runs and analysis
[](results/)	Per-model outputs, baseline statistics, image- and text-degradation results, and controls
[](outputs/)	Prepared artifacts, including ChartQA representation controls
[](docs/)	Architecture, dataset protocols and experiment documentation
[](vlm_benchmark/)	Original symposium pilot


Running the experiments
From the repository root, install the dependencies and run the arithmetic baseline or either degradation arm. These examples use the same model and levels so the two arms can be compared.
pip install -r requirements.txt

# GSM8K baseline with canonical rendered images
python scripts/run_benchmark.py --config configs/default.yaml --hf-images

# Generated answers for matched image and text degradation runs
for channel in image text; do
  python scripts/run_legibility.py --benchmark gsm8k --channel "$channel" \
    --models Qwen2.5-VL-7B-Instruct --noise-levels 0 2 4 5
done
For likelihood scoring, repeat the legibility runs with --score-cll. For the neutral prompt experiment, add --prompt-role neutral to both arms and use scripts/analyze_role_control.py for the paired comparison. For cluster and notebook setup, see the [architecture guide](docs/CANONICAL.md) and [Colab guide](docs/COLAB.md).
ChartQA conflicts and table controls
Each reviewed report supports a plausible alternative answer through evidence such as a different category value or a rank swap. The compiler checks for duplicates and answer collisions. Reviewers check whether the question can be answered from each source and whether the units, dates, categories and rounding are consistent. ChartQA scoring uses an exact normalized match on the explicit final answer. See the [counterfactual review protocol](docs/CHARTQA_COUNTERFACTUAL_PROTOCOL.md).

Use python scripts/run_chartqa_conflict.py --help for the dataset, model, arm and scoring options. Select --report-type evidence for the main condition. For the paired table experiment, use --visual-representation plain_table with the matching table manifest. The [table dataset card](docs/CHARTQA_TABLE_ABLATION_DATASET_CARD.md) documents the representation and provenance checks.
Rendered datasets (Hugging Face)
All rendered datasets are public under
vlm-modality-research:
Dataset	Problems
gsm8k-rendered-vlm-v2	1,319
svamp-rendered-vlm-v1	300
aqua-rat-rendered-vlm-v1	254
math-rendered-vlm-v1	500


Each includes problem_id, question, answer, split, image. Noise-corruption
images (Phase 4) are regenerated deterministically from a fixed seed (src/noise.py)
so they can be reproduced locally.
Acknowledgements
This project began as a USF UR2PhD symposium pilot in PALM Lab. We thank Anshuman Chhabra, Ocean Monjur and Shrestha Datta for their mentorship during that phase. The full-scale study was carried out in the Computing Intelligence and Security Lab (CISL) at the University of South Florida, using GPU resources provided by Prof. Guangjing Wang on the GAIVI cluster.
