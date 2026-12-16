# MAD-libs
Study on the distribution of generated outputs from ***M***usicGen, ***A***CE-Step, ***D***iffRhythm, and ***L***yria

## Dependencies
Run `pip install -r requirements.txt` to install dependencies.

If you add a new dependency, please add it to one of the `requirements.txt` depending on which part(s) it's most relevant to.

`nltk` is a required dependency for prompt generation.
If you set `prompt_strategy.use_nltk_pos_tagger=true`, download the tagger once before running:
`python -c "import nltk; nltk.download('averaged_perceptron_tagger_eng')"`

## Hydra Pipeline

### Prompt Generation
There are 1-2 layers depending on your configuration:
1. **Base generator** (creates candidate prompts)
2. **Optional ranker** (over-generates then keeps the best/diverse subset)

Think of it like: `base strategy` -> maybe `rank` -> final prompts

### Base Generators

#### `blank`
Repeats one fixed string (by default, empty string)

Command:
`python3 run_prompts.py prompt_strategy=blank`

#### `keyword_mix`
Randomly mixes style, mood, and instrument words from small lists

Command:
`python3 run_prompts.py prompt_strategy=keyword_mix`

#### `madlibs` (w/ 3 diff internal modes)
Uses part-of-speech slots and then fills them with lexicon words. Modes are:

- **Original templates** (`induction_method=none`)
  Uses only the hand-written template list

  Command:
  `python3 run_prompts.py prompt_strategy=madlibs prompt_strategy.induction_method=none`

- **Induced templates** (`induction_method=templates`)
  Learns template structures from caption corpus, then samples from those learned templates

  Command:
  `python3 run_prompts.py prompt_strategy=madlibs prompt_strategy.induction_method=templates`

- **PCFG** (`induction_method=pcfg`)
  Learns a probabilistic grammar over POS sequences and then samples syntax from that grammar

  Command:
  `python3 run_prompts.py prompt_strategy=madlibs_pcfg`

#### `dependency_graph`
Builds lightweight dependency-role templates from captions (subject/object-ish roles around a root token), then resamples those templates

Command:
`python3 run_prompts.py prompt_strategy=dependency_graph`

#### `llm` (w/ 2 diff internal modes)
Uses an LLM directly. Modes are:

- **"Seed" generation** (`generation_mode=seed`)
  Asks the model for one prompt per request (basically unconditional/system-prompt-conditional prompt sampling)

  Command:
  `python3 run_prompts.py prompt_strategy=llm prompt_strategy.generation_mode=seed`

- **Caption alternates** (`generation_mode=caption_alternates`)
  For each source caption, generates `K` alternates by slotting and replacing. Output count is approximately `K * N`, where:
  - `K = prompt_strategy.alternates_per_caption`
  - `N = number of filtered source captions`

  Command:
  `python3 run_prompts.py prompt_strategy=llm prompt_strategy.generation_mode=caption_alternates`

### Ranked Wrappers
Rankers generate many candidates from a base strategy, score them with a caption-trained n-gram LM + diversity/repetition terms, then keep a diverse top subset

#### `ranked_madlibs`
Wraps `madlibs` base strategy

Default command:
`python3 run_prompts.py prompt_strategy=ranked_madlibs`

You can set `madlibs` configuration options with `prompt_strategy.base_strategy.*` for example:
`python3 run_prompts.py prompt_strategy=ranked_madlibs prompt_strategy.base_strategy.induction_method=none`

#### `ranked_dependency_graph`
Wraps a dependency-graph base strategy.

Command:
`python3 run_prompts.py prompt_strategy=ranked_dependency_graph`

### Typical Workflow

1. Generate prompts:
`python3 run_prompts.py prompt_strategy=madlibs`

2. Generate audio (reuses existing prompts file):
`python run_generation.py generator=musicgen`

3. Run analysis:
`python run_mir.py analysis_type=mir`

4. Run the GPU-heavy analysis pass:
`python run_mir.py analysis_type=gpu`

### Lyria
Lyria can be run with:
`python run_generation.py generator=lyria`

This generator uses the Google `google-genai` realtime music session under the hood and saves fixed-length `.wav` files for each prompt. Set either `GOOGLE_API_KEY` or `GEMINI_API_KEY` before running.

### MagentaRT
MagentaRT runs Magenta RealTime 3 (`mrt3_base`) locally with JAX:
`python run_generation.py generator=magentart`

It needs its own environment, `environment_magentart` (Python 3.12+):
`conda env create -f environment_magentart.yml`
`conda activate environment_magentart && uv pip install -r requirements-magentart.txt`

The checkpoint and resources are already in `generator.magenta_home`. These commands download them:
`mrt models init --a2a --download-path /dartfs/rc/lab/S/SinghN/shared/models/magenta_rt3`
`mrt checkpoints download mrt3_base --a2a --download-path /dartfs/rc/lab/S/SinghN/shared/models/magenta_rt3`

MRT3 is an audio-to-audio model that generates an accompaniment for an input track. Here it gets no track, so only the prompt steers it. With `prompt_strategy=blank`, add `generator.use_prompt=false`.

On the cluster, `experiments/generation/magentart.sh` generates for one prompt strategy on a GPU, then runs the MIR analysis. Submit it from the repo root; it adds `generator.use_prompt=false` for `blank` itself:
`sbatch --job-name=generate_sdd_magentart experiments/generation/magentart.sh sdd`

Its 12-hour limit covers `blank` and `sdd` on an H200. The other strategies have 10,000 text prompts, so add `--time=18:00:00` for them. To start on whichever H200 frees up first, add `--partition=h200,h200_preemptable`.

### YuE2
YuE2 runs [YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) locally with PyTorch:
`python run_generation.py generator=yue2`

It needs its own environment, `environment_yue2` (Python 3.12), and the `yue` submodule (YuE2's GitHub repo):
`git submodule update --init yue`
`conda env create -f environment_yue2.yml`
`conda activate environment_yue2 && uv pip install -r requirements-yue2.txt`

The model and decoder are already in `generator.checkpoint_dir`; they download there on first use.

The prompt is YuE2's style text. YuE2 first writes a score with a `Vocal` and an `Ins` part, and it sings the `Vocal` part even with empty lyrics. So by default the generator follows YuE2's instrumental workflow, from the `yue` submodule: it moves the `Vocal` notes into `Ins`, then generates the song from that score. YuE2 doesn't guarantee this removes all vocals. In 5 test clips, it cut the share of energy that demucs separates as vocals from 18–36% to 5–16%. Set `generator.instrumental=false` to let YuE2 sing. YuE2 has no length input: `generator.duration` forces that many seconds of tokens, cutting the song off there. Blank prompts leave the style empty, so `blank` needs no extra override.

On the cluster, `experiments/generation/yue2.sh` generates for one prompt strategy on a GPU, then runs the MIR analysis. Submit it from the repo root:
`sbatch --job-name=generate_sdd_yue2 experiments/generation/yue2.sh sdd`

On an H200 a 90 s clip takes about 35 s, so its 12-hour limit covers `sdd`. The strategies with 10,000 prompts take about 4 days, longer than the partition's 3-day limit.

### ACE Music
ACE Music runs [ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) locally. Its language model (in vLLM) plans each song and writes its music tokens, and a DiT and an audio decoder (in PyTorch) turn them into audio:
`python run_generation.py generator=acemusic`

It needs its own environment, `environment_acemusic` (Python 3.12):
`conda env create -f environment_acemusic.yml`
`conda activate environment_acemusic && uv pip install -r requirements-acemusic.txt`

The models are already in `generator.checkpoint_dir`. This command downloads them:
`hf download ACE-Music/ACE-Music-V1-Flash lm/ dit/ decoder/ --revision 24af681c6be59f85cca8213a898de2e0b854ea04 --local-dir /dartfs/rc/lab/S/SinghN/shared/models/acemusic_v1_flash`

The prompt is ACE Music's caption, and the lyrics are empty, so the clips are instrumental. ACE Music refuses an empty caption, so blank prompts get `generator.blank_caption` instead: `NO USER INPUT`, the marker ACE-Step 1.5 uses when there is no user input. The language model first writes a plan with its own caption, tempo, key and length, which the generator saves as `plan.txt` beside each clip. `generator.params.duration` (90 s) goes into the plan, and the model can end the song a little earlier. Set `generator.params.abc=true` to have it write a score first, as in ACE Music's benchmarks.

On the cluster, `experiments/generation/acemusic.sh` generates for one prompt strategy on a GPU, then runs the MIR analysis. Submit it from the repo root:
`sbatch --job-name=generate_sdd_acemusic experiments/generation/acemusic.sh sdd`

On an H200 the models take about 8 minutes to load and warm up, then a 90 s clip takes about 12 s, so its 12-hour limit covers `sdd`. The strategies with 10,000 prompts take about 33 hours: add `--time=2-00:00:00`.

## Formatting
Please format code contributions by running `ruff format`.

## Testing
Please run the pytest suite with `PYTHONPATH=. pytest`.
