# Quality tests

Speed work changes rounding, kernels and formats. These two tools say whether
it changed the answers.

| Tool | Question it answers | Time for Qwen4-35B-A3B on a 12 GB laptop card |
| --- | --- | --- |
| `kld.py` | How far did the probabilities move from the original model? Sees small damage first. | 2-4 minutes, `full` about an hour |
| `tasks.py` | Are the answers still right? Does long thinking loop? | about 10 minutes |

## Against the original model: `kld.py`

It needs a reference: conversations the full-precision model wrote, with its
probabilities. [basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2)
has them for several models; take the `*_assistant.safetensors` file of the
model's folder. Nothing is downloaded for you. So far it scores the models of
the Qwen runtime.

```sh
python tools/quality/kld.py run before.npz --ref REF.safetensors -- MODEL.gguf --context 34000
FLYWEIGHT_FP4_ACTIVATIONS=0 python tools/quality/kld.py run after.npz --ref REF.safetensors -- MODEL.gguf --context 34000
python tools/quality/kld.py compare before.npz after.npz
```

Everything after `--` goes to the loader as it would to `flyweight serve`. With
drafting on, `--window 4` scores through the pass that checks drafts.

- **`--slice`**: `quick` is 21 short conversations, `long` the 7 from 8,000 to
  32,000 tokens, `standard` both, `full` all 417. Damage to long prompts does
  not show in the short ones: always run `standard` before a release.
- **Read the verdict, not the digits.** A change counts when it is more than
  two error bars from zero. Run one setup twice to see the noise: which experts
  sit on the GPU changes the rounding.
- **"WRONG PICKS"** means the engine chose a word that was not its own best
  one. That is a bug whatever the KLD says.

## Right answers: `tasks.py`

Start the server as you use it, then:

```sh
python tools/quality/tasks.py run before.json --url http://127.0.0.1:8080
python tools/quality/tasks.py compare before.json after.json
```

Maths, code that is run against tests, formatting rules, tool calls, facts from
a conversation that grows turn by turn, and long thinking at the end of that
conversation, watched for loops. `--only`, `--count`, `--turns` and `--thoughts`
set how much; both runs need the same settings.

These are few questions, so only large damage shows: use `kld.py` to judge a
kernel or a format. Code the model writes runs on your machine, in a process
that cannot open files, start programs or use the network.
