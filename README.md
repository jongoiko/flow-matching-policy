# Flow Matching Policy

<p align="center">
    <img src="media/pusht_1.gif" alt="Push-T" width="30%"/>
    <img src="media/lift_1.gif" alt="Lift" width="30%"/>
    <img src="media/can_1.gif" alt="Can" width="30%"/>
</p>
<p align="center">
    <img src="media/square_1.gif" alt="Square" width="30%"/>
    <img src="media/tool_hang_1.gif" alt="Tool Hang" width="30%"/>
    <img src="media/transport_1.gif" alt="Transport" width="30%"/>
</p>

Flow matching [[2]](#2) has become a popular generative modeling method for robot learning \[[6](#6), [7](#7), [8](#8)\].
This repo implements behavior cloning using flow matching and action chunking.
We train and evaluate policies on [robomimic](https://robomimic.github.io/) [[3]](#3) and Push-T, obtaining results competitive with Diffusion Policy [[1]](#1).

In particular, the repo implements:
- Flow matching policies with either an MLP or a conditional 1D UNet (using FiLM conditioning [[9]](#9)) velocity predictor;
- Action chunking, _i.e._ predict a chunk of future actions, execute part of the chunk, then replan [[4]](#4);
- A plain MSE regression policy as a baseline;
- Optional 6D rotation representation for actions [[5]](#5), exponential moving average (EMA) of weights and mixed-precision training;
- Evaluation in simulation during training (success rate, reward, rollout videos), logged to [Weights & Biases](https://wandb.ai/).

The repo supports low-dimensional state-based policies (_i.e._ no vision-based policies as of yet).

## Results

We follow the evaluation protocol of Diffusion Policy [[1]](#1).
For the five robomimic tasks (Lift, Can, Square, Tool Hang and Transport, proficient-human demonstrations, low-dimensional observations) the target metric is success rate; for Push-T it is the target area coverage.
Each policy is trained with 3 seeds and evaluated on 50 episodes every 100 epochs.
Each entry reads `best/average`, where `best` is the score of the best-performing checkpoint of each seed, averaged over the 3 seeds, and `average` is the average of the last 10 checkpoints of each seed, averaged over the 3 seeds (for a total of 1500 rollouts).

| | Lift | Can | Square | Transport | Tool Hang | Push-T |
|---|---|---|---|---|---|---|
| Flow Matching Policy | 1.00/1.00 | 1.00/0.97 | 0.96/0.90 | 0.84/0.74 | 0.71/0.52 | 0.98/0.95 |
| Diffusion Policy | 1.00/0.98 | 1.00/0.96 | 1.00/0.93 | 0.94/0.82 | 0.50/0.30 | 0.95/0.91 |

Diffusion Policy numbers are taken from the paper (CNN variant, state observations).
Note that Diffusion Policy saves checkpoints every 50 epochs, whereas we evaluate every 100 epochs.

### Training curves

The curves below show the success rate (except for Push-T, where we show target area coverage) of each of the 3 seeds over training epochs, evaluated on 50 episodes every 100 epochs.

<p align="center">
    <img src="media/pusht.png" alt="Push-T training curves" width="45%"/>
    <img src="media/robomimic_lift.png" alt="Lift training curves" width="45%"/>
</p>
<p align="center">
    <img src="media/robomimic_can.png" alt="Can training curves" width="45%"/>
    <img src="media/robomimic_square.png" alt="Square training curves" width="45%"/>
</p>
<p align="center">
    <img src="media/robomimic_tool_hang.png" alt="Tool Hang training curves" width="45%"/>
    <img src="media/robomimic_transport.png" alt="Transport training curves" width="45%"/>
</p>

## Training

The script `train_all.sh` trains all policies (every task and seed) with the hyperparameters listed [below](#hyperparameters).
It is strongly recommended to run everything with [uv](https://docs.astral.sh/uv/) to automatically install all dependencies.
Datasets are downloaded automatically on the first run.

To train a single policy, use `src/imitation/train.py`:

```
usage: src/imitation/train.py [-h] [OPTIONS] [{policy:mse-policy,policy:flow-policy}]

Train a behavior cloning policy.

╭─ options ──────────────────────────────────────────────────────────────────────────────────────────────╮
│ -h, --help              show this help message and exit                                                │
│ --task {pusht,robomimic/lift,robomimic/can,robomimic/square,robomimic/tool_hang,robomimic/transport}   │
│                         The task that the policy is trained and evaluated on. (default: pusht)         │
│ --data-dir PATH         The path to download the dataset to. (default: data)                           │
│ --checkpoint {None}|PATH                                                                               │
│                         Path of checkpoint to resume training from. If not provided, a policy is       │
│                         trained from scratch. (default: None)                                          │
│ --pred-chunk-size INT   The predicted action chunk size. Must be >= exec_chunk_size. (default: 8)      │
│ --exec-chunk-size INT   The executed action chunk size. Must be <= pred_chunk_size. (default: 8)       │
│ --obs-horizon INT       The horizon of past observations/states to pass as input to the policy.        │
│                         (default: 1)                                                                   │
│ --rot-to-6d {True,False}                                                                               │
│                         Whether to convert the 3D rotation component of the action space to the 6D     │
│                         representation of Zhou et al. (default: False)                                 │
│ --use-ema {True,False}  Whether to use an Exponential Moving Average (EMA) of model weights for policy │
│                         evaluation. (default: False)                                                   │
│ --use-amp {True,False}  Whether to use Automatic Mixed Precision (AMP) during training. (default:      │
│                         True)                                                                          │
│ --batch-size INT        The batch size. (default: 512)                                                 │
│ --lr FLOAT              The AdamW learning rate. (default: 0.0003)                                     │
│ --lr-warmup-steps INT   The number of learning rate warmup steps. (default: 500)                       │
│ --weight-decay FLOAT    The AdamW weight decay. (default: 0.0)                                         │
│ --hidden-dims (INT,...)                                                                                │
│                         The number and size of hidden layers: if using an MLP, then these are the      │
│                         hidden layer sizes, and if using a 1D UNet, these are the downsampling         │
│                         dimensions. (default: '(256, 256, 256)')                                       │
│ --num-epochs INT        The number of epochs to train for. (default: 3000)                             │
│ --num-eval-episodes INT                                                                                │
│                         How many episodes to run at each policy evaluation. (default: 50)              │
│ --eval-interval INT     How often to run evaluation, measured in training epochs. (default: 1000)      │
│ --num-video-episodes INT                                                                               │
│                         How many videos to record during evaluation. (default: 5)                      │
│ --video-size (INT,INT)  The size of recorded rollout videos. (default: '(256, 256)')                   │
│ --log-interval INT      How often to log training metrics, measured in training steps. (default: 200)  │
│ --seed INT              Random seed. (default: 42)                                                     │
│ --wandb-project STR     WandB project name. (default: imitation-mse-flow)                              │
│ --exp-name {None}|STR   Experiment name suffix for logging and WandB. (default: None)                  │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ subcommands ──────────────────────────────────────────────────────────────────────────────────────────╮
│ The policy type -- either MSE or flow. (default: policy:mse-policy)                                    │
│   • policy:mse-policy   MSE (mean squared error) policy.                                               │
│   • policy:flow-policy  Flow policy.                                                                   │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────╯
```

The policy-specific options are available by running `uv run src/imitation/train.py policy:flow-policy --help`.
For example, to train a flow policy with the hyperparameters of the [table below](#hyperparameters) on Transport:

```shell
uv run src/imitation/train.py \
    --task robomimic/transport --seed 0 \
    --pred-chunk-size 16 --exec-chunk-size 8 --obs-horizon 2 \
    --rot-to-6d True --use-ema True \
    --batch-size 256 --lr 0.0001 --lr-warmup-steps 500 --weight-decay 1e-6 \
    --num-epochs 4500 --eval-interval 100 \
    --hidden-dims "(256, 512, 1024)" \
    policy:flow-policy --policy.architecture unet \
    --policy.conv-kernel-size 5 --policy.time-embed-dim 256
```

Training metrics, evaluation results and rollout videos are logged to Weights & Biases, and a checkpoint is saved after every evaluation.

### Hyperparameters

We use the same hyperparameters across tasks for simplicity.

| Hyperparameter | Value |
|---|---|
| `batch_size` | 256 |
| `eval_interval` | 100 |
| `exec_chunk_size` | 8 |
| `hidden_dims` | (256, 512, 1024) |
| `lr` | 0.0001 |
| `lr_warmup_steps` | 500 |
| `num_epochs` | 4500 |
| `num_eval_episodes` | 50 |
| `obs_horizon` | 2 |
| `policy.architecture` | unet |
| `policy.cond_predict_scale` | True |
| `policy.conv_kernel_size` | 5 |
| `policy.flow_num_steps` | 10 |
| `policy.groupnorm_n_groups` | 8 |
| `policy.time_embed_dim` | 256 |
| `pred_chunk_size` | 16 |
| `rot_to_6d` | True |
| `use_amp` | True |
| `use_ema` | True |
| `weight_decay` | 1e-06 |

`rot_to_6d` only applies to the robomimic tasks (Push-T actions contain no 3D rotations).

## Action chunking with flow matching

Instead of predicting a single action, the policy predicts a *chunk* of $`H`$ future actions (`--pred-chunk-size`) from the last $`O`$ observations $`\mathbf{o}_t`$ (`--obs-horizon`).
Only the first $`E \le H`$ actions of the chunk are executed (`--exec-chunk-size`) before the policy is queried again, which allows temporally consistent behavior while still reacting to new observations.

Let $`\mathbf{A}_t \in \mathbb{R}^{H \times d_a}`$ be a demonstrated action chunk and $`\mathbf{A}_{t,0} \sim \mathcal{N}(0, I)`$ be noise of the same shape.
We sample a flow matching timestep $`\tau \sim \mathcal{U}(0, 1)`$ (with $`\tau = 0`$ being noise and $`\tau = 1`$ data) and define the interpolation $`\mathbf{A}_{t,\tau} = \tau \mathbf{A}_t + (1 - \tau) \mathbf{A}_{t,0}`$.
We then train a network $`v_\theta`$ to predict the velocity that moves $`\mathbf{A}_{t,\tau}`$ toward $`\mathbf{A}_t`$, using the flow matching loss [[2]](#2)

$$\mathcal{L}_{\text{FM}}(\theta) = \frac{1}{B} \sum_{j=1}^{B} \left\| v_\theta\big(\mathbf{o}_t^{(j)}, \mathbf{A}_{t,\tau}^{(j)}, \tau^{(j)}\big) - \big(\mathbf{A}_t^{(j)} - \mathbf{A}_{t,0}^{(j)}\big) \right\|_2^2.$$

At inference time, we sample initial noise $`\mathbf{A}_{t,0} \sim \mathcal{N}(0, I)`$ and integrate the ODE

$$\frac{d\mathbf{A}_{t,\tau}}{d\tau} = v_\theta(\mathbf{o}_t, \mathbf{A}_{t,\tau}, \tau)$$

from $`\tau = 0`$ to $`\tau = 1`$ using Euler integration:

$$\mathbf{A}_{t,\tau + \frac{1}{n}} = \mathbf{A}_{t,\tau} + \frac{1}{n} \cdot v_\theta(\mathbf{o}_t, \mathbf{A}_{t,\tau}, \tau),$$

which is repeated $`n`$ times from $`\tau = 0`$ to $`\tau = 1`$ to obtain $`\mathbf{A}_{t,1}`$, where $`n`$ is the number of integration steps (`--policy.flow-num-steps`, 10 by default).
$`\mathbf{A}_{t,1} = \mathbf{A}_t`$ is the final action chunk, of which the first $`E`$ actions are executed in open loop.
Observations and actions are normalized to $`[-1, 1]`$ feature-wise using the dataset statistics.

## More trained policy rollouts

### Push-T

<p align="center">
    <img src="media/pusht_2.gif" alt="Push-T rollout 1" width="30%"/>
    <img src="media/pusht_3.gif" alt="Push-T rollout 2" width="30%"/>
    <img src="media/pusht_4.gif" alt="Push-T rollout 3" width="30%"/>
</p>

### Lift

<p align="center">
    <img src="media/lift_2.gif" alt="Lift rollout 1" width="30%"/>
    <img src="media/lift_3.gif" alt="Lift rollout 2" width="30%"/>
    <img src="media/lift_4.gif" alt="Lift rollout 3" width="30%"/>
</p>

### Can

<p align="center">
    <img src="media/can_2.gif" alt="Can rollout 1" width="30%"/>
    <img src="media/can_3.gif" alt="Can rollout 2" width="30%"/>
    <img src="media/can_4.gif" alt="Can rollout 3" width="30%"/>
</p>

### Square

<p align="center">
    <img src="media/square_2.gif" alt="Square rollout 1" width="30%"/>
    <img src="media/square_3.gif" alt="Square rollout 2" width="30%"/>
    <img src="media/square_4.gif" alt="Square rollout 3" width="30%"/>
</p>

### Tool Hang

<p align="center">
    <img src="media/tool_hang_2.gif" alt="Tool Hang rollout 1" width="30%"/>
    <img src="media/tool_hang_3.gif" alt="Tool Hang rollout 2" width="30%"/>
    <img src="media/tool_hang_4.gif" alt="Tool Hang rollout 3" width="30%"/>
</p>

### Transport

<p align="center">
    <img src="media/transport_2.gif" alt="Transport rollout 1" width="30%"/>
    <img src="media/transport_3.gif" alt="Transport rollout 2" width="30%"/>
    <img src="media/transport_4.gif" alt="Transport rollout 3" width="30%"/>
</p>

## Acknowledgements and references

- Thanks to [Quentin Rouxel](https://leph.io/quentinrouxel/) for his advice on training flow matching policies for imitation learning.
- [CS 185/285 at UC Berkeley](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/), especially [Homework 1](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw1.pdf).
- The 1D conditional UNet and the EMA implementation are adapted from the [Diffusion Policy codebase](https://github.com/real-stanford/diffusion_policy).
- The rotation conversion code is adapted from [PyTorch3D](https://github.com/facebookresearch/pytorch3d).
- Push-T is evaluated with [gym-pusht](https://github.com/huggingface/gym-pusht), and the robomimic tasks with [robomimic](https://github.com/ARISE-Initiative/robomimic) / [robosuite](https://robosuite.ai/).


<a id="1">[1]</a>
Chi, Cheng, et al. "Diffusion policy: Visuomotor policy learning via action diffusion." The International Journal of Robotics Research (2023).

<a id="2">[2]</a>
Lipman, Yaron, et al. "Flow matching for generative modeling." arXiv preprint arXiv:2210.02747 (2022).

<a id="3">[3]</a>
Mandlekar, Ajay, et al. "What matters in learning from offline human demonstrations for robot manipulation." arXiv preprint arXiv:2108.03298 (2021).

<a id="4">[4]</a>
Zhao, Tony Z., et al. "Learning fine-grained bimanual manipulation with low-cost hardware." Robotics: Science and Systems (RSS), 2023.

<a id="5">[5]</a>
Zhou, Yi, et al. "On the continuity of rotation representations in neural networks." Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019.

<a id="6">[6]</a>
Black, Kevin, et al. "$\pi_0 $: A Vision-Language-Action Flow Model for General Robot Control." arXiv preprint arXiv:2410.24164 (2024).

<a id="7">[7]</a>
Ding, Haoran, et al. "Fast and Robust Visuomotor Riemannian Flow Matching Policy." arXiv preprint arXiv:2412.10855 (2024).

<a id="8">[8]</a>
Rouxel, Quentin, et al. "Flow matching imitation learning for multi-support manipulation." 2024 IEEE-RAS 23rd International Conference on Humanoid Robots (Humanoids). IEEE, 2024.

<a id="9">[9]</a>
Perez, Ethan, et al. "Film: Visual reasoning with a general conditioning layer." Proceedings of the AAAI conference on artificial intelligence. Vol. 32. No. 1. 2018.
