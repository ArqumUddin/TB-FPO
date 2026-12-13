"""Records what the FPO++ authors' own loss code returns, for tests/test_fpopp.py.

This needs PyTorch and a clone of https://github.com/amazon-far/fpo-control, which
the project does not. It only has to be run again if the reference changes:

    python scripts/make_fpopp_reference.py path/to/fpo-control tests/data/fpopp_reference.npz
"""

import subprocess
import sys
import textwrap
import types

import numpy as np
import torch

repo, out = sys.argv[1], sys.argv[2]
pkg = f"{repo}/isaaclab_experiments/isaaclab_fpo/isaaclab_fpo"
# The package imports Isaac Lab on load. Only these two files are needed, and
# only this helper from the rest of the package.
utils = types.ModuleType("isaaclab_fpo.utils")
utils.resolve_nn_activation = lambda n: {"elu": torch.nn.ELU()}[n]
sys.modules["isaaclab_fpo"] = types.ModuleType("isaaclab_fpo")
sys.modules["isaaclab_fpo.utils"] = utils
ns = {"__name__": "authors_actor_critic"}
exec(compile(open(f"{pkg}/modules/actor_critic.py").read(), "actor_critic.py", "exec"), ns)
src = open(f"{pkg}/algorithms/fpo.py").read()
ste = src[src.index("def clamp_ste"):]
ste = ste[:ste.index("\n\n\n")]
body = src[src.index("            # Clamp CFM losses symmetrically"):]
end = body.index('            else:\n                raise ValueError(f"Unknown trust_region_mode')
body = textwrap.dedent(body[:end])

torch.set_default_dtype(torch.float64)
BATCH, PAIRS, ACTION, OBS = 64, 16, 6, 9
cfg = types.SimpleNamespace(
    activation="elu", timestep_embed_dim=8, actor_mlp_output_scale=1.0, actor_scale=1.0,
    cfm_loss_t_inverse_cdf_beta=1.0, sampling_steps=64, training_sampling_steps=None,
    cfm_loss_reduction="sqrt", action_perturb_std=0.0, actor_hidden_dims=[32, 32],
    critic_hidden_dims=[8], actor_final_layer_weight_scale=None)
# The authors' Spot settings.
algorithm = types.SimpleNamespace(
    cfm_loss_clamp=20.0, cfm_loss_clamp_negative_advantages=True,
    cfm_loss_clamp_negative_advantages_max=20.0, cfm_diff_clamp_max=10.0, clip_param=0.05,
    trust_region_mode="aspo", n_samples_per_action=PAIRS)


def record(extreme):
    torch.manual_seed(0)
    old = ns["ActorCritic"](OBS, OBS, ACTION, cfg)
    new = ns["ActorCritic"](OBS, OBS, ACTION, cfg)
    new.load_state_dict(old.state_dict())
    with torch.no_grad():
        for p in new.actor.parameters():
            p += 0.02 * torch.randn_like(p)
    obs, action = torch.randn(BATCH, OBS), torch.randn(BATCH, ACTION)
    if extreme:
        action[:8] *= 6.0
    eps, t = torch.randn(BATCH, PAIRS, ACTION), 0.005 + 0.99 * torch.rand(BATCH, PAIRS, 1)
    advantage = torch.randn(BATCH, 1)
    old_loss = old.get_cfm_loss(obs, action, eps, t)[0].detach()
    if extreme:
        old_loss[8:12] += 15.0
    new_loss = new.get_cfm_loss(obs, action, eps, t)[0]
    env = dict(torch=torch, self=algorithm, old_cfm_loss_batch=old_loss, cfm_loss_batch=new_loss,
               advantages_batch=advantage, batch_size=BATCH)
    exec(ste, env)
    exec(body, env)
    env["surrogate_loss"].backward()
    data = dict(obs=obs, action=action, eps=eps, t=t, advantage=advantage[:, 0],
                old_loss=old_loss, new_loss=new_loss, surrogate=env["surrogate_loss"])
    layers = [m for m in new.actor if isinstance(m, torch.nn.Linear)]
    for i, m in enumerate(layers):
        data |= {f"w{i}": m.weight.T, f"b{i}": m.bias, f"gw{i}": m.weight.grad.T, f"gb{i}": m.bias.grad}
    new._compiled_integrate_flow = new._integrate_flow
    data["zero_sample_action"] = new.act_inference(obs)
    ratio_limited = (old_loss.clamp(max=20) - new_loss.clamp(max=20)) > 10
    print(f"extreme={extreme}: surrogate {env['surrogate_loss'].item():.6g}, pairs over the loss limit "
          f"{int((new_loss > 20).sum())}, over the ratio limit {int(ratio_limited.sum())}, of {BATCH * PAIRS}")
    return {k: v.detach().numpy() for k, v in data.items()}


commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
np.savez_compressed(out, commit=commit,
                    **{f"ordinary/{k}": v for k, v in record(False).items()},
                    **{f"extreme/{k}": v for k, v in record(True).items()})
