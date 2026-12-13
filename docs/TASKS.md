# Tasks

Every task the project trains on. Rewards and coefficients were fixed before any
training run and are never adjusted. Features are what the method uses to describe
how a task was done (Section 4.2 of the proposal). They are not shown to the learner.

## Walker

The planar two-legged walker of dm_control, from Playground 0.2.0 (`WalkerWalk`).

- **Observation (24):** orientation of each body (14), the torso's upright component (1),
  joint and root velocities (9). Playground calls the single number "height", but it is
  not one, so the learner is never told how high the torso is.
- **Action (6):** torque at both hips, knees and ankles, in [-1, 1].
- **Start:** random joint angles and a random torso angle, so most episodes begin with a fall.
- **End:** after 1000 steps of 0.025 s. Falling does not end an episode.

Each step pays at most 1. `v` is the forward speed of the body's center of mass and the
target speed is 1 m/s.

| Rung | Reward per step |
|---|---|
| 1, task only | `(5 * clip(v / 1, 0, 1) + 1) / 6` |
| 2, lightly shaped | rung 1 `- 0.05 * mean(a^2) - 0.05 * mean(((a - a_prev) / 2)^2)` |
| 3, fully shaped | the shipped reward: rung 1's form times `(3 * standing + upright) / 4` |

Rung 1 is the reward of the MPC-Injection experiment. Both penalties on rung 2 have a
mean between 0 and 1, so neither can take more than 5% of the largest reward.

**Features (10):** mean and variability of torso height, mean torso tilt, mean forward
speed, and for each foot its mean height, the variability of that height, and its duty
factor.

## Quadruped

Boston Dynamics Spot on flat ground, from Playground 0.2.0 (`SpotFlatTerrainJoystick`),
with the robot model from MuJoCo Menagerie.

- **Observation:** 81 numbers for the actor: noisy gyro, gravity direction, joint angles and
  foot positions, a short history of joint errors, the last action, and the command. The
  critic also sees the noiseless state, contacts and forces.
- **Action (12):** joint targets, as offsets from the standing pose.
- **Command:** 1 m/s forward, no sideways motion, no turning. The shipped task draws a new
  command every 200 steps, which would mix several behaviors in one episode.
- **End:** after 1000 steps of 0.02 s, or when the body tilts past about 32 degrees.

The reward is the sum of the terms below times 0.02, and never less than 0. Coefficients
are the shipped ones on every rung.

| Term | Coefficient | Rung 1 | Rung 2 | Rung 3 |
|---|---|---|---|---|
| tracking_lin_vel | 1.5 | x | x | x |
| tracking_ang_vel | 0.8 | x | x | x |
| torques | -0.0002 | | x | x |
| action_rate | -0.01 | | x | x |
| energy | -0.001 | | x | x |
| lin_vel_z | -2.0 | | | x |
| ang_vel_xy | -0.05 | | | x |
| orientation | -5.0 | | | x |
| termination | -1.0 | | | x |
| posture | 1.0 | | | x |
| feet_slip | -0.1 | | | x |
| feet_clearance | -2.0 | | | x |
| feet_height | -0.1 | | | x |
| feet_air_time | 0.1 | | | x |

`posture` only acts when the command is to stand still. Under a constant forward command
it is always 1.

Rungs 2 and 3 pay for saving energy, so energy cannot decide which gait is preferred. That
is decided by recovery from a push and by return under changed friction and payload. Energy
per distance is still reported, marked as rewarded on those two rungs.

**Features (24):** mean and variability of body height, mean tilt, mean forward and sideways
speed, agreement of heading and travel, the same three numbers per foot as the walker, and
for each of the six pairs of feet the share of time both are in the same state, ground or
air. Without the pairs, a trot and a pace would look the same.
