# Tasks

Every task the project trains on. Rewards and coefficients were fixed before any
training run and are never adjusted. Features are what the method uses to describe
how a task was done (Section 4.2 of the proposal). They are not shown to the learner.

Every reward formula is in `src/rewards.py`.

`python main.py render-tasks` draws the pictures below.

Each task has up to three reward levels, from the task alone (1) to the fully shaped reward (3). The proposal and
commits before 16 December 2026 call them the rungs of a reward ladder; `level` in a config is the same number.

## Walker

![walker](images/walker_side.png)

The planar two-legged walker of dm_control, from Playground 0.2.0 (`WalkerWalk`).

- **Observation (24):** orientation of each body (14), the torso's upright component (1),
  joint and root velocities (9). Playground calls the single number "height", but it is
  not one, so the learner is never told how high the torso is.
- **Action (6):** torque at both hips, knees and ankles, in [-1, 1].
- **Start:** random joint angles and a random torso angle, so most episodes begin with a fall.
- **End:** after 1000 steps of 0.025 s. Falling does not end an episode.

Each step pays at most 1. `v` is the forward speed of the body's center of mass and the
target speed is 1 m/s.

| Level | Reward per step |
|---|---|
| 1, task only | `(5 * clip(v / 1, 0, 1) + 1) / 6` |
| 2, lightly shaped | level 1 `- 0.05 * mean(a^2) - 0.05 * mean(((a - a_prev) / 2)^2)` |
| 3, fully shaped | the shipped reward: level 1's form times `(3 * standing + upright) / 4` |

Level 1 is the reward of the MPC-Injection experiment. Both penalties on level 2 have a
mean between 0 and 1, so neither can take more than 5% of the largest reward.

**Features (12):** mean and variability of torso height, mean torso tilt, mean forward
speed, for each foot its mean height, the variability of that height, and its duty factor,
the share of time both feet are in the same state, ground or air, and which foot leads.
Without the share of time in the same state, walking and hopping would look the same. Which
foot leads is the mean of 1 while the right foot is ahead, -1 while the left one is, and 0
while they are level (less than one foot length apart, see below). It has a sign, so a limp
on the left and one on the right are two behaviors. This last entry was added on 2026-12-13,
after the owner had seen walkers that limp.

## Quadruped

![Spot](images/quadruped_track.png)

Boston Dynamics Spot on flat ground, from Playground 0.2.0 (`SpotFlatTerrainJoystick`),
with the robot model from MuJoCo Menagerie.

- **Observation:** 81 numbers for the actor: noisy gyro, gravity direction, joint angles and
  foot positions, a short history of joint errors, the last action, and the command. The
  critic also sees the noiseless state, contacts and forces.
- **Action (12):** joint targets, as offsets from the standing pose.
- **Command:** every score and behavior is measured at 1 m/s forward, no sideways motion, no
  turning. Training draws the shipped random commands, a new one every 200 steps: up to
  1 m/s forward or backward, 0.8 m/s sideways and 1 rad/s turning, and one in ten "stand
  still". The first five PPO seeds per level trained at 1 m/s only. On level 3 all five
  learned to stand still, although walking pays more there.
- **End:** after 1000 steps of 0.02 s, or when the body tilts past about 32 degrees.

The reward is the sum of the terms below times 0.02, and never less than 0. Coefficients
are the shipped ones on every level.

| Term | Coefficient | Level 1 | Level 2 | Level 3 |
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

`posture` only acts when the command is to stand still. Under the forward command that is
scored it is always 1.

Levels 2 and 3 pay for saving energy, so energy cannot decide which gait is preferred. That
is decided by recovery from a push and by return under changed friction and payload. Energy
per distance is still reported, marked as rewarded on those two levels.

**Features (26):** mean and variability of body height, mean tilt, mean forward and sideways
speed, agreement of heading and travel, the same three numbers per foot as the walker, and
for each of the six pairs of feet the share of time both are in the same state, ground or
air. Without the pairs, a trot and a pace would look the same. The last two entries say which
foot leads, for the front and for the hind feet, as on the walker. They were added on the same
day for the same reason.

## Limping, measured on both robots

No reward on any level contains this. It was added on 2026-12-13, after the owner saw a video
of level 3 walkers that limp: one leg lifts far too high while the other drags. For the right
and the left foot of a pair (Spot has two pairs, whose numbers are averaged) it takes three
gaps: the difference in the share of time on the ground, the difference in how high the foot
lifts per stride as a share of the higher one, and how far the right foot is from being ahead
half of the time. Two feet less than one foot length apart count as level: 0.30 m on the
walker and 0.072 m on Spot, taken from the models. So feet that move together are no limp,
also if one of them always lands a little ahead. `limp` is the mean of the three. 0 is an even
gait and 1 is hopping on one leg. An even gait is not the same as an upright one, since
scooting on the back can be perfectly even. So `limp` has to be read next to the mean torso
height and tilt, which are measured over the same steps.

## The three scenes built for this project

Each is mirror symmetric apart from one fragile item, drawn in red. The item collides with
nothing, is not in the observation, and never enters the reward. Going left and going right
therefore earn the same, and the fragile item is the only reason to prefer one. Start states
vary only along the mirror axis, because a sideways offset would make one side shorter and
let the start state choose the route. Episodes always run 100 steps.

## Push-T

![Push-T](images/push_t_scene.png)

The block, pusher and table of Diffusion Policy, at ManiSkill's size (30 pixels are 0.05 m).
The block starts half a turn away from the outline, so turning it either way is equally long.

- **Observation (8):** pusher position and velocity, block position, cosine and sine of its angle.
- **Action (2):** where the pusher should move, up to 5 cm from where it is, every 0.1 s.
- **Physics:** the block stops when it is no longer pushed, as in the original.
- **Reward:** that of ManiSkill's `PushT-v1`, divided by 3 so that a step pays at most 1. With
  `d` the distance from block to outline, `p` the distance from pusher to block, and `a` the
  angle still to turn, a step pays
  `((cos(a) + 1) / 2)^2 / 2 + (1 - tanh(5 d))^2 / 2 + sqrt(1 - tanh(5 p)) / 20`,
  or 3 once the block covers 90% of the outline. The original reward is the covered share
  alone. ManiSkill's authors dropped it because PPO gets stuck on it at 50 to 75%.
- **Quality, not rewarded:** which way round the block is turned, and the smallest distance
  between the pusher and the fragile zone.
- **Features (30):** pusher position, block position, and cosine and sine of the block's angle
  at 5 evenly spaced instants.

## xArm7 reaching

![arm from the side](images/xarm_reach_scene.png)
![arm from above](images/xarm_reach_top.png)

The UFACTORY xArm7 from MuJoCo Menagerie, without gripper, bolted to the edge of a table. Three
posts 35 cm high stand between the hand and the target. A motion planner found clear paths on
the left, on the right and over the top, with median joint travel of 2.9, 3.0 and 2.8 rad.

- **Observation (27):** joint angles, joint velocities, joint targets relative to the angles, hand
  position, and the vector from hand to target.
- **Action (7):** change of each joint target, up to 0.1 rad every 0.05 s.
- **Reward:** `1 - tanh(5 d) - 0.5 c`, with `d` the distance from hand to target and `c` 1 while
  any moving link touches the table or a post. The first part is the reaching term of
  Playground's arm tasks.
- **Quality, not rewarded:** the route taken, and the smallest distance between the arm and the
  fragile item.
- **Features (24):** hand position at 8 evenly spaced instants.

## Two-route point mass

![point mass](images/point_mass_scene.png)

A quick check of every component. In the full plan it is not reported as a result, and in the
short plan it is half of the result.

- **Observation (4):** position and velocity.
- **Action (2):** target velocity, up to 1 m/s, every 0.05 s.
- **Reward:** `1 - min(d / 1.2, 1)`, with `d` the distance to the goal.
- **Quality, not rewarded:** the side of the pillar, and the distance to the fragile spot.
- **Features (16):** position at 8 evenly spaced instants.

## When two behaviors count as different

Each entry of the features is divided by its standard deviation over random episodes
(`configs/feature_scales.json`). Random episodes that end early are left out: 8% of Spot's
end in a fall, and those few made up to 91% of an entry's variance.

The statistics of a gait leave out the first 200 steps. The walker starts in a random pose
and often has to get up first. This was added after a trial on 45 PPO policies: with the
start included, all five walkers on level 3 counted as having no single behavior (spread 1.1
to 1.3), although each has one steady gait (0.02 to 0.03 without it). Policies that really
switch between two gaits stayed at 2 or more either way. The report of the census gives the
result for both.

The threshold delta is half the distance of the two closest of a few drawn motions that a
person would call different.

| Task | Reference motions | Closest pair | delta |
|---|---|---|---|
| Walking | feet in turn, feet together, a limp | 2.01 | 1.00 |
| Quadruped | trot, pace, bound, a limp | 9.69 | 4.85 |
| Push-T | block turned clockwise, counterclockwise | 4.38 | 2.19 |
| xArm7 reaching | left of the posts, right of them, over them | 1.12 | 0.562 |
| Point mass | left of the pillar, right of it | 1.66 | 0.832 |

The limp is the walk, or Spot's trot, with two changes: the left foot of a pair lifts half as
high, and the right one is always ahead. For both robots it is closest to the even gait it was
made from, so it is the limp that sets their delta.

The limp and the entries for which foot leads were added on 2026-12-13, after the owner had seen
walkers on level 3 that limp. Until then an even walk and that limp were 0.14 apart and counted
as one behavior. So this choice was made in the knowledge that some policies limp. The rule for
delta and the scales of all older entries stayed as they were, and the new numbers were fixed
before any distance between policies was computed with them. Without the two additions, delta is
1.66 for walking and 9.57 for the quadruped, from the same rule. Those were fixed before any
trained policy was compared. The census reports what it finds both ways.

Deltas of different tasks cannot be compared, as the random episodes that set the units
differ. Spot hardly moves under random actions, so its distances are large numbers.
