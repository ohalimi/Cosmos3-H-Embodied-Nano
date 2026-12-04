# SutureBot task success (Nigel Nelson's protocol, reconstructed)

Reconstructs the Open-H team's closed-loop SutureBot evaluation and its slide, "SutureBot task success: model
comparison with Cosmos3-H-Edge experiment 4". A new checkpoint can then be scored the same way and added as one
more column. Protocol ID `openh.suturebot-sim-taskcompletion.v1`.

No results are stored here. Reference bars are read at render time from a private file with the schema of
`reference_bars.example.json`.

## Provenance

- **Protocol code:** `team_protocol_33ba1315/` is copied verbatim from `shuver/cosmos3-openh` (internal GitLab),
  branch `nigeln/suturebot-evaluation-handoff-20260922`, commit `33ba13153d02552d43b08820135cf2b035caf473`. The
  team's newer work has not been published yet. When it is, diff it against this folder.
- **Slide:** the team's plot script was not published. `render_slide.py` redraws the same chart from counts.
  Given the slide's own values as the reference file, it reproduces every bar, label and average.

## What is measured

A bar is a judgment of simulated video, not a robot success rate.

1. **Policy server:** the checkpoint under test serves actions over HTTP (`serve_edge_suturebot_policy.py`;
   UniPC, 35 steps, guidance 6, shift 1, regular weights, chunk 12 at 10 Hz).
2. **Simulator:** a Cosmos-Predict2 2B dVRK world model
   (`exp_605_action_ft_ac_predict2_video2world_2b_jhu_training/iter_000020000.pt`) rolls the policy out in closed
   loop from 30 fixed left-endoscope start images, 10 each for needle pickup, needle throw and knot tying. It uses
   1 conditioning frame, guidance 0, and 3 seeds, for 90 rollouts. Pickup and knot run 21 chunks; throw runs 28.
   The code is `cosmos-surg-dvrk`'s `policy_eval/cosmos_policy_eval_loop_{prepare,execute}.py` with
   `edge_suturebot_simulator.patch`.
3. **Judge:** V-JEPA 2 with the ViT-H encoder `vith.pt` and the 11-class head
   `bohb3_i44_lr5em04_w5_bs16_fp3_ap2/best_avg_f1_83.3_epoch_65.pt`, at 256 px and 10 FPS.
4. **Rules** (`summarize_edge_suturebot_eval.py`): an event counts only before its parent anomaly.
   - Handover requires pickup.
   - Extraction must follow insertion.
   - Each event is successes out of 30.
   - Average is the unweighted mean of the five rates.

## Running it on a new checkpoint

The order is serve → simulate → score → summarize → render. The three `*_draco.sbatch` files are the team's
launchers. On another cluster only their paths change.

```bash
ITERATION=50000 sbatch serve_edge_suturebot_draco.sbatch                      # writes servers/iter_*/server.addr
ITERATION=50000 sbatch --ntasks=4 --gres=gpu:4 eval_edge_suturebot_draco.sbatch
RUN_ROOT=.../evaluations/iter_000050000 sbatch score_edge_suturebot_draco.sbatch  # writes results.json

python render_slide.py --reference /private/path/reference_bars.json --out slide.png \
    --add "My checkpoint 50k=path/to/results.json"                            # new column in black
```

The cost is about 2.5 GPU hours per checkpoint with four simulator workers, plus a few minutes of scoring.

## Inputs these launchers need

The following live on Draco under `/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_holoscan/users/`:

- the 30 start images: `nigeln/37_cosmos3/outputs/edge_suturebot_policy_eval/source/cosmos_surg_dvrk/policy_eval/first_frames_cosmos3`;
- the simulator source: `cosmos_surg_dvrk` from the same folder (the public `Cosmos-Surg-dVRK` GitHub repo holds
  only a README);
- the world model: `nigeln/14_cosmos_predict2/checkpoints/cosmos2_posttraining/jhu_dvrk/...`;
- the judge: `nigeln/16_vjepa2` (`cosmos_auto_eval`, the classifier and `vith.pt`), with the venv
  `justchen/16_vjepa2_venv_pinned`;
- the containers: `nigeln/images/cosmos-predict2-container.sqsh` and `justchen/enroot/cuda-base.sqsh` (x86).

## Comparability caveats

- **Data split:** the team holds simulator-touched `hf_suturebot` episodes out of training
  (`openh_simulator_holdout_v6.json` on `nigeln/edge`). A checkpoint trained on the default seed-42 5% split sees
  some of them. It compares cleanly with models trained on the same split, not with models that apply the holdout.
- **Statistical unit:** 30 is 10 start images × 3 seeds, not 30 independent trials. The 95% interval is about
  ±18 points near 50%.
- **aarch64 clusters:** the team's containers are x86, and rebuilt environments can shift verdicts. Replay a
  checkpoint the team has already scored, and check it lands within its seed spread, before trusting new columns.
