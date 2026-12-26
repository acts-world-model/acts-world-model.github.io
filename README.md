# ACTS world model: backup index

This file lists where the ACTS world-model code, data, checkpoints and results are stored (November 2026 backups/releases).
The project page itself (`index.html`, `static/`) is served by GitHub Pages from this branch.

* **Latest code that was run**: branch [`code`](https://github.com/acts-world-model/acts-world-model.github.io/tree/code) (2026-11-16 state, includes the sensor-only / no-force ablation).
* Cluster root used everywhere below: `/group2/ct/weihanx/world_model` (abbreviated `WM/`). Hugging Face account: `WitneyWW`.

## 1. Hugging Face repositories

| date | repo | type / visibility | what is stored | local source (save path) |
|---|---|---|---|---|
| 2026-11-08 | [`WitneyWW/acts-world-model`](https://huggingface.co/WitneyWW/acts-world-model) | model, **private** | first self-contained code release of the 3 causal runs (`umi_all`, `rope`, `pusht`): data prep, train, infer, eval, configs, splits, `REPRO_CHECKS.md` | `WM/acts_release/` |
| 2026-11-08 | [`WitneyWW/vtm-cosmos-data`](https://huggingface.co/datasets/WitneyWW/vtm-cosmos-data) (created 09-22, extended 11-08) | dataset, public | added `raw/videos/<ep>/<5 streams>.mp4`, `raw/parquet/<ep>.parquet`, `raw/episodes.json` (166 split episodes, 16 GB), `splits/`, and the 3 `val0909` action dirs that were missing since 09-22. Existing: `mixed_{mb,pushT,rope}_{latents,actions}` (2,590 files) | latents/actions: `WM/mixed_{mb,pushT,rope}_{latents,actions}/`; raw staging: `WM/.hf_stage_acts/{raw,splits}/` |
| 2026-11-13 (updated until 11-17) | [`WitneyWW/acts-sensoronly-ablation`](https://huggingface.co/WitneyWW/acts-sensoronly-ablation) | model, public (14,292 files) | code + data + raw + checkpoints + results of the sensor-only / no-force ablation, see section 2 | staging: `WM/acts_sensoronly_release/` (file symlinks to the real data/ckpts) |
| 2026-11-10 | Space [`WitneyWW/vtm-sensoronly-vs-all`](https://huggingface.co/spaces/WitneyWW/vtm-sensoronly-vs-all) | static Space, public | motherboard: sensor-only (ep017) vs `umi_all` (ep019): GT / sensor-only / umi_all videos + PSNR/SSIM/LPIPS | page builder `WM/checkpoints/hf_spaces/build_sensoronly_vs_all_space.py`; media `WM/vtm_cosmos/runs/val_qual_sensoronly_vs_all/` |
| 2026-11-17 | Space [`WitneyWW/acts-sensoronly-force-ablation`](https://huggingface.co/spaces/WitneyWW/acts-sensoronly-force-ablation) | static Space, public | sensor-only ± force table (epoch_009 / epoch_014) and 6 example cases | tables: `WM/vtm_cosmos/runs/sensoronly_force_table_1117.md`, `sensoronly_force_test_epoch009_1117.md`, `main_table_sensoronly_force_e014_test_1117.md` |

Earlier (not November, listed for completeness): `WitneyWW/vtm-cosmos-nano-ckpts` (model, 09-22: `custom_v1` ep010, `rope_v1`/`pusht_v1`/`umi_all_v1` ep019),
Spaces `acts-causal-rollouts` (09-18) and `acts-short-horizon` (09-25).

### Paper checkpoints (added 2026-12-21)

Everything the paper (arXiv PDF in `static/paper/`) reports on the ACTS side is on the Hub in [`WitneyWW/vtm-cosmos-nano-ckpts`](https://huggingface.co/WitneyWW/vtm-cosmos-nano-ckpts): the three final 20-epoch models (`nano_action_causal_{umi_all,pusht,rope}_v1/epoch_019.pt`, Tab. 1-3) and the six 10-epoch models of the force-informed action ablation (Appendix H, Tab. 6): `nano_action_causal_{umi_all,pusht,rope}_v1/epoch_009.pt` (with force) and `nano_action_causal_{umi_all,pusht,rope}_noforce_v1/epoch_009.pt` (pose-only); sha256 verified. Local runs: `WM/vtm_cosmos/runs/<run>/` (kept: `epoch_009.pt`, config, logs, `contact_epoch_009_test` / `contact_epoch_019_test` eval outputs).

## 2. `WitneyWW/acts-sensoronly-ablation`: contents and local save paths

Sensor-only = the two per-hand view-action streams are not modelled; no-force = `sensor_actions_fps15_noforce.pt` (the `k_f·Δf·n` term removed).

### Checkpoints (`checkpoints/<run>/` on the Hub)

Local runs live in `WM/vtm_cosmos/runs/<run>/` (`epoch_XXX.pt`, `last.pt`, `best.pt`, `config.yaml`, `train.log`, `metrics.jsonl`, `action_normalizer.json`).
File index is 0-based: `epoch_014.pt` is the 15th epoch.

| run | task | on the Hub | local (epochs 000-019) |
|---|---|---|---|
| `nano_action_causal_umi_sensoronly_noforce_v1` (Slurm 884599, `rebuttal_2`) | motherboard | `epoch_009`, `epoch_013`, `epoch_019` (final; added 2026-12-21, sha256 verified) + refreshed `train.log` / `metrics.jsonl` | `WM/vtm_cosmos/runs/nano_action_causal_umi_sensoronly_noforce_v1/` |
| `nano_action_causal_umi_sensoronly_v1` (Slurm 869528, `rebuttal_1`) | motherboard | `epoch_009`, `epoch_014`, `epoch_019` (added 2026-12-21, sha256 verified) + config / normalizer / logs; results `test_epoch_009`, `test_epoch_014` | `WM/vtm_cosmos/runs/nano_action_causal_umi_sensoronly_v1/` |
| `nano_action_causal_pusht_v1` (parent, full model) | pushT | `epoch_014`, `epoch_015`, `epoch_019` | `WM/vtm_cosmos/runs/nano_action_causal_pusht_v1/` |
| `nano_action_causal_rope_v1` (parent, full model) | rope | `epoch_014`, `epoch_015`, `epoch_019` | `WM/vtm_cosmos/runs/nano_action_causal_rope_v1/` |
| `nano_action_causal_pusht_sensoronly_v1` | pushT | `epoch_009`, `epoch_014` | trained by a collaborator; only the Hub copy |
| `nano_action_causal_rope_sensoronly_v1` | rope | `epoch_009` | trained by a collaborator; only the Hub copy |
| tactile VAE LoRA (latents use `lora_last.pt`) | | `checkpoints/vae/lora_last.pt` (sha256 `8fae543f...`), `lora_best.pt`, `train_config.json`, `lora_train_list.csv` (list of the 6,628 FreeTacMan tactile videos it was trained on; the videos themselves are not stored) | `WM/third_party/wan22_vae/lora_out_refflow/` (moved there 2026-12-21); list: `WM/data_preprocessing/freetacman_tactile_shuffled_filtered.csv` |
| base Wan2.2 VAE | | `mirror/Wan2.2_VAE.pth` (2.8 GB, sha256 identical to upstream `Wan-AI/Wan2.2-TI2V-5B`); `download.py --what wan_vae` still fetches from upstream | deleted copy; re-download from upstream or `mirror/` |

The pushT / rope sensor-only runs (with and without force) were run and uploaded by a collaborator (`jhhj25`); part of their results sit in open
pull requests (`refs/pr/N`) of the Hub repo and were read from there (`WM/.acts_pr3_dl/`).

### Data (`data/` on the Hub, 166 split episodes)

`data/mixed_mb_{latents,actions}` (46 GB), `data/mixed_pushT_{latents,actions}` (32 GB), `data/mixed_rope_{latents,actions}` (46 GB), `data/raw/` (16 GB: videos, parquet, `episodes.json`).
Actions per episode: `sensor_actions_with_dforce_fps15.pt`, `sensor_actions_fps15_noforce.pt`, `view_actions_fps15.pt`.
Local sources: `WM/mixed_{mb,pushT,rope}_{latents,actions}/`.

### Results (`results/<run>/<split>_epoch_XXX/` on the Hub)

| run | stored |
|---|---|
| `nano_action_causal_umi_sensoronly_noforce_v1` | `test_epoch_009` (20 cases; png strips omitted) |
| `nano_action_causal_umi_sensoronly_v1` | `test_epoch_009`, `test_epoch_014` |
| `nano_action_causal_pusht_sensoronly_v1` | `val_epoch_009`, `test_epoch_009`, `test_epoch_014` |
| `nano_action_causal_rope_sensoronly_v1` | `val_epoch_009`, `test_epoch_009` |

Local motherboard eval dirs: `WM/vtm_cosmos/runs/<run>/contact_epoch_XXX_test/` (`umi_sensoronly_v1`: 009, 013, 014, 017; `umi_sensoronly_noforce_v1`: 009, 013).
Eval of the +force pushT/rope runs at epoch 9 (done locally 11-17): `WM/.acts_so_pr3_eval/`.

Summary tables on the Hub root: `RESULTS_sensoronly_force_1117.md`, `RESULTS_sensoronly_force_test_epoch009.md`, `RESULTS_main_sensoronly_force_epoch014_test.md`.
Finding (matched epoch_009): force minus no-force is at most 0.6 dB everywhere, with no consistent benefit.

## 3. GitHub

| branch | content | local repo |
|---|---|---|
| `main` | project page + this backup index | `WM/.acts_github` (branch `main`) |
| `code` | 2026-11-08 first release (commit `fe906d4`), then **2026-11-16 latest code** (superset: sensor-only configs, val scripts, relaxed view-stream checks) | `WM/.acts_github` (branch `code`) |

## 4. Reproducibility checks

Verification copies (`.acts_e2e`, `.acts_so_e2e`, `.acts_so_pr3_eval`) were **deleted on 2026-12-21** after everything in them was uploaded to the Hub; the records are in `REPRO_CHECKS.md` on the `code` branch.

| when | what |
|---|---|
| 11-08 | code + data + ckpts re-downloaded from the Hub, eval Δ = 0.000 dB vs original, latents bit-exact, 30-step train smoke OK |
| 11-13 | same for `acts-sensoronly-ablation` (8 configs x 30-step smoke, eval Δ = 0) |
| 11-16 | val-inference smoke (job 892638; leftover dir `WM/.acts_so_val_smoke/`, its symlinks are now dangling) |

## 5. Local copies deleted on 2026-12-21 (restore from Hugging Face)

The cluster disk was 100 % full, so every local file that is byte-identical to a Hub file was deleted (5,162 files, 202 GB; each file verified by size + sha256 / git blob hash against the Hub before deletion). Files that are **not** on the Hub, or whose size differs, were kept. Restoring into the same path heals all symlinks that point into these trees. `WM = /group2/ct/weihanx/world_model`.

| local path (under `WM/`) | deleted | restore from | command (`huggingface_hub`) |
|---|---|---|---|
| `React/` | 3,681 files, 66.3 GB (kept: 4,055 local-only files, 230 files whose size differs from the Hub revision) | dataset [`yxma/React`](https://huggingface.co/datasets/yxma/React) | `snapshot_download("yxma/React", repo_type="dataset", local_dir=WM+"/React")`; pass `allow_patterns=["old_data/**"]` in a second call, a plain snapshot skips `old_data/` |
| `mixed_pushT_latents/`, `mixed_rope_latents/` (+ `mixed_{mb,pushT,rope}_actions/`) | 416 latent files, 77.8 GB; 1,004 action files, 0.3 GB | dataset [`WitneyWW/vtm-cosmos-data`](https://huggingface.co/datasets/WitneyWW/vtm-cosmos-data) | `snapshot_download("WitneyWW/vtm-cosmos-data", repo_type="dataset", local_dir=WM, allow_patterns=["mixed_pushT_*/**", "mixed_rope_*/**", "mixed_mb_actions/**"])` (`mixed_mb_latents/` is only symlinks to `mode1_v2_video_latents_wan2.2_fps15`, untouched) |
| `checkpoints/pretrained/Wan2.2-TI2V-5B/` | 5 files, 20 GB | model `Wan-AI/Wan2.2-TI2V-5B` | `snapshot_download("Wan-AI/Wan2.2-TI2V-5B", local_dir=WM+"/checkpoints/pretrained/Wan2.2-TI2V-5B")` |
| `checkpoints/hf/Cosmos3-Nano/` | 42 files, 30.4 GB | model `nvidia/Cosmos3-Nano` | `snapshot_download("nvidia/Cosmos3-Nano", local_dir=WM+"/checkpoints/hf/Cosmos3-Nano")` |
| `vtm_cosmos/runs/<run>/<file>.pt` (14 files, 7.6 GB) | see below | see below | download the file, then move it to `WM/vtm_cosmos/runs/<run>/` |

Checkpoints deleted from `WM/vtm_cosmos/runs/` and where to get them (Hub repo / path):

| run | file | Hub repo | path in repo |
|---|---|---|---|
| `nano_action_causal_custom_v1` | `epoch_010.pt` | `WitneyWW/vtm-cosmos-nano-ckpts` | `nano_action_causal_custom_v1/epoch_010.pt` |
| `nano_action_causal_umi_all_v1` | `epoch_019.pt` | `WitneyWW/vtm-cosmos-nano-ckpts` | `nano_action_causal_umi_all_v1/epoch_019.pt` |
| `nano_action_causal_pusht_v1` | `epoch_019.pt` | `WitneyWW/vtm-cosmos-nano-ckpts` | `nano_action_causal_pusht_v1/epoch_019.pt` |
| `nano_action_causal_rope_v1` | `epoch_019.pt` | `WitneyWW/vtm-cosmos-nano-ckpts` | `nano_action_causal_rope_v1/epoch_019.pt` |
| `nano_action_causal_pusht_v1` | `epoch_014.pt`, `epoch_015.pt` | `WitneyWW/acts-sensoronly-ablation` | `checkpoints/nano_action_causal_pusht_v1/<file>` |
| `nano_action_causal_rope_v1` | `epoch_014.pt`, `epoch_015.pt` | `WitneyWW/acts-sensoronly-ablation` | `checkpoints/nano_action_causal_rope_v1/<file>` |
| `nano_action_causal_umi_sensoronly_noforce_v1` | `epoch_009.pt`, `epoch_013.pt`, `epoch_019.pt` | `WitneyWW/acts-sensoronly-ablation` | `checkpoints/nano_action_causal_umi_sensoronly_noforce_v1/<file>` |
| `nano_action_causal_umi_sensoronly_v1` | `epoch_009.pt`, `epoch_014.pt`, `epoch_019.pt` | `WitneyWW/acts-sensoronly-ablation` | `checkpoints/nano_action_causal_umi_sensoronly_v1/<file>` |

Second pass (2026-12-21): files whose **content** (sha256) equals a file in `WitneyWW/vtm-cosmos-data`, regardless of local name, were deleted from `WM/model_v3_latents/` (243 files, 75.7 GB; 6 not on the Hub kept), `WM/mode1_v2_video_latents_wan2.2_fps15/` (64 files, 28.5 GB) and `WM/mode1_v2_video_latents_wan2.2_fps15_val0909/` (9 files, 4.7 GB). These were the symlink targets of `WM/mixed_mb_latents/{tac,visual,wrist}/`, whose (now dangling) symlinks were removed. Restore the motherboard latents as real files with `snapshot_download("WitneyWW/vtm-cosmos-data", repo_type="dataset", local_dir=WM, allow_patterns=["mixed_mb_latents/**"])`. `WM/mode1_v2_videos/` (96 GB of source mp4, not byte-identical to anything on the Hub) was kept.

Third pass (2026-12-21, 481 GB, everything not reported in the paper): from `WM/vtm_cosmos/runs/` the runs `*_viewonly_v1`, `*_nowrist_v1`, `custom_v1`, `umi_sensoronly_v1`, `umi_sensoronly_noforce_v1`, `nano_lora_mb_v1`, `nano_action_joint_*`, `nano_action_causal_v1`, all smoke runs and `val_qual_sensoronly_vs_all`; from the six paper runs (`{umi_all,pusht,rope}_v1` and `_noforce_v1`) every epoch except `epoch_009` (force-informed ablation, App. H; also on the Hub) and the eval dirs other than `contact_epoch_009_test` / `contact_epoch_019_test`; `WM/checkpoints/{runs_mot,runs_mot_force,eval,hf/iws}` (the earlier Diffusion-Forcing MoT line) and `WM/mode1_v2_videos`. Kept: `WM/checkpoints/runs_contactworld`, `WM/contactworld_baseline`, `WM/contactworld_data` (ContactWorld baseline of the paper; see 5b), `WM/vm_diffusion` code, the VAE LoRA under `WM/third_party/wan22_vae/`.

Also deleted earlier on 2026-12-21 (not on the Hub, not needed): the old project copy `visual-wrist-tactile-cosmos` (superseded by `world_model/vtm_cosmos`), the plain clone `Wan2.2`, and the verification copies `.acts_e2e`, `.acts_so_e2e`, `.acts_so_pr3_eval`. The staging symlinks in `WM/acts_sensoronly_release/{data,checkpoints}` now dangle; the release itself lives on the Hub and in the `code` branch.

### Fourth pass (2026-12-22, about 250 GB)

`WM` = `/group2/ct/weihanx/world_model`. Backed up first, sha256 verified, then deleted locally:

| Deleted local path | Restore from |
|---|---|
| `WM/contactworld_data/react_{mb,pusht,rope}/{train,val,test}.zarr` (137 GB) | dataset `WitneyWW/vtm-cosmos-data`, `baseline/contactworld/` (`cat <name>.zarr.tar.part* \| tar -xf -`) |
| `WM/vtm_cosmos/runs/nano_action_causal_{umi_all,pusht,rope}{,_noforce}_v1/{best,last,epoch_009}.pt` | model `WitneyWW/vtm-cosmos-nano-ckpts`, `<run>/` |
| `WM/data/{motherboard,pushT}/{depth,videos,reference,latency_check,latency_clips}` (only files on the Hub) | dataset `yxma/React`, `old_data/{motherboard,pushT}/` |
| `WM/data/{motherboard_v3,pushT_v3}/calibration` (3 files each) | model `WitneyWW/acts-sensoronly-ablation`, `preprocessing/data/` |
| `WM/data/validation/{actions,meta}` (matching files) | dataset `WitneyWW/vtm-cosmos-data`, `mixed_mb_actions/motherboard_0909_episode_00{0,1,2}/` and `raw/parquet/` |

Also uploaded:

* The nine final ContactWorld baseline checkpoints (step 100000): dataset `WitneyWW/vtm-cosmos-data`, `baseline/contactworld_ckpts/<task>/...`. The local copies of these nine were deleted as well; the intermediate steps and `last.ckpt` were deleted without backup.
* A code snapshot (`vtm_cosmos`, `vm_diffusion` without `legacy/`, `iclr2027`, `contactworld_baseline`, `vae` and others): private model repo `WitneyWW/acts-world-model`, `code_snapshot/world_model_code_snapshot_20261221.tar.gz`.
* Contact-window evaluation metadata and predicted latents (`contact_epoch_*_test`): `WitneyWW/vtm-cosmos-nano-ckpts`, `<run>/`. The png/mp4 files of these folders (45 GB) are **not** confirmed to be on the Hub, although the upload commit message says so. They were deleted locally on 2026-12-22; regenerate them from the checkpoints with the contact-window evaluation. `WM/.venv` was deleted too (package list: `WM/venv_py310_requirements.txt`).

Deleted without backup (not used by the final training): `contactworld_data/sim` (upstream ContactWorld data), smoke checkpoints and logs in `vm_diffusion/legacy/{.smoke_flowaux,_probe,slurm-logs}`, `vm_diffusion/slurm-logs`, `iclr2027/eval_0909/_work_strips`, `.checkpoints/imagebind_huge.pth` (public), `cfm/pretrained_models`, the built pages in `checkpoints/hf_spaces/`, and the smoke, external and web-page folders in `vtm_cosmos/runs/`.

## 5b. ContactWorld baseline data (backed up 2026-12-21)

The training data of the paper's ContactWorld baseline (`WM/contactworld_data/react_{mb,pusht,rope}/{train,val,test}.zarr`, 137 GB) is on the Hub in dataset [`WitneyWW/vtm-cosmos-data`](https://huggingface.co/datasets/WitneyWW/vtm-cosmos-data) under **`baseline/contactworld/`**, as 14 tar parts of at most 20 GB (`react_<task>_<split>.zarr.tar.part00, 01, ...`; sha256 verified; zarr has 177k small files, so it is tarred). Restore: `cat react_mb_train.zarr.tar.part* | tar -x -C WM/contactworld_data/react_mb`. The local copy was kept. The released ContactWorld simulation data (`WM/contactworld_data/sim/`, 16 GB, upstream) is not on the Hub.

**Lost in the third deletion pass by mistake:** `WM/checkpoints/eval/` also held the ContactWorld scoring outputs (`checkpoints/eval/contactworld/*_step100k_vs_cosmos_*`, `readout_*`, `sim_sanity`). The trained baseline checkpoints (`WM/checkpoints/runs_contactworld/`), the scripts and the data are intact, so the scores can be regenerated with `contactworld_baseline/score_cw_latent.sbatch` / `run_task.sh`; the numbers in the paper are unaffected.

## 6. Not backed up (as of 2026-12-21)

* Intermediate epochs of the motherboard sensor-only runs other than those listed in section 2.
* The FreeTacMan tactile videos used to train the VAE LoRA (the LoRA itself is stored, so latents and decoding are reproducible, but the LoRA cannot be retrained from this repo).
* `vtm_cosmos/` development tree (view-only, no-wrist, no-force, custom-attention ablation runs), `vm_diffusion/`, `checkpoints/runs_mot*`.

## 7. `wan22-vae` removed (2026-12-21)

`/group2/ct/weihanx/wan22-vae` was deleted. Its code, scripts and all five LoRA variants (`lora_out`, `lora_out_edge`, `lora_out_flow`, `lora_out_fps6`, `lora_out_refflow`; only `lora_out_refflow` is on the Hub) were moved, byte-identical (70 files, sha256 checked), to **`/group2/ct/weihanx/world_model/third_party/wan22_vae/`**; every absolute path in `vtm_cosmos/`, `vm_diffusion/` and `iclr2027/` was rewritten to it (`PYTHONPATH` in `vtm_cosmos/scripts/env.sh` too). Generated outputs were dropped: `compare_*`, `cosmos_out*`, `recon_*`, `gate_fps15`, `_contact_preview`, logs and all `*.mp4`. The release code on the `code` branch uses its own `third_party/wan22_vae` and was not touched.

## 8. `world_model` deleted from the cluster (2026-12-26)

`/group2/ct/weihanx/world_model` no longer exists locally. Before deletion every remaining local-only file (55,361 paths, 9.7 GB:
development code, logs, result tables, baseline scripts and readouts, all five VAE LoRA variants, local React variants, old action
encodings) was packed into one tar per top-level directory and uploaded to the private Hub repo `WitneyWW/acts-world-model` under
**`final_archive_20261226/`** (tar contents compared byte-for-byte with the disk, sha256 of every archive verified on the Hub).
`final_archive_20261226/README.md` there explains how to restore on another server: either reproduce from the release (branch `code`
+ the Hub repos of section 1), or unpack the archive into a new `world_model/` and re-download the large data listed in section 5.
All "kept locally" / "local copy" statements above are superseded by this section: the local paths now only describe where a file
belongs after restoring.
