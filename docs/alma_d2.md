# Alma-D2 in sumo

Alma-D2 = ANYmal-D + DynaArm2. The MPC samples over the command interface of a low-level whole-body
controller (WBC); the WBC turns commands into joint targets inside every rollout and in the simulation.

## Variants

| Variant   | URDF (rsl_assets/Alma-D2/urdf) | End effector      |
|-----------|--------------------------------|-------------------|
| `hook`    | `alma_hook.urdf`               | hook on the flange |
| `no_hook` | `alma_no_hook.urdf`            | bare flange        |

The no-hook URDF must be the hook URDF minus the `hook` link and `joint_hook`; the converter refuses to build
otherwise, and `test_variants_differ_only_by_hook` checks the generated models. Tasks use the `tool` site
(`dynaarm_END_EFFECTOR`, identical in both variants) as the end-effector point; the hook variant additionally has
a `hook` site.

## Tasks

Every task exists for both variants as `alma_d2_<variant>_<task>` (38 tasks):

| Task | Source |
|------|--------|
| `base` | Alma-D2 scene; counterpart of `spot_base` (stand, fall penalty) |
| `reach` | Alma-D2 scene; tool point to a goal |
| `box_push`, `chair_push`, `cone_push`, `rack_push`, `tire_push`, `box_upright`, `chair_upright`, `cone_upright`, `rack_upright`, `tire_upright`, `chair_ramp`, `barrier_upright`, `barrier_drag`, `tire_roll`, `tire_stack`, `tire_rack_drag`, `rugged_box_push` | the `spot_<task>` scene with Alma-D2 swapped in |

The Spot ports (`sumo/tasks/alma_d2/alma_d2_spot.py`) remove the Spot robot from the Spot task XML, attach
Alma-D2, recreate Spot's frames as sites on Alma-D2 (`site_body` → base, `site_arm_link_fngr`/`site_arm_link_wr1`
→ tool frame, foot and arm-link sites → Alma-D2 feet/links), and re-create all Spot sensors on them. The Spot task
code (objects, rewards, configs, reset distributions, success checks) then runs unchanged. Differences:

* **Action space:** the WBC command vector. Spot rewards see it in Spot's control layout (base velocity
  commands mapped by name); `w_wbc_command` (added to each config) weighs a normalized WBC command cost.
* **No gripper:** in `barrier_upright`, `barrier_drag` and `tire_rack_drag` the resistance-based grasp terms are
  zero; grasp-point proximity and gripper-orientation terms use the tool frame (Spot's gripper x-axis = tool
  z-axis, the flange normal). Grasping tasks can only be solved by hooking/pushing.
* **Physics:** Alma-D2's timestep (0.005 s) and solver settings replace the Spot scene's, so the WBC always runs
  at its trained rate.
* **Resets:** samples where Spot's distribution puts the object inside the robot are redrawn (Spot has the
  same overlap in a few percent of resets).
* **Failure:** Spot tasks without a failure check get a fall check (base below `spot_fallen_threshold`).
* Rewards that use Spot's standing height as a torso target (`tire_stack`) keep Spot's 0.52 m; Alma-D2 stands
  at 0.59 m.

With the stub WBC the robot cannot walk, so only objects within arm reach can be moved.

## Run

```bash
pixi run sumo task=alma_d2_hook_tire_push      # GUI (Viser at http://localhost:8080); switch task in the GUI
pixi run sumo task=alma_d2_no_hook_barrier_upright
pixi run python -m sumo.run_mpc --init-task=alma_d2_no_hook_box_push --visualize
pixi run pytest tests/test_alma_d2.py -v
```

MPC updates take ~0.1 s (Alma-D2 scenes) to ~0.3 s (Spot scenes with mesh objects) for 32 rollouts over a 2 s
horizon, since the WBC rollouts run in Python.

## Selecting the WBC

The spec is chosen per variant with `SUMO_ALMA_D2_<VARIANT>_WBC_SPEC` (e.g. `SUMO_ALMA_D2_NO_HOOK_WBC_SPEC`),
falling back to `SUMO_ALMA_D2_WBC_SPEC` for all variants (task, rollouts and simulation all resolve it the same
way). Default:
`sumo/wbc/specs/alma_d2_stub.yaml`, a placeholder that holds the stance and tracks arm joint commands. It
ignores base velocity commands, so the robot does not walk.

To plug in the learned WBC:

1. Export the policy to ONNX with a single observation input and a dynamic batch axis.
2. Copy `sumo/wbc/specs/alma_d2_wbc.template.yaml` next to it and fill every `TODO` from the training config:
   joint order, default joint positions, action scale, PD gains, command layout (= MPC action space), and
   observation terms in order. Missing observation terms go in `sumo/wbc/observations.py`.
3. `export SUMO_ALMA_D2_WBC_SPEC=/path/to/alma_d2_wbc.yaml` (or one spec per variant, if the WBC was
   trained separately for each end effector).
4. Check it stands: `pixi run sumo task=alma_d2_hook_base` (and `alma_d2_no_hook_base`). To walk in the
   Spot tasks, the base velocity commands must be named `base_lin_vel_x`, `base_lin_vel_y`, `base_ang_vel_z`.

## Robot model

`sumo/models/xml/alma_d2/alma_d2_<variant>.xml`, `scene_<variant>.xml` and `sumo/models/meshes/alma_d2/` are
generated from rsl_assets:

```bash
# Dynaarm2 / ZED meshes are Git LFS objects on the dev/mm/locoma branch of rsl_assets
cd ../rsl_assets && git lfs fetch origin origin/dev/mm/locoma --include="Dynaarm2/meshes/**,ANYmal-D/meshes/zed/**"
for f in $(git ls-tree -r --name-only origin/dev/mm/locoma | grep -E '^(Dynaarm2/meshes/|ANYmal-D/meshes/zed/)'); do
  mkdir -p "$(dirname $f)"; git show "origin/dev/mm/locoma:$f" | git lfs smudge > "$f"; done
cd ../sumo && pixi run python scripts/build_alma_d2_mjcf.py            # all variants
```

To add a variant, add it to `ALMA_D2_VARIANTS` in `sumo/tasks/alma_d2/alma_d2_constants.py` and re-run the
converter; all tasks are registered for it automatically. New Spot tasks are ported automatically too.

The converter merges fixed links itself (MuJoCo's `fusestatic` loses about half the mass on this URDF) and
checks that mass, COM, geom and site placement match the unfused model. Actuator gains in the XML are
placeholders; the WBC spec overrides them at runtime.
