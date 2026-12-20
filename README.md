# akars

Rust rewrite entry point for AKA-00 hardware control on SG2002.

Implemented scope:

- USB camera capture from `/dev/cvi-usb-camera0` using the StarryOS ioctl protocol.
- MJPEG decode and letterbox preprocessing through a pure Rust image pipeline.
- YOLOv8 CVI runtime inference and postprocess from `aka-sg2002/detect.*`.
- UART motor protocol from `aka-rk3588/motor/uart_motor_driver.*`.
- ZP10D arm UART protocol from `aka-rk3588/arm`.
- Tennis chasing and grab state machine from `aka-sg2002/tennis.cpp`.

`AKA-00/demo` and shell scripts are intentionally not rewritten here.

Host builds compile the pure Rust pieces and use a TPU stub. SG2002 builds link
only the TPU SDK runtime libraries for `riscv64gc-unknown-linux-musl`.

Build for SG2002:

```bash
cd akars
scripts/setup.sh
scripts/build.sh
```

`scripts/setup.sh` installs the Rust target, initializes the TPU SDK submodule,
downloads the Xuantie V3.4.0 musl toolchain, verifies its SHA-256, and extracts
it to `toolchains/xuantie-v3.4.0`. The TPU SDK lives at
`toolchains/tpu-sdk-sg200x` as a git submodule.

For an offline setup, provide the toolchain archive explicitly:

```bash
scripts/setup.sh --archive /path/to/Xuantie-900-gcc-linux-6.6.36-musl64-x86_64-V3.4.0-20260323.tar.gz
```

Override local paths when needed:

```bash
AKARS_TOOLCHAIN_DIR=/path/to/xuantie-v3.4.0 \
AKARS_TPU_SDK_DIR=/path/to/tpu-sdk-sg200x \
scripts/build.sh
```

Build facts:

- Target: `riscv64gc-unknown-linux-musl`. The AKA-00 board runs a musl rootfs,
  not glibc and not bare-metal `-none-elf`.
- Rust uses the prebuilt target `std`; nightly and `-Zbuild-std` are not needed.
- `.cargo/config.toml` disables static CRT and requests the board loader:
  `/lib/ld-musl-riscv64v0p7_xthead.so.1`.
- `scripts/linker.sh` uses the Xuantie V3.4.0 GCC driver directly; its GNU ld
  links current Rust output successfully.

The output binary is `target/riscv64gc-unknown-linux-musl/release/akars`. On the
device it needs `libcviruntime.so`, `libcvikernel.so`, and the matching
`libstdc++.so.6` reachable via `LD_LIBRARY_PATH`.

Upload the binary to a rootfs partition device, for example an SD card second
partition:

```bash
scripts/upload.sh /dev/sda2
```

This also copies the motion-parameter config (`akars.toml`, falling back to
`akars.example.toml`) to `/root/akars.toml`. An existing on-board config is kept
unless you pass `--force-config`, so tuned values survive re-uploads.

Run on device:

```bash
./akars /path/to/yolo_model.cvimodel \
  --camera /dev/cvi-usb-camera0 \
  --motor /dev/ttyS3 \
  --arm /dev/ttyS2
```

Useful options:

- `--frames N`: stop after N frames for smoke tests.
- `--conf X`: confidence threshold, default `0.5`. `[detect] conf_threshold` in the
  config file, when set, takes precedence (see "Lost-ball search" below).
- `--iou X`: NMS IOU threshold, default `0.5`.
- `--classes N`: class count, default `1`.
- `--config PATH`: motion-parameter config, default `/root/akars.toml`.

## Motion parameter tuning

The chassis (chasing, lane-keeping, turn pulses, approach-speed grading, search
and back-off), the grab state machine (distance thresholds, confirm frames, per-
phase durations), the arm (servo pose angles, pulse calibration, grasp timings),
the bucket chase (target colour, approach speeds, find/deposit timings) and the
motor mapping (`speed_scale`, `min_speed`, `ppr`, `pwm_freq`) are read
from a TOML file at startup instead of being compiled in. Edit the file and
restart the program — no rebuild needed.

- Default path is `/root/akars.toml` (next to the `/root/akars` binary);
  override with `--config PATH`.
- `akars.example.toml` in this directory lists every key with a one-line
  description and the values calibrated on a real car. They are a starting
  point, not neutral constants — servo angles, grab distances and the turn
  polarity depend on the individual arm/claw mounting, so re-check them per
  vehicle. Copy it to `/root/akars.toml` and edit.
- The whole file, any `[section]`, or any single key may be omitted; a missing
  value falls back to the compiled-in default declared in `src/config.rs`, which
  mirrors the `pub(crate) const` values in `src/robot.rs` and `src/arm.rs`. Those
  defaults are not repeated in the example file, so the numbers written there are
  purely the tuned ones. A missing or unparseable file only prints a warning and
  runs entirely on defaults.
- `--iou` / `--classes` and the device paths stay on the command line; the motion
  parameters above and the detection threshold (`[detect] conf_threshold`) are
  externalized.
- `[chassis] turn_reverse = true` mirrors the left/right steering polarity for every
  closed-loop differential on the chassis — the chase correction, the lost-ball
  search turn, the bucket-approach proportional steer and the bucket search spin. It is
  meant for boards whose two motor channels are wired to the opposite sides (a
  "left" command physically turns right). Chasing is normally closed-loop (it
  corrects toward the ball) but still inherits the mirror so all paths stay
  consistent. Use `false` for a normally wired car instead of rebuilding.
- **Lost-ball search: continuous spin, slow second lap, lower threshold.** After
  `lost_grace_frames` missed frames the car spins in place toward the side the ball
  was last seen — a drive command every frame, never a brake, so the rotation never
  stutters. A ball at ~2m is only ~14x20 px and its confidence sits right at the 0.5
  threshold, so it is easily missed while spinning. Three settings recover it:
  - `[detect] conf_threshold` (e.g. `0.3`) lowers the detection threshold. It is the
    only gate in the detection path — there is no size/radius filter. Below 0.5 a
    candidate has to be seen in two frames out of three before it is accepted, so a
    single noisy frame cannot stop the search.
  - After one full revolution without a ball the search turns slowly about the inner
    wheel: the inner wheel stops and the outer wheel keeps the first-lap speed
    (`[chassis] search_slow_speed`, default = `idle_speed`). The turn rate roughly
    halves while the driven wheel's load stays what it was, instead of pushing the PWM
    below the chassis' static-friction floor (which would make it stutter). The lap is
    recognised by aligning each frame's horizontal luma profile with the profiles
    recorded during the lap (two consecutive frames must match); `[chassis]
    search_lap_max_ms` is the fallback when the view has no features. If the slow turn
    stalls — a break-away kick fires although the first lap needed none — the search
    reverts to the normal in-place spin.
  - Watch the `[search]` log lines: `full turn done ... -> slow turn about the inner
    wheel` (lap recognised, with the measured lap time), `no full turn recognised within
    ...` (fallback timer), `slow turn stalled ... -> back to spinning in place`.
  - The first lap runs at `[chassis] idle_speed`. It sits just above the
    static-friction floor, so a small step changes the spin rate a lot (42 is
    27 % PWM, 48 is 29 %). Keep the lap inside what the lap recognition can
    follow: about 140 px of image shift per frame. A lap shorter than `[chassis]
    search_lap_min_ms` (1500 ms built in) is only recognised on its second
    return, because only frames at least that old are compared; lower the key
    (600 ms in `akars.toml`) so a fast first lap is recognised as soon as the
    view comes back. Tune with the `full turn done ... (X.Xs)` line: raise
    `idle_speed` while laps keep being recognised; `no full turn recognised`
    while the car really is turning means it is too fast. The slow laps are not
    affected (`search_slow_speed` is clamped to at most `idle_speed`).
  False positives after lowering the threshold (the car runs off after nothing) mean
  `conf_threshold` is too low; raise it again.
- **The far and mid stages of the ball approach have their own PWM ceiling:
  `[chassis] chase_speed_scale`.** Logical speeds stop at 100, so with
  `[motor] speed_scale = 50` the far stage (`chase_speed_far = 86`) plus the
  steering differential (`turn_pulse_speed_diff = 14`) already sits at that
  ceiling and raising the numbers achieves nothing. While the ball's area ratio
  is below `chase_mid_area` the chase is driven with the borrowed scale instead
  (`Motor::scaled`, the same mechanism as `[bucket] approach_speed_scale`): at
  60 the far stage goes from 44 % to 53 % PWM and the mid stage from 38 % to
  46 %. The near stage — the last stretch up to the grab — the alignment
  pulses, the reverse pulses and the search all keep the global scale, so the
  final approach is unchanged. Leave the key out to inherit the motor scale.
- `[grab] grab_turn_direction = "left" | "right"` sets the open-loop pre-grab turn
  side on its own, independent of `turn_reverse`. Because the claw sits off-center
  from the camera and that offset side varies with how the arm is mounted, different
  cars need to turn toward different sides to bring the ball in front of the claw,
  so this is an explicit per-car calibration value rather than something derived from
  the wiring polarity.
- **Open-loop chassis motions are wall-clock timed, never frame-stepped.** The
  pre-grab blind turn is `grab_turn_count` pulses of `grab_turn_ms`, separated and
  followed by `grab_turn_gap_ms`; the back-off is one reverse pulse of
  `grab_backoff_ms`. Both run to completion inside a single call and brake
  immediately at the end, instead of being advanced one frame at a time. They used
  to be stepped by the frame loop, which let the frame period (~60ms, and much
  longer whenever the camera hiccups) quantize the pulse: the same config would
  sometimes deliver half a pulse and sometimes sweep the whole motion in one go, so
  the claw landed in different places and the reverse pulse occasionally backed
  much further than intended. Braking at the end of every pulse also stops it from
  inheriting the previous one's residual spin. The motion per grab is now
  repeatable; retune `grab_turn_ms` / `grab_turn_count` if the claw starts stopping
  short, since the pulses no longer carry that coast over.
- After the back-off pulse the car stays still for a short **settle window** before
  the distance is re-judged, so the EMA has taken in fresh post-back-off frames;
  judging immediately would re-use the pre-back-off (too-close) reading and back off
  forever. That window never moves the chassis, so its frame-based timing cannot
  turn into displacement.
- `[bucket] chase_bucket = true | false` decides whether a successful grab hands over
  to the "chase the bucket -> deposit the ball" loop (`true`, the default) or the
  claw just releases in place and the car chases the next ball (`false`). It used to
  live in `[grab]`; a stale `[grab] chase_bucket` is now ignored, so move it into
  `[bucket]`. For quick on-car debugging the `AKARS_NO_BUCKET` environment variable
  force-disables the bucket loop without editing the config file.
- `[bucket]` holds everything the bucket chase itself needs, so a colour or
  distance retune never needs a rebuild: the target colour as a **name**
  (`bucket_color = "blue" | "red" | "green"`, blue by default), the blob
  `min_area_fullres`, the `confirm_frames` / `lost_frames` de-bounce counters, the
  `search_speed` spin, the two-stage approach (`approach_speed`, `brake_speed`,
  `area_brake`, `area_deposit`), the proportional steer (`k_turn`, `max_bias`,
  `center_dead_zone`) and the deposit timings (`brake_ms`, `deposit_ms`, `home_ms`,
  `deposit_backoff_ms`). `deposit_backoff_ms` is a short straight reverse run taken
  **as soon as the claw has opened**, before the arm leaves its carry pose. The ball
  is dropped with the claw right over the bucket mouth; swinging the open arm up to
  its ready pose, or closing the claw, while the car is still there drags the claw
  across the rim, and the car then backs away with the claw hooked on the bucket. So
  the order is: open the claw, reverse straight with the arm held and the claw open,
  then return the arm to its ready pose and close the claw once the car is clear.
  Backing off also clears the chassis for the next action, an in-place spin to
  search for a ball, which would otherwise sweep it into the bucket. Unlike the
  pre-grab back-off (a wall-clock pulse that runs to completion inside one call,
  because it has to stop the claw at a precise distance) this one only has to get
  clear of the rim, so it is an ordinary frame-stepped timed phase at
  `[chassis] backward_speed`: a frame of slop does not matter and the camera loop
  keeps running. `0` disables the reverse; the arm then returns to its ready pose
  while the car is still at the bucket (the old behaviour).
- **While carrying a ball the car steers around other balls on the way to the
  bucket** (`[bucket] avoid_balls`, on by default). Only during the approach
  phase does the main loop run the tennis detector on the same frame as the
  bucket colour detection (so the approach loop runs at ~20 fps instead of
  faster, and only while the car is driving). The obstacle is the nearest ball
  that is confident, not too far away and not the carried one — the carried
  ball sits at the bottom centre of the picture, large and cut off by the
  bottom edge, which is also what any ball looks like once it is under the
  claw, too late to avoid. A ball blocks the path when its horizontal offset
  from the bucket is smaller than the room the car needs: `avoid_clearance_cm`
  (18 cm) turned into pixels from the ball's area (distance ≈ 7.3 cm / √area,
  focal length ≈ 500 px). The car then aims at a point that far to the side of
  the ball — on the bucket's side, so the detour is the short one — and drops
  to the mid approach speed; driving at that point passes the ball at the set
  clearance. When the ball has come alongside (area ≥ 0.10) or leaves the
  picture, the car keeps the last command for `avoid_hold_ms` so the nose does
  not swing back into it, then homes on the bucket again. Three guards: a
  detour longer than `avoid_max_ms` is abandoned; a ball that fails to grow by
  8 % within a second means the car is not really closing on it (typically the
  carried ball taken for an obstacle) and that detour is abandoned too; after
  either the car ignores balls for `avoid_max_ms`. The pixel geometry is an
  estimate, so `avoid_clearance_cm` is the number to tune: raise it if the car
  clips a ball, lower it if the detour is too wide. Log lines: `[bucket] avoid:
  ball in the way ... -> passing on the left/right side`, `... ball passed ->
  back to the bucket`, `... gave up (...)`.
- **Wall-crash escape while searching for the bucket** (`[bucket] wall_escape`,
  on by default). A search spin whose picture stops changing is normally static
  friction and gets a break-away kick every ~1.3 s. But if the picture has been
  still for `[bucket] wall_crash_ms` (2 s) **and** the car demonstrably moved
  at some point during this search (the initial standstill of a fresh spin is
  never treated as a wall — that is what the kicks are for) **and** no bucket
  is in front, the car is pinned rather than stuck: it reverses straight for
  `[bucket] wall_backoff_ms` (400 ms) at the break-away speed, then resumes the
  search spin. The reverse itself counts as motion, so a car that gets pinned
  again does not need a fresh grace period. Only the bucket search phase has
  this; the ball chase keeps its kick loop (a wall there usually means the ball
  is at the wall too, and pushing is the right move). A featureless scene can
  still fool the stillness check into a needless back-off; the cost is half a
  second of reversing. Log lines: `[bucket] wall crash: spinning but stuck for
  X.Xs ... -> back off`, `wall escape: reversing ...`, `wall escape done ->
  searching for the bucket again`.
  The hue window, the saturation/value floors and the chroma-plane fast reject behind
  each colour name are **not** in the file: they live in the preset table in
  `src/bucket.rs`, because a hand-tuned H/S/V window is exactly how you
  lose a blue bucket (most real blues sit near H=210, not at 240). Add a colour
  there if you need one; yellow is deliberately absent since the tennis ball is
  yellow-green. Two guardrails that used to be compile-time assertions now run at
  load time: both approach speeds are raised to the minimum speed that actually
  moves the car (`>= 20`), and `brake_speed` is capped at `approach_speed` — the
  reference's creep speed of 5 maps to ~15% PWM, the car never moves in the brake
  band, the area stops growing and the car parks forever at `area_brake`.
  `akars capture --bucket` reads this file too and prints the colour it is judged by
  (including the mean H of the saturated pixels in view), so you can tell which name
  fits the real bucket.
- `[bucket] search_direction = "left" | "right"` picks the side the car spins while
  looking for the bucket (left by default). Which side reaches the bucket first
  depends on the venue layout, so it is a config value rather than a constant; like
  every other closed-loop differential it is mirrored by `[chassis] turn_reverse`.
- `[bucket] approach_speed_scale` (optional) is a PWM full-scale percentage used
  **only** while approaching the bucket. The three approach speeds are logical
  values capped at 100, so under e.g. `[motor] speed_scale = 50` the fast tier can
  never output more than 50% PWM however high it is set. `approach_speed_scale = 60`
  lifts that ceiling for the approach alone (100 -> 60% PWM) while chasing, turning,
  searching and backing off keep using `[motor] speed_scale`, so none of their
  calibration changes. The scale is borrowed for the approach branch only and
  restored on exit, and the stall kick plus the "minimum PWM that moves the car"
  floor of `brake_speed` are computed with it. Omit the key (the default) to inherit
  the motor value. It needs a binary that knows the key: an older build ignores it
  and maps the logical speeds with the motor scale instead.
- **A grab only counts if the claw actually closed on the ball.** After the full
  grab sequence — including the lift — `arm.grab()` reads the claw position back
  over the servo bus (ZP10S `#002PRAD!` -> `#002P1500!`) and compares it with the
  close target: a held ball blocks the jaws, so the servo stalls clearly above
  `[arm] id2_angle_close`; an empty close walks all the way to it. The read happens
  **after the lift**, not right after closing: closing on the ball is not the same
  as still holding it once the arm is up, and a ball that slips or gets shaken out
  mid-lift lets the (still commanded) jaws close the rest of the way. That is also
  the final holding state the bucket chase inherits. A **missed** grab never enters
  the bucket/deposit stage — the car goes straight back to the chase -> grab loop
  with the claw left closed (the arm is already back at its ready pose after the
  lift), so a `chase_bucket = true` car can no longer drive off hunting a bucket
  with an empty claw. Tune the
  empty-close band with `[arm] grab_close_tolerance_deg` (degrees above the close
  angle still counted as empty) on the logged `claw closed to N deg` line; the
  boundary is `id2_angle_close + grab_close_tolerance_deg`, so it moves with the
  close angle — when the close angle is tightened to grip harder, widen the
  tolerance by the same number of degrees to keep the verdict where it was
  calibrated. (The close angle is the only grip-strength knob here: the servo is a
  position servo and keeps pushing towards it while the ball blocks the jaws, up to
  the servo's own torque limit.) Set
  `[arm] grab_verify = false` to skip the read entirely (or when the servo
  firmware does not answer `PRAD`). With no reply the verdict degrades to
  "unknown" and the old keep-going behavior is kept, so a car without position
  feedback keeps working exactly as before.
- **The claw waits closed and only opens on the way down.** While the car chases,
  the jaws sit closed at the ready pose: that is how the program starts
  (`tuck_pos()`), how an empty close hands back to the chase (no reopening), and
  how a deposit ends. The grab sequence closes the claw again right before the
  distance adjust and the blind turn, so when the arm goes down the jaws open
  during the descent instead of already being wide open — a wide-open claw
  coming down is the wider silhouette and knocks an off-centre ball away with a
  jaw tip first. The first ball and the re-grab after an empty close used to be
  the two exceptions (they waited with the jaws open); both now take the same
  path as every ball after a deposit. One exception stays on purpose: when a
  release could not be confirmed the claw is left open so an unfallen ball is
  not gripped again (`[bucket] deposit: keeping claw open`); the next grab
  sequence closes it.
- **Arm and claw speed is one number: `[arm] grab_move_time_ms`.** Every arm or
  claw motion — the descent with the claw opening, the close, the lift, and the
  deposit's release, arm return and re-close — is sent with it as the servo's
  travel time (500 ms by default; it was 1000 ms for the grab and a hard-coded
  900 ms at the bucket). Smaller is faster; below what the servo can physically
  do it just moves flat out, so a too-small value only means the motion no
  longer matches the number. The three waits after the grab steps
  (`grab_settle_pre_close_ms`, `grab_settle_close_ms`, `grab_settle_lift_ms`;
  800/600/700 ms) include the motion and are clamped to never be shorter than
  `grab_move_time_ms`, so the claw cannot start closing while the arm is still
  going down even if only the move time is retuned; a test keeps the built-in
  default, the example and `akars.toml` self-consistent. At the bucket the
  release and the arm return are confirmed by reading the servo positions back,
  and polling starts once the motion is half done (never later than the old
  550/450 ms), so each step ends as soon as the servo has arrived. A grab now
  blocks for 2.1 s instead of 3.7 s. To go faster, lower `grab_move_time_ms` and
  the three waits with it; back off if the ball is knocked away as the claw comes
  down, slips out during the lift, or the arm visibly arrives after the claw. The
  `[arm] grab: move …ms, wait …/…/…ms` line in the log shows what is in effect.
- The grab trigger compares an **EMA-filtered** ball area ratio (`[grab]
  area_filter_alpha`) against `grab_area` with a **hysteresis band** (`[grab]
  grab_hysteresis_frac`, a fraction of `grab_area`): jitter of the raw YOLO box
  around the threshold line no longer resets the confirmation. The dwell is timed
  in **milliseconds** (`[grab] grab_confirm_ms`), not frames, so the trigger
  distance no longer depends on camera framerate. While confirming, the chassis
  actively brakes (`CMD_BRAKE`) instead of coasting to a stop, and once engaged the
  straight segment stops creeping forward.
- **The grab distance is closed-loop on the settled area.** `grab_area` is where
  the ball should be when the claw goes down (the area it shows with the car
  stopped at the claw's sweet spot), but it is also the brake line — and the car
  still coasts several centimetres after the brake, so where it ends up is not
  where it crossed the line. When the dwell fires the car has been braking for the
  whole window, so the *raw* area of that frame is the real distance; it has to
  lie in `grab_area × (1 ± [grab] grab_area_tol)`. Too close (the claw would land
  ahead of the ball and only pinch its front half) → a short reverse pulse; too
  far → a short forward pulse. After each pulse the car holds still for a settle
  window and the distance is re-measured from fresh frames, up to 2 retries. The
  first pulse lasts `[grab] grab_adjust_ms`; later pulses are sized from how far
  the previous one actually moved the car (distance ∝ 1/√area) and doubled when it
  did not move at all. Still out of band after the retries, or ball lost → abort
  back to chasing. A ball inside the band goes straight to the blind turn with no
  extra delay. `[grab] grab_area_max` only starts the continuous slow reverse
  while the car is still chasing (the "ramming" distance); it no longer decides
  where the grab happens.
- **Ball-out-of-frame too-close signal**: the ball bbox shows the near-clip
  signature — its bottom edge touches the frame bottom, or the rigid-sphere box
  comes out squashed (width − height > 20px; fully-framed boxes measure within
  a few px, clipped ones tens) — the area readout there is clipped and no
  longer a trustworthy distance. While the grab gate is still disengaged, that
  signal enters the same pulse-based backoff used for "too close" at grab
  start (one wall-clock timed reverse pulse, then a settle window and a
  re-measure); once engaged the
  approach is left alone — the dwell already brakes every frame and hands over
  to the grab sequence within ~200ms, whose distance adjustment owns the measured
  back-off. Interrupting mid-dwell would cut every normal coast-in at the
  claw's ~11cm sweet spot and loop chase↔reverse forever. Once stopped, a ball
  whose bottom is clipped while its area is inside the grab band is grabbed as it
  is (normal for a low camera pitch); clipped *and* below the band means the box
  was cut small by the frame edge — that is "too close", never "too far" — and
  gets the full `grab_backoff_ms` reverse first.
- Migration: the old `[grab] grab_confirm_threshold` (consecutive-frame count) is
  gone; leftover keys on a card are ignored and the dwell falls back to
  `grab_confirm_ms` (default 300ms, ~= the old 5 frames at 17fps).

### Calibrating grab distances (area ratio -> physical distance)

`grab_area` and friends are ball-bbox fractions of the **raw camera frame**
(640x360 here; the 640x480 letterbox used for inference is mapped back before
the area is computed, so it never enters the denominator). For a ball of fixed
physical size the area follows an inverse-square law, `a ~= (k/z)^2`, with one
car-specific constant `k` that absorbs ball size, lens and mounting. Measure it
with `akars capture` (or the on-screen bbox) at 2-3 known ball-center distances,
fit `k = z*sqrt(a)`, then translate thresholds:

```text
car1 measured (k ~= 7.2-7.5 cm, valid 120cm down to ~11.5cm):
  0.004 -> ~120cm   0.015 -> ~60cm   0.15 -> ~19cm   0.20 -> ~16cm
  0.39 -> ~11.5cm (armtest claw sweet spot)   0.58 -> ~8.4cm (bottom clipped)
```

Set `grab_area` to the area the ball shows when it sits at the claw's sweet
spot, measured with the car stopped (`akars armtest` finds the spot). It is
both the brake line and the grab distance: the car brakes when the filtered
area reaches it, coasts a few centimetres, and the closed-loop adjustment then
walks it back or forward into `grab_area × (1 ± grab_area_tol)` before the
claw goes down. So the claw lands on the same spot every time regardless of
approach speed or battery. If it still pinches the front half of the ball (car
too close) lower `grab_area` by 0.02–0.03 (≈ 4mm of distance around 0.39); if
it grabs the rear half (too far) raise it by the same step. The `[grab]` log
lines show every step: `too close for the claw (area=…, want …) -> back off
120ms`, `settled at … -> grab`.
Area values well above the sweet spot are unreliable as a distance readout: once
the ball is closer than ~11.5cm its bottom edge leaves the frame, the bbox gets
clipped and stops following `1/z^2` (k drops from ~7.3 to ~6.4 by 0.58). The
area keeps growing monotonically there, which is all the closed loop needs, but
re-check `k` per vehicle and after mounting changes; `akars motortest` verifies
the chassis start/stop/reverse behavior the coast distance depends on.

Test TPU inference on a single image:

```bash
./akars detect /path/to/yolo_model.cvimodel input.jpg --out result.jpg
```

Runs the model on `input.jpg`, prints each detection (class, score, box), and
writes `result.jpg` with the boxes drawn. Same `--classes` / `--conf` / `--iou`
options as above; `--out` defaults to `detect_out.jpg`. Useful for verifying the
model and runtime independently of the camera and motors.

Web control:

```bash
./akars serve \
  --listen 0.0.0.0:8080 \
  --motor /dev/ttyS3 \
  --arm /dev/ttyS2
```

Open `http://<device-ip>:8080/` to control the base and arm from the built-in frontend.
Use `--mock` to run the same frontend/backend on a development machine without AKA hardware.
