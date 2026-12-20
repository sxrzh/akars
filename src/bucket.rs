//! 彩色桶识别 + 「抓起来 → 找桶 → 放进去」的状态机。**默认目标是蓝色**
//! (`[bucket] bucket_color`,预设表见 `color_preset`)。
//!
//! 移植自 /tmp/aka-rk3588（同类小车的 C++ 实现）：
//!   - 检测器：`test_cmds.cpp:458-704`（`_rgb2hsv` / `_is_red` / `_find_red_boxes`）
//!   - 状态机：`tennis.cpp:329-441`（FIND_BUCKET / APPROACH_BUCKET）+ `:340-361`（DEPOSIT）
//!
//! 四处与参考**故意不同**，原因写在各处的注释里：
//!   1. 检测跑在**色度网格**上（320×240），不是全分辨率 RGB —— 零拷贝路径下用户态
//!      根本没有像素，只有 ioctl 4 拷回来的 I420/I422。颜色本来就只在色度里，
//!      而面积比是尺度无关的，所以 0.90 / 0.70 这些阈值原值就可用。
//!   2. `BUCKET_SEARCH_SPD` 用 24（本仓库 `IDLE_SPEED`）而不是参考的 12 ——
//!      12 映射后 PWM 约 20%，低于 `robot.rs` 注释里实测的"下单但车不动"线。
//!   3. 趋近用**独立的连续比例差速**，不接 `robot.rs` 的 `servo_step` —— 参考就是连续
//!      比例；我们的球道因为连续修正会摆头才改成脉冲+静置（见 `robot.rs:98-128`）。
//!      桶是静止大目标、末端还有 350ms 硬刹托底，所以这里回归连续控制，且完全隔离在
//!      本模块内，不会渗进追球逻辑。但接线极性补偿是共享的：左右方向同样过
//!      `[chassis] turn_reverse`，和追球/丢球搜索/找桶旋转同源，不然轮子通道反接的
//!      底盘在追桶时会左右反向。
//!   4. 舵机角度不搬（两边标定不同），只搬时序。
//!   5. **目标色可配**:参考写死红色,我们用蓝色。颜色判据(色相窗口 + S/V 下限 + 早退
//!      用的色度平面)全部收在 `color_preset` 这张预设表里,配置文件只写颜色名
//!      (`[bucket] bucket_color = "blue"`);其余代码颜色无关,加一种颜色只加一行。

use crate::arm::Arm;
use crate::camera::PlanarFormat;
use crate::config;
use crate::motor::Motor;
use std::time::{Duration, Instant};

// ── 趋近参数的**内置默认值**（与参考同名同值）─────────────────────────────
//
// 下列常量全部可以通过配置文件 `[bucket]` 段覆盖（`config::BucketConfig`）。
// 这里只留默认值，作为单一真值来源：`config.rs` 的默认值直接取这些常量，
// 所以配置文件缺项时行为与硬编码时代完全一致，改参数则不用重编译。

/// 桶面积比 ≥ 此值 → 够近，可以放球。
pub(crate) const BUCKET_AREA_DEPOSIT: f32 = 0.90;
/// 桶面积比 ≥ 此值 → 进入制动区，降到蠕行速度（避免撞桶）。
pub(crate) const BUCKET_AREA_BRAKE: f32 = 0.70;
/// 远距快速趋近速度（面积 < `area_brake * 0.5`）：拿到球后先快速冲向桶，转向 bias 同步按比例放大。
pub(crate) const BUCKET_APPROACH_SPD_FAR: i32 = 55;
/// 中距趋近速度（`area_brake * 0.5` ≤ 面积 < `area_brake`）。
pub(crate) const BUCKET_APPROACH_SPD: i32 = 25;
/// 制动区（面积 ≥ 0.70）的蠕行速度。
///
/// **不能照抄参考的 5**。参考写 5，但它的 `min_speed` 同样是 15，所以 5 映射后只有
/// 15% PWM —— 而本车实测"推得动整车"的下限是 26%（速度 20，见 `MIN_MOVING_SPEED`）。
/// 5 只有下限的六成，车原地不动；不动则面积不涨，于是永远卡在 0.70~0.89 出不去。
/// 参考那边多半也没真跑进过制动区。
///
/// 取 22：高于下限且留一点余量，又明显低于趋近档 25，两级才还有意义。
pub(crate) const BUCKET_BRAKE_SPD: i32 = 22;
/// 实测能推得动整车的最低速度档。低于它 PWM 过不了静摩擦，车"看着在下令、不动"
/// （来源：`robot.rs` 接近速度分级那段的实测结论，值 20 → 26% PWM）。
/// 这条是**护栏不是参数**：不顺配置文件下发，两级速度都按它钳制（见 `approach_speeds`）。
const MIN_MOVING_SPEED: i32 = 20;
/// 制动区最低实效 PWM（%）：对齐本车持续滚动下限（`chase_speed_near=40 -> 26% PWM`），
/// 防止低 `speed_scale`（如 50%）下 `brake_speed=26 -> 20% PWM` 落入静摩擦死区原地卡死。
const BUCKET_MIN_APPROACH_PWM: i16 = 26;
/// 趋近阶段基于桶检测框判断画面停滞的容差：连续 `BUCKET_STALL_FRAMES` 帧内面积与中心
/// 几乎未变，说明车轮未动（不受相机单像素噪点/频闪影响）。
const BUCKET_BOX_STALL_AREA_EPS: f32 = 0.015;
const BUCKET_BOX_STALL_CX_EPS: i32 = 10;
/// 亮度网格每个采样点做块平均时的半径（`[c-4..=c+4]` 即 9×9 像素块，以 `c` 为中心，
/// 既带来 9× 噪点抑制，又避免偶数对称窗口在边界上精确抵消）。
const LUMA_PATCH_HALF: usize = 4;
/// 绕行时车身中线离挡道球心的距离(厘米)。
pub(crate) const BUCKET_AVOID_CLEARANCE_CM: f32 = 18.0;
/// 挡道的球从画面里消失后,照原指令再直走的时长(毫秒)。
pub(crate) const BUCKET_AVOID_HOLD_MS: u64 = 350;
/// 单次绕行的时长上限(毫秒):也是放弃之后不再理球的那段时间。
pub(crate) const BUCKET_AVOID_MAX_MS: u64 = 4000;
/// 找桶旋转被挡住(撞墙)的判定时长(毫秒):静摩擦助推约每 1.3s 一次,这段时间里已经试过
/// 仍转不动,而这一轮找桶里确实转过 —— 是被墙挡住,不是起步的静摩擦。
pub(crate) const BUCKET_WALL_CRASH_MS: u64 = 2000;
/// 撞墙脱困的倒车时长(毫秒):稍微退开一点,回头再旋转找桶。
pub(crate) const BUCKET_WALL_BACKOFF_MS: u64 = 400;
/// 球心到相机的距离 ≈ 这个值 / √面积比(厘米,见 README「Calibrating grab distances」)。
const BALL_RANGE_CM: f32 = 7.3;
/// 相机焦距(640 宽下的像素数):一个物体偏开车头方向多少弧度,画面里就偏开多少倍焦距的像素。
const CAMERA_FOCAL_PX_640: f32 = 500.0;
/// 面积比不到这么大的球还在 1.5m 开外,不构成挡道。
pub(crate) const OBSTACLE_MIN_AREA: f32 = 0.002;
/// 面积比到了这么大,球已经并到车头旁边(约 23cm):这一颗算是让过去了。
const OBSTACLE_PASSED_AREA: f32 = 0.10;
/// 绕行以来球的面积比至少要涨到这个倍数,才算车确实在靠近它;这么久(毫秒)里不涨就放弃。
const BALL_GROWTH_FACTOR: f32 = 1.08;
const BALL_GROWTH_TIMEOUT_MS: u64 = 1000;
/// 爪里那颗球(或者已经到了爪下的球)的样子:框底落在画面底部这一段里,或者又大又居中。
/// 持球趋近时它一直在画面正下方,不能当成路上的球。
pub(crate) const OWN_BALL_BOTTOM_FRAC: f32 = 0.88;
pub(crate) const OWN_BALL_AREA_FRAC: f32 = 0.8;
pub(crate) const OWN_BALL_CENTER_FRAC: f32 = 0.30;

/// 三级趋近速度（远距快跑 / 中距趋近 / 近距制动）的加载期归一化。
///
/// 踩过这个坑：参考的制动档 5 映射后只有 15% PWM，车在制动区里根本不动，而面积又不会
/// 再涨，于是永远卡在 0.70~0.89 —— 场上表现为"靠近桶就站住"。
/// 这里钳制为 `MIN_MOVING_SPEED <= brake <= approach <= far <= 100`。
fn approach_speeds(cfg: &config::BucketConfig) -> (i32, i32, i32) {
    let approach = cfg.approach_speed.clamp(MIN_MOVING_SPEED, 100);
    let far = cfg.approach_speed_far.clamp(approach, 100);
    let brake = cfg.brake_speed.clamp(MIN_MOVING_SPEED, approach);
    (far, approach, brake)
}

/// 追桶趋近专用的 PWM 满量程缩放:`[bucket] approach_speed_scale` 给了正数就用它,
/// 否则沿用电机全局的 `[motor] speed_scale`。
///
/// 三档趋近速度都是逻辑值、最大 100,在全局缩放(如 50%)下远距档的输出就此封顶;
/// 单独给趋近一段更大的缩放就能继续提速,而不用动追球/搜索/后退的标定值。
fn approach_pwm_scale(cfg: &config::BucketConfig, motor: &Motor) -> i32 {
    match cfg.approach_speed_scale {
        Some(scale) if scale > 0 => scale,
        _ => motor.speed_scale(),
    }
}

/// 转向增益：bias = K × 偏差 / 半宽，夹在 ±MAX_BIAS。
pub(crate) const BUCKET_K_TURN: f32 = 20.0;
pub(crate) const BUCKET_MAX_BIAS: i32 = 8;
/// 中心死区（全分辨率像素）。注意它比追球的死区紧得多：桶是大目标，不需要亚像素级对准。
pub(crate) const BUCKET_CENTER_DEAD_ZONE: i32 = 15;
/// 找不到桶时原地旋转搜索的速度（默认向左转，方向见 `[bucket] search_direction`）。
/// **故意不用参考的 12**，见文件头注释。
pub(crate) const BUCKET_SEARCH_SPD: i32 = 24;
/// 趋近中连续多少帧看不到桶 → 退回搜索。
pub(crate) const BUCKET_LOST_FRAMES: i32 = 10;
/// 连续多少帧看到桶 → 确认（防抖）。
pub(crate) const BUCKET_CONFIRM_CNT: i32 = 3;
/// 放球前的硬刹时长（ms）：低速蠕行靠桶后短刹停稳即可，避免在桶前空等浪费时间。
pub(crate) const BUCKET_BRAKE_MS: u64 = 200;
/// 放球时松爪/抬臂/合爪单步舵机运动时长（ms）：跟 `[arm] grab_move_time_ms`，和抓球共用
/// 同一个快慢旋钮。填了负数按 0 计，不会拼出非法指令。
fn deposit_move_ms(a: &config::ArmConfig) -> i32 {
    a.grab_move_time_ms.max(0)
}
/// 松爪后最早开始轮询 `#002PRAD!` 的等待上限（ms）：实际不晚于运动时长的一半，见
/// [`deposit_poll_min_ms`]。
const BUCKET_DEPOSIT_RELEASE_MIN_MS: u64 = 550;
/// 机械臂开始回待抓位后最早开始轮询 `#001PRAD!` 的等待上限（ms），同样不超过运动时长的一半。
const BUCKET_DEPOSIT_LIFT_MIN_MS: u64 = 450;

/// 放球时松爪、回位两段等待最早开始读回角度的时刻：运动走完一半之后，且不超过原来的固定值
/// `cap_ms`（运动时长比它还长时保持原样）。到位与否由读回的角度说了算，早读只是白读，
/// 所以只要不早于动作可能完成的时刻即可；运动调快以后轮询跟着提前，不必干等。
fn deposit_poll_min_ms(cap_ms: u64, move_ms: i32) -> u64 {
    cap_ms.min(move_ms.max(0) as u64 / 2)
}

/// 松爪放球阶段的最长等待上限（ms）：运动走完一半后一旦实测夹爪张开到位即刻提前进入倒车。
pub(crate) const BUCKET_DEPOSIT_MS: u64 = 950;
/// 机械臂回待抓位阶段的最长等待上限（ms）：运动走完一半后一旦实测舵机1到位即刻提前合爪收工。
pub(crate) const BUCKET_HOME_MS: u64 = 900;
/// 放完球后的**倒退时长**（ms），**排在动爪之前**：松爪确认后手臂保持持球位、爪子
/// 张开直线退出，退完才让机械臂回待抓位、合爪。球是在桶口上方放下的，车还贴着桶就去
/// 抬臂/合爪，张开的爪子会扫到桶沿，随后倒车就钩在桶上。退开之后的下一个动作是
/// 原地旋转找球，不退的话车身一扫也会扫到桶壁。
///
/// 这里只求“退开一点”，不要求停准 —— 所以按帧推进的定时相就够用，不走抓球那个
/// 跑满墙钟的后退脉冲（那个是为了退准）。0 = 不退（此时机械臂在桶口原地回位，
/// 是旧行为）。速度不给新参数，直接用 `[chassis] backward_speed`：和“抓球时太近
/// 先退”是同一个物理动作。
pub(crate) const BUCKET_DEPOSIT_BACKOFF_MS: u64 = 300;
/// 连通域的最小面积（**全分辨率像素数**，色度网格上按采样率折算）。
pub(crate) const BUCKET_MIN_AREA_FULLRES: i32 = 1000;

/// 调参开关：AKARS_BUCKET_LOG=1 时每帧打印桶状态机的决策（默认关；
/// 但阶段切换与周期心跳日志默认开启，避免进入 `[bucket]` 后日志变成黑盒）。
fn bucket_log() -> bool {
    std::env::var("AKARS_BUCKET_LOG").is_ok()
}

/// 脱困助推的目标实际 PWM（%）：高于本车实测 26% 静摩擦下限，且与原版 34% 中速档一致，
/// 无论 `speed_scale` 设为 50 还是 85 都能提供足够且可控的起步力矩。
pub(crate) const BREAKAWAY_TARGET_PWM: i16 = 34;
/// 画面亮度网格静止判定阈值（0..255 平均像素差）：低于此值视为相机画面完全未动。
pub(crate) const STALL_LUMA_DIFF_THRESH: f32 = 2.5;
/// 静摩擦脱困助推持续时长与冷却时长（ms）。
pub(crate) const STALL_KICK_MS: u64 = 250;
pub(crate) const STALL_COOLDOWN_MS: u64 = 500;
/// 找桶阶段连续静止多少帧触发脱困助推（~0.6s）。
const BUCKET_STALL_FRAMES: u16 = 10;
/// 找桶阶段每连续丢失这么多帧（~3s）打印一次色相统计，便于排查光照导致的桶色漏检。
const BUCKET_FIND_HUE_LOG_FRAMES: i32 = 50;
/// 默认日志心跳间隔（帧）：即使未开 `AKARS_BUCKET_LOG`，也约每 1.5s 打印一次状态。
const BUCKET_HEARTBEAT_FRAMES: u16 = 25;

/// 轻量亮度网格快照（8×6 = 48 采样点，约 48 字节，保持 `Copy`），
/// 用于在无目标检测（盲搜球 / 找桶）或低速趋近时判断底盘是否被静摩擦卡住。
pub(crate) const LUMA_GRID_W: usize = 8;
pub(crate) const LUMA_GRID_H: usize = 6;
pub(crate) const LUMA_GRID_LEN: usize = LUMA_GRID_W * LUMA_GRID_H;

#[derive(Clone, Copy, Debug)]
pub(crate) struct LumaSnapshot {
    samples: [u8; LUMA_GRID_LEN],
}

impl Default for LumaSnapshot {
    fn default() -> Self {
        Self {
            samples: [0; LUMA_GRID_LEN],
        }
    }
}

impl LumaSnapshot {
    pub(crate) fn capture(pixels: &[u8], width: i32, height: i32) -> Option<Self> {
        let w = width.max(1) as usize;
        let h = height.max(1) as usize;
        let y_len = w.checked_mul(h)?;
        if pixels.len() < y_len {
            return None;
        }
        let mut samples = [0u8; LUMA_GRID_LEN];
        for gy in 0..LUMA_GRID_H {
            let cy = (gy * h + h / 2) / LUMA_GRID_H;
            let y0 = cy.saturating_sub(LUMA_PATCH_HALF);
            let y1 = (cy + LUMA_PATCH_HALF + 1).min(h).max(y0 + 1).min(h);
            for gx in 0..LUMA_GRID_W {
                let cx = (gx * w + w / 2) / LUMA_GRID_W;
                let x0 = cx.saturating_sub(LUMA_PATCH_HALF);
                let x1 = (cx + LUMA_PATCH_HALF + 1).min(w).max(x0 + 1).min(w);
                let mut sum: u32 = 0;
                let mut count: u32 = 0;
                for y in y0..y1 {
                    let row = y * w;
                    for x in x0..x1 {
                        sum += pixels[row + x] as u32;
                        count += 1;
                    }
                }
                samples[gy * LUMA_GRID_W + gx] = (sum / count.max(1)) as u8;
            }
        }
        Some(Self { samples })
    }

    pub(crate) fn mean_abs_diff(&self, other: &Self) -> f32 {
        let sum: u32 = self
            .samples
            .iter()
            .zip(other.samples.iter())
            .map(|(&a, &b)| a.abs_diff(b) as u32)
            .sum();
        sum as f32 / LUMA_GRID_LEN as f32
    }
}

/// 横向亮度轮廓的格数：640 宽的画面每 16 像素一格。
pub(crate) const PROFILE_BINS: usize = 40;
/// 认“转回了之前的朝向”时，两条轮廓相对平移的搜索范围（格，640 宽下 ±96 像素）。
/// 车常速旋转一帧横移几十像素，转回同一朝向时不会正好停在同一格上。
pub(crate) const PROFILE_MAX_LAG_BINS: i32 = 6;

/// 一帧画面的横向亮度轮廓：每格取全高度的平均亮度。车原地转时整幅画面横向平移，所以两条
/// 轮廓平移后重合（见 [`ColumnProfile::alignment`]）就是同一个朝向 —— 搜索时用它认出
/// “转完了一圈”。比 [`LumaSnapshot`] 细得多（40 列对 8 列），不同的朝向不容易撞车。
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ColumnProfile {
    bins: [u8; PROFILE_BINS],
}

impl Default for ColumnProfile {
    fn default() -> Self {
        Self {
            bins: [0; PROFILE_BINS],
        }
    }
}

impl ColumnProfile {
    pub(crate) fn capture(pixels: &[u8], width: i32, height: i32) -> Option<Self> {
        let w = usize::try_from(width.max(1)).ok()?;
        let h = usize::try_from(height.max(1)).ok()?;
        let bin_px = w / PROFILE_BINS;
        let y_len = w.checked_mul(h)?;
        // 画面太窄时每格不足 1 像素，不取。
        if bin_px == 0 || pixels.len() < y_len {
            return None;
        }
        let mut sums = [0u32; PROFILE_BINS];
        for row in pixels[..y_len].chunks_exact(w) {
            for (sum, chunk) in sums.iter_mut().zip(row.chunks_exact(bin_px)) {
                *sum += chunk.iter().map(|&p| u32::from(p)).sum::<u32>();
            }
        }
        let per_bin = (bin_px * h) as u32;
        let mut bins = [0u8; PROFILE_BINS];
        for (out, sum) in bins.iter_mut().zip(sums) {
            *out = (sum / per_bin) as u8;
        }
        Some(Self { bins })
    }

    /// 两条轮廓相对平移 ±[`PROFILE_MAX_LAG_BINS`] 格之内的最高归一化互相关：1 = 平移后完全
    /// 重合（同一个朝向），0 = 毫无关系。对整体明暗变化（自动曝光）不敏感；任一条几乎是平的
    /// （白墙、空地）时恒为 0，对齐与否没有意义。
    pub(crate) fn alignment(&self, other: &Self) -> f32 {
        (-PROFILE_MAX_LAG_BINS..=PROFILE_MAX_LAG_BINS)
            .map(|lag| self.ncc_at(other, lag))
            .fold(0.0, f32::max)
    }

    /// 轮廓的起伏（标准差，亮度级）。
    pub(crate) fn spread(&self) -> f32 {
        let sum: u32 = self.bins.iter().map(|&b| u32::from(b)).sum();
        let sum_sq: u32 = self.bins.iter().map(|&b| u32::from(b) * u32::from(b)).sum();
        let n = PROFILE_BINS as f32;
        (sum_sq as f32 / n - (sum as f32 / n).powi(2))
            .max(0.0)
            .sqrt()
    }

    /// 只比重叠段。`lag` 是 `self` 比 `other` 向右多看到的格数。各和都先用整数累加：
    /// n·Σxy 与 (Σx)² 最大不过 (40 × 255)² ≈ 1e8，远在 u64 之内。
    fn ncc_at(&self, other: &Self, lag: i32) -> f32 {
        let (a, b) = if lag >= 0 {
            let l = lag as usize;
            (&self.bins[l..], &other.bins[..PROFILE_BINS - l])
        } else {
            let l = (-lag) as usize;
            (&self.bins[..PROFILE_BINS - l], &other.bins[l..])
        };
        let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0u64, 0u64, 0u64, 0u64, 0u64);
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (u64::from(x), u64::from(y));
            sa += x;
            sb += y;
            saa += x * x;
            sbb += y * y;
            sab += x * y;
        }
        let n = a.len() as u64;
        let cov = (n * sab) as f32 - (sa * sb) as f32;
        let var_a = (n * saa) as f32 - (sa * sa) as f32;
        let var_b = (n * sbb) as f32 - (sb * sb) as f32;
        if var_a <= 0.0 || var_b <= 0.0 {
            return 0.0;
        }
        (cov / (var_a * var_b).sqrt()).clamp(-1.0, 1.0)
    }
}

/// 基于画面亮度静止检测的通用静摩擦脱困监测（保持 `Copy`，追球搜索与追桶共用）。
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MotionStallKick {
    prev_luma: Option<LumaSnapshot>,
    stall_frames: u16,
    kick_until: Option<Instant>,
    cooldown_until: Option<Instant>,
}

impl MotionStallKick {
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    /// 外部观测量(如追球 EMA 面积)确认底盘仍在移动时,清零亮度静止帧计数,防止纯色地面误判。
    pub(crate) fn clear_stall_count(&mut self) {
        self.stall_frames = 0;
    }

    #[cfg(test)]
    pub(crate) fn is_kicking(&self) -> bool {
        self.kick_until.is_some()
    }

    /// 由外部停滞信号（例如桶检测框长时间未变化）复用同一助推与冷却窗口触发脱困助推。
    pub(crate) fn trigger_kick(
        &mut self,
        commanded_speed: i32,
        min_kick_speed: i32,
        motor: &Motor,
        now: Instant,
    ) -> Option<i32> {
        if let Some(until) = self.kick_until {
            if now < until {
                let kick_speed =
                    motor.breakaway_speed(min_kick_speed.max(commanded_speed), BREAKAWAY_TARGET_PWM);
                if kick_speed > commanded_speed {
                    return Some(kick_speed);
                }
            }
            return None;
        }
        if let Some(cooldown) = self.cooldown_until {
            if now < cooldown {
                return None;
            }
            self.cooldown_until = None;
        }
        if commanded_speed <= 0 || min_kick_speed <= 0 {
            return None;
        }
        let kick_speed =
            motor.breakaway_speed(min_kick_speed.max(commanded_speed), BREAKAWAY_TARGET_PWM);
        if kick_speed <= commanded_speed {
            return None;
        }
        self.kick_until = Some(now + Duration::from_millis(STALL_KICK_MS));
        self.cooldown_until = Some(now + Duration::from_millis(STALL_KICK_MS + STALL_COOLDOWN_MS));
        Some(kick_speed)
    }

    /// 推进一帧静止检测；若连续 `frames_trigger` 帧画面几乎未动，返回助推速度。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step(
        &mut self,
        pixels: &[u8],
        width: i32,
        height: i32,
        commanded_speed: i32,
        min_kick_speed: i32,
        frames_trigger: u16,
        motor: &Motor,
        now: Instant,
    ) -> Option<i32> {
        let Some(snap) = LumaSnapshot::capture(pixels, width, height) else {
            self.reset();
            return None;
        };
        let kick_speed =
            motor.breakaway_speed(min_kick_speed.max(commanded_speed), BREAKAWAY_TARGET_PWM);
        if let Some(until) = self.kick_until {
            if now < until && kick_speed > commanded_speed {
                return Some(kick_speed);
            }
            self.kick_until = None;
        }
        if let Some(cooldown) = self.cooldown_until {
            if now < cooldown {
                self.prev_luma = Some(snap);
                self.stall_frames = 0;
                return None;
            }
            self.cooldown_until = None;
        }
        if commanded_speed <= 0 || min_kick_speed <= 0 {
            self.prev_luma = Some(snap);
            self.stall_frames = 0;
            return None;
        }
        if let Some(prev) = self.prev_luma.replace(snap) {
            if prev.mean_abs_diff(&snap) < STALL_LUMA_DIFF_THRESH {
                self.stall_frames = self.stall_frames.saturating_add(1);
                if self.stall_frames >= frames_trigger {
                    self.stall_frames = 0;
                    self.kick_until = Some(now + Duration::from_millis(STALL_KICK_MS));
                    self.cooldown_until =
                        Some(now + Duration::from_millis(STALL_KICK_MS + STALL_COOLDOWN_MS));
                    if kick_speed > commanded_speed {
                        return Some(kick_speed);
                    }
                }
            } else {
                self.stall_frames = 0;
            }
        }
        None
    }
}

/// 全局转向极性：`[chassis] turn_reverse` 置 true 时镜像左右，与追球修正/
/// 丢球搜索共用同一份接线补偿。抓取盲转不吃本开关（看 `grab_turn_direction`）。
fn turn_polarity() -> i32 {
    if config::get().chassis.turn_reverse {
        -1
    } else {
        1
    }
}

/// 找桶阶段左右轮目标速度：按 `[bucket] search_direction` 旋转，并经过
/// `[chassis] turn_reverse` 极性镜像，确保与物理左/右一致。
fn bucket_find_wheels(
    speed: i32,
    direction: config::BucketSearchDirection,
    polarity: i32,
) -> (i32, i32) {
    match direction {
        config::BucketSearchDirection::Left => (-polarity * speed, polarity * speed),
        config::BucketSearchDirection::Right => (polarity * speed, -polarity * speed),
    }
}

// ── 检测器 ────────────────────────────────────────────────────────────────

/// 一个目标色连通域的包围盒。**`x, y` 是左上角**（沿用参考 `BucketBox` 的约定）——
/// 不要套用 `detector::Box2d` 的中心约定，两边含义相反。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketBox {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub area: i32,
}

/// 检测结果。坐标已换算回**全分辨率 640×480 坐标系**，这样下游的控制常数
/// （死区 15px、半宽 320、K_TURN）与参考逐字一致，不用重新标定。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BucketResult {
    /// 最大连通域的采样数 / 色度网格面积。与"全分辨率目标色像素占比"等价：
    /// 分子分母同时被采样率除，比值不变。
    pub area_ratio: f32,
    pub cx: i32,
    pub cy: i32,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

/// 色度网格的布局：告诉检测器该去哪里读 U/V、每个采样点覆盖多大的亮度块。
#[derive(Clone, Copy, Debug)]
struct ChromaLayout {
    cw: i32,
    ch: i32,
    /// 每个采样点横向/纵向覆盖的全分辨率像素数（I420 是 2×2，I422 是 2×1）。
    sx: i32,
    sy: i32,
    u_off: usize,
    v_off: usize,
}

impl ChromaLayout {
    fn for_format(planar: PlanarFormat, w: i32, h: i32) -> Self {
        let luma = w as usize * h as usize;
        match planar {
            // Y 满分辨率 + U/V 各 1/4（横纵都减半）。
            PlanarFormat::I420 => Self {
                cw: w / 2,
                ch: h / 2,
                sx: 2,
                sy: 2,
                u_off: luma,
                v_off: luma + luma / 4,
            },
            // Y 满分辨率 + U/V 横向减半、纵向不减。
            PlanarFormat::I422 => Self {
                cw: w / 2,
                ch: h,
                sx: 2,
                sy: 1,
                u_off: luma,
                v_off: luma + luma / 2,
            },
        }
    }

    fn sample_count(&self) -> usize {
        (self.cw * self.ch) as usize
    }

    /// 全分辨率像素数 → 色度网格采样数（向下取整，宁可严一点）。
    fn min_area_chroma(&self, fullres: i32) -> i32 {
        (fullres / (self.sx * self.sy)).max(1)
    }
}

/// 在一帧平面 YUV 里找最大的目标色连通域；找不到返回 `None`。
///
/// `min_area_fullres` 用**全分辨率像素数**表达（与参考的 `min_area=1000` 同量纲），
/// 内部按采样率折算到色度网格。
pub fn detect_bucket(
    frame: &[u8],
    width: i32,
    height: i32,
    planar: PlanarFormat,
    min_area_fullres: i32,
) -> Option<BucketResult> {
    if width <= 0 || height <= 0 {
        return None;
    }
    let layout = ChromaLayout::for_format(planar, width, height);
    let needed = layout.v_off + layout.sample_count();
    if frame.len() < needed {
        return None;
    }

    let mask = build_color_mask(frame, width, &layout);
    let boxes = find_boxes(
        &mask,
        layout.cw,
        layout.ch,
        layout.min_area_chroma(min_area_fullres),
    );
    let best = boxes.iter().max_by_key(|b| b.area)?;

    // 色度网格坐标 → 全分辨率坐标（横向恒定 ×2；纵向 I420 是 ×2、I422 是 ×1）。
    let x = best.x * layout.sx;
    let y = best.y * layout.sy;
    let w = best.w * layout.sx;
    let h = best.h * layout.sy;
    Some(BucketResult {
        area_ratio: best.area as f32 / layout.sample_count() as f32,
        cx: x + w / 2,
        cy: y + h / 2,
        x,
        y,
        w,
        h,
    })
}

/// 诊断用：把画面里"有颜色"（够饱和、够亮）的采样点的 H/S/V 均值报出来。
///
/// 用来对着真桶标定颜色：`detect_bucket` 判不出来时，这里能告诉你桶的实际色相
/// 落在哪 —— 比如"均值 H=25"就说明该把 `bucket_color` 换成 `red`，"均值 H=215"
/// 却报 not found 说明 `blue` 的窗口漏了它。**它故意不走早退那道判据**：那道是给
/// "当前目标色"用的，而标定恰恰要知道"当前目标色之外还有什么颜色"。
///
/// 用法是把桶怼近相机再跑 `capture --bucket`：均值会被画面里所有饱和色一起拉动，
/// 桶占满画面时才等于桶的颜色。它只用来读数定阈值，不参与控制。
///
/// 注意均值是跨 0/360 卷绕取的：蓝色（240）离接缝远，量蓝色很准；
/// 红色（0/360 正好是接缝）会被拉偏，只能当粗参考。
pub fn bucket_color_stats(
    frame: &[u8],
    width: i32,
    height: i32,
    planar: PlanarFormat,
) -> Option<(i32, i32, i32, usize)> {
    if width <= 0 || height <= 0 {
        return None;
    }
    let layout = ChromaLayout::for_format(planar, width, height);
    if frame.len() < layout.v_off + layout.sample_count() {
        return None;
    }
    let w = width as usize;
    // 和检测器用同一条 S/V 下限(取自目标色预设),只是**不卡色相** —— 这正是标定要看的
    // 东西:被阈值卡掉的那些像素到底是什么色相。
    let preset = target_color();
    let (mut hs, mut ss, mut vs, mut n) = (0i64, 0i64, 0i64, 0usize);
    for cy in 0..layout.ch as usize {
        for cx in 0..layout.cw as usize {
            let (h, s, v) = sample_hsv(frame, w, &layout, cx, cy);
            if s < preset.min_sat || v < preset.min_val {
                continue;
            }
            hs += h as i64;
            ss += s as i64;
            vs += v as i64;
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    Some((
        (hs / n as i64) as i32,
        (ss / n as i64) as i32,
        (vs / n as i64) as i32,
        n,
    ))
}

/// 取一个色度采样点，重建出它的 (H, S, V)。
/// 亮度取该采样点覆盖的亮度块均值（I420: 2×2，I422: 2×1）—— 检测器和标定都走这里，
/// 保证"哪里算目标色"和"看到的色相是多少"用的是同一套几何。
fn sample_hsv(
    frame: &[u8],
    width: usize,
    layout: &ChromaLayout,
    cx: usize,
    cy: usize,
) -> (i32, i32, i32) {
    let idx = cy * layout.cw as usize + cx;
    let u = frame[layout.u_off + idx];
    let v = frame[layout.v_off + idx];

    let (mut sum, mut n) = (0u32, 0u32);
    for dy in 0..layout.sy as usize {
        let row = cy * layout.sy as usize + dy;
        for dx in 0..layout.sx as usize {
            sum += frame[row * width + cx * layout.sx as usize + dx] as u32;
            n += 1;
        }
    }
    let (r, g, b) = yuv_to_rgb((sum / n) as u8, u, v);
    rgb2hsv(r, g, b)
}

/// 逐采样点判目标色，生成 0/1 掩膜。
fn build_color_mask(frame: &[u8], width: i32, layout: &ChromaLayout) -> Vec<u8> {
    let w = width as usize;
    // 早退判据和颜色判据必须来自同一份预设:各读一次配置既慢,也可能在运行期 init
    // 之后两份对不上,变成"早退按蓝、判据按红"。
    let preset = target_color();
    let mut mask = vec![0u8; layout.sample_count()];
    for cy in 0..layout.ch as usize {
        for cx in 0..layout.cw as usize {
            let idx = cy * layout.cw as usize + cx;
            if preset
                .guard
                .excludes(frame[layout.u_off + idx], frame[layout.v_off + idx])
            {
                continue;
            }
            let (h, s, v) = sample_hsv(frame, w, layout, cx, cy);
            if preset.matches(h, s, v) {
                mask[idx] = 1;
            }
        }
    }
    mask
}

/// BT.601 定点 YUV→RGB，系数与 `image_bridge.rs:317-355` 保持一致
/// （同一条色彩链路，不然两处对"红"的判断会被不同的矩阵悄悄错开）。
fn yuv_to_rgb(y: u8, u: u8, v: u8) -> (u8, u8, u8) {
    let y = y as i32;
    let u = u as i32 - 128;
    let v = v as i32 - 128;
    let r = y + ((91881 * v) >> 16);
    let g = y - ((22554 * u + 46802 * v) >> 16);
    let b = y + ((116130 * u) >> 16);
    (clamp_u8(r), clamp_u8(g), clamp_u8(b))
}

fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// RGB → HSV，**逐字照搬参考**（`test_cmds.cpp:470-488`），包括两个怪癖：
/// 红区的取模 `(G-B) % (delta*6)`，以及负色相 `+360` 回绕后**先转 int 再返回**。
/// 它不是教科书写法，但阈值是针对它的输出调出来的 —— 改了它，`color_preset` 里的窗口就挪了。
fn rgb2hsv(r: u8, g: u8, b: u8) -> (i32, i32, i32) {
    let (r, g, b) = (r as i32, g as i32, b as i32);
    let cmax = r.max(g).max(b);
    let cmin = r.min(g).min(b);
    let delta = cmax - cmin;

    let v = cmax;
    let s = if cmax == 0 { 0 } else { delta * 255 / cmax };
    if delta == 0 {
        return (0, s, v);
    }

    let h = if cmax == r {
        60.0 * ((g - b) % (delta * 6)) as f32 / delta as f32
    } else if cmax == g {
        60.0 * ((b - r) as f32 / delta as f32 + 2.0)
    } else {
        60.0 * ((r - g) as f32 / delta as f32 + 4.0)
    };
    let h = if h < 0.0 { h + 360.0 } else { h };
    (h as i32, s, v)
}

// ── 目标色预设 ──────────────────────────────────────────────────────────
//
// 色相/饱和度这些数值**只出现在这张表里**:配置文件只写颜色名
// (`[bucket] bucket_color = "blue"`),`config::BucketColor` 到这里查判据。
//
// 本仓 `rgb2hsv` 约定:红=0/360、黄=60、绿=120、青=180、纯蓝=240、品红=300。
// 三种颜色的 S/V 下限都沿用参考的 S≥80、V≥50。

/// 一种目标色的完整判据。
#[derive(Clone, Copy, Debug)]
pub struct ColorPreset {
    /// 颜色名,与 TOML 取值一致(日志用)。
    pub name: &'static str,
    /// 窗口一端:不跨接缝时是下界;跨接缝(`wrap`)时是贴着 360 那一段的起点。
    pub hue_min: i32,
    /// 窗口另一端:不跨接缝时是上界;跨接缝时是贴着 0 那一段的终点。
    pub hue_max: i32,
    /// 窗口是否横跨 0/360 接缝(红)。
    pub wrap: bool,
    /// 饱和度下限(0~255)。
    pub min_sat: i32,
    /// 亮度下限(0~255)。
    pub min_val: i32,
    /// 无损早退:哪个色度平面低到阈值以下就一定不是这个颜色。
    guard: ChromaGuard,
}

impl ColorPreset {
    /// `(h, s, v)` 是否落在目标色窗口内。
    fn matches(&self, h: i32, s: i32, v: i32) -> bool {
        if s < self.min_sat || v < self.min_val {
            return false;
        }
        if self.wrap {
            h >= self.hue_min || h <= self.hue_max
        } else {
            (self.hue_min..=self.hue_max).contains(&h)
        }
    }

    /// 色相窗口的可读形式(日志用):跨接缝时写成两段。
    pub fn hue_window_label(&self) -> String {
        if self.wrap {
            format!("H≥{} 或 H≤{}", self.hue_min, self.hue_max)
        } else {
            format!("H∈[{},{}]", self.hue_min, self.hue_max)
        }
    }
}

/// 单平面色度早退判据:那个平面的值低于阈值就一定不是目标色。
///
/// 它是**无损**的(写错只会丢早退、变慢,不会漏检),所以按色相的主通道挑一项就够:
/// 蓝色时 `cmax == B`,而 `Cb - 128 = 0.5B - 0.169R - 0.331G ≥ 0` 恒成立(最坏情况
/// R=G=B 是灰、S=0,本来就过不了判据),所以 Cb 明显低于 128 的像素(绿/红/黄背景)
/// 一定不是蓝;120 是给定点换算留的舍入余量。红看 Cr(V 平面),对称。
/// 绿/青的 U、V 会同时越过 128(H 越靠青 U 越高),没有单平面判据,只能走全路径。
#[derive(Clone, Copy, Debug)]
enum ChromaGuard {
    /// U(Cb) 低于此值 → 不是目标色。
    LowU(u8),
    /// V(Cr) 低于此值 → 不是目标色。
    LowV(u8),
    /// 没有单平面判据。
    None,
}

impl ChromaGuard {
    fn excludes(self, u: u8, v: u8) -> bool {
        match self {
            ChromaGuard::LowU(limit) => u < limit,
            ChromaGuard::LowV(limit) => v < limit,
            ChromaGuard::None => false,
        }
    }
}

/// 颜色名 → 判据。加一种颜色只加一个分支、一行测试。
fn color_preset(color: config::BucketColor) -> ColorPreset {
    match color {
        // 蓝窗**别按"240 两边各放 20"来取**。这个约定下 R=0 时 `H = 60×(4 - G/B)`,
        // 只要蓝里带一点绿,色相就往下漂 —— 真实的蓝桶(深蓝 R=0/G=90/B=170)落在 208,
        // 浅蓝 (100,160,220) 落在 210,紫蓝 (80,60,200) 才到 248;取 [220,260] 会把最
        // 常见的几种蓝全漏掉。所以用 OpenCV 惯例的蓝色区间:0-180 制的 H∈[100,130],
        // 换算到本约定就是 [200,260] —— 盖住上述所有蓝,同时把青(180)挡在外面。
        config::BucketColor::Blue => ColorPreset {
            name: "blue",
            hue_min: 200,
            hue_max: 260,
            wrap: false,
            min_sat: 80,
            min_val: 50,
            guard: ChromaGuard::LowU(120),
        },
        // 红色正好横跨 0/360 接缝:直窗口 [340,20] 会一个字都匹配不上,必须回绕。
        config::BucketColor::Red => ColorPreset {
            name: "red",
            hue_min: 340,
            hue_max: 20,
            wrap: true,
            min_sat: 80,
            min_val: 50,
            guard: ChromaGuard::LowV(120),
        },
        // 绿窗居中于 120:上界 160 把青(180)挡在外面,下界 80 与网球的黄绿(55~70)
        // 留出间隔 —— 手里夹着的那颗球不会被当成桶。
        config::BucketColor::Green => ColorPreset {
            name: "green",
            hue_min: 80,
            hue_max: 160,
            wrap: false,
            min_sat: 80,
            min_val: 50,
            guard: ChromaGuard::None,
        },
    }
}

/// 当前配置的目标色判据。`capture --bucket` 用它打印"按什么判"。
pub fn target_color() -> ColorPreset {
    color_preset(config::get().bucket.bucket_color)
}

/// 两遍扫描 + 并查集的 4-连通域标记，照搬参考 `test_cmds.cpp:497-576`。
/// 输入是色度网格上的 0/1 掩膜，返回面积 ≥ `min_area`（采样数）的连通域。
fn find_boxes(mask: &[u8], cw: i32, ch: i32, min_area: i32) -> Vec<BucketBox> {
    let (cw, ch) = (cw as usize, ch as usize);
    let n = cw * ch;
    if mask.len() < n || n == 0 {
        return Vec::new();
    }

    let mut label = vec![0i32; n];
    // parent[0] = 0 占位：标签 0 表示背景。
    let mut parent: Vec<i32> = vec![0];
    let mut next_label = 1i32;

    // 第一遍：只看上、左两个邻居（4-连通）。
    for y in 0..ch {
        for x in 0..cw {
            let idx = y * cw + x;
            if mask[idx] == 0 {
                continue;
            }
            let up = if y > 0 { label[(y - 1) * cw + x] } else { 0 };
            let left = if x > 0 { label[y * cw + x - 1] } else { 0 };
            match (up, left) {
                (0, 0) => {
                    label[idx] = next_label;
                    parent.push(next_label);
                    next_label += 1;
                }
                (u, 0) => label[idx] = u,
                (0, l) => label[idx] = l,
                (u, l) => {
                    label[idx] = l;
                    let (ra, rb) = (
                        uf_find(&mut parent, u as usize),
                        uf_find(&mut parent, l as usize),
                    );
                    if ra != rb {
                        parent[ra] = rb as i32;
                    }
                }
            }
        }
    }

    // 第二遍：路径压缩后统计每个根的包围盒与面积。
    let mut x0 = vec![cw as i32; next_label as usize];
    let mut y0 = vec![ch as i32; next_label as usize];
    let mut x1 = vec![-1i32; next_label as usize];
    let mut y1 = vec![-1i32; next_label as usize];
    let mut cnt = vec![0i32; next_label as usize];
    for y in 0..ch {
        for x in 0..cw {
            let idx = y * cw + x;
            if label[idx] == 0 {
                continue;
            }
            let root = uf_find(&mut parent, label[idx] as usize);
            label[idx] = root as i32;
            cnt[root] += 1;
            let (xi, yi) = (x as i32, y as i32);
            if xi < x0[root] {
                x0[root] = xi;
            }
            if yi < y0[root] {
                y0[root] = yi;
            }
            if xi > x1[root] {
                x1[root] = xi;
            }
            if yi > y1[root] {
                y1[root] = yi;
            }
        }
    }

    let mut boxes = Vec::new();
    for l in 1..next_label as usize {
        // 第二遍之后所有 label 都已指向根，非根节点没有自己的像素。
        if uf_find(&mut parent, l) != l || cnt[l] < min_area {
            continue;
        }
        boxes.push(BucketBox {
            x: x0[l],
            y: y0[l],
            w: x1[l] - x0[l] + 1,
            h: y1[l] - y0[l] + 1,
            area: cnt[l],
        });
    }
    boxes
}

/// 并查集 find，路径减半（避免递归，同参考的 while 写法）。
fn uf_find(parent: &mut [i32], mut x: usize) -> usize {
    while parent[x] as usize != x {
        parent[x] = parent[parent[x] as usize];
        x = parent[x] as usize;
    }
    x
}

// ── 趋近控制 ──────────────────────────────────────────────────────────────

/// 趋近桶时的两轮速度：比例转向 + 中心死区 + 三级速度（远距快跑 / 中距趋近 / 制动区蠕行）。
/// `cx` 与 `half_w` 都在全分辨率坐标系里。`polarity` 来自 `[chassis] turn_reverse`：
/// 轮子通道与物理左右反接的底盘用它把差速镜像，使修正朝物理上正确的一侧；
/// 死区/幅值/速度档与极性无关。
#[cfg(test)]
fn bucket_approach_command(area_ratio: f32, cx: i32, half_w: i32, polarity: i32) -> (i32, i32) {
    bucket_approach_command_with_brake_floor(area_ratio, cx, half_w, polarity, MIN_MOVING_SPEED)
}

/// 结合实际电机缩放 `motor` 的趋近指令：保证制动区蠕行速度实效 PWM ≥ `BUCKET_MIN_APPROACH_PWM`，
/// 防止低 `speed_scale` 下静摩擦把车钉在制动区里。
fn approach_command_for_motor(
    area_ratio: f32,
    cx: i32,
    half_w: i32,
    polarity: i32,
    motor: &Motor,
) -> (i32, i32) {
    let min_brake = motor.breakaway_speed(
        config::get().bucket.brake_speed.clamp(MIN_MOVING_SPEED, 100),
        BUCKET_MIN_APPROACH_PWM,
    );
    bucket_approach_command_with_brake_floor(area_ratio, cx, half_w, polarity, min_brake)
}

fn bucket_approach_command_with_brake_floor(
    area_ratio: f32,
    cx: i32,
    half_w: i32,
    polarity: i32,
    min_brake_spd: i32,
) -> (i32, i32) {
    let cfg = config::get().bucket;
    let (raw_far_spd, raw_approach_spd, raw_brake_spd) = approach_speeds(&cfg);
    let brake_spd = raw_brake_spd
        .max(min_brake_spd.clamp(MIN_MOVING_SPEED, 100))
        .min(100);
    let approach_spd = raw_approach_spd.max(brake_spd);
    let far_spd = raw_far_spd.max(approach_spd);
    let half_w = half_w.max(1);
    let off = cx - half_w;
    let raw_bias = if off.abs() <= cfg.center_dead_zone {
        0
    } else {
        (cfg.k_turn * off as f32 / half_w as f32) as i32
    };
    let far_area = cfg.area_brake * 0.5;
    let (spd, max_bias) = if area_ratio >= cfg.area_brake {
        (brake_spd, cfg.max_bias)
    } else if area_ratio >= far_area {
        (approach_spd, cfg.max_bias)
    } else {
        // 远距快速档按速度比例放大转向 bias 上限，保持与中距一致的转弯响应，不欠转。
        let scale = (far_spd as f32 / approach_spd.max(1) as f32).max(1.0);
        (far_spd, ((cfg.max_bias as f32) * scale).round() as i32)
    };
    let bias = raw_bias.clamp(-max_bias, max_bias) * polarity;
    ((spd + bias).clamp(-100, 100), (spd - bias).clamp(-100, 100))
}

/// 趋近阶段基于桶检测框 `(area_ratio, cx)` 的进展停滞监测（保持 `Copy`）。
#[derive(Clone, Copy, Debug, Default)]
struct BucketProgressStall {
    anchor: Option<(f32, i32)>,
    unchanged_frames: u16,
}

impl BucketProgressStall {
    fn reset(&mut self) {
        self.anchor = None;
        self.unchanged_frames = 0;
    }

    fn step(&mut self, area_ratio: f32, cx: i32, commanded_speed: i32) -> bool {
        if commanded_speed <= 0 {
            self.anchor = Some((area_ratio, cx));
            self.unchanged_frames = 0;
            return false;
        }
        if let Some((prev_area, prev_cx)) = self.anchor {
            if (area_ratio - prev_area).abs() < BUCKET_BOX_STALL_AREA_EPS
                && (cx - prev_cx).abs() < BUCKET_BOX_STALL_CX_EPS
            {
                self.unchanged_frames = self.unchanged_frames.saturating_add(1);
                if self.unchanged_frames >= BUCKET_STALL_FRAMES {
                    self.unchanged_frames = 0;
                    self.anchor = Some((area_ratio, cx));
                    return true;
                }
                return false;
            }
        }
        self.anchor = Some((area_ratio, cx));
        self.unchanged_frames = 0;
        false
    }
}

// ── 持球趋近时绕开路上的其他球 ──────────────────────────────────────────

/// 持球趋近桶时,路上离车最近的那颗不是爪里拿着的球(由 `robot.rs` 从识别结果里挑出来)。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BallObstacle {
    /// 球框面积 / 画面面积:越大越近。
    pub(crate) area_ratio: f32,
    /// 球心在画面里的横坐标(全分辨率像素)。
    pub(crate) cx: i32,
}

/// 这一帧趋近该怎么走(见 [`BucketTrack::steer_around_ball`])。
#[derive(Clone, Copy, Debug, PartialEq)]
enum BallSteer {
    /// 对准球旁边那一点绕过去:对准点的横坐标,以及选速度档用的面积比。
    Around { cx: i32, speed_area: f32 },
    /// 球刚从视野里消失:照上一帧的绕行指令直走。
    Hold((i32, i32)),
    /// 不用绕,照常对准桶。
    None,
}

/// 一次绕行的状态(保持 `Copy`:`BucketTrack` 在 `RobotState` 里)。
#[derive(Clone, Copy, Debug, Default)]
struct BallAvoid {
    /// 正在绕行。
    active: bool,
    /// 从球的哪一侧过:+1 右、-1 左。
    side: f32,
    started: Option<Instant>,
    /// 最后一次看到挡道球的时刻。
    last_seen: Option<Instant>,
    /// 上一帧的绕行指令:球不见后的那一小段直走照它走。
    last_cmd: (i32, i32),
    /// 绕行以来球最大的面积比,和它最后一次明显变大(车确实在靠近)的时刻。
    peak_area: f32,
    grew_at: Option<Instant>,
    /// 放弃绕行后到这一刻为止不再理球。
    block_until: Option<Instant>,
}

impl BallAvoid {
    /// 这次绕行结束(让过去了,或者离开趋近阶段):下一次从零开始,但不解除放弃后的冷却。
    fn stop(&mut self) {
        *self = Self {
            block_until: self.block_until,
            ..Self::default()
        };
    }

    /// 放弃这次绕行,之后 `until` 之前不再理路上的球。
    fn give_up(&mut self, until: Instant) {
        *self = Self {
            block_until: Some(until),
            ..Self::default()
        };
    }
}

/// 车身中线离球心 `clearance_cm` 时,球该在画面里偏离车头方向多少像素:距离 ≈
/// [`BALL_RANGE_CM`] / √面积比,偏角 ≈ 间距 / 距离,像素 = 焦距 × 偏角。所以球越近
/// (面积比越大),要让开的像素越多 —— 直着走向“球旁边那一点”正好是以这个间距平行掠过它。
fn clearance_px(area_ratio: f32, clearance_cm: f32, image_w: i32) -> f32 {
    let focal = CAMERA_FOCAL_PX_640 * image_w as f32 / 640.0;
    focal * clearance_cm * area_ratio.max(0.0).sqrt() / BALL_RANGE_CM
}

/// 从球的哪一侧过:+1 右、-1 左。桶在球的哪一侧就从哪一侧过 —— 绕的路最短,绕完桶多半还在
/// 画面里;两边一样远时靠左(抓球前车会先向左盲转,爪子在车头偏右的一侧,左边更空);
/// 桶已经转出画面时沿用上一次的方向。
fn pass_side(ball_off: f32, bucket_off: Option<f32>, previous: f32) -> f32 {
    match bucket_off {
        Some(b) if b > ball_off => 1.0,
        Some(_) => -1.0,
        None if previous == 0.0 => -1.0,
        None => previous,
    }
}

/// 撞墙判定:被驱动旋转但画面持续静止。与 [`MotionStallKick`] 分开 —— 助推负责
/// “起步转不起来”的静摩擦;这一轮找桶里确实转过、现在又长时间静止,才是撞墙,
/// 那时该做的是倒车脱困,不是继续加力顶(见 [`BucketTrack::begin_wall_escape`])。
#[derive(Clone, Copy, Debug, Default)]
struct WallCrash {
    prev_luma: Option<LumaSnapshot>,
    /// 这一轮找桶以来画面确实变过(车动过):起步时还没动,不判撞墙。
    ever_moved: bool,
    /// 连续静止从何时起;画面一动或桶出现在面前就清零。
    still_since: Option<Instant>,
}

impl WallCrash {
    fn reset(&mut self) {
        *self = Self::default();
    }

    /// 只更新画面、不动静止计时:桶在面前时停车是正常的(确认驻留、制动区、等桶回来),
    /// 不构成撞墙证据。
    fn observe(&mut self, frame: Option<(&[u8], i32, i32)>) {
        if let Some((pixels, w, h)) = frame {
            if let Some(cur) = LumaSnapshot::capture(pixels, w, h) {
                if self
                    .prev_luma
                    .as_ref()
                    .is_some_and(|prev| prev.mean_abs_diff(&cur) >= STALL_LUMA_DIFF_THRESH)
                {
                    self.ever_moved = true;
                }
                self.prev_luma = Some(cur);
            }
        }
        self.still_since = None;
    }

    /// 判定一帧:返回 `Some(已连续静止多久)` 表示这一帧画面没有在动。
    fn step(&mut self, frame: Option<(&[u8], i32, i32)>, now: Instant) -> Option<Duration> {
        let Some((pixels, w, h)) = frame else {
            // 拿不到画面:证据不足,静止计时清零,别拿旧数据判撞墙。
            self.still_since = None;
            return None;
        };
        let Some(cur) = LumaSnapshot::capture(pixels, w, h) else {
            self.still_since = None;
            return None;
        };
        let moved = self
            .prev_luma
            .as_ref()
            .is_some_and(|prev| prev.mean_abs_diff(&cur) >= STALL_LUMA_DIFF_THRESH);
        self.prev_luma = Some(cur);
        if moved {
            self.ever_moved = true;
            self.still_since = None;
            return None;
        }
        Some(now.saturating_duration_since(*self.still_since.get_or_insert(now)))
    }
}

// ── 状态机 ────────────────────────────────────────────────────────────────

/// 放球后的倒退时长 → 目的地相。`ms = 0` 表示不退（机械臂在桶口原地回位，旧行为）。
fn deposit_backoff_phase(ms: u64, now: Instant, release_confirmed: bool) -> Option<BucketPhase> {
    (ms > 0).then(|| BucketPhase::DepositBackoff {
        until: now + Duration::from_millis(ms),
        release_confirmed,
    })
}

/// 一帧的只读视图，打包成**一个**参数。
///
/// 拆成四个散参数（pixels / width / height / planar）时，任何一处传错都不会报错 ——
/// 只会拿错的几何去算，静默出一堆垃圾。打包之后类型系统替我们盯着这件事。
#[derive(Clone, Copy, Debug)]
pub struct FrameView<'a> {
    pub pixels: &'a [u8],
    pub width: i32,
    pub height: i32,
    pub planar: PlanarFormat,
}

/// 桶流程是否还在进行中。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BucketOutcome {
    Busy,
    /// 放球完成，调用方负责复位球侧状态并回到追球。
    Finished,
}

/// 桶流程的阶段。与 `robot.rs` 的 `GrabPhase` 同构：进入某段时发一次动作，
/// 之后按时间戳推进，主循环照常取帧打日志。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BucketPhase {
    /// 未启用（默认）。
    Idle,
    /// 旋转搜索目标色桶；看到后连续确认若干帧。
    Find,
    /// 已确认，差速对准并趋近。
    Approaching,
    /// 够近，硬刹 350ms（参考在停车前整段 brake）。
    Braking { until: Instant },
    /// 已松爪，等舵机走完并落球（按真实墙钟 `started` 门控轮询，绝不在半途打断）。
    DepositRelease {
        started: Instant,
        until: Instant,
    },
    /// 松爪后的直线倒退：手臂保持持球位、爪子张开，先把车退出桶沿再动爪。
    /// `release_confirmed` 随行 —— 退完之后合不合爪取决于它。
    DepositBackoff {
        until: Instant,
        release_confirmed: bool,
    },
    /// 已离开桶沿：机械臂回待抓位（用 `#001PRAD!` 确认舵机1到位），之后才合爪。
    DepositLift {
        started: Instant,
        until: Instant,
        release_confirmed: bool,
    },
    /// 没配置倒退（`deposit_backoff_ms = 0`）时：机械臂原地回位并合爪后的等待，然后交还追球。
    DepositHome { until: Instant },
    /// 撞墙脱困：找桶旋转被挡住，直线倒车一小段，退开后回到 `Find` 旋转找桶。
    WallEscape { until: Instant },
}

/// 桶流程的全部状态。必须保持 `Copy` —— `RobotState` 依赖它。
#[derive(Clone, Copy, Debug)]
pub struct BucketTrack {
    phase: BucketPhase,
    /// 连续看到桶的帧数（防抖）。
    confirm: i32,
    /// 连续看不到桶的帧数（趋近中用它决定退回搜索）。
    lost: i32,
    /// `Find` 阶段首次进入的时刻。
    find_started: Option<Instant>,
    /// 阶段内帧计数，用于低频心跳日志。
    phase_frames: u16,
    /// 放球阶段确认夹爪未完全张开时的重发次数。
    release_retries: u8,
    /// 抬臂出桶阶段确认舵机1未到位时的重发次数。
    lift_retries: u8,
    /// 画面亮度静止卡滞脱困监测（`Find` 与 `Approaching` 共用）。
    stall: MotionStallKick,
    /// 趋近阶段桶检测框进展停滞监测（兜底亮度噪点/频闪）。
    progress_stall: BucketProgressStall,
    /// 趋近时绕开路上其他球的状态。
    avoid: BallAvoid,
    /// 撞墙判定:连续静止 + 这一轮找桶里确实动过(见 `WallCrash`)。
    wall: WallCrash,
}

impl Default for BucketTrack {
    fn default() -> Self {
        Self {
            phase: BucketPhase::Idle,
            confirm: 0,
            lost: 0,
            find_started: None,
            phase_frames: 0,
            release_retries: 0,
            lift_retries: 0,
            stall: MotionStallKick::default(),
            progress_stall: BucketProgressStall::default(),
            avoid: BallAvoid::default(),
            wall: WallCrash::default(),
        }
    }
}

impl BucketTrack {
    /// 桶流程是不是正在进行（主循环据此决定走不走拷贝路径）。
    pub fn is_active(&self) -> bool {
        !matches!(self.phase, BucketPhase::Idle)
    }

    /// 正在朝桶开:这时才会推到路上的球,主循环据此决定这一帧要不要跑网球识别。
    /// 原地找桶、刹车和放球阶段车不往前走,不必识别。
    pub fn drives_toward_bucket(&self) -> bool {
        matches!(self.phase, BucketPhase::Approaching)
    }

    #[cfg(test)]
    pub fn phase(&self) -> BucketPhase {
        self.phase
    }

    #[cfg(test)]
    pub fn confirm_count(&self) -> i32 {
        self.confirm
    }

    #[cfg(test)]
    pub fn lost_count(&self) -> i32 {
        self.lost
    }

    /// 抓到球之后进入：开始找桶。调用方此时夹爪闭合、球在手上。
    pub fn start(&mut self) {
        self.phase = BucketPhase::Find;
        self.confirm = 0;
        self.lost = 0;
        self.find_started = None;
        self.phase_frames = 0;
        self.release_retries = 0;
        self.lift_retries = 0;
        self.stall.reset();
        self.progress_stall.reset();
        self.avoid = BallAvoid::default();
        self.wall.reset();
    }

    /// 收尾：清干净状态并把控制权交回追球。
    fn finish(&mut self) -> BucketOutcome {
        self.phase = BucketPhase::Idle;
        self.confirm = 0;
        self.lost = 0;
        self.find_started = None;
        self.phase_frames = 0;
        self.release_retries = 0;
        self.lift_retries = 0;
        self.stall.reset();
        self.progress_stall.reset();
        self.avoid = BallAvoid::default();
        self.wall.reset();
        eprintln!("[bucket] done -> back to chase");
        BucketOutcome::Finished
    }

    /// 让机械臂回待抓位（舵机0/1，不动夹爪）并进入 `DepositLift`，之后逐帧确认到位。
    /// 未到位时的补发也走这里，所以不碰 `lift_retries`（由进入本阶段的地方清零）。
    fn begin_arm_return(&mut self, arm: &mut Arm, now: Instant, release_confirmed: bool) {
        let move_ms = deposit_move_ms(&config::get().arm);
        arm.lift_arm_only_timed(move_ms);
        self.phase = BucketPhase::DepositLift {
            started: now,
            until: now + Duration::from_millis(config::get().bucket.home_ms),
            release_confirmed,
        };
        self.phase_frames = 0;
        eprintln!(
            "[bucket] deposit: returning arm to ready (servo1->{:.0}°, {move_ms}ms)",
            config::get().arm.servo1_ready
        );
    }

    /// 持球趋近时,路上有别的球挡道就对准球旁边那一点绕过去(见 [`clearance_px`]、
    /// [`pass_side`]),返回这一帧该怎么走;不用绕时返回 [`BallSteer::None`],照常对准桶。
    fn steer_around_ball(
        &mut self,
        obstacle: Option<BallObstacle>,
        bucket: Option<BucketResult>,
        half_w: i32,
        now: Instant,
        cfg: &config::BucketConfig,
    ) -> BallSteer {
        let ball = match obstacle {
            Some(ball) if cfg.avoid_balls => Some(ball),
            _ => None,
        };
        let limit = Duration::from_millis(cfg.avoid_max_ms);
        if self.avoid.block_until.is_some_and(|t| now < t) {
            return BallSteer::None;
        }
        if let Some(ball) = ball {
            let ball_off = ball.cx as f32 - half_w as f32;
            let bucket_off = bucket.map(|b| b.cx as f32 - half_w as f32);
            let clearance = clearance_px(ball.area_ratio, cfg.avoid_clearance_cm, half_w * 2);
            // 球离车头的横向偏差比“该让开的间距”还小,就是挡在去桶的路上。
            let in_the_way = bucket_off.is_some_and(|b| (ball_off - b).abs() < clearance);
            if ball.area_ratio < OBSTACLE_PASSED_AREA && (in_the_way || self.avoid.active) {
                // 球比绕行以来见过的明显变大:车确实在靠近它。
                if ball.area_ratio >= self.avoid.peak_area * BALL_GROWTH_FACTOR {
                    self.avoid.peak_area = ball.area_ratio;
                    self.avoid.grew_at = Some(now);
                }
                let over_time = self.avoid.started.is_some_and(|t| now >= t + limit);
                // 绕了一会儿球却一点没变大:车并没有在靠近它 —— 多半是认错了(比如把爪里那颗
                // 当成了路上的球),再绕下去只会越走越偏。
                let not_closing = self
                    .avoid
                    .grew_at
                    .is_some_and(|t| now >= t + Duration::from_millis(BALL_GROWTH_TIMEOUT_MS));
                if over_time || not_closing {
                    eprintln!(
                        "[bucket] avoid: gave up ({}, area={:.3}) -> back to the bucket",
                        if over_time {
                            "took too long"
                        } else {
                            "ball not getting closer"
                        },
                        ball.area_ratio
                    );
                    self.avoid.give_up(now + limit);
                    return BallSteer::None;
                }
                if !self.avoid.active {
                    eprintln!(
                    "[bucket] avoid: ball in the way (area={:.3}, cx={}) -> passing on the {} side",
                    ball.area_ratio,
                    ball.cx,
                    if pass_side(ball_off, bucket_off, 0.0) > 0.0 { "right" } else { "left" }
                );
                }
                let side = pass_side(ball_off, bucket_off, self.avoid.side);
                self.avoid.active = true;
                self.avoid.side = side;
                self.avoid.started.get_or_insert(now);
                self.avoid.last_seen = Some(now);
                self.stall.reset();
                self.progress_stall.reset();
                // 慢一档走:速度档按“桶至少已经到中距”来选。
                let speed_area = bucket
                    .map_or(0.0, |b| b.area_ratio)
                    .max(cfg.area_brake * 0.5);
                let cx = half_w as f32 + ball_off + side * clearance;
                return BallSteer::Around {
                    cx: cx.round() as i32,
                    speed_area,
                };
            }
        }
        // 球从画面里消失了,或者已经并到车头旁:照原指令再直走一小段,免得车头刚到球旁边
        // 就转回去扫到它。
        if !self.avoid.active {
            return BallSteer::None;
        }
        let held = self
            .avoid
            .last_seen
            .is_none_or(|t| now >= t + Duration::from_millis(cfg.avoid_hold_ms));
        let over_time = self.avoid.started.is_some_and(|t| now >= t + limit);
        if !held && !over_time {
            return BallSteer::Hold(self.avoid.last_cmd);
        }
        eprintln!("[bucket] avoid: ball passed -> back to the bucket");
        self.avoid.stop();
        BallSteer::None
    }

    /// 判定撞墙:进入短促倒车脱困(见 `BucketPhase::WallEscape`)。`still` 是已经连续
    /// 静止的时长,打日志用。
    fn begin_wall_escape(&mut self, still: Duration, motor: &mut Motor, now: Instant) {
        eprintln!(
            "[bucket] wall crash: spinning but stuck for {:.1}s with no bucket in view -> back off",
            still.as_secs_f32()
        );
        self.stall.reset();
        self.progress_stall.reset();
        // ever_moved 保留不动:能判到撞墙就说明车动过;倒车也确实是运动,
        // 脱困之后再被挡住,不必重新等“起步”。
        let ms = config::get().bucket.wall_backoff_ms;
        self.phase = BucketPhase::WallEscape {
            until: now + Duration::from_millis(ms),
        };
        self.phase_frames = 0;
        // 立即开始倒车,别让上一条旋转指令再多锁存一帧。
        let base = config::get().chassis.backward_speed;
        let spd = motor.breakaway_speed(base, BREAKAWAY_TARGET_PWM);
        motor.backward(spd);
        eprintln!(
            "[bucket] wall escape: reversing {ms}ms at speed={spd} (pwm={}%)",
            motor.effective_pwm(spd)
        );
    }

    /// 推进一帧。`frame` 是拷贝路径(ioctl 4)拿到的平面 YUV 原始字节 ——
    /// 相机 I/O 留在调用方，这里只吃字节，所以单测能直接喂合成帧。
    /// `obstacle` 是调用方从同一帧的网球识别里挑出的挡道球(趋近阶段才有,见 `drives_toward_bucket`)。
    pub fn step(
        &mut self,
        frame: FrameView<'_>,
        obstacle: Option<BallObstacle>,
        motor: &mut Motor,
        arm: &mut Arm,
        now: Instant,
    ) -> BucketOutcome {
        let (width, height, planar) = (frame.width, frame.height, frame.planar);
        // 本帧的桶参数快照（全局配置是 Copy，逐帧取一次即可）。
        let cfg = config::get().bucket;
        self.phase_frames = self.phase_frames.saturating_add(1);
        let verbose = bucket_log();
        let heartbeat =
            self.phase_frames == 1 || self.phase_frames.is_multiple_of(BUCKET_HEARTBEAT_FRAMES);
        match self.phase {
            BucketPhase::Idle => BucketOutcome::Finished,

            BucketPhase::Braking { until } => {
                self.stall.reset();
                if now < until {
                    motor.brake();
                    return BucketOutcome::Busy;
                }
                // 停稳 → 立即张开夹爪（grab_move_time_ms 行程，配合提前开角检测缩短桶前等待）。
                let move_ms = deposit_move_ms(&config::get().arm);
                motor.standby();
                arm.release_timed(move_ms);
                self.release_retries = 0;
                self.phase = BucketPhase::DepositRelease {
                    started: now,
                    until: now + Duration::from_millis(cfg.deposit_ms),
                };
                self.phase_frames = 0;
                eprintln!(
                    "[bucket] deposit: braking done, opening claw to {:.0}° ({move_ms}ms)",
                    config::get().arm.id2_angle_open
                );
                BucketOutcome::Busy
            }

            BucketPhase::DepositRelease { started, until } => {
                motor.standby();
                let elapsed = now.saturating_duration_since(started);
                let move_ms = deposit_move_ms(&config::get().arm);
                let poll_ready = elapsed
                    >= Duration::from_millis(deposit_poll_min_ms(
                        BUCKET_DEPOSIT_RELEASE_MIN_MS,
                        move_ms,
                    ));
                if now < until && !poll_ready {
                    return BucketOutcome::Busy;
                }
                // 过了最短真实墙钟（运动走完一半）后再读回夹爪实测开角：
                // 判据收紧到 `id2_angle_open - 15°`（如 125°，远高于持球角 ~65-110°），
                // 防止爪子尚未张开或刚微松就倒车、把球夹着带走。
                let arm_cfg = config::get().arm;
                let mut release_confirmed = true;
                if let Some(angle) = arm.claw_angle_deg() {
                    let min_open = (arm_cfg.id2_angle_open - 15.0).max(arm_cfg.id2_angle_close);
                    if angle < min_open {
                        if now >= until {
                            if self.release_retries < 2 {
                                self.release_retries += 1;
                                eprintln!(
                                    "[bucket] deposit: claw only at {angle:.0}° (< {min_open:.0}°) after {}ms, resending release ({}/2)",
                                    elapsed.as_millis(),
                                    self.release_retries
                                );
                                arm.release_timed(move_ms);
                                self.phase = BucketPhase::DepositRelease {
                                    started: now,
                                    until: now + Duration::from_millis(cfg.deposit_ms),
                                };
                                self.phase_frames = 0;
                                return BucketOutcome::Busy;
                            }
                            eprintln!(
                                "[bucket] deposit: claw still at {angle:.0}° after retries ({}ms) -> moving on without closing claw",
                                elapsed.as_millis()
                            );
                            release_confirmed = false;
                        } else {
                            return BucketOutcome::Busy;
                        }
                    } else {
                        eprintln!(
                            "[bucket] deposit: claw opened to {angle:.0}° (target {:.0}°, {}ms) -> ball released",
                            arm_cfg.id2_angle_open,
                            elapsed.as_millis()
                        );
                    }
                } else if now < until {
                    return BucketOutcome::Busy;
                } else {
                    eprintln!(
                        "[bucket] deposit: release wait done ({}ms) -> ball released",
                        elapsed.as_millis()
                    );
                }
                // 放球后先倒车再动爪：手臂保持持球位、爪子张开直线退出桶沿。车还贴着桶
                // 就去抬臂/合爪，张开的爪子会扫到桶沿，随后倒车就钩在桶上。
                if let Some(phase) =
                    deposit_backoff_phase(cfg.deposit_backoff_ms, now, release_confirmed)
                {
                    self.phase = phase;
                    self.phase_frames = 0;
                    if release_confirmed {
                        eprintln!(
                            "[bucket] deposit: reversing {}ms with the arm held and the claw open",
                            cfg.deposit_backoff_ms
                        );
                    } else {
                        eprintln!(
                            "[bucket] deposit: reversing {}ms with the arm held, keeping the claw open (release unconfirmed)",
                            cfg.deposit_backoff_ms
                        );
                    }
                    return BucketOutcome::Busy;
                }
                // 没配置倒退（deposit_backoff_ms = 0）：机械臂在桶口原地回位，是旧行为。
                self.lift_retries = 0;
                self.begin_arm_return(arm, now, release_confirmed);
                BucketOutcome::Busy
            }

            BucketPhase::DepositBackoff {
                until,
                release_confirmed,
            } => {
                self.stall.reset();
                self.progress_stall.reset();
                // 手臂保持持球位、爪子张开，用至少 34% 实效 PWM 的脱困速度直线倒车退出桶沿。
                if now < until {
                    let base = config::get().chassis.backward_speed;
                    let spd = motor.breakaway_speed(base, BREAKAWAY_TARGET_PWM);
                    motor.backward(spd);
                    if self.phase_frames == 1 || verbose {
                        eprintln!(
                            "[bucket] backoff: speed={spd} (pwm={}%)",
                            motor.effective_pwm(spd)
                        );
                    }
                    return BucketOutcome::Busy;
                }
                motor.brake();
                // 已经离开桶沿：这时才让机械臂回待抓位。
                self.lift_retries = 0;
                self.begin_arm_return(arm, now, release_confirmed);
                BucketOutcome::Busy
            }

            BucketPhase::DepositLift {
                started,
                until,
                release_confirmed,
            } => {
                motor.standby();
                let elapsed = now.saturating_duration_since(started);
                let move_ms = deposit_move_ms(&config::get().arm);
                let poll_ready = elapsed
                    >= Duration::from_millis(deposit_poll_min_ms(
                        BUCKET_DEPOSIT_LIFT_MIN_MS,
                        move_ms,
                    ));
                if now < until && !poll_ready {
                    return BucketOutcome::Busy;
                }
                // 用 #001PRAD! 确认舵机1确实已回到待抓位：到位即刻提前进入合爪，未到位则补发。
                let arm_cfg = config::get().arm;
                if let Some(angle) = arm.arm_lift_angle_deg() {
                    if (angle - arm_cfg.servo1_ready).abs() > 30.0 {
                        if now >= until {
                            if self.lift_retries < 2 {
                                self.lift_retries += 1;
                                eprintln!(
                                    "[bucket] deposit: arm not at ready yet (servo1={angle:.0}°, target {:.0}°) after {}ms, retrying ({}/2)",
                                    arm_cfg.servo1_ready,
                                    elapsed.as_millis(),
                                    self.lift_retries
                                );
                                self.begin_arm_return(arm, now, release_confirmed);
                                return BucketOutcome::Busy;
                            }
                            eprintln!(
                                "[bucket] deposit: servo1 still at {angle:.0}° after retries ({}ms)",
                                elapsed.as_millis()
                            );
                        } else {
                            return BucketOutcome::Busy;
                        }
                    } else {
                        eprintln!(
                            "[bucket] deposit: arm back at ready (servo1={angle:.0}°, target {:.0}°, {}ms)",
                            arm_cfg.servo1_ready,
                            elapsed.as_millis()
                        );
                    }
                } else if now < until {
                    return BucketOutcome::Busy;
                } else {
                    eprintln!(
                        "[bucket] deposit: arm return wait done ({}ms)",
                        elapsed.as_millis()
                    );
                }
                // 机械臂已回待抓位：仅当松爪确认成功时才合爪；若松爪未确认则保持张爪，
                // 绝不把未落的球重新夹紧。
                if release_confirmed {
                    arm.close_claw_timed(move_ms);
                    eprintln!("[bucket] deposit: closing claw, handing back to chase");
                } else {
                    eprintln!("[bucket] deposit: keeping claw open, handing back to chase");
                }
                // 倒退已在机械臂回位之前完成：直接收工。没配置倒退时沿用原地归位等待。
                if cfg.deposit_backoff_ms == 0 {
                    self.phase = BucketPhase::DepositHome {
                        until: now + Duration::from_millis(cfg.home_ms),
                    };
                    self.phase_frames = 0;
                    return BucketOutcome::Busy;
                }
                self.finish()
            }

            BucketPhase::DepositHome { until } => {
                motor.standby();
                if now < until {
                    return BucketOutcome::Busy;
                }
                self.finish()
            }

            BucketPhase::WallEscape { until } => {
                // 贴着墙倒车:与放球后的倒退同一个物理动作(静摩擦下限 + 脱困目标 PWM)。
                if now < until {
                    let base = config::get().chassis.backward_speed;
                    let spd = motor.breakaway_speed(base, BREAKAWAY_TARGET_PWM);
                    motor.backward(spd);
                    return BucketOutcome::Busy;
                }
                motor.brake();
                // 退开 → 回头旋转找桶。ever_moved 保留:再被挡住就不必重新等起步。
                self.phase = BucketPhase::Find;
                self.confirm = 0;
                self.lost = 0;
                self.find_started = Some(now);
                self.phase_frames = 0;
                eprintln!("[bucket] wall escape done -> searching for the bucket again");
                BucketOutcome::Busy
            }

            BucketPhase::Find => {
                let started = *self.find_started.get_or_insert(now);
                match detect_bucket(frame.pixels, width, height, planar, cfg.min_area_fullres) {
                    Some(r) => {
                        self.confirm += 1;
                        self.lost = 0;
                        self.stall.reset();
                        self.progress_stall.reset();
                        // 桶在面前:停车(确认驻留)是正常动作,不算撞墙证据;只更新画面、
                        // 保留“车动过”的记忆。
                        self.wall.observe(Some((frame.pixels, width, height)));
                        // 确认期内站定不动，别边转边确认。
                        motor.standby();
                        if self.confirm >= cfg.confirm_frames {
                            self.phase = BucketPhase::Approaching;
                            self.confirm = 0;
                            self.phase_frames = 0;
                            eprintln!(
                                "[bucket] confirmed, area={:.3} cx={} -> approach (pwm_scale={})",
                                r.area_ratio,
                                r.cx,
                                approach_pwm_scale(&cfg, motor)
                            );
                        } else if verbose || heartbeat {
                            eprintln!(
                                "[bucket] find: seen {}/{} area={:.3} cx={}",
                                self.confirm, cfg.confirm_frames, r.area_ratio, r.cx
                            );
                        }
                    }
                    None => {
                        self.confirm = 0;
                        self.lost += 1;
                        // 撞墙判定:被驱动旋转但画面持续静止够久。起步时还没转起来不算 ——
                        // 那交给下面的静摩擦助推;助推也解不开、而这一轮找桶里确实转过,
                        // 面前又没有桶(本分支桶本来就没检测到),就是撞墙了:倒车脱困。
                        if cfg.wall_escape {
                            if let Some(still) =
                                self.wall.step(Some((frame.pixels, width, height)), now)
                            {
                                if self.wall.ever_moved
                                    && still >= Duration::from_millis(cfg.wall_crash_ms)
                                {
                                    self.begin_wall_escape(still, motor, now);
                                    return BucketOutcome::Busy;
                                }
                            }
                        }
                        // 按 `[bucket] search_direction`（默认左转）原地旋转扫桶；
                        // 轮速经过 `[chassis] turn_reverse` 极性镜像，使日志里的左/右始终对应物理方向。
                        let p = turn_polarity();
                        let kick = self.stall.step(
                            frame.pixels,
                            width,
                            height,
                            cfg.search_speed,
                            cfg.search_speed,
                            BUCKET_STALL_FRAMES,
                            motor,
                            now,
                        );
                        let spd = kick.unwrap_or(cfg.search_speed);
                        if kick.is_some() {
                            eprintln!(
                                "[bucket] find: stalled (static friction) -> kick speed={spd} (pwm={}%)",
                                motor.effective_pwm(spd)
                            );
                        }
                        let (l, r) = bucket_find_wheels(spd, cfg.search_direction, p);
                        motor.drive(l, r);
                        if self.lost % BUCKET_FIND_HUE_LOG_FRAMES == 0 {
                            if let Some((h, s, v, n)) =
                                bucket_color_stats(frame.pixels, width, height, planar)
                            {
                                eprintln!(
                                    "[bucket] find: still searching ({}ms, lost={}) color_stats mean H={h} S={s} V={v} px={n}",
                                    now.saturating_duration_since(started).as_millis(),
                                    self.lost
                                );
                            }
                        } else if verbose || heartbeat {
                            eprintln!(
                                "[bucket] find: searching {} spd={spd} lost={} elapsed={}ms",
                                cfg.search_direction.label(),
                                self.lost,
                                now.saturating_duration_since(started).as_millis()
                            );
                        }
                    }
                }
                BucketOutcome::Busy
            }

            BucketPhase::Approaching => {
                let bucket =
                    detect_bucket(frame.pixels, width, height, planar, cfg.min_area_fullres);
                // 路上有球挡道:这一帧对准球旁边那一点,不看桶在哪。
                match self.steer_around_ball(obstacle, bucket, width / 2, now, &cfg) {
                    BallSteer::Around { cx, speed_area } => {
                        let mut motor = motor.scaled(approach_pwm_scale(&cfg, motor));
                        let (l, r) = approach_command_for_motor(
                            speed_area,
                            cx,
                            width / 2,
                            turn_polarity(),
                            &motor,
                        );
                        self.avoid.last_cmd = (l, r);
                        motor.drive(l, r);
                        return BucketOutcome::Busy;
                    }
                    BallSteer::Hold((l, r)) => {
                        motor.drive(l, r);
                        return BucketOutcome::Busy;
                    }
                    BallSteer::None => {}
                }
                match bucket {
                    None => {
                        self.lost += 1;
                        self.stall.reset();
                        self.progress_stall.reset();
                        // 等桶回来是故意停车,不算撞墙证据。
                        self.wall.observe(Some((frame.pixels, width, height)));
                        if self.lost > cfg.lost_frames {
                            self.phase = BucketPhase::Find;
                            self.confirm = 0;
                            self.find_started = Some(now);
                            self.phase_frames = 0;
                            motor.standby();
                            eprintln!("[bucket] approach: lost -> back to find");
                        } else {
                            // 短暂丢失：站住等它回来，别接着往前冲。
                            motor.standby();
                            if verbose {
                                eprintln!(
                                    "[bucket] approach: lost {}/{}",
                                    self.lost, cfg.lost_frames
                                );
                            }
                        }
                    }
                    Some(r) => {
                        self.lost = 0;
                        // 桶在面前:停车(制动区/放球)不算撞墙证据,只保留运动记忆。
                        self.wall.observe(Some((frame.pixels, width, height)));
                        if r.area_ratio >= cfg.area_deposit {
                            self.stall.reset();
                            self.progress_stall.reset();
                            self.phase = BucketPhase::Braking {
                                until: now + Duration::from_millis(cfg.brake_ms),
                            };
                            self.phase_frames = 0;
                            motor.brake();
                            eprintln!(
                                "[bucket] area={:.3} -> brake {}ms",
                                r.area_ratio, cfg.brake_ms
                            );
                        } else {
                            // 追桶趋近按专用 PWM 缩放输出(缺省即电机全局缩放);守卫只在
                            // 本分支内生效,之后的刹车/放球/倒车仍按全局缩放走。
                            let pwm_scale = approach_pwm_scale(&cfg, motor);
                            let mut motor = motor.scaled(pwm_scale);
                            let (base_l, base_r) = approach_command_for_motor(
                                r.area_ratio,
                                r.cx,
                                width / 2,
                                turn_polarity(),
                                &motor,
                            );
                            let base_mag = base_l.abs().max(base_r.abs());
                            let box_stalled = self.progress_stall.step(r.area_ratio, r.cx, base_mag);
                            let kick = if let Some(kick_spd) = self.stall.step(
                                frame.pixels,
                                width,
                                height,
                                base_mag,
                                cfg.brake_speed,
                                BUCKET_STALL_FRAMES,
                                &motor,
                                now,
                            ) {
                                Some((kick_spd, "luma"))
                            } else if box_stalled {
                                self.stall
                                    .trigger_kick(base_mag, cfg.brake_speed, &motor, now)
                                    .map(|kick_spd| (kick_spd, "bucket-box"))
                            } else {
                                None
                            };
                            let (l, rr) = if let Some((kick_spd, reason)) = kick {
                                let bias = (base_l - base_r) / 2;
                                let kl = (kick_spd + bias).clamp(20, 100);
                                let kr = (kick_spd - bias).clamp(20, 100);
                                eprintln!(
                                    "[bucket] approach: stalled ({reason}, area={:.3}, cx={}) -> kick L={kl} R={kr} (pwm={}%)",
                                    r.area_ratio,
                                    r.cx,
                                    motor.effective_pwm(kick_spd)
                                );
                                (kl, kr)
                            } else {
                                (base_l, base_r)
                            };
                            motor.drive(l, rr);
                            if verbose || heartbeat || self.phase_frames.is_multiple_of(8) {
                                eprintln!(
                                    "[bucket] approach area={:.3} box=({}x{}) cx={} off={} L={} R={} pwm={}/{}%",
                                    r.area_ratio,
                                    r.w,
                                    r.h,
                                    r.cx,
                                    r.cx - width / 2,
                                    l,
                                    rr,
                                    motor.effective_pwm(l),
                                    motor.effective_pwm(rr)
                                );
                            }
                        }
                    }
                }
                BucketOutcome::Busy
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arm::{angle_to_pulse, format_move_command, Arm};
    use crate::motor::Motor;

    const W: i32 = 640;
    const H: i32 = 480;

    /// BT.601 正向（测试侧），与 `yuv_to_rgb` 的定点逆变换配对使用。
    fn rgb_to_yuv601(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
        let (r, g, b) = (r as f32, g as f32, b as f32);
        let y = 0.299 * r + 0.587 * g + 0.114 * b;
        let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
        (
            y.round().clamp(0.0, 255.0) as u8,
            cb.round().clamp(0.0, 255.0) as u8,
            cr.round().clamp(0.0, 255.0) as u8,
        )
    }

    /// 测试用的"桶"颜色：纯蓝（H=240，落在 blue 窗正中）。
    /// 换目标色时改这里和 `color_preset` 的预设表，其余测试跟着走。
    const TEST_BUCKET_RGB: (u8, u8, u8) = (0, 0, 255);

    /// 造一帧平面 YUV：灰底 + 若干纯目标色矩形（全分辨率坐标，必须偶数对齐，
    /// 这样每个色度采样点覆盖的亮度块要么全是目标色要么全灰，边界不含糊）。
    fn synthetic(
        w: usize,
        h: usize,
        planar: PlanarFormat,
        rects: &[(usize, usize, usize, usize)],
    ) -> Vec<u8> {
        let y_size = w * h;
        let c_size = match planar {
            PlanarFormat::I420 => w * h / 4,
            PlanarFormat::I422 => w * h / 2,
        };
        let mut f = vec![128u8; y_size + c_size * 2];
        let (ry, ru, rv) = rgb_to_yuv601(TEST_BUCKET_RGB.0, TEST_BUCKET_RGB.1, TEST_BUCKET_RGB.2);
        for &(x, y, rw, rh) in rects {
            assert!(
                x % 2 == 0 && y % 2 == 0 && rw % 2 == 0 && rh % 2 == 0,
                "测试矩形必须偶数对齐"
            );
            assert!(
                x + rw <= w && y + rh <= h,
                "测试矩形越界:{x},{y},{rw},{rh} 不在 {w}×{h} 内"
            );
            for row in y..y + rh {
                f[row * w + x..row * w + x + rw].fill(ry);
            }
            let cw = w / 2;
            let (v_off, row_scale) = match planar {
                PlanarFormat::I420 => (y_size + c_size, 2usize),
                PlanarFormat::I422 => (y_size + c_size, 1usize),
            };
            for row in y..y + rh {
                if row_scale == 2 && row % 2 != 0 {
                    continue;
                }
                let crow = row / row_scale;
                for col in (x..x + rw).step_by(2) {
                    let idx = crow * cw + col / 2;
                    f[y_size + idx] = ru;
                    f[v_off + idx] = rv;
                }
            }
        }
        f
    }

    // ── 颜色判据 ──────────────────────────────────────────────────────────

    #[test]
    fn converts_rgb_to_hsv_like_the_reference() {
        assert_eq!(rgb2hsv(255, 0, 0), (0, 255, 255), "纯红:H=0");
        assert_eq!(rgb2hsv(0, 255, 0), (120, 255, 255), "纯绿:H=120");
        assert_eq!(rgb2hsv(0, 0, 255), (240, 255, 255), "纯蓝:H=240");
        // 灰色:delta=0,S=0。
        assert_eq!(rgb2hsv(100, 100, 100), (0, 0, 100));
        // G<B 的红(品红一侧):靠取模 + `+360` 回绕落到 300~360。
        let (h, s, v) = rgb2hsv(200, 50, 150);
        assert!((300..360).contains(&h), "期望落在回绕段,实得 H={h}");
        assert!(s > 0 && v == 200);
    }

    /// 蓝窗边界必须是闭的，且不许把色相环上的邻居放进来。
    #[test]
    fn blue_window_boundaries_match() {
        // 窗口 [200, 260]，门槛 S≥80、V≥50。
        let blue = color_preset(config::BucketColor::Blue);
        assert!(blue.matches(blue.hue_min, 80, 50), "闭区间左端");
        assert!(blue.matches(blue.hue_max, 80, 50), "闭区间右端");
        assert!(!blue.matches(blue.hue_min - 1, 255, 255), "左端外一点");
        assert!(!blue.matches(blue.hue_max + 1, 255, 255), "右端外一点");
        assert!(!blue.matches(240, 79, 255), "S 差一点");
        assert!(!blue.matches(240, 255, 49), "V 差一点");
        // 色相环上的非蓝邻居一个都不许漏进来。青(180)是左边界最近的那个。
        for h in [0, 60, 120, 180, 190, 270, 300, 340] {
            assert!(!blue.matches(h, 255, 255), "H={h} 不该被判成桶");
        }
    }

    /// 红窗横跨 0/360 接缝，必须写成回绕形式:直窗口 `[340,20]` 会一个字都匹配不上。
    #[test]
    fn red_window_wraps_across_the_hue_seam() {
        let red = color_preset(config::BucketColor::Red);
        assert!(red.wrap);
        for h in [340, 350, 359, 0, 10, 20] {
            assert!(red.matches(h, 255, 255), "红窗该收下 H={h}");
        }
        for h in [30, 60, 120, 200, 240, 300, 330] {
            assert!(!red.matches(h, 255, 255), "红窗不该收 H={h}");
        }
    }

    /// 无论选哪个颜色，网球（黄绿 H≈55~70）都不许被判成桶 —— 否则追桶循环会把
    /// 手里夹着的那颗球当成目标。
    #[test]
    fn no_preset_takes_the_tennis_ball_for_a_bucket() {
        for color in [
            config::BucketColor::Blue,
            config::BucketColor::Red,
            config::BucketColor::Green,
        ] {
            let preset = color_preset(color);
            for h in 50..=75 {
                assert!(
                    !preset.matches(h, 255, 255),
                    "{} 把网球 H={h} 当桶了",
                    preset.name
                );
            }
        }
    }

    /// 早退只能让进算更快，不许挡住真正的目标色。
    #[test]
    fn chroma_guard_never_hides_the_target_colour() {
        let blue = color_preset(config::BucketColor::Blue);
        let (_, u, _) = rgb_to_yuv601(0, 90, 170);
        assert!(!blue.guard.excludes(u, 128), "深蓝桶被 U 早退挡掉了");
        let red = color_preset(config::BucketColor::Red);
        let (_, _, v) = rgb_to_yuv601(200, 30, 30);
        assert!(!red.guard.excludes(128, v), "红桶被 V 早退挡掉了");
        // 绿色没有单平面判据，任何色度值都不许早退。
        let green = color_preset(config::BucketColor::Green);
        assert!(!green.guard.excludes(255, 255));
    }

    /// 窗口必须盖住**真实的蓝**，不是只盖住"纯蓝"。这个约定下 R=0 时
    /// `H = 60×(4 - G/B)`，蓝里带绿就往下漂 —— 顺手把这块盯住，
    /// 免得以后有人把窗口"对称地"调回 240±20。
    #[test]
    fn hue_window_covers_realistic_blue_objects() {
        // 几种真实蓝物体在该 RGB 下的色相(见 rgb2hsv 的算法)。
        let realistic_blues = [
            ((0u8, 0u8, 255u8), 240), // 理想纯蓝
            ((0, 90, 170), 208),      // 常见深蓝塑料桶
            ((0, 60, 120), 210),      // 更暗的蓝
            ((30, 80, 200), 222),     // 标准中蓝
            ((100, 160, 220), 210),   // 浅蓝/天蓝
            ((80, 60, 200), 248),     // 偏紫的蓝
            ((20, 35, 90), 227),      // 藏青
        ];
        for ((r, g, b), expect) in realistic_blues {
            let (h, s, v) = rgb2hsv(r, g, b);
            assert_eq!(h, expect, "({r},{g},{b}) 的色相遇算计有变");
            assert!(
                color_preset(config::BucketColor::Blue).matches(h, s, v),
                "({r},{g},{b}) H={h} 应被判成蓝"
            );
        }
    }

    #[test]
    fn converts_yuv_back_to_rgb() {
        let (r, g, b) = yuv_to_rgb(76, 85, 255);
        assert!(
            r > 240 && g < 20 && b < 20,
            "纯红应还原成红,实得 {r},{g},{b}"
        );
        let (r, g, b) = yuv_to_rgb(128, 128, 128);
        assert!(
            (r as i32 - 128).abs() <= 2
                && (g as i32 - 128).abs() <= 2
                && (b as i32 - 128).abs() <= 2,
            "灰应还原成灰,实得 {r},{g},{b}"
        );
    }

    // ── 检测器 ────────────────────────────────────────────────────────────

    #[test]
    fn finds_a_blue_rect_and_reports_full_resolution_coords() {
        let frame = synthetic(640, 480, PlanarFormat::I420, &[(200, 150, 200, 160)]);
        let r = detect_bucket(&frame, W, H, PlanarFormat::I420, BUCKET_MIN_AREA_FULLRES)
            .expect("应找到蓝块");
        // 面积比与全分辨率口径一致:200*160 / (640*480)
        let expect = (200.0 * 160.0) / (640.0 * 480.0);
        assert!(
            (r.area_ratio - expect).abs() < 1e-4,
            "实得 {}",
            r.area_ratio
        );
        // 坐标必须换算回全分辨率,否则死区 15px / 半宽 320 这些常数全错。
        assert_eq!((r.x, r.w), (200, 200));
        assert_eq!((r.y, r.h), (150, 160));
        assert_eq!((r.cx, r.cy), (300, 230));
    }

    #[test]
    fn same_rect_gives_same_ratio_in_i422() {
        // 大核回退路径是 I422。采样率不同(2×1 vs 2×2),但面积比是尺度无关的,
        // 所以 0.90/0.70 这些阈值在两个格式下通用。
        let i420 = synthetic(640, 480, PlanarFormat::I420, &[(200, 150, 200, 160)]);
        let i422 = synthetic(640, 480, PlanarFormat::I422, &[(200, 150, 200, 160)]);
        let a = detect_bucket(&i420, W, H, PlanarFormat::I420, BUCKET_MIN_AREA_FULLRES).unwrap();
        let b = detect_bucket(&i422, W, H, PlanarFormat::I422, BUCKET_MIN_AREA_FULLRES).unwrap();
        assert!((a.area_ratio - b.area_ratio).abs() < 1e-4);
        assert_eq!((a.cx, a.cy), (b.cx, b.cy));
        assert_eq!((a.x, a.y, a.w, a.h), (b.x, b.y, b.w, b.h));
    }

    #[test]
    fn picks_the_largest_blob() {
        let frame = synthetic(
            640,
            480,
            PlanarFormat::I420,
            &[(0, 0, 100, 100), (400, 260, 200, 200)],
        );
        let r = detect_bucket(&frame, W, H, PlanarFormat::I420, BUCKET_MIN_AREA_FULLRES).unwrap();
        assert_eq!(r.cx, 500, "应取大的那块(400..600)");
        assert_eq!(r.w, 200);
    }

    #[test]
    fn connectivity_is_four_connected() {
        // 对角相接 → 两块;边相接 → 一块。色度采样点是 2×2 全分辨率像素,
        // 所以色度上相邻 = 全分辨率上隔 2 像素。
        let diag = synthetic(
            640,
            480,
            PlanarFormat::I420,
            &[(20, 20, 2, 2), (22, 22, 2, 2)],
        );
        let r = detect_bucket(&diag, W, H, PlanarFormat::I420, 1).unwrap();
        assert_eq!(r.area_ratio, 1.0 / (320.0 * 240.0), "只应命中一个采样点");
        // 直接打 find_boxes 看连通域个数更直接。
        let layout = ChromaLayout::for_format(PlanarFormat::I420, W, H);
        assert_eq!(
            find_boxes(
                &build_color_mask(&diag, W, &layout),
                layout.cw,
                layout.ch,
                1
            )
            .len(),
            2
        );

        let edge = synthetic(
            640,
            480,
            PlanarFormat::I420,
            &[(20, 20, 2, 2), (22, 20, 2, 2)],
        );
        assert_eq!(
            find_boxes(
                &build_color_mask(&edge, W, &layout),
                layout.cw,
                layout.ch,
                1
            )
            .len(),
            1
        );
    }

    #[test]
    fn min_area_scales_with_the_chroma_grid() {
        // 1000 全分辨率像素 → 250 个色度采样点。
        let small = synthetic(640, 480, PlanarFormat::I420, &[(100, 100, 30, 30)]); // 900px → 225 采样
        assert!(detect_bucket(&small, W, H, PlanarFormat::I420, BUCKET_MIN_AREA_FULLRES).is_none());
        let big = synthetic(640, 480, PlanarFormat::I420, &[(100, 100, 80, 50)]); // 4000px → 1000 采样
        assert!(detect_bucket(&big, W, H, PlanarFormat::I420, BUCKET_MIN_AREA_FULLRES).is_some());
    }

    #[test]
    fn rejects_short_and_gray_frames() {
        let short = vec![128u8; 1000];
        assert!(detect_bucket(&short, W, H, PlanarFormat::I420, 1).is_none());
        // 全灰:没有任何目标色。
        let gray = vec![128u8; 640 * 480 * 3 / 2];
        assert!(detect_bucket(&gray, W, H, PlanarFormat::I420, 1).is_none());
    }

    #[test]
    fn bucket_color_stats_reads_the_hue_off_a_full_blue_frame() {
        let blue = synthetic(640, 480, PlanarFormat::I420, &[(0, 0, 640, 480)]);
        let (h, s, v, n) =
            bucket_color_stats(&blue, W, H, PlanarFormat::I420).expect("应有有色像素");
        // 纯蓝经 YUV 往返后落在 239~240(定点往返有 ±1 的色相抖动),窗口正中。
        assert!((238..=241).contains(&h), "纯蓝 H≈240,实得 {h}");
        assert!(s >= 250 && v >= 250, "纯蓝应又饱和又亮,实得 S={s} V={v}");
        assert_eq!(n, 320 * 240, "整幅都是目标色,采样数应等于整个色度网格");
    }

    #[test]
    fn bucket_color_stats_ignores_gray() {
        // 全灰 S=0 —— 不该被当成"有色像素"报出来。
        let gray = vec![128u8; 640 * 480 * 3 / 2];
        assert!(bucket_color_stats(&gray, W, H, PlanarFormat::I420).is_none());
    }

    /// 这个才是标定场景:桶其实是橙的(H≈25),检测器看不见它(窗口是蓝 220~260),
    /// 但 `bucket_color_stats` 要能把"它其实是 25 号色"报出来 —— 这就是不开整车
    /// 也能发现"颜色搞错了 / 阈值该挪"的依据。
    #[test]
    fn bucket_color_stats_reports_a_hue_that_detection_rejects() {
        let (oy, ou, ov) = rgb_to_yuv601(255, 106, 0);
        let mut frame = vec![128u8; 640 * 480 * 3 / 2];
        let (w, h) = (640usize, 480usize);
        frame[..w * h].fill(oy);
        for i in 0..(w / 2) * (h / 2) {
            frame[w * h + i] = ou;
            frame[w * h + w * h / 4 + i] = ov;
        }

        assert!(
            detect_bucket(&frame, W, H, PlanarFormat::I420, 1).is_none(),
            "H≈25 落在蓝窗之外,检测器应该看不见"
        );
        let (h, s, v, n) =
            bucket_color_stats(&frame, W, H, PlanarFormat::I420).expect("标定应看得见");
        assert!((20..30).contains(&h), "应报出真实色相约 25,实得 H={h}");
        assert!(s >= 80 && v >= 50);
        assert_eq!(n, 320 * 240);
    }

    /// 暴力 flood fill,用来对拍并查集那份实现。
    fn brute_boxes(mask: &[u8], cw: usize, ch: usize) -> Vec<BucketBox> {
        let mut seen = vec![false; cw * ch];
        let mut out = Vec::new();
        for start in 0..cw * ch {
            if mask[start] == 0 || seen[start] {
                continue;
            }
            seen[start] = true;
            let mut stack = vec![start];
            let (mut x0, mut y0, mut x1, mut y1, mut area) =
                (cw as i32, ch as i32, -1i32, -1i32, 0i32);
            while let Some(i) = stack.pop() {
                let (x, y) = ((i % cw) as i32, (i / cw) as i32);
                area += 1;
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
                if x > 0 && mask[i - 1] != 0 && !seen[i - 1] {
                    seen[i - 1] = true;
                    stack.push(i - 1);
                }
                if (x as usize) + 1 < cw && mask[i + 1] != 0 && !seen[i + 1] {
                    seen[i + 1] = true;
                    stack.push(i + 1);
                }
                if y > 0 && mask[i - cw] != 0 && !seen[i - cw] {
                    seen[i - cw] = true;
                    stack.push(i - cw);
                }
                if (y as usize) + 1 < ch && mask[i + cw] != 0 && !seen[i + cw] {
                    seen[i + cw] = true;
                    stack.push(i + cw);
                }
            }
            out.push(BucketBox {
                x: x0,
                y: y0,
                w: x1 - x0 + 1,
                h: y1 - y0 + 1,
                area,
            });
        }
        out
    }

    #[test]
    fn union_find_matches_brute_force_on_random_masks() {
        // 并查集那两遍扫描是整份移植里最容易写错的地方,用随机掩膜对拍。
        let (cw, ch) = (37usize, 29usize);
        let mut seed = 0x1234_5678u32;
        for round in 0..200 {
            let mut mask = vec![0u8; cw * ch];
            for m in mask.iter_mut() {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                *m = ((seed >> 16) & 1) as u8;
            }
            let mut got = find_boxes(&mask, cw as i32, ch as i32, 1);
            let mut want = brute_boxes(&mask, cw, ch);
            got.sort_by_key(|b| (b.y, b.x, b.w, b.h, b.area));
            want.sort_by_key(|b| (b.y, b.x, b.w, b.h, b.area));
            assert_eq!(got, want, "第 {round} 轮掩膜:连通域不一致");
        }
    }

    // ── 趋近控制 ──────────────────────────────────────────────────────────

    #[test]
    fn approach_holds_a_dead_zone_and_clamps_the_bias() {
        let half = W / 2; // 320
        let far = config::BucketConfig::default().approach_speed_far; // 55
        // 远距(area=0.1 < 0.70*0.5): 速度=far(55), bias 上限按 55/25=2.2x 同步放大到 18。
        // 死区内不动舵:off = cx - 320
        assert_eq!(bucket_approach_command(0.1, half, half, 1), (far, far));
        assert_eq!(bucket_approach_command(0.1, half + 15, half, 1), (far, far));
        // 出死区:比例转向(20*16/320 = 1)
        assert_eq!(
            bucket_approach_command(0.1, half + 16, half, 1),
            (far + 1, far - 1)
        );
        // 偏到底:bias 夹在 ±18 (8 * 55/25 = 17.6 -> 18)
        assert_eq!(
            bucket_approach_command(0.1, W, half, 1),
            (far + 18, far - 18)
        );
        assert_eq!(
            bucket_approach_command(0.1, 0, half, 1),
            (far - 18, far + 18)
        );

        // 中距(area=0.50, 在 [0.35, 0.70) 内): 速度=25, bias 夹在 ±8。
        assert_eq!(bucket_approach_command(0.50, half, half, 1), (25, 25));
        assert_eq!(bucket_approach_command(0.50, half + 16, half, 1), (26, 24));
        assert_eq!(bucket_approach_command(0.50, W, half, 1), (33, 17));
        assert_eq!(bucket_approach_command(0.50, 0, half, 1), (17, 33));
    }

    /// 三级趋近速度的护栏:低于"推得动整车"下限的取值被抬到下限,且满足
    /// `MIN_MOVING_SPEED <= brake <= approach <= far <= 100`。
    #[test]
    fn approach_speeds_clamp_to_the_moving_threshold() {
        let mut cfg = config::BucketConfig {
            approach_speed: 25,
            brake_speed: 5,
            ..Default::default()
        };
        assert_eq!(
            approach_speeds(&cfg),
            (cfg.approach_speed_far, 25, MIN_MOVING_SPEED)
        );

        // 连趋近档都低于下限:三档一起抬到合法区间。
        cfg.approach_speed = 10;
        cfg.approach_speed_far = 8;
        cfg.brake_speed = 22;
        assert_eq!(
            approach_speeds(&cfg),
            (MIN_MOVING_SPEED, MIN_MOVING_SPEED, MIN_MOVING_SPEED)
        );

        // 制动档反而比趋近档快:压回趋近档。
        cfg.approach_speed = 30;
        cfg.approach_speed_far = 60;
        cfg.brake_speed = 40;
        assert_eq!(approach_speeds(&cfg), (60, 30, 30));

        // 默认值原样通过 —— 护栏不应悄悄改掉标定值。
        let d = config::BucketConfig::default();
        assert_eq!(
            (d.approach_speed_far, d.approach_speed, d.brake_speed),
            approach_speeds(&d)
        );
    }

    /// `[chassis] turn_reverse` 的极性只镜像差速修正，死区/幅值/速度档不变，
    /// 与追球/丢球搜索共用同一份接线补偿。
    #[test]
    fn approach_mirrors_only_the_bias_with_turn_polarity() {
        let half = W / 2; // 320
        let far = config::BucketConfig::default().approach_speed_far;
        // 死区内：直行不受极性影响。
        assert_eq!(bucket_approach_command(0.1, half + 15, half, -1), (far, far));
        // 出死区：两轮目标镜像，修正幅值不变。
        assert_eq!(
            bucket_approach_command(0.1, half + 16, half, -1),
            (far - 1, far + 1)
        );
        assert_eq!(
            bucket_approach_command(0.1, W, half, -1),
            (far - 18, far + 18)
        );
        assert_eq!(
            bucket_approach_command(0.1, 0, half, -1),
            (far + 18, far - 18)
        );
        // 制动区同样只镜像方向，不拆速度档。
        assert_eq!(
            bucket_approach_command(0.80, half + 160, half, -1),
            (14, 30)
        );
    }

    #[test]
    fn approach_creeps_once_in_the_brake_zone() {
        let half = W / 2;
        assert_eq!(bucket_approach_command(0.69, half, half, 1), (25, 25));
        assert_eq!(
            bucket_approach_command(0.70, half, half, 1),
            (22, 22),
            "进入制动区降到蠕行档"
        );
        assert_eq!(bucket_approach_command(0.90, half, half, 1), (22, 22));
        // 制动区 + 大偏差:仍是一个向前的小弧,不是原地转。
        // (参考的 spd=5 在这里会让内轮反转成 13/-3 —— 而两轮都低于能动下限,
        //  整车根本不动,正是"靠近桶就站住"的成因。)
        // bias 在 off=160 就顶到 ±8 了(20×160/320 = 10 → 夹到 8)。
        assert_eq!(bucket_approach_command(0.80, half + 100, half, 1), (28, 16));
        assert_eq!(bucket_approach_command(0.80, half + 160, half, 1), (30, 14));
        assert_eq!(
            bucket_approach_command(0.80, half + 160, half, 1),
            bucket_approach_command(0.80, W, half, 1)
        );
        // 关键不变量:制动力矩全给到偏差那一侧时,外侧轮仍在能动档以上 ——
        // 车会偏着走,但绝不死住。(内侧轮可能低于下限而拖住,那是允许的。)
        let (l, r) = bucket_approach_command(0.80, half + 160, half, 1);
        assert!(
            l.max(r) >= MIN_MOVING_SPEED,
            "两轮都低于能动下限 = 整车死住"
        );
    }

    // ── 状态机 ────────────────────────────────────────────────────────────

    fn bucket_frame() -> Vec<u8> {
        // 够大的一块目标色,面积比 ≈ 0.92 > BUCKET_AREA_DEPOSIT。
        synthetic(640, 480, PlanarFormat::I420, &[(0, 0, 620, 460)])
    }

    fn small_bucket_frame() -> Vec<u8> {
        // 面积比 ≈ 0.10,看得见但还很远。
        synthetic(640, 480, PlanarFormat::I420, &[(280, 200, 80, 80)])
    }

    fn no_bucket_frame() -> Vec<u8> {
        vec![128u8; 640 * 480 * 3 / 2]
    }

    struct Rig {
        track: BucketTrack,
        motor: Motor,
        arm: Arm,
    }

    impl Rig {
        fn new() -> Self {
            Self {
                track: BucketTrack::default(),
                motor: Motor::mock(),
                arm: Arm::mock(),
            }
        }

        fn step(&mut self, frame: &[u8], now: Instant) -> BucketOutcome {
            self.step_with(frame, now, None)
        }

        fn step_with(
            &mut self,
            frame: &[u8],
            now: Instant,
            obstacle: Option<BallObstacle>,
        ) -> BucketOutcome {
            self.track.step(
                FrameView {
                    pixels: frame,
                    width: 640,
                    height: 480,
                    planar: PlanarFormat::I420,
                },
                obstacle,
                &mut self.motor,
                &mut self.arm,
                now,
            )
        }
    }

    #[test]
    fn idle_until_started() {
        let mut rig = Rig::new();
        assert!(!rig.track.is_active());
        assert_eq!(
            rig.step(&bucket_frame(), Instant::now()),
            BucketOutcome::Finished
        );
        rig.track.start();
        assert!(rig.track.is_active());
        assert_eq!(rig.track.phase(), BucketPhase::Find);
    }

    #[test]
    fn find_needs_three_consecutive_sightings() {
        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        let frame = small_bucket_frame();

        rig.step(&frame, now);
        assert_eq!(rig.track.phase(), BucketPhase::Find, "1 帧不够");
        rig.step(&frame, now);
        assert_eq!(rig.track.phase(), BucketPhase::Find, "2 帧不够");
        rig.step(&frame, now);
        assert_eq!(rig.track.phase(), BucketPhase::Approaching, "第 3 帧才确认");

        // 中间丢一帧 → 计数清零,重新数 3 帧。
        let mut rig = Rig::new();
        rig.track.start();
        rig.step(&frame, now);
        rig.step(&no_bucket_frame(), now);
        assert_eq!(rig.track.confirm_count(), 0);
        rig.step(&frame, now);
        rig.step(&frame, now);
        assert_eq!(
            rig.track.phase(),
            BucketPhase::Find,
            "丢过一帧后要重新数满 3 帧"
        );
    }

    #[test]
    fn approach_holds_then_gives_up_after_the_lost_grace() {
        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        let frame = small_bucket_frame();
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step(&frame, now);
        }
        assert_eq!(rig.track.phase(), BucketPhase::Approaching);

        // 宽限期内:站住等,不回退。
        for _ in 0..BUCKET_LOST_FRAMES {
            rig.step(&no_bucket_frame(), now);
        }
        assert_eq!(
            rig.track.phase(),
            BucketPhase::Approaching,
            "10 帧内不该放弃"
        );
        // 第 11 帧 → 退回搜索。
        rig.step(&no_bucket_frame(), now);
        assert_eq!(rig.track.phase(), BucketPhase::Find);

        // 重新看到桶即清零丢失计数。
        let mut rig2 = Rig::new();
        rig2.track.start();
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig2.step(&frame, now);
        }
        rig2.step(&no_bucket_frame(), now);
        assert_eq!(rig2.track.lost_count(), 1);
        rig2.step(&frame, now);
        assert_eq!(rig2.track.lost_count(), 0);
    }

    #[test]
    fn deposit_sequence_advances_on_timestamps() {
        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        let frame = small_bucket_frame();
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step(&frame, now);
        }

        // 够近 → 硬刹。
        rig.step(&bucket_frame(), now);
        let BucketPhase::Braking { until } = rig.track.phase() else {
            panic!("期望 Braking,实得 {:?}", rig.track.phase());
        };
        assert_eq!(until - now, Duration::from_millis(BUCKET_BRAKE_MS));
        // 刹车期间不动地方。
        rig.step(&bucket_frame(), now + Duration::from_millis(1));
        assert!(matches!(rig.track.phase(), BucketPhase::Braking { .. }));

        // 刹完 → 松爪。
        let t1 = until;
        rig.step(&bucket_frame(), t1);
        let BucketPhase::DepositRelease {
            started: s1,
            until: t2,
        } = rig.track.phase()
        else {
            panic!("期望 DepositRelease,实得 {:?}", rig.track.phase());
        };
        assert_eq!(s1, t1);
        assert_eq!(t2 - t1, Duration::from_millis(BUCKET_DEPOSIT_MS));

        // 松爪未满最短真实墙钟等待前，连续多帧也不得提前进入倒车。
        let move_ms = deposit_move_ms(&config::get().arm);
        let release_min = deposit_poll_min_ms(BUCKET_DEPOSIT_RELEASE_MIN_MS, move_ms);
        for step_ms in (50..release_min).step_by(50) {
            rig.step(&bucket_frame(), t1 + Duration::from_millis(step_ms));
            assert!(
                matches!(rig.track.phase(), BucketPhase::DepositRelease { .. }),
                "松爪仅 {}ms 不应提前进入倒车",
                step_ms
            );
        }

        // 松爪等够 → 先倒车（手臂保持持球位、爪子张开），不是先抬臂。
        rig.step(&bucket_frame(), t2);
        let BucketPhase::DepositBackoff {
            until: t_back,
            release_confirmed,
        } = rig.track.phase()
        else {
            panic!("期望 DepositBackoff,实得 {:?}", rig.track.phase());
        };
        assert!(release_confirmed);
        assert_eq!(
            t_back - t2,
            Duration::from_millis(BUCKET_DEPOSIT_BACKOFF_MS)
        );
        // 倒退期间两轮同速后退，还没收工。
        assert_eq!(
            rig.step(&bucket_frame(), t_back - Duration::from_millis(1)),
            BucketOutcome::Busy
        );
        let (left, right) = rig.motor.last_pwm.expect("倒退应下发底盘转速");
        assert!(
            left < 0 && left == right,
            "应直线倒车,实得 L={left} R={right}"
        );

        // 倒完 → 机械臂回待抓位。
        rig.step(&bucket_frame(), t_back);
        let BucketPhase::DepositLift {
            started: s_lift,
            until: t_lift,
            release_confirmed,
        } = rig.track.phase()
        else {
            panic!("期望 DepositLift,实得 {:?}", rig.track.phase());
        };
        assert!(release_confirmed);
        assert_eq!(s_lift, t_back);
        assert_eq!(t_lift - t_back, Duration::from_millis(BUCKET_HOME_MS));

        // 回位未满最短真实墙钟等待前，连续多帧也不得提前收工。
        let lift_min = deposit_poll_min_ms(BUCKET_DEPOSIT_LIFT_MIN_MS, move_ms);
        for step_ms in (50..lift_min).step_by(50) {
            rig.step(&bucket_frame(), t_back + Duration::from_millis(step_ms));
            assert!(
                matches!(rig.track.phase(), BucketPhase::DepositLift { .. }),
                "回位仅 {}ms 不应提前收工",
                step_ms
            );
        }

        // 回位等待到点 → 收工（倒退已在回位之前完成，不会再倒一次），状态清干净。
        assert_eq!(rig.step(&bucket_frame(), t_lift), BucketOutcome::Finished);
        assert!(!rig.track.is_active());
        assert_eq!(rig.track.confirm_count(), 0);
        assert_eq!(rig.track.lost_count(), 0);
    }

    /// 放球后“先倒车再动爪”：倒退结束之前不许出现任何手臂（舵机0/1）指令或合爪
    /// （舵机2 闭合）指令 —— 车还贴着桶时抬臂/合爪，张开的爪子会挂到桶沿上。
    #[test]
    fn deposit_reverses_before_moving_the_arm_or_claw() {
        let arm_cfg = config::get().arm;
        // 放球的舵机速度跟 [arm] grab_move_time_ms,和抓球共用一个旋钮。
        let move_ms = deposit_move_ms(&config::get().arm);
        assert_eq!(move_ms, arm_cfg.grab_move_time_ms);
        // 时长填了负数:按 0 计,不会拼出带负号的指令。
        let mut broken = arm_cfg;
        broken.grab_move_time_ms = -5;
        assert_eq!(deposit_move_ms(&broken), 0);
        let claw_open = format_move_command(2, angle_to_pulse(arm_cfg.id2_angle_open), move_ms);
        let claw_close = format_move_command(2, angle_to_pulse(arm_cfg.id2_angle_close), move_ms);
        let arm_return = vec![
            format_move_command(0, angle_to_pulse(arm_cfg.servo0_ready), move_ms),
            format_move_command(1, angle_to_pulse(arm_cfg.servo1_ready), move_ms),
        ];

        let mut rig = Rig::new();
        let mut t = Instant::now();
        rig.track.start();
        let frame = small_bucket_frame();
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step(&frame, t);
        }
        // 一路走到松爪结束、进入倒车。
        while !matches!(rig.track.phase(), BucketPhase::DepositBackoff { .. }) {
            t += Duration::from_millis(50);
            rig.step(&bucket_frame(), t);
            assert!(rig.track.is_active(), "还没进入倒车就收工了");
        }
        let BucketPhase::DepositBackoff { until, .. } = rig.track.phase() else {
            unreachable!();
        };
        let commands_before_reverse = rig.arm.sent_commands().to_vec();
        assert!(
            commands_before_reverse
                .iter()
                .all(|c| c.starts_with("#002")),
            "松爪阶段只该动过夹爪,实得 {commands_before_reverse:?}"
        );
        assert!(
            commands_before_reverse.contains(&claw_open),
            "松爪阶段应发出过张爪指令"
        );

        // 倒退全程：手臂与夹爪都保持不动。
        rig.step(&no_bucket_frame(), until - Duration::from_millis(1));
        assert!(matches!(
            rig.track.phase(),
            BucketPhase::DepositBackoff { .. }
        ));
        assert_eq!(
            rig.arm.sent_commands(),
            commands_before_reverse.as_slice(),
            "倒退结束前不该动爪"
        );

        // 倒退结束：先让机械臂回待抓位。
        rig.step(&bucket_frame(), until);
        assert!(matches!(rig.track.phase(), BucketPhase::DepositLift { .. }));
        let sent: Vec<String> = rig.arm.sent_commands()[commands_before_reverse.len()..].to_vec();
        assert_eq!(sent, arm_return, "倒退结束后应让机械臂回待抓位");

        // 回位等待到点：合爪并收工。
        t = until + Duration::from_millis(BUCKET_HOME_MS);
        assert_eq!(rig.step(&bucket_frame(), t), BucketOutcome::Finished);
        let last_claw = rig
            .arm
            .sent_commands()
            .iter()
            .rev()
            .find(|c| c.starts_with("#002"))
            .expect("收工前应发出合爪指令");
        assert_eq!(last_claw, &claw_close);
    }

    /// 轮询起点跟随运动时长:动作走完一半才开始读回角度,且不超过原来的固定值
    /// (运动时长非法时为 0,不会因负数溢出)。
    #[test]
    fn deposit_poll_start_follows_the_move_time() {
        assert_eq!(deposit_poll_min_ms(BUCKET_DEPOSIT_RELEASE_MIN_MS, 500), 250);
        assert_eq!(deposit_poll_min_ms(BUCKET_DEPOSIT_LIFT_MIN_MS, 500), 250);
        assert_eq!(deposit_poll_min_ms(BUCKET_DEPOSIT_RELEASE_MIN_MS, 900), 450);
        assert_eq!(
            deposit_poll_min_ms(BUCKET_DEPOSIT_RELEASE_MIN_MS, 2000),
            550,
            "运动很长时不超过原来的固定值"
        );
        assert_eq!(deposit_poll_min_ms(BUCKET_DEPOSIT_LIFT_MIN_MS, 2000), 450);
        assert_eq!(deposit_poll_min_ms(BUCKET_DEPOSIT_RELEASE_MIN_MS, -1), 0);
        assert_eq!(deposit_poll_min_ms(BUCKET_DEPOSIT_RELEASE_MIN_MS, 0), 0);
    }

    /// 松爪等待靠读回角度提前结束:运动走完一半之前不读(哪怕爪子已张开也原地等),
    /// 之后每帧读一次,一旦张开到位立刻进入倒车,不必等满 deposit_ms。
    #[test]
    fn deposit_release_polls_after_half_the_move_and_leaves_early() {
        let arm_cfg = config::get().arm;
        let move_ms = deposit_move_ms(&arm_cfg);
        let poll_min = deposit_poll_min_ms(BUCKET_DEPOSIT_RELEASE_MIN_MS, move_ms);
        assert!(
            poll_min * 2 < BUCKET_DEPOSIT_MS,
            "轮询起点 {poll_min}ms 应明显早于最长等待 {BUCKET_DEPOSIT_MS}ms"
        );
        let still_closed = angle_to_pulse(arm_cfg.id2_angle_close + 10.0);
        let opened = angle_to_pulse(arm_cfg.id2_angle_open - 2.0);

        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        rig.track.phase = BucketPhase::DepositRelease {
            started: now,
            until: now + Duration::from_millis(BUCKET_DEPOSIT_MS),
        };
        rig.arm.queue_position_replies([still_closed, opened]);

        // 未到起点:不读,等。
        assert_eq!(
            rig.step(&bucket_frame(), now + Duration::from_millis(poll_min - 50)),
            BucketOutcome::Busy
        );
        assert!(matches!(
            rig.track.phase(),
            BucketPhase::DepositRelease { .. }
        ));
        // 起点到了,读到爪子还没张开:继续等。
        assert_eq!(
            rig.step(&bucket_frame(), now + Duration::from_millis(poll_min)),
            BucketOutcome::Busy
        );
        assert!(matches!(
            rig.track.phase(),
            BucketPhase::DepositRelease { .. }
        ));
        // 下一帧读到张开到位:不等满最长等待,直接倒车。
        assert_eq!(
            rig.step(&bucket_frame(), now + Duration::from_millis(poll_min + 60)),
            BucketOutcome::Busy
        );
        let BucketPhase::DepositBackoff {
            release_confirmed, ..
        } = rig.track.phase()
        else {
            panic!("张开到位应立刻进入倒车,实得 {:?}", rig.track.phase());
        };
        assert!(release_confirmed);
    }

    /// 回位等待同样靠读回提前结束:起点之前不读;舵机1 还在路上就等,一进待抓位 30° 以内
    /// 就合爪收工,合爪指令用的也是 grab_move_time_ms。
    #[test]
    fn deposit_lift_polls_after_half_the_move_and_leaves_early() {
        let arm_cfg = config::get().arm;
        let move_ms = deposit_move_ms(&arm_cfg);
        let poll_min = deposit_poll_min_ms(BUCKET_DEPOSIT_LIFT_MIN_MS, move_ms);
        let on_the_way = angle_to_pulse(arm_cfg.servo1_ready + 60.0);
        let arrived = angle_to_pulse(arm_cfg.servo1_ready + 10.0);

        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        rig.track.phase = BucketPhase::DepositLift {
            started: now,
            until: now + Duration::from_millis(BUCKET_HOME_MS),
            release_confirmed: true,
        };
        rig.arm.queue_position_replies([on_the_way, arrived]);

        // 未到起点:不读,等。
        assert_eq!(
            rig.step(&bucket_frame(), now + Duration::from_millis(poll_min - 50)),
            BucketOutcome::Busy
        );
        // 起点到了,但舵机1 还没回到位:继续等。
        assert_eq!(
            rig.step(&bucket_frame(), now + Duration::from_millis(poll_min)),
            BucketOutcome::Busy
        );
        assert!(matches!(rig.track.phase(), BucketPhase::DepositLift { .. }));
        // 下一帧读到到位:合爪并收工。
        assert_eq!(
            rig.step(&bucket_frame(), now + Duration::from_millis(poll_min + 60)),
            BucketOutcome::Finished
        );
        let claw_close = format_move_command(2, angle_to_pulse(arm_cfg.id2_angle_close), move_ms);
        assert_eq!(rig.arm.sent_commands().last(), Some(&claw_close));
    }

    /// 没配置倒退（`deposit_backoff_ms = 0`）时机械臂原地回位，之后沿用一段归位等待再收工。
    #[test]
    fn deposit_without_backoff_hands_back_after_the_home_wait() {
        let now = Instant::now();
        assert_eq!(deposit_backoff_phase(0, now, true), None);
        let mut rig = Rig::new();
        rig.track.start();
        rig.track.phase = BucketPhase::DepositHome {
            until: now + Duration::from_millis(BUCKET_HOME_MS),
        };
        assert_eq!(
            rig.step(
                &bucket_frame(),
                now + Duration::from_millis(BUCKET_HOME_MS - 1)
            ),
            BucketOutcome::Busy
        );
        assert_eq!(
            rig.step(&bucket_frame(), now + Duration::from_millis(BUCKET_HOME_MS)),
            BucketOutcome::Finished
        );
        assert!(!rig.track.is_active());
    }

    /// 配置了倒退时，倒退相带着松爪确认结果，时长取自 `deposit_backoff_ms`。
    #[test]
    fn deposit_backoff_phase_carries_the_release_result() {
        let now = Instant::now();
        assert_eq!(
            deposit_backoff_phase(300, now, true),
            Some(BucketPhase::DepositBackoff {
                until: now + Duration::from_millis(300),
                release_confirmed: true
            })
        );
        assert_eq!(
            deposit_backoff_phase(300, now, false),
            Some(BucketPhase::DepositBackoff {
                until: now + Duration::from_millis(300),
                release_confirmed: false
            })
        );
        // 缺省是真退,不是 0。
        assert!(config::BucketConfig::default().deposit_backoff_ms > 0);
    }

    #[test]
    fn deposit_runs_to_completion_after_the_bucket_leaves_view() {
        // 放球途中就算桶离开视野也必须走完,不能退回去搜索 —— 球已经在桶口了。
        let mut rig = Rig::new();
        let now = Instant::now();
        rig.track.start();
        let frame = small_bucket_frame();
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step(&frame, now);
        }
        rig.step(&bucket_frame(), now);
        let mut t = now;
        while rig.track.is_active() {
            t += Duration::from_millis(50);
            rig.step(&no_bucket_frame(), t);
        }
        assert_eq!(rig.track.phase(), BucketPhase::Idle);
    }

    /// 夹着球找桶期间绝不能中途超时退回追球(否则会夹着球不放就去原地转找下一个球),
    /// 即使持续超过 60 秒未看到桶也必须保持 Busy 留在 Find 阶段直到找到桶。
    #[test]
    fn find_stays_active_holding_ball_until_bucket_found() {
        let mut rig = Rig::new();
        let t0 = Instant::now();
        rig.track.start();
        let blank = no_bucket_frame();
        assert_eq!(rig.step(&blank, t0), BucketOutcome::Busy);
        assert_eq!(
            rig.step(&blank, t0 + Duration::from_secs(30)),
            BucketOutcome::Busy
        );
        assert_eq!(
            rig.step(&blank, t0 + Duration::from_secs(60)),
            BucketOutcome::Busy
        );
        assert!(rig.track.is_active());
        assert_eq!(rig.track.phase(), BucketPhase::Find);
    }

    #[test]
    fn motion_stall_kick_triggers_on_static_frames_and_resets_on_motion() {
        let mut kick = MotionStallKick::default();
        let motor = Motor::mock();
        let static_frame = no_bucket_frame();
        let mut moved_frame = static_frame.clone();
        for pixel in &mut moved_frame[..640 * 480] {
            *pixel = 180;
        }
        let t0 = Instant::now();
        // 第 0 帧建立基线，随后连续 BUCKET_STALL_FRAMES 帧静止即触发助推。
        for i in 0..=BUCKET_STALL_FRAMES {
            let t = t0 + Duration::from_millis(50 * i as u64);
            let res = kick.step(&static_frame, 640, 480, 24, 24, BUCKET_STALL_FRAMES, &motor, t);
            if i < BUCKET_STALL_FRAMES {
                assert_eq!(res, None);
            } else {
                assert!(res.is_some(), "连续静止帧达阈值应触发助推");
            }
        }
        // 运动画面应重置计数，不误触发。
        kick.reset();
        let t1 = t0 + Duration::from_secs(2);
        assert_eq!(
            kick.step(&static_frame, 640, 480, 24, 24, BUCKET_STALL_FRAMES, &motor, t1),
            None
        );
        assert_eq!(
            kick.step(
                &moved_frame,
                640,
                480,
                24,
                24,
                BUCKET_STALL_FRAMES,
                &motor,
                t1 + Duration::from_millis(50)
            ),
            None
        );
    }

    #[test]
    fn approach_lifts_low_brake_speed_above_static_friction_under_scale_50() {
        // speed_scale=50, min_speed=22 时 brake_speed=26 实效仅 20% PWM，会卡在静摩擦死区；
        // approach_command_for_motor 应把它抬到 ≥26% PWM（逻辑速度 40）。
        let motor = Motor::mock_with_scale(50, 22);
        let raw_pwm = motor.effective_pwm(26);
        assert!(
            raw_pwm < BUCKET_MIN_APPROACH_PWM,
            "前置条件: 26 映射后仅 {raw_pwm}%"
        );
        let (l, r) = approach_command_for_motor(0.50, W / 2, W / 2, 1, &motor);
        assert!(
            motor.effective_pwm(l) >= BUCKET_MIN_APPROACH_PWM
                && motor.effective_pwm(r) >= BUCKET_MIN_APPROACH_PWM,
            "制动区速度应高于静摩擦下限，实得 L={l}({}%) R={r}({}%)",
            motor.effective_pwm(l),
            motor.effective_pwm(r)
        );
    }

    #[test]
    fn approach_triggers_stall_kick_when_bucket_box_stops_changing() {
        // 模拟 18-37-56Z 现场：即使相机画面有噪点/频闪导致亮度差偏大，只要桶检测框连续
        // BUCKET_STALL_FRAMES 帧面积与中心几乎不变，也应触发脱困助推。
        let mut track = BucketTrack::default();
        let mut motor = Motor::mock_with_scale(50, 22);
        let mut arm = Arm::mock();
        let t0 = Instant::now();
        track.start();

        // 先通过 Find 连续 3 帧确认进入 Approaching。
        let small = small_bucket_frame();
        for i in 0..BUCKET_CONFIRM_CNT {
            track.step(
                FrameView {
                    pixels: &small,
                    width: W,
                    height: H,
                    planar: PlanarFormat::I420,
                },
                None,
                &mut motor,
                &mut arm,
                t0 + Duration::from_millis(50 * i as u64),
            );
        }
        assert_eq!(track.phase(), BucketPhase::Approaching);

        // 构造面积 ≈0.50（落在制动区且 < area_deposit=0.90）的静止桶帧，
        // 并交替注入微弱像素跳变模拟相机频闪噪点（每帧亮度差 ≥ 3.0 > 2.5）。
        let frame_a = synthetic(W as usize, H as usize, PlanarFormat::I420, &[(0, 0, 640, 240)]);
        let mut frame_b = frame_a.clone();
        for px in &mut frame_b[..(W * H) as usize] {
            *px = px.saturating_add(5);
        }

        let mut kicked = false;
        for i in 0..=(BUCKET_STALL_FRAMES + 2) {
            let pixels = if i % 2 == 0 { &frame_a } else { &frame_b };
            track.step(
                FrameView {
                    pixels,
                    width: W,
                    height: H,
                    planar: PlanarFormat::I420,
                },
                None,
                &mut motor,
                &mut arm,
                t0 + Duration::from_millis(50 * (i as u64 + 5)),
            );
            if track.stall.is_kicking() {
                kicked = true;
                break;
            }
        }
        assert!(kicked, "桶检测框连续不变时应触发脱困助推");
    }

    #[test]
    fn luma_snapshot_block_average_smooths_single_pixel_noise() {
        let w = 640usize;
        let h = 480usize;
        let y_len = w * h;
        let f1 = vec![128u8; y_len * 2];
        // 在每块内注入高反差棋盘噪点（+6/-6），块平均应将其完全抵消。
        let mut f2 = f1.clone();
        for y in 0..h {
            for x in 0..w {
                if (x + y) % 2 == 0 {
                    f2[y * w + x] = 134;
                } else {
                    f2[y * w + x] = 122;
                }
            }
        }
        let s1 = LumaSnapshot::capture(&f1, w as i32, h as i32).unwrap();
        let s2 = LumaSnapshot::capture(&f2, w as i32, h as i32).unwrap();
        assert!(
            s1.mean_abs_diff(&s2) < 0.5,
            "块平均应抑制单像素噪点，实得 diff={}",
            s1.mean_abs_diff(&s2)
        );
        // 真正整体位移/亮度变化时仍应明显超过阈值。
        let f3 = vec![140u8; y_len * 2];
        let s3 = LumaSnapshot::capture(&f3, w as i32, h as i32).unwrap();
        assert!(s1.mean_abs_diff(&s3) >= STALL_LUMA_DIFF_THRESH);
    }

    /// 横向亮度轮廓(搜索时用它认"转完了一圈"):画面平移几十像素后仍对得上,整体变亮不算数,
    /// 无关画面与平坦画面对不上。
    #[test]
    fn column_profile_aligns_under_pan_and_ignores_global_brightness() {
        // 640×16 的竖条纹,宽窄亮暗各不相同(不是周期图案)。`shifted` 是画面向右平移 s 像素。
        let (w, h) = (640usize, 16usize);
        let widths = [37, 91, 12, 140, 58, 210, 5, 77, 10];
        let levels = [200u8, 40, 120, 250, 60, 150, 90, 30, 180];
        let shifted = |s: usize, gain: u8| -> Vec<u8> {
            let mut f = vec![0u8; w * h];
            for y in 0..h {
                for x in 0..w {
                    let (mut start, mut idx) = (0, 0);
                    while start + widths[idx] <= (x + s) % w {
                        start += widths[idx];
                        idx += 1;
                    }
                    f[y * w + x] = levels[idx].saturating_add(gain);
                }
            }
            f
        };
        let base = ColumnProfile::capture(&shifted(0, 0), w as i32, h as i32).unwrap();
        assert!(
            base.spread() > 50.0,
            "条纹画面起伏应很大,实得 {}",
            base.spread()
        );
        assert!(base.alignment(&base) > 0.999, "同一画面完全重合");
        assert!(
            base.alignment(&ColumnProfile::capture(&shifted(20, 0), w as i32, h as i32).unwrap())
                > 0.9,
            "平移 20 像素(不到一格半)仍对得上"
        );
        assert!(
            ColumnProfile::capture(&shifted(0, 40), w as i32, h as i32)
                .unwrap()
                .alignment(&ColumnProfile::capture(&shifted(90, 0), w as i32, h as i32).unwrap())
                > 0.9,
            "整体亮 40 级(自动曝光)且平移 90 像素仍对得上"
        );
        assert!(
            ColumnProfile::capture(&shifted(160, 0), w as i32, h as i32)
                .unwrap()
                .alignment(&ColumnProfile::capture(&shifted(0, 0), w as i32, h as i32).unwrap())
                < 0.5,
            "平移 160 像素超出搜索范围:剩下的重叠段对不上"
        );
        assert_eq!(
            base.alignment(&ColumnProfile::default()),
            0.0,
            "平坦画面对齐没有意义"
        );

        // 每格是全高度的平均:上下两半明暗互补的两条画面,轮廓应是它们的平均值。
        let mut halves = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                halves[y * w + x] = if y < h / 2 { 40 } else { 200 };
            }
        }
        let flat = ColumnProfile::capture(&halves, w as i32, h as i32).unwrap();
        assert_eq!(flat.spread(), 0.0);
        assert!(
            ColumnProfile::capture(&halves[..w * (h - 1)], w as i32, h as i32).is_none(),
            "像素不够时不取"
        );
        assert!(
            ColumnProfile::capture(&halves, 39, h as i32).is_none(),
            "画面太窄(每格不足 1 像素)时不取"
        );
    }

    #[test]
    fn find_turns_left_by_default_and_respects_polarity() {
        let spd = 42;
        assert_eq!(
            bucket_find_wheels(spd, config::BucketSearchDirection::Left, 1),
            (-42, 42),
            "默认向左旋转找桶时应左轮后退、右轮前进"
        );
        assert_eq!(
            bucket_find_wheels(spd, config::BucketSearchDirection::Left, -1),
            (42, -42),
            "turn_reverse=true 时应镜像轮速以保持物理向左转"
        );
        assert_eq!(
            bucket_find_wheels(spd, config::BucketSearchDirection::Right, 1),
            (42, -42),
            "配置为 right 时应左轮前进、右轮后退"
        );

        // 端到端验证 BucketTrack::step 在未见桶时确实向底盘下发向左转 PWM。
        let mut rig = Rig {
            track: BucketTrack::default(),
            motor: Motor::mock_with_scale(100, 0),
            arm: Arm::mock(),
        };
        rig.track.start();
        let blank = no_bucket_frame();
        rig.step(&blank, Instant::now());
        let (left_pwm, right_pwm) = rig.motor.last_pwm.expect("Find 阶段应下发底盘转速");
        assert!(
            left_pwm < 0 && right_pwm > 0 && left_pwm.abs() == right_pwm.abs(),
            "默认找桶应向左原地转，实得 left_pwm={left_pwm}, right_pwm={right_pwm}"
        );
    }

    /// 追桶趋近可以单独用比全局更大的 PWM 缩放:逻辑值上限 100 在 `[motor] speed_scale=50`
    /// 下只能输出 50%,换 60% 缩放后同一逻辑值输出 60%;守卫离开作用域即恢复,
    /// 追球/搜索等其它动作不受影响。
    #[test]
    fn approach_scale_lifts_the_output_ceiling_only_while_borrowed() {
        let motor = Motor::mock_with_scale(50, 22);
        assert_eq!(
            approach_pwm_scale(&config::BucketConfig::default(), &motor),
            50,
            "未配置时沿用电机全局缩放"
        );
        let boosted = config::BucketConfig {
            approach_speed_scale: Some(60),
            ..Default::default()
        };
        assert_eq!(approach_pwm_scale(&boosted, &motor), 60);
        let bogus = config::BucketConfig {
            approach_speed_scale: Some(0),
            ..Default::default()
        };
        assert_eq!(approach_pwm_scale(&bogus, &motor), 50, "非正数按未配置处理");

        let mut motor = motor;
        {
            let mut motor = motor.scaled(60);
            assert_eq!(motor.effective_pwm(100), 60);
            // 逻辑 62 → 42%,逻辑 38 → 30%:中距档与制动档在 60% 缩放下的目标实效。
            assert_eq!(motor.effective_pwm(62), 42);
            assert_eq!(motor.effective_pwm(38), 30);
            motor.drive(100, 100);
            assert_eq!(motor.last_pwm, Some((60, 60)));
            // 脱困速度按临时缩放反推:34% 目标对应逻辑 46,而不是 50% 缩放下的 66。
            assert_eq!(motor.breakaway_speed(38, BREAKAWAY_TARGET_PWM), 46);
        }
        assert_eq!(motor.speed_scale(), 50, "守卫离开作用域后应恢复全局缩放");
        motor.drive(100, 100);
        assert_eq!(motor.last_pwm, Some((50, 50)));
    }

    /// 未配置 `approach_speed_scale` 时趋近输出与引入该选项之前完全一致(沿用电机全局
    /// 缩放),且不会把缩放泄漏到别的阶段。
    #[test]
    fn approach_without_bucket_scale_keeps_motor_scaling() {
        let mut rig = Rig {
            track: BucketTrack::default(),
            motor: Motor::mock_with_scale(50, 22),
            arm: Arm::mock(),
        };
        let now = Instant::now();
        rig.track.start();
        let frame = small_bucket_frame();
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step(&frame, now);
        }
        assert_eq!(rig.track.phase(), BucketPhase::Approaching);
        rig.step(&frame, now);
        // 默认远距档 55 → 死区映射 64 → ×50% = 32% PWM。
        assert_eq!(rig.motor.last_pwm, Some((32, 32)));
        assert_eq!(rig.motor.speed_scale(), 50);
    }

    // ── 持球趋近时绕开路上的其他球 ────────────────────────────────────────

    /// 让开的像素数随球变近(面积比变大)按 √面积比增长,和间距、帧宽成正比。
    #[test]
    fn clearance_px_follows_distance_and_clearance() {
        let far = clearance_px(0.002, 18.0, 640);
        let near = clearance_px(0.02, 18.0, 640);
        assert!((far - 55.2).abs() < 0.5, "1.5m 外让开约 55px,实得 {far}");
        assert!(
            (near - 174.4).abs() < 0.5,
            "50cm 处让开约 174px,实得 {near}"
        );
        assert!(
            (near / far - 10f32.sqrt()).abs() < 0.01,
            "面积比 10 倍 → 让开 √10 倍"
        );
        assert!(
            (clearance_px(0.002, 9.0, 640) - far / 2.0).abs() < 0.01,
            "间距减半,让开一半"
        );
        assert!(
            (clearance_px(0.002, 18.0, 320) - far / 2.0).abs() < 0.01,
            "按帧宽等比缩放"
        );
    }

    /// 从桶所在的那一侧绕:绕的路最短。桶不在了沿用上次的方向;两边一样远靠左。
    #[test]
    fn passes_on_the_bucket_side_of_the_ball() {
        assert_eq!(pass_side(0.0, Some(80.0), -1.0), 1.0, "桶在球右边 → 右侧过");
        assert_eq!(
            pass_side(0.0, Some(-80.0), 1.0),
            -1.0,
            "桶在球左边 → 左侧过"
        );
        assert_eq!(pass_side(10.0, Some(10.0), 1.0), -1.0, "一样远 → 靠左");
        assert_eq!(pass_side(10.0, None, 1.0), 1.0, "桶看不见 → 沿用上次");
        assert_eq!(pass_side(10.0, None, 0.0), -1.0, "没有上次 → 靠左");
    }

    /// 已确认桶、正在趋近的台架:电机缩放 100%、死区下限 1,记下的 PWM 就是逻辑轮速。
    fn approaching_rig() -> Rig {
        let mut rig = Rig {
            track: BucketTrack::default(),
            motor: Motor::mock_with_scale(100, 1),
            arm: Arm::mock(),
        };
        let now = Instant::now();
        rig.track.start();
        let frame = small_bucket_frame();
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step(&frame, now);
        }
        assert_eq!(rig.track.phase(), BucketPhase::Approaching);
        rig
    }

    /// 去桶的路上有球:对准球旁边那一点(间距换算成的像素),从桶所在的那一侧过,并降一档速度。
    #[test]
    fn approach_swerves_around_a_ball_in_the_way() {
        let mut rig = approaching_rig();
        let now = Instant::now();
        let frame = small_bucket_frame(); // 桶在正中(cx = 320),还在远处
        let ball = BallObstacle {
            area_ratio: 0.01,
            cx: 330,
        };
        rig.step_with(&frame, now, Some(ball));
        assert!(rig.track.avoid.active, "球挡在去桶的路上 → 绕行");
        assert_eq!(rig.track.avoid.side, -1.0, "桶在球的左边 → 从左侧过");

        // 对准点 = 画面中心 + 球的偏差 − 间距;速度档按“桶至少到了中距”选。
        let clearance = clearance_px(
            ball.area_ratio,
            config::get().bucket.avoid_clearance_cm,
            640,
        );
        let target = (320.0 + 10.0 - clearance).round() as i32;
        let (l, r) = approach_command_for_motor(0.35, target, 320, turn_polarity(), &rig.motor);
        assert_eq!(rig.motor.last_pwm, Some((l as i16, r as i16)));
        let (mid, _) = approach_command_for_motor(0.35, 320, 320, turn_polarity(), &rig.motor);
        let (fast, _) = approach_command_for_motor(0.10, 320, 320, turn_polarity(), &rig.motor);
        assert!(l < r, "从左侧过:左轮慢、右轮快,实得 {l}/{r}");
        assert_eq!(l + r, 2 * mid, "绕行时走中距档");
        assert!(
            mid < fast,
            "中距档应比远距档慢(缩放 100%、下限 1 时应完全不打折)"
        );
    }

    /// 球在去桶的路旁边(偏开得比间距还多):不挡道,照常对准桶。
    #[test]
    fn approach_ignores_a_ball_beside_the_path() {
        let mut rig = approaching_rig();
        let ball = BallObstacle {
            area_ratio: 0.01,
            cx: 480,
        };
        rig.step_with(&small_bucket_frame(), Instant::now(), Some(ball));
        let (l, r) = approach_command_for_motor(0.10, 320, 320, turn_polarity(), &rig.motor);
        assert_eq!(rig.motor.last_pwm, Some((l as i16, r as i16)));
        assert!(!rig.track.avoid.active);
    }

    /// 绕行把桶转出画面时照旧绕;球并到车头旁之后照原指令再直走一小段,然后才回头找桶。
    #[test]
    fn keeps_passing_while_the_bucket_is_out_of_view_then_straights_out() {
        let mut rig = approaching_rig();
        let hold = config::get().bucket.avoid_hold_ms;
        let now = Instant::now();
        let ball = BallObstacle {
            area_ratio: 0.01,
            cx: 330,
        };
        rig.step_with(&small_bucket_frame(), now, Some(ball));
        let around = rig.motor.last_pwm;
        assert!(around.is_some());
        assert!(rig.track.avoid.active);

        // 桶转出了画面:只要球还在前面(而且在变大,车确实在靠近它),照旧绕 —— 绕多久都算绕,
        // 不会被当成“球不见了”。
        let later = now + Duration::from_millis(10 * hold);
        let closer = BallObstacle {
            area_ratio: 0.02,
            cx: 330,
        };
        rig.step_with(&no_bucket_frame(), later, Some(closer));
        assert!(rig.track.avoid.active, "球还在前面 → 还在绕");
        let around = rig.motor.last_pwm;
        assert!(
            matches!(around, Some((l, r)) if l < r),
            "还在往左绕,实得 {around:?}"
        );

        // 球已经并到车头旁(面积比过了线):这一颗算让过去了,照原指令直走。
        let alongside = BallObstacle {
            area_ratio: OBSTACLE_PASSED_AREA + 0.02,
            cx: 330,
        };
        rig.step_with(&no_bucket_frame(), later, Some(alongside));
        assert_eq!(rig.motor.last_pwm, around, "车头刚到球旁,别急着转回去");
        rig.step_with(&no_bucket_frame(), later, None);
        assert_eq!(rig.motor.last_pwm, around, "球不见了也再直走一小段");
        assert!(rig.track.avoid.active);

        // 直走够了:回头对准桶(桶又回来了 → 直着走向它)。
        rig.step_with(
            &small_bucket_frame(),
            later + Duration::from_millis(hold),
            None,
        );
        assert!(!rig.track.avoid.active);
        let (l, r) = approach_command_for_motor(0.10, 320, 320, turn_polarity(), &rig.motor);
        assert_eq!(rig.motor.last_pwm, Some((l as i16, r as i16)));
    }

    /// 绕了一会儿球却一点没变大:车没在靠近它(多半是认错了,比如把爪里那颗当成了路上的球),
    /// 放弃这次绕行并冷却一段时间;球确实在变大就继续绕。
    /// 绕了一会儿球却一点没变大:车没在靠近它(多半是认错了,比如把爪里那颗当成了路上的球),
    /// 放弃这次绕行并冷却一段时间;球确实在变大就继续绕。
    #[test]
    fn gives_up_unless_the_ball_is_getting_closer() {
        let mut rig = approaching_rig();
        let cfg = config::get().bucket;
        let now = Instant::now();
        let frame = small_bucket_frame();
        let at = |area_ratio| BallObstacle {
            area_ratio,
            cx: 330,
        };
        let homing =
            |motor: &Motor| approach_command_for_motor(0.10, 320, 320, turn_polarity(), motor);
        rig.step_with(&frame, now, Some(at(0.01)));
        assert!(rig.track.avoid.active);

        // 一秒里球一点没变大(或只大了一点点):车没在靠近它 → 放弃。
        let t1 = now + Duration::from_millis(BALL_GROWTH_TIMEOUT_MS);
        rig.step_with(&frame, t1, Some(at(0.0102)));
        assert!(!rig.track.avoid.active, "一秒里只大了 1% → 不算在靠近,放弃");
        let (l, r) = homing(&rig.motor);
        assert_eq!(
            rig.motor.last_pwm,
            Some((l as i16, r as i16)),
            "放弃后照常对准桶"
        );

        // 冷却期内再看到球也不理 —— 中途离开过趋近阶段(丢了桶回去找、又找到)也不解除冷却;
        // 冷却期过了才重新绕。
        let t2 = t1 + Duration::from_millis(100);
        rig.step_with(&frame, t2, Some(at(0.02)));
        assert!(!rig.track.avoid.active, "冷却期内不理球");
        for _ in 0..BUCKET_LOST_FRAMES + 1 {
            rig.step_with(&no_bucket_frame(), t2, None);
        }
        assert_eq!(rig.track.phase(), BucketPhase::Find);
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step_with(&frame, t2, None);
        }
        assert_eq!(rig.track.phase(), BucketPhase::Approaching);
        rig.step_with(&frame, t2, Some(at(0.02)));
        assert!(!rig.track.avoid.active, "离开过趋近阶段,冷却照样算");
        let later = t1 + Duration::from_millis(cfg.avoid_max_ms);
        rig.step_with(&frame, later, Some(at(0.02)));
        assert!(rig.track.avoid.active, "冷却期过了重新绕");
        assert_eq!(rig.track.avoid.started, Some(later), "重新计时");

        // 球确实在变大:不会因为“不靠近”被放弃;但绕到单次上限还是放弃。
        rig.step_with(&frame, later + Duration::from_millis(2000), Some(at(0.03)));
        assert!(rig.track.avoid.active, "球在靠近 → 继续绕");
        rig.step_with(
            &frame,
            later + Duration::from_millis(cfg.avoid_max_ms),
            Some(at(0.05)),
        );
        assert!(!rig.track.avoid.active, "绕到单次上限 → 放弃");
    }

    /// 只有朝桶开的阶段车在往前走,才需要主循环跑网球识别。
    #[test]
    fn only_the_approach_watches_for_balls() {
        let mut rig = Rig::new();
        assert!(!rig.track.drives_toward_bucket());
        rig.track.start();
        assert!(!rig.track.drives_toward_bucket(), "原地找桶时不往前走");
        let frame = small_bucket_frame();
        let now = Instant::now();
        for _ in 0..BUCKET_CONFIRM_CNT {
            rig.step(&frame, now);
        }
        assert!(rig.track.drives_toward_bucket());
        rig.track.phase = BucketPhase::Braking { until: now };
        assert!(!rig.track.drives_toward_bucket(), "刹车放球时不往前走");
    }

    // ── 撞墙脱困 ─────────────────────────────────────────────────────────

    /// 缩放 100%、死区下限 1 的台架:记下的 PWM 就是逻辑轮速,倒车看得一清二楚。
    fn wall_rig() -> Rig {
        Rig {
            track: BucketTrack::default(),
            motor: Motor::mock_with_scale(100, 1),
            arm: Arm::mock(),
        }
    }

    /// 起步(这一轮找桶里还没动过)不算撞墙:那是静摩擦,交给助推,不倒车。
    #[test]
    fn wall_crash_needs_motion_first() {
        let mut rig = wall_rig();
        rig.track.start();
        let now = Instant::now();
        let stuck = no_bucket_frame();
        let crash = config::get().bucket.wall_crash_ms;
        for i in 0..(crash / 60 + 20) {
            rig.step(&stuck, now + Duration::from_millis(i * 60));
            assert!(
                !matches!(rig.track.phase(), BucketPhase::WallEscape { .. }),
                "起步还没动过,不判撞墙"
            );
        }
        assert!(matches!(rig.track.phase(), BucketPhase::Find));
        assert!(!rig.track.wall.ever_moved, "全程静止,车确实没动过");
    }

    /// 动过之后再长时间静止(面前又没有桶):判撞墙,立即稍微倒车,退开后回头旋转找桶。
    #[test]
    fn wall_crash_backs_off_then_searches_again() {
        let mut rig = wall_rig();
        rig.track.start();
        let now = Instant::now();
        let len = no_bucket_frame().len();
        // 先动起来:画面大变 → 起步完成。
        let dark: Vec<u8> = vec![60; len];
        let bright: Vec<u8> = vec![180; len];
        rig.step(&dark, now);
        rig.step(&bright, now + Duration::from_millis(60));
        assert!(rig.track.wall.ever_moved);

        // 持续静止:超过 wall_crash_ms → 撞墙 → WallEscape。
        let crash = config::get().bucket.wall_crash_ms;
        let mut t = now + Duration::from_millis(120);
        let mut t_escape = None;
        for _ in 0..(crash / 60 + 40) {
            rig.step(&no_bucket_frame(), t);
            if matches!(rig.track.phase(), BucketPhase::WallEscape { .. }) {
                t_escape = Some(t);
                break;
            }
            t += Duration::from_millis(60);
        }
        let t_escape = t_escape.expect("动过之后再长时间静止应判撞墙");
        assert!(
            t_escape - now >= Duration::from_millis(crash),
            "静止不够久不该判撞墙"
        );
        let (l, r) = rig.motor.last_pwm.expect("撞墙后应下发倒车");
        assert!(l < 0 && l == r, "应直线倒车,实得 L={l} R={r}");

        // 倒满 wall_backoff_ms → 回到找桶旋转。
        let back = config::get().bucket.wall_backoff_ms;
        rig.step(&no_bucket_frame(), t_escape + Duration::from_millis(back));
        assert!(
            matches!(rig.track.phase(), BucketPhase::Find),
            "退开后回头找桶"
        );
        assert!(
            rig.track.wall.ever_moved,
            "倒车证明车能动,起步记忆保留:再被挡住不必重新等起步"
        );
        // 新一轮找桶(下一颗球)从零开始,起步保护恢复。
        rig.track.start();
        assert!(!rig.track.wall.ever_moved);
    }

    /// 桶在面前时停车是正常的(确认驻留、制动区):静止再久也不判撞墙。
    #[test]
    fn no_wall_crash_while_the_bucket_is_in_front() {
        let mut rig = wall_rig();
        rig.track.start();
        let now = Instant::now();
        let frame = small_bucket_frame();
        let mut t = now;
        for _ in 0..70 {
            rig.step(&frame, t);
            assert!(
                !matches!(rig.track.phase(), BucketPhase::WallEscape { .. }),
                "桶在面前,停车不算撞墙"
            );
            t += Duration::from_millis(60);
        }
        assert!(
            matches!(rig.track.phase(), BucketPhase::Approaching),
            "3 帧确认后应进入趋近"
        );
    }

    /// 拿不到画面(帧损坏)时静止计时清零:别拿旧数据判撞墙。
    #[test]
    fn wall_crash_clock_resets_when_frames_are_unreadable() {
        let now = Instant::now();
        let gray = no_bucket_frame();
        let mut wall = WallCrash::default();
        wall.step(Some((&gray, 640, 480)), now);
        assert!(
            wall.step(Some((&gray, 640, 480)), now + Duration::from_millis(60))
                .is_some(),
            "画面没变 → 在计静止"
        );
        // 拿不到帧:证据不足,计时清零。
        assert_eq!(wall.step(None, now + Duration::from_millis(120)), None);
        assert_eq!(
            wall.step(Some((&gray, 640, 480)), now + Duration::from_millis(180)),
            Some(Duration::from_millis(0)),
            "静止应从缺帧之后重新计"
        );
        // 帧太短读不出画面,同样清零。
        let broken = vec![0u8; 10];
        assert_eq!(
            wall.step(Some((&broken, 640, 480)), now + Duration::from_millis(240)),
            None
        );
        assert_eq!(
            wall.step(Some((&gray, 640, 480)), now + Duration::from_millis(300)),
            Some(Duration::from_millis(0)),
            "静止应从坏帧之后重新计"
        );
    }
}
