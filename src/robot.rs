use crate::arm::{Arm, CLAW_SERVO_ID, GrabVerdict, grab_wait_ms};
use crate::bucket::{
    self, BREAKAWAY_TARGET_PWM, BucketOutcome, ColumnProfile, LumaSnapshot, MotionStallKick,
    STALL_COOLDOWN_MS, STALL_KICK_MS, STALL_LUMA_DIFF_THRESH,
};
use crate::camera::{CameraFrame, UsbCamera};
use crate::config;
use crate::detector::Detection;
use crate::image_bridge;
use crate::motor::Motor;
use crate::tpu::{InferTiming, InferenceConfig, ModelInputFormat, YoloModel};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Debug)]
pub struct RobotConfig {
    pub inference: InferenceConfig,
}

impl Default for RobotConfig {
    fn default() -> Self {
        Self {
            inference: InferenceConfig::default(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum RobotStatus {
    ChaseTennis,
    GrabTennis,
}

/// 抓取序列的各阶段。每段只在进入时发一次底盘/机械臂指令,之后按时间戳推进,
/// 主循环在整段抓取期间照常取帧、推理、打日志(不像脉冲版那样整段 sleep 掉)。
#[derive(Clone, Copy, Debug)]
enum GrabPhase {
    Idle,
    /// ChaseTennis 结束触发抓取后、正式执行后退/盲转下爪前的调试阶段:
    /// 底盘保持刹停,夹爪开合 `pre_grab_claw_cycles` 次,最后停在张开待抓位。
    PreGrabClaw {
        remaining: u8,
        until: Instant,
        closing: bool,
    },
    /// 太近(停稳后量到的面积比高于下爪带):直线后退一小段再量。脉冲按墙钟定时
    /// 一次跑完(见 `adjust_pulse`),结束立即刹车。球贴脸(框被画面底边切掉一大截)时
    /// 也是从这里用整段 `grab_backoff_ms` 退开。
    Backoff,
    /// 太远(面积比低于下爪带):直线前进一小段再量。
    Creep,
    /// 精调脉冲后的静止观测窗:车已停住,等 EMA 吃进几帧新读数再复判距离。
    /// 这一段不动,所以帧节奏不会变成位移。
    BackoffSettle {
        until: Instant,
        max_until: Instant,
    },
    /// 抓取前盲转微调(补偿爪子相对相机的偏心,方向由 grab_turn_direction 决定)。
    /// 整段在一次调用里按墙钟跑完,见 `blind_turn_sequence`。
    Turn,
    /// 爪子闭合,等伺服到位。
    Closing {
        until: Instant,
    },
    /// 松开,等伺服到位。
    Releasing {
        until: Instant,
    },
    /// 爪子归位,到位后回到追球。
    Homing {
        until: Instant,
    },
}

/// 转向阶段。直道是连续的(不给差速),修正是离散的(脉冲 + 静置)—— 见 servo_step 的注释。
#[derive(Clone, Copy, Debug)]
enum SteerPhase {
    /// 偏差在车道内:两轮同速走直线。
    Straight,
    /// 跑偏了,正在发修正脉冲;dir = +1 右转 / -1 左转。
    Correcting { until: Instant, dir: i32 },
    /// 脉冲后静置:只走直线,等转动惯性停稳再评估。
    Settling { until: Instant },
}

/// `SearchLap::step` 对搜索一帧的结论。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LapOutcome {
    /// 还在第一圈里。
    None,
    /// 画面转回了之前看过的朝向:转完了一圈。
    ViewReturned,
    /// 兜底时长到了也没认出一圈(画面没特征、车没转,或拿不到像素),按一圈算。
    TimedOut,
}

/// 丢球搜索的圈数状态:连续旋转不停顿,转完一圈还没找到就放慢下一圈。
#[derive(Clone, Copy, Debug)]
struct SearchLap {
    /// 本次搜索的起手时刻(兜底计时的起点)。
    started: Option<Instant>,
    /// 这一圈里每帧的横向亮度轮廓及其距起手的时间,按时间有序,用来认出“转回了之前看过的
    /// 朝向”。数组而不是 Vec:`RobotState` 必须保持 `Copy`。
    seen: [(Duration, ColumnProfile); LAP_HISTORY],
    /// `seen` 里记了几帧。
    seen_len: usize,
    /// 上一帧的画面亮度快照:这一帧与它几乎没变 = 车没在转,不能认圈。
    prev_luma: Option<LumaSnapshot>,
    /// 是否已经转完过一圈(之后都用慢速)。
    slow: bool,
    /// 慢速圈(绕内侧轮转)转不动、已经放弃:之后慢速圈照旧两轮对转。
    pivot_failed: bool,
    /// 第一圈(两轮对转)里脱困助推触发过几次。
    first_lap_kicks: u8,
    /// 上一帧是否处在脱困助推窗口内(用来数助推的次数)。
    in_kick: bool,
}

impl Default for SearchLap {
    fn default() -> Self {
        Self {
            started: None,
            seen: [(Duration::ZERO, ColumnProfile::default()); LAP_HISTORY],
            seen_len: 0,
            prev_luma: None,
            slow: false,
            pivot_failed: false,
            first_lap_kicks: 0,
            in_kick: false,
        }
    }
}

impl SearchLap {
    /// 推进搜索的一帧,返回这一帧有没有判定转完第一圈。
    ///
    /// 车原地转时画面横向平移:当前画面若与至少 `min_lap`(配置 `search_lap_min_ms`)之前的
    /// 某一帧平移对得上(见 [`SearchLap::revisited`]),就是转完了一圈。比的是这一圈里记下的每一帧,而不只是
    /// 起手那一帧 —— 常速旋转一帧横移几十像素,转回来时不一定正好有一帧落在起手的朝向上。
    /// 画面始终对不上(白墙、空地)或拿不到像素时,超过 `max_lap` 也按一圈算,免得一直常速转。
    fn step(
        &mut self,
        frame: Option<(&[u8], i32, i32)>,
        now: Instant,
        min_lap: Duration,
        max_lap: Duration,
    ) -> LapOutcome {
        let started = *self.started.get_or_insert(now);
        if self.slow {
            return LapOutcome::None;
        }
        let elapsed = now.saturating_duration_since(started);
        let mut outcome = LapOutcome::None;
        if let Some((pixels, w, h)) = frame {
            let luma = LumaSnapshot::capture(pixels, w, h);
            let moving = match (self.prev_luma, luma) {
                (Some(prev), Some(cur)) => prev.mean_abs_diff(&cur) >= STALL_LUMA_DIFF_THRESH,
                _ => false,
            };
            self.prev_luma = luma;
            if let Some(profile) = ColumnProfile::capture(pixels, w, h) {
                if moving && self.revisited(&profile, elapsed, min_lap) {
                    outcome = LapOutcome::ViewReturned;
                }
                // 记满(帧率高于约 21fps)就挤掉最旧的一帧;这时离兜底时长也快到了。
                if self.seen_len == LAP_HISTORY {
                    self.seen.copy_within(1..LAP_HISTORY, 0);
                    self.seen_len -= 1;
                }
                self.seen[self.seen_len] = (elapsed, profile);
                self.seen_len += 1;
            }
        }
        if outcome == LapOutcome::None && elapsed >= max_lap {
            outcome = LapOutcome::TimedOut;
        }
        if outcome != LapOutcome::None {
            self.slow = true;
            self.seen_len = 0;
        }
        outcome
    }

    /// 当前画面(`cur`,距起手 `elapsed`)是否与“至少 `min_lap` 之前”连续两帧的画面对得上。转速不变时,转回同一朝向的前后两帧会依次对上之前的前后两帧;碰巧相似的
    /// 孤立画面过不了这一关。
    fn revisited(&self, cur: &ColumnProfile, elapsed: Duration, min_lap: Duration) -> bool {
        if cur.spread() < LAP_MIN_SPREAD {
            return false;
        }
        let Some((_, prev)) = self.seen.get(self.seen_len.wrapping_sub(1)) else {
            return false;
        };
        if prev.spread() < LAP_MIN_SPREAD {
            return false;
        }
        self.seen[..self.seen_len]
            .windows(2)
            // 按时间有序:较旧的那帧不够 `min_lap` 老,后面的更不够。
            .take_while(|pair| elapsed.saturating_sub(pair[0].0) >= min_lap)
            .any(|pair| {
                cur.alignment(&pair[1].1) >= LAP_MATCH_CORR
                    && prev.alignment(&pair[0].1) >= LAP_MATCH_CORR
            })
    }

    /// 确凿看到球之后再次丢球:从常速的第一圈重新扫起。`pivot_failed` 留着 —— 绕内侧轮转
    /// 要是转不动,下次也不必再试。
    fn restart(&mut self) {
        self.started = None;
        self.seen_len = 0;
        self.prev_luma = None;
        self.slow = false;
        self.first_lap_kicks = 0;
        self.in_kick = false;
    }

    /// 慢速圈是否绕内侧轮转(内侧轮停住、只驱动外侧轮)。第一圈、以及绕轮转放弃之后,
    /// 都是两轮对转的原地转。
    fn pivots(&self) -> bool {
        self.slow && !self.pivot_failed
    }

    /// 搜索的一帧处于脱困助推窗口内(`kicking`)。只在助推开始的那一帧计数;返回 `true`
    /// 表示这一次助推说明绕内侧轮转转不动、慢速圈就此改回两轮对转(只在那一刻返回一次)。
    fn note_kick(&mut self, kicking: bool) -> bool {
        let began = kicking && !self.in_kick;
        self.in_kick = kicking;
        if !began {
            return false;
        }
        if !self.slow {
            self.first_lap_kicks = self.first_lap_kicks.saturating_add(1);
            return false;
        }
        // 两轮对转的第一圈里也助推过:多半是画面没特征或地面涩,不怪绕轮转。
        if self.first_lap_kicks > 0 || self.pivot_failed {
            return false;
        }
        self.pivot_failed = true;
        true
    }
}

/// “够近且居中”的抓取门控:EMA 压单帧框抖动,滞回防阈值线来回穿越,
/// 驻留用时间而不是帧数,消除帧率依赖(同一配置应同一距离触发)。
#[derive(Clone, Copy, Debug, Default)]
struct GrabGate {
    /// 滤波后的面积比;`0.0` 表示尚未播下种子,第一次观测直接取当帧值。
    ema: f32,
    /// 滞回状态:`ema ≥ grab_area` 进,`< grab_area − band` 出。
    engaged: bool,
    /// 由近距贴底裁切直接触发的 engage(相机俯角下球底先出画于 grab_area 之前),
    /// 滞回退出下沿放宽至 `grab_area * CLIPPED_ENGAGE_RATIO`,防止在贴底抓球区被误翻回 false。
    clipped_engaged: bool,
    /// 连续满足 `engaged && centered` 的起始时刻;条件断了就清。
    since: Option<Instant>,
    /// 连续处于 `engaged && !centered` 的起始时刻;超过 `GRAB_ALIGN_TIMEOUT_MS`
    /// 仍无法原地居中时主动解除 `engaged`,避免原地静摩擦卡死。
    unaligned_since: Option<Instant>,
}

impl GrabGate {
    /// 把一帧原始面积推进滤波。抓取状态机期间也调用:只观测、不改转向。
    fn observe(&mut self, raw_area: f32, cfg: &config::Config) {
        let alpha = cfg.grab.area_filter_alpha.clamp(0.01, 1.0);
        self.ema = if self.ema > 0.0 {
            alpha.mul_add(raw_area, (1.0 - alpha) * self.ema)
        } else {
            raw_area
        };
    }

    /// 球在接近抓球区时已贴出画面底边:直接进入 engaged,交给驻留确认与下爪流程,
    /// 避免"贴底必后退 → 退回低于 grab_area 必 Abort → 再靠近再贴底"的数学死循环。
    fn force_engage_clipped(&mut self) {
        self.engaged = true;
        self.clipped_engaged = true;
    }

    /// 基于已观测的 ema 做滞回 + 驻留判定,`true` 表示驻留到点可交接抓取。
    fn step(&mut self, centered: bool, cfg: &config::Config, now: Instant) -> bool {
        let exit_area = if self.clipped_engaged {
            cfg.grab.grab_area * CLIPPED_ENGAGE_RATIO
        } else {
            let band = cfg.grab.grab_area * cfg.grab.grab_hysteresis_frac.clamp(0.0, 0.9);
            cfg.grab.grab_area - band
        };
        if self.engaged {
            if self.ema < exit_area {
                self.engaged = false;
                self.clipped_engaged = false;
            }
        } else if self.ema >= cfg.grab.grab_area {
            self.engaged = true;
        }

        if self.engaged && centered {
            self.unaligned_since = None;
            let since = *self.since.get_or_insert(now);
            return now.duration_since(since) >= Duration::from_millis(cfg.grab.grab_confirm_ms);
        }
        self.since = None;
        if self.engaged {
            let unaligned_since = *self.unaligned_since.get_or_insert(now);
            if now.duration_since(unaligned_since) >= Duration::from_millis(GRAB_ALIGN_TIMEOUT_MS) {
                eprintln!(
                    "[grab] engaged but unaligned for {}ms (ema={:.3}) -> disengage to re-approach",
                    GRAB_ALIGN_TIMEOUT_MS, self.ema
                );
                self.engaged = false;
                self.clipped_engaged = false;
                self.unaligned_since = None;
            }
        } else {
            self.unaligned_since = None;
        }
        false
    }

    /// 已连续处于 `engaged && !centered` 的时长;居中或未 engage 时返回 `None`。
    fn unaligned_elapsed(&self, now: Instant) -> Option<Duration> {
        if self.engaged {
            self.unaligned_since.map(|t| now.saturating_duration_since(t))
        } else {
            None
        }
    }

    /// 短暂漏检宽限期内暂停驻留计时,但保留已观测的 `ema` 与 `engaged`,
    /// 防止近距离单帧偶发漏检把车踢回 `engaged=false` 重新前冲撞球。
    fn pause_dwell(&mut self) {
        self.since = None;
        self.unaligned_since = None;
    }

    /// 交接/取消/丢球后整体复位:下一颗球的接近要重新计时、重新滤波。
    fn reset(&mut self) {
        *self = Self::default();
    }
}

#[derive(Clone, Copy, Debug)]
struct RobotState {
    status: RobotStatus,
    area_ratio: f32,
    ball_cx: i32,
    // “够近且居中”门控(EMA+滞回+时间窗),取代旧的连续帧硬计数。
    gate: GrabGate,
    // 本次抓取已执行的 Backoff 重试次数,`start_grab` 清零。
    backoff_retries: u32,
    // 本次 BackoffSettle 刹停后丢弃的初始惯性滞后帧数。
    backoff_discarded: u8,
    backoff_observed: u8,
    // 下爪前精调(`Backoff`/`Creep`):下一段脉冲的时长、上一段脉冲前的面积比、
    // 实测的“每毫秒走多远”(距离 ∝ 1/√面积;0 = 还没测到)。
    adjust_ms: u64,
    adjust_area_before: f32,
    adjust_gain: f32,
    // 最近一帧球框底边是否已贴出画面(球出镜头)。裁切区里面积读数不可信,
    // Backoff 复判把它当独立的"仍然太近"信号用。
    ball_clipped: bool,
    // 连续漏检帧数;在宽限期内先保持不动等球重现,超过阈值才判定真丢并搜索。
    miss_count: i32,
    // 转向阶段:直线 / 修正脉冲 / 静置。
    steer_phase: SteerPhase,
    // 抓取状态机当前阶段。
    grab_phase: GrabPhase,
    // 居中直行时的静摩擦卡滞检测:基准面积、累计停滞帧数、助推/冷却截止时刻。
    stall_anchor_ema: f32,
    stall_frames: u16,
    stall_kick_until: Option<Instant>,
    stall_cooldown_until: Option<Instant>,
    // 本帧 EMA 面积增长率与调整角度前“过近慢退”累计帧数。
    ema_rate: f32,
    too_close_frames: u16,
    // 丢球原地盲搜时的画面静止卡滞脱困监测。
    search_stall: MotionStallKick,
    // 追球/转向修正/调角前慢退时的画面静止卡滞脱困监测。
    chase_stall: MotionStallKick,
    // 「抓起来 → 追蓝桶 → 放进桶」流程的状态机。
    bucket: bucket::BucketTrack,
    // 丢球搜索的圈数状态:转完一圈还没找到就放慢下一圈。
    search_lap: SearchLap,
    // 距上一次出现低置信度候选过了几帧(0 = 上一帧就有),用来要求"连续看到"。
    weak_age: u8,
}

impl Default for RobotState {
    fn default() -> Self {
        Self {
            status: RobotStatus::ChaseTennis,
            area_ratio: 0.0,
            ball_cx: 0,
            gate: GrabGate::default(),
            backoff_retries: 0,
            backoff_discarded: 0,
            backoff_observed: 0,
            adjust_ms: 0,
            adjust_area_before: 0.0,
            adjust_gain: 0.0,
            ball_clipped: false,
            miss_count: 0,
            steer_phase: SteerPhase::Straight,
            grab_phase: GrabPhase::Idle,
            stall_anchor_ema: 0.0,
            stall_frames: 0,
            stall_kick_until: None,
            stall_cooldown_until: None,
            ema_rate: 0.0,
            too_close_frames: 0,
            search_stall: MotionStallKick::default(),
            chase_stall: MotionStallKick::default(),
            bucket: bucket::BucketTrack::default(),
            search_lap: SearchLap::default(),
            weak_age: NO_RECENT_CANDIDATE,
        }
    }
}

// 参考帧宽度。像素类阈值(如中心死区)以此为基准按分辨率缩放,保证不同分辨率下行为一致。
pub(crate) const REFERENCE_FRAME_WIDTH: f32 = 640.0;
// 基础中心死区(像素,基于 640 宽)。球中心偏离画面中心在此范围内即视为“已居中”,不再转向,避免对着中心反复微调。
pub(crate) const CENTER_MARGIN: i32 = 50;
// 中心死区随接近放大的系数。有效死区 = CENTER_MARGIN × (1 + 此值 × area_ratio);
// 抓球前不再追求亚像素级居中(抓取自带左转补偿),近处放宽容差直接消除小幅 hunting。
pub(crate) const MARGIN_PROXIMITY_GAIN: f32 = 2.0;

// ── 直线锁定(lane keeping) ───────────────────────────────────────────────
// 三轮车(前二主动轮 + 后一从动轮),相机落在主动轮连线上 ⇒ 两轮同速下发就是严格直线
// (同样的 PWM 给到两侧,ESP32 各自的转速 PID 会把它保持住)。
//
// 转向只在**跑偏**时发生:偏差超过 BREAK 起一个修正脉冲,脉冲结束(或刹车/过头)后静置
// 一段时间,再回到直线段重新评估。直道阶段一个差速都不给,所以不会"扭着过去"。
// 三个抗摆头的机制缺一不可:
//   1. 车道滞环(只在真跑偏时动作,不给检测抖动任何反应);
//   2. 脉冲 + 静置(离散校正,不在运动中去测量);
//   3. 预测刹车(用上一帧的行程量提前收油)。
pub(crate) const LANE_BREAK_PX: i32 = 80;

// ── 修正脉冲(跑偏后的离散校正) ──────────────────────────────────────────
// **幅值恒定、时长正比于偏差** —— 对"最小动作就是一大格"的底盘来说,这是唯一能做出
// 细修正的办法:用时间平均,而不是用更小的幅值(后者会被死区映射吃掉/转不动)。
// 时长沿用原 TURN_PULSE_* 那套(clamp 后 55~250ms),它们本来就是调出来的。
//
// 幅值分两档 —— 两种修正的手感不是一回事,实测结论也不同:
//   - 原地转(近处,bias = 0):22 = 原代码 TURN_SPEED,实测能转,别再动;
//   - 差速段(远处,bias > 0):同一个 22 会甩出一个又大又快的弧(外轮 forward+22),
//     到头来"幅度过大",所以单独给小一档。调它**不会**影响原地转。
//
// 这两个是**角速度**(转多少),不是行进速度(跑多快)。想提速别加它们 ——
// 加了只会甩得更猛、过头更多,而车并不会更快到球跟前。
//
// ── 帧率补偿(22 → 20) ─────────────────────────────────────────────────
// 上面那套是按 25fps 标定的,实测主循环只有 18fps。帧间隔 40ms → 55.6ms,脉冲结束
// 之后到下一帧决策之间的"滑行"多转 39%,这正是过头的来源,所以原地转速要按比例下调。
//
// 两条算法给的是同一个数:
//   1. 帧率等比:  22 × 18/25 = 15.84
//   2. 总转角不变: R' = R × (T+40)/(T+55.6),T∈[55,250] → 18.9 ~ 20.9
// 两者下沿都跌破实测静摩擦下限 20(见上面 CHASE_SPEED 那段的下限约束),
// 所以托底取 20 —— 更低的转速会"看着在下令、车不动"。
pub(crate) const TURN_PULSE_SPEED: i32 = 20;
pub(crate) const TURN_PULSE_SPEED_DIFF: i32 = 10;
pub(crate) const TURN_PULSE_GAIN_MS: f32 = 250.0;
pub(crate) const TURN_PULSE_MIN_MS: u64 = 55;
pub(crate) const TURN_PULSE_MAX_MS: u64 = 250;
// 脉冲后的静置:这段时间只走直线、不评估不修正,等转动惯性停稳再采下一帧。
//
// 这不是"低帧率时代遗留的 sleep",**而是相位裕度**:20fps + 约一帧延迟下,如果边转边测,
// 读到的偏差永远是"上一帧的旧值 + 这一帧还在转"的叠加,于是必然过头、左右摆。
// 摆头是在把这段静置删掉、改成"每帧连续修"之后才出现的 —— 别再把这条去掉。
pub(crate) const CORRECT_SETTLE_MS: u64 = 100;
// 预测刹车的收油点:剩余偏差 ≥ 此值 × “一帧行程”时继续转,≤ 1 个行程时提前结束脉冲。
// 2.0 = 多留一个行程的余量,抵掉轮子减速本身也要时间这件事。
pub(crate) const BRAKE_TRAVEL_MARGIN: f32 = 2.0;
// 接近阻尼下限。原地旋转时越近的球在画面里划过越快;
// 脉冲时长 × clamp(1 - area_ratio, 此值, 1),球越大(越近)脉冲压得越短,避免近处过冲。
pub(crate) const PROXIMITY_DAMP_MIN: f32 = 0.35;

// 原地转的距离阈值。area_ratio ≥ 此值时,修正脉冲把前进分量丢掉,两轮等幅反向
// (±TURN_PULSE_SPEED)—— 只转不走,免得近距离"边转边顶",用前进量把偏差推成位移。
// 两轮的差仍是 2×TURN_PULSE_SPEED,所以角速度不变,少的只是前冲。
// 直线/静置段不走这里(照常按 approach_speed 前进),所以接近不会因此停住。
pub(crate) const TURN_INPLACE_AREA: f32 = 0.20;

// ── 接近速度分级(面积比越大越近,越慢) ──────────────────────────────────
// 静止球场景下最直接的提速手段:远处快跑,近了减速,免得冲到跟前才发现要抓。
// 下限约束:20 是实测能推得动整车的最低档,低于它会"看着在下令、车不动"
// (映射后 PWM 太小,过不了静摩擦)。所以 NEAR 只能往上加,不能往下减。
// 上限约束:25cm 小车从 50cm 外冲过来刹不住,分级的意义就是提前把速度收下来 ——
// 越靠下的一档越要保守,冲过头是直接顶飞球。
//
// 映射后的实际 PWM(speed → map_deadzone(min_speed=15) → ×speed_scale 85%):
//   40 → 40% / 32 → 34% / 26 → 30%      (满量程 85%)
// 改之前是 26/22/20 → 30%/28%/26%,三档全挤在满量程三分之一附近 —— 这就是车慢的根源,
// 提速的空间一直在,只是当初按"能推到球就行"调的。
pub(crate) const CHASE_FAR_AREA: f32 = 0.15;
pub(crate) const CHASE_MID_AREA: f32 = 0.30;
pub(crate) const CHASE_SPEED_FAR: i32 = 40;
pub(crate) const CHASE_SPEED_MID: i32 = 32;
pub(crate) const CHASE_SPEED_NEAR: i32 = 26;

// ── 抓取状态机各段时长(按帧推进,不再阻塞主循环) ────────────────────────
// 太近时后退的时长。
pub(crate) const GRAB_BACKOFF_MS: u64 = 200;
// 抓取前每次盲转微调的时长。
pub(crate) const GRAB_TURN_MS: u64 = 250;
// 两次盲转微调之间的停稳间隔,以及爪子各动作后的等待。
pub(crate) const GRAB_TURN_GAP_MS: u64 = 100;
pub(crate) const GRAB_CLOSE_MS: u64 = 200;
pub(crate) const GRAB_RELEASE_MS: u64 = 100;
pub(crate) const GRAB_HOME_MS: u64 = 100;

// 球框面积占画面比 ≥ 此值 → 认为“够近可抓”,是触发抓取的主要距离阈值。
pub(crate) const GRAB_AREA: f32 = 0.40;
// 面积比 ≥ 此值 → “太近了”,先后退一点再抓,避免撞飞球。必须 > GRAB_AREA。
pub(crate) const GRAB_AREA_MAX: f32 = 0.55;

// 抓取前小幅盲转微调的次数(补偿爪子相对相机的安装偏心,把球挪到爪子正前方)。
pub(crate) const GRAB_TURN_COUNT: i32 = 3;
// 确认驻留窗(时间):"够近且居中"须连续保持这么久才真正执行抓取。用时间不用
// 帧数:帧数窗在 11fps 与 18fps 下驻留差近一倍,抓取距离会跟着相机卡跑。
pub(crate) const GRAB_CONFIRM_MS: u64 = 300;
// 面积比 EMA 系数:越大越贴当帧,越小越平滑(滞后 ≈ 1/α 帧)。单帧框宽/高
// 被量化和回归噪声抖动 ±几 px,直接比阈值会让确认计时反复复位。
pub(crate) const AREA_FILTER_ALPHA: f32 = 0.4;
// 触发线的滞回带宽,按 GRAB_AREA 的比例计:ema ≥ 阈值进 engage,< 阈值×(1−此值)
// 才退出。带内抖动不清计时,防阈值线来回穿越造成的抖档。
pub(crate) const GRAB_HYSTERESIS_FRAC: f32 = 0.1;
// 抓取起手"太近→再退"的重试上限;封顶后仍判太近(或在裁切区)就放弃本次抓取
// 回追球重新逼近,不再硬着头皮盲转。
pub(crate) const GRAB_BACKOFF_RETRY_MAX: u32 = 2;
// 球底"出镜头"判定的贴边余量(px):bbox 底边距画面底边不足此值即视为已被裁。
// 进入裁切区后面积比不再满足 1/z²、读数失真,唯一安全动作是后退脱离。
pub(crate) const BOTTOM_CLIP_PX: f32 = 4.0;
// 球框长宽差判裁切的阈值(px):球是刚体球,正常成像 w≈h(实测全框时差 ≤8px);
// 底部被画面边缘削掉后框高变矮,w−h 拉开(实测 8.4cm 贴脸裁切时 395×339,差 56px)。
// 比贴边信号更早也更稳,两条信号取并。
pub(crate) const BOTTOM_CLIP_ASPECT_PX: f32 = 20.0;
// 长宽差裁切判据的纵向门限:仅当球框底边落在画面底部区域时才检查 w−h,
// 防止中远距离因视角/检测框略扁误触发贴脸后退。
const BOTTOM_CLIP_MIN_Y_FRAC: f32 = 0.75;
// 已进入抓取距离(engaged)但未居中时的对准升级与超时参数:
// 前 600ms 用短促 65ms 脉冲微调,避免近距甩过头左右摇摆;超过 600ms 仍未居中才温和升档到
// 28% 实效 PWM + 110ms 脉冲克服静摩擦;超过 2000ms 仍未居中且偏差在放宽边界内则直接下爪。
const GRAB_ALIGN_ESCALATE_MS: u64 = 600;
const GRAB_ALIGN_TIMEOUT_MS: u64 = 2000;
const ENGAGED_ALIGN_MIN_PULSE_MS: u64 = 65;
const ENGAGED_ALIGN_BOOST_PULSE_MS: u64 = 110;
const ALIGN_BOOST_PWM: i16 = 28;
const GRAB_ALIGN_RELAXED_MARGIN_PX: i32 = 90;
// 调整角度前过近慢退的速度上限与升档帧数:默认先以 ≤24 慢速直线倒车,连续 6 帧仍未脱离再升至 backward_speed。
const PRE_ALIGN_BACKOFF_SPEED: i32 = 24;
const TOO_CLOSE_BOOST_FRAMES: u16 = 6;
// 追球逼近预测点刹:近球区(≥ grab_area * 0.70)且当前帧 EMA 涨势过快、预计 3 帧内冲过 grab_area 时提前点刹减速。
const APPROACH_BRAKE_MIN_FRAC: f32 = 0.70;
const APPROACH_BRAKE_EMA_RATE: f32 = 0.020;
// 后退脉冲后静止观测窗的最长兜底时长(ms):正常等满 BACKOFF_SETTLE_MS 即复判,
// 若因刹车瞬间模糊一帧未看到球则多等到此上限,避免拿 ema=0 误判球丢。
const BACKOFF_SETTLE_MAX_MS: u64 = 600;
// ── 下爪前精调:停稳后把距离收到 grab_area 附近 ──────────────────────────
// grab_area 是车还在走时的刹车线,刹住时车已经滑进了好几厘米;下爪那一刻球离车多远,只由
// 停稳之后量到的面积比说了算。落在 grab_area × (1 ± 容差) 之内才下爪:偏大(太近,爪子会
// 落到球心前方、只夹住球的前半截)就短退,偏小(太远)就短进,退/进完停稳再量。
/// 下爪带的容差(相对 grab_area 的比例)。10% ≈ 距离上 ±5%。
pub(crate) const GRAB_AREA_TOL: f32 = 0.10;
/// 精调第一段脉冲的时长(ms)。之后按上一段实测“每毫秒走多远”和还差的路程来定,
/// 夹在 [`GRAB_ADJUST_MIN_MS`] 与 [`GRAB_ADJUST_MAX_MS`] 之间;上一段没动就加倍。
pub(crate) const GRAB_ADJUST_MS: u64 = 120;
const GRAB_ADJUST_MIN_MS: u64 = 40;
const GRAB_ADJUST_MAX_MS: u64 = 600;
// 相机俯角偏低时,球在到达 grab_area 之前底边就可能先贴出画面(实测 0.31 即触底而 grab_area=0.39):
// 贴底且面积已达 grab_area * 此比例时直接进抓取门控,不再踢进 Backoff 陷入前后死循环。
const CLIPPED_ENGAGE_RATIO: f32 = 0.70;
// Backoff 刹停后先丢弃的惯性/缓冲滞后帧数,防止刚刹停瞬间读到后退前旧帧导致多退。
const BACKOFF_DISCARD_FRAMES: u8 = 2;
// 居中直行时的静摩擦卡滞检测与温和助推参数(不限制近距下限,远中近全程兜底)。
pub(crate) const CRAWL_SPEED: i32 = 35;
const STALL_EMA_PROGRESS: f32 = 0.010;
const STALL_FRAMES_TRIGGER: u16 = 10;
// ChaseTennis 结束触发抓取前的调试爪子开合次数(0 = 关闭)与每次动作等待时长(ms)。
pub(crate) const PRE_GRAB_CLAW_CYCLES: i32 = 0;
pub(crate) const PRE_GRAB_CLAW_HOLD_MS: u64 = 1000;
// 盲转脉冲期间重发目标速度的间隔(ms)。ESP32 锁存目标速度,重发是失效保护;
// 但脉冲的结束点必须由墙钟决定,不能靠"下一帧再发停止指令"。
const BLIND_TURN_RESEND_MS: u64 = 50;
// 丢失宽限帧数。看到过球后若漏检,先原地保持不动等它重现,连续漏检超过此值才判定真丢并开始搜索,
// 避免转向时的偶发漏检(运动模糊/擦边)立刻触发盲搜把球搞丢。
pub(crate) const LOST_GRACE_FRAMES: i32 = 8;

// ── 搜索转完一圈后放慢 ────────────────────────────────────────────────────
// 搜索是连续旋转、不停顿。约 2m 的球在画面里只有十几个像素,常速旋转下带运动模糊识别不到,
// 所以转完一圈还没找到就放慢转速再扫。放慢的办法不是压低 PWM:搜索的 27% 只比本车静摩擦下限
// 26% 高一点,再低就走走停停;而是改成绕内侧轮转 —— 内侧轮停住、外侧轮照原速(见
// `search_wheels`),转速约减半,而外侧轮的负载与两轮对转时相同。
/// 起手后这么久之内不判定“转完一圈”:只有至少这么久之前的画面才拿来比,免得把刚转开的
/// 画面当成转回来。
pub(crate) const SEARCH_LAP_MIN_MS: u64 = 1500;
/// 兜底:搜了这么久还没认出转完一圈(白墙、空地,画面没特征),也按一圈算并放慢。
pub(crate) const SEARCH_LAP_MAX_MS: u64 = 6000;
/// 当前画面与旧画面平移对齐后的互相关不低于它才算“同一个朝向”。
const LAP_MATCH_CORR: f32 = 0.85;
/// 画面横向亮度轮廓的起伏低于它(白墙、空地)时,对齐与否没有意义,不认圈。
const LAP_MIN_SPREAD: f32 = 2.0;
/// 搜索第一圈里最多记多少帧的画面轮廓:兜底时长 6s × 约 20fps。
const LAP_HISTORY: usize = 128;

// ── 低置信度候选 ──────────────────────────────────────────────────────────
// 识别门槛(`[detect] conf_threshold`)调低是为了捞回远处的小球。调低后会出现置信度不到 0.5
// 的候选,这种要"连续看到"才认:上一帧或再上一帧也有候选(见 WEAK_CONFIRM_FRAMES)。搜索旋转
// 时真球会在画面里扫过好多帧,不差这一两帧;而偶发的单帧噪声要是直接采纳,车就会停下来等
// 8 帧再接着转,搜索变成转一段停一段。
/// 置信度不低于它的检测直接采纳(也是缺省的识别门槛)。
pub(crate) const CONFIDENT_SCORE: f32 = 0.5;
/// 低置信度候选须在之前这么多帧内也出现过一次才采纳。
pub(crate) const WEAK_CONFIRM_FRAMES: usize = 2;
/// `weak_age` 的"最近没有候选"取值。
const NO_RECENT_CANDIDATE: u8 = WEAK_CONFIRM_FRAMES as u8 + 1;

// 没检测到球时原地慢转搜索的速度。转得快=扫过一圈快,但盲转过头会甩过球再转回来,
// 所以它是"够快能扫到"的档,不是越快越好。
//
// ── 帧率补偿(24 → 20) ─────────────────────────────────────────────────
// 搜索是**连续旋转**(不是脉冲),所以"转过头"的量 = 转速 × 从球入画面到控制生效的
// 那几个帧。帧率 25→18 后帧间隔 40ms→55.6ms,同样的转速下这段多转 39% —— 这就是
// "球在眼前还是被甩过去"的来源,所以转速要按比例下调。
//   帧率等比: 24 × 18/25 = 17.28
// 下沿仍受实测静摩擦下限 20 约束(见上面 CHASE_SPEED 那段),故托底取 20。
pub(crate) const IDLE_SPEED: i32 = 20;
// 抓取前盲转微调的速度。**别单独动它**:它是和 GRAB_TURN_MS 配成一对标定出来的
// ——"3 次 × 250ms"对应爪子偏心需要补的那个角度。只加速度不改时长,转过的角度按比例
// 变大,球就被顶到爪子旁边而不是正前方了。要提速得两个一起按同比例改。
pub(crate) const GRAB_TURN_SPEED: i32 = 18;
// 太近(≥ GRAB_AREA_MAX)时的后退速度。快一点只是退得更远些,退多了下一轮自己会再靠上来。
pub(crate) const BACKWARD_SPEED: i32 = 24;

pub fn install_signal_handlers() {
    unsafe {
        crate::linux::signal(crate::linux::SIGINT, signal_handler);
        crate::linux::signal(crate::linux::SIGTERM, signal_handler);
    }
}

extern "C" fn signal_handler(_: i32) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

/// 一帧的网球识别结果,连同各段耗时(打日志用)。
struct FrameDetections {
    detections: Vec<Detection>,
    preprocess: Duration,
    timing: InferTiming,
}

/// 对一帧跑网球识别(YUV 预处理 + TPU 推理)。追球每帧都跑;持球趋近桶时也跑,用来看路上
/// 有没有别的球挡道(见 [`ball_obstacle`])。
fn infer_balls(
    model: &mut YoloModel,
    input_buffer: &mut [u8],
    input_format: ModelInputFormat,
    frame: &CameraFrame,
    inference: InferenceConfig,
) -> Result<FrameDetections, String> {
    let (model_w, model_h) = model.input_dimensions();
    let image_w = frame.width as i32;
    let image_h = frame.height as i32;
    let started = Instant::now();
    let prepped = match input_format {
        ModelInputFormat::RgbPlanar => {
            image_bridge::yuv422p_to_rgb_planar(&frame.pixels, input_buffer, model_w, model_h)
                .map_err(|err| format!("YUV preprocess failed: {err}"))
        }
        ModelInputFormat::Yuv420Planar => image_bridge::yuv422p_to_yuv420p_scaled(
            &frame.pixels,
            input_buffer,
            image_w,
            image_h,
            model_w,
            model_h,
        )
        .map_err(|err| format!("YUV preprocess failed: {err}")),
        ModelInputFormat::YuvNv12 => {
            image_bridge::yuv422p_to_nv12(&frame.pixels, input_buffer, model_w, model_h)
                .map_err(|err| format!("YUV preprocess failed: {err}"))
        }
        ModelInputFormat::YuvNv21 => {
            image_bridge::yuv422p_to_nv21(&frame.pixels, input_buffer, model_w, model_h)
                .map_err(|err| format!("YUV preprocess failed: {err}"))
        }
    };
    prepped?;
    let preprocess = started.elapsed();
    let mut timing = InferTiming::default();
    let result = match input_format {
        ModelInputFormat::RgbPlanar => model.infer_rgb_planar_timed(
            input_buffer,
            image_w,
            image_h,
            inference,
            Some(&mut timing),
        ),
        _ => model.infer_yuv420_timed(input_buffer, image_w, image_h, inference, Some(&mut timing)),
    };
    result
        .map(|detections| FrameDetections {
            detections,
            preprocess,
            timing,
        })
        .map_err(|err| format!("inference failed: {err}"))
}

pub fn stop_requested() -> bool {
    STOP_REQUESTED.load(Ordering::SeqCst)
}

pub fn run_tennis_hunter(
    mut camera: UsbCamera,
    mut model: YoloModel,
    mut motor: Motor,
    mut arm: Arm,
    config: RobotConfig,
) {
    let mut robot = RobotState::default();
    // 上一帧看到的居中偏差(像素)。预测刹车要用"两帧之间偏差缩了多少"当作一帧转动的
    // 行程量,所以它必须逐帧穿过主循环;上一帧没看到球时是 None,刹车自动让位给纯比例。
    let mut prev_offset: Option<i32> = None;
    let mut total_time = Duration::ZERO;
    let mut frame_count = 0u64;
    let mut frame_idx = 0u64;
    let (model_w, model_h) = model.input_dimensions();
    let input_format = model.input_format();
    let input_len = input_format.buffer_len(model_w, model_h).unwrap_or(0);
    if input_len == 0 {
        eprintln!("[camera] invalid model input size: {}x{}", model_w, model_h);
        motor.standby();
        return;
    }
    eprintln!(
        "[tpu] model input {model_w}x{model_h} format={input_format:?} (conf threshold: {:.2})",
        config.inference.confidence_threshold
    );
    let mut input_buffer = vec![0u8; input_len];

    // 启动就合拢夹爪:和放完球回到待抓位时的姿态一致(见 bucket.rs 的 DepositLift)。这样第一颗球
    // 下爪前夹爪也是合拢的 —— 爪尖先落到球上、随手臂下沉才向两边张开;张开的爪子下沉时更宽,
    // 球稍有偏差就先被爪尖碰乱。空合重抓同理(见 `finish_grab`、`plan_grab_distance`)。
    standby_pose(&mut arm);

    // 一直跑到收到 SIGINT/SIGTERM 为止:调用方传入的帧数上限不再生效。
    while !stop_requested() {
        frame_idx += 1;

        // ── 桶流程进行中:独占一帧跑桶色检测(不推理),由 robot.bucket.is_active() 触发。
        if robot.bucket.is_active() {
            let bucket_start = Instant::now();
            let frame = match camera.get_frame() {
                Ok(frame) => frame,
                Err(err) => {
                    eprintln!("[bucket] frame failed: {err}");
                    sleep_us(100_000);
                    continue;
                }
            };
            let capture_us = bucket_start.elapsed().as_micros() as i64;
            // 朝桶开的路上才看有没有别的球挡道:要跑一遍网球识别,别的阶段不花这个时间。
            let obstacle = if robot.bucket.drives_toward_bucket() {
                match infer_balls(
                    &mut model,
                    &mut input_buffer,
                    input_format,
                    &frame,
                    config.inference,
                ) {
                    Ok(inference) => ball_obstacle(
                        &inference.detections,
                        frame.width as i32,
                        frame.height as i32,
                    ),
                    Err(err) => {
                        eprintln!("[bucket] ball detection failed: {err}");
                        None
                    }
                }
            } else {
                None
            };
            let control_start = Instant::now();
            let outcome = robot.bucket.step(
                bucket::FrameView {
                    pixels: &frame.pixels,
                    width: frame.width as i32,
                    height: frame.height as i32,
                    planar: crate::camera::PlanarFormat::I422,
                },
                obstacle,
                &mut motor,
                &mut arm,
                Instant::now(),
            );
            let control_time = control_start.elapsed();
            eprintln!(
                "[time] frame={} capture={:.1} ms [bucket]",
                frame_idx,
                capture_us as f32 / 1000.0
            );
            let frame_time = Duration::from_micros(capture_us.max(0) as u64) + control_time;
            total_time += frame_time;
            frame_count += 1;
            let fps = if frame_time.as_secs_f32() > 0.0 {
                1.0 / frame_time.as_secs_f32()
            } else {
                0.0
            };
            let avg_fps = if total_time.as_secs_f32() > 0.0 {
                frame_count as f32 / total_time.as_secs_f32()
            } else {
                0.0
            };
            eprintln!(
                "[FPS] {fps:.2} avg: {avg_fps:.2} ({:.1}ms, control={:.1}ms)",
                frame_time.as_secs_f32() * 1000.0,
                control_time.as_secs_f32() * 1000.0
            );

            if outcome == BucketOutcome::Finished {
                prev_offset = None;
                robot.status = RobotStatus::ChaseTennis;
                robot.miss_count = 0;
                robot.gate.reset();
                robot.steer_phase = SteerPhase::Straight;
                robot.ball_cx = 0;
                robot.area_ratio = 0.0;
            }
            continue;
        }

        // ── 取帧:内核 ioctl 4 返回 YUV422 planar(I422),用户态转换后喂张量。
        let capture_start = Instant::now();
        let frame = match camera.get_frame() {
            Ok(frame) => frame,
            Err(err) => {
                eprintln!("[camera] failed to get frame: {err}");
                sleep_us(100_000);
                continue;
            }
        };
        let capture_us = capture_start.elapsed().as_micros() as i64;

        let inference = match infer_balls(
            &mut model,
            &mut input_buffer,
            input_format,
            &frame,
            config.inference,
        ) {
            Ok(inference) => inference,
            Err(err) => {
                eprintln!("[detect] {err}");
                continue;
            }
        };
        let image_w = frame.width as i32;
        let image_h = frame.height as i32;
        let detections = inference.detections;
        let preprocess_us = inference.preprocess.as_micros() as i64;
        let timing = inference.timing;
        eprintln!(
            "[time] frame={} capture={:.1} pre={:.1} fwd={:.1} post={:.1} ms",
            frame_idx,
            capture_us as f32 / 1000.0,
            inference.preprocess.as_secs_f32() * 1000.0,
            inference.timing.forward_us as f32 / 1000.0,
            inference.timing.postprocess_us as f32 / 1000.0,
        );

        let control_start = Instant::now();
        prev_offset = handle_detections(
            &detections,
            Some((&frame.pixels, image_w, image_h)),
            image_w,
            image_h,
            prev_offset,
            &mut robot,
            &mut motor,
            &mut arm,
        );

        let control_time = control_start.elapsed();
        let frame_time = Duration::from_micros(
            capture_us.max(0) as u64
                + preprocess_us.max(0) as u64
                + timing.forward_us.max(0) as u64
                + timing.postprocess_us.max(0) as u64,
        ) + control_time;
        total_time += frame_time;
        frame_count += 1;
        let fps = if frame_time.as_secs_f32() > 0.0 {
            1.0 / frame_time.as_secs_f32()
        } else {
            0.0
        };
        let avg_fps = if total_time.as_secs_f32() > 0.0 {
            frame_count as f32 / total_time.as_secs_f32()
        } else {
            0.0
        };
        eprintln!(
            "[FPS] {fps:.2} avg: {avg_fps:.2} ({:.1}ms, control={:.1}ms)",
            frame_time.as_secs_f32() * 1000.0,
            control_time.as_secs_f32() * 1000.0
        );
    }

    motor.standby();
}

/// 取目标球(NMS 后通常只有一个,留多候选容错):置信度不低于 [`CONFIDENT_SCORE`] 的检测里取
/// bbox 面积最大的,与旧版一致;只有低置信度候选时才在它们里取面积最大的 —— 识别门槛调低后,
/// 一个又大又弱的误检挤不掉确凿的真球。
fn best_ball(detections: &[Detection]) -> Option<&Detection> {
    biggest_of(detections.iter().filter(|d| d.score >= CONFIDENT_SCORE))
        .or_else(|| biggest_of(detections.iter()))
}

/// 候选里 bbox 面积最大的那个。
fn biggest_of<'a>(cands: impl Iterator<Item = &'a Detection>) -> Option<&'a Detection> {
    cands.max_by(|a, b| {
        let area_a = a.bbox.w * a.bbox.h;
        let area_b = b.bbox.w * b.bbox.h;
        area_a.total_cmp(&area_b)
    })
}

/// 低置信度候选的"连续看到"判定,并推进 `weak_age`(距上一个候选过了几帧,0 = 上一帧就有)。
/// `seen` 表示本帧有候选;本帧有、且之前 `WEAK_CONFIRM_FRAMES` 帧内也有过,才算连续看到。
fn confirm_weak_candidate(weak_age: &mut u8, seen: bool) -> bool {
    let confirmed = seen && *weak_age <= WEAK_CONFIRM_FRAMES as u8;
    *weak_age = if seen {
        0
    } else {
        (*weak_age + 1).min(NO_RECENT_CANDIDATE)
    };
    confirmed
}

/// 慢速圈(绕内侧轮转)里外侧轮的速度:`[chassis] search_slow_speed`,夹在 1 到 `idle_speed`
/// 之间(第一圈的速度就是上限,“慢速圈”不该比第一圈快)。
fn slow_turn_speed(chassis: &config::ChassisConfig) -> i32 {
    chassis
        .search_slow_speed
        .clamp(1, chassis.idle_speed.max(1))
}

/// 搜索这一帧的转动速度和转法(见 [`search_wheels`]):第一圈、以及绕内侧轮转放弃之后,是
/// 两轮对转的原地转,用 `idle_speed`;慢速圈绕内侧轮转,外侧轮用 `slow_turn_speed`。
fn search_command(lap: &SearchLap, chassis: &config::ChassisConfig) -> (i32, bool) {
    if lap.pivots() {
        (slow_turn_speed(chassis), true)
    } else {
        (chassis.idle_speed, false)
    }
}

/// 搜索这一帧下发给左右电机通道的速度。`to_right` 是要转的方向(物理);`pivot` 为 true 时
/// 内侧轮停住、只驱动外侧轮,车绕内侧轮转:外侧轮照原速,转速约为两轮对转的一半,而它
/// 出的力也与对转时相仿(对转时每个轮子各出一半),不必把 PWM 压到静摩擦死区边上。
///
/// 两轮对转时这个结果与原来的“速度 × 极性”一致(交换两轮 = 两个都变号);绕内侧轮转时
/// 则必须交换而不是变号:要停的是物理上的内侧轮,而 `[chassis] turn_reverse` 是左右通道反接。
fn search_wheels(speed: i32, to_right: bool, pivot: bool, reversed: bool) -> (i32, i32) {
    let (left, right) = match (to_right, pivot) {
        (true, true) => (speed, 0),
        (true, false) => (speed, -speed),
        (false, true) => (0, speed),
        (false, false) => (-speed, speed),
    };
    if reversed {
        (right, left)
    } else {
        (left, right)
    }
}

/// 球框面积 / 画面面积。尺度无关的距离代理(真实距离 ∝ 1/√area)。
fn ball_area_ratio(best: &Detection, image_w: i32, image_h: i32) -> f32 {
    let image_area = (image_w.max(1) * image_h.max(1)) as f32;
    (best.bbox.w * best.bbox.h) / image_area
}

/// 持球趋近桶时,路上离车最近的那颗挡道球(面积比最大)。爪里那颗不算:它一直在画面底部
/// 正中、又大、框底贴着画面底边;已经到了爪下的球(20cm 内)也是这个样子,但那时既让不开
/// 也不必让了。只认置信度够的检测,免得噪声让车平白绕一下。
pub(crate) fn ball_obstacle(
    detections: &[Detection],
    image_w: i32,
    image_h: i32,
) -> Option<bucket::BallObstacle> {
    let own_area = config::get().grab.grab_area * bucket::OWN_BALL_AREA_FRAC;
    let mut nearest: Option<(f32, i32)> = None;
    for d in detections.iter().filter(|d| d.score >= CONFIDENT_SCORE) {
        let area = ball_area_ratio(d, image_w, image_h);
        let centred = (d.bbox.x - image_w as f32 / 2.0).abs()
            <= image_w as f32 * bucket::OWN_BALL_CENTER_FRAC;
        let own = d.bbox.y + d.bbox.h / 2.0 >= image_h as f32 * bucket::OWN_BALL_BOTTOM_FRAC
            || (area >= own_area && centred);
        if own || area < bucket::OBSTACLE_MIN_AREA {
            continue;
        }
        if nearest.is_none_or(|(seen, _)| area > seen) {
            nearest = Some((area, d.bbox.x.round() as i32));
        }
    }
    nearest.map(|(area_ratio, cx)| bucket::BallObstacle { area_ratio, cx })
}

/// 球框底边是否已贴出画面底边(球出镜头)。触球近距离下框底碰到画面边缘,
/// 面积被裁剪后不再满足 1/z²,距离读数失真且只能单调偏大,是"贴脸"的硬信号。
/// 两路信号取并:①框底贴到画面底边余量线;②框被削矮(w−h 超过长宽差阈值,
/// 球是刚体球、正常成像 w≈h,只有底部出画才会拉开这个差)。
fn ball_bottom_clipped(best: &Detection, image_h: i32) -> bool {
    let y2 = best.bbox.y + best.bbox.h / 2.0;
    let touches_bottom = y2 >= image_h as f32 - BOTTOM_CLIP_PX;
    let near_bottom = y2 >= image_h as f32 * BOTTOM_CLIP_MIN_Y_FRAC;
    let aspect_squashed = near_bottom && best.bbox.w - best.bbox.h > BOTTOM_CLIP_ASPECT_PX;
    touches_bottom || aspect_squashed
}

/// 处理一帧检测,返回这一帧的居中偏差(没看到球时 None,留给下一帧算行程量)。
#[allow(clippy::too_many_arguments)]
fn handle_detections(
    detections: &[Detection],
    frame_pixels: Option<(&[u8], i32, i32)>,
    image_w: i32,
    image_h: i32,
    prev_offset: Option<i32>,
    robot: &mut RobotState,
    motor: &mut Motor,
    arm: &mut Arm,
) -> Option<i32> {
    let cfg = config::get();

    // 识别门槛可能被调低(见 CONFIDENT_SCORE):置信度不够的候选要连续看到才采纳。
    let confident = detections.iter().any(|d| d.score >= CONFIDENT_SCORE);
    let take_weak = confirm_weak_candidate(&mut robot.weak_age, !detections.is_empty());
    let detections: &[Detection] = if confident || take_weak {
        detections
    } else {
        &[]
    };

    // 抓取序列进行中:主循环照常取帧/推理/打日志,这里只按时间戳推进各阶段;
    // 只在 BackoffSettle(后退刹停后)跳过前 BACKOFF_DISCARD_FRAMES 帧惯性滞后,
    // 再用稳态新帧更新 ema/ball_clipped,避免把后退前旧帧种进刚清零的 gate。
    if !matches!(robot.grab_phase, GrabPhase::Idle) {
        robot.search_stall.reset();
        robot.chase_stall.reset();
        if matches!(robot.grab_phase, GrabPhase::BackoffSettle { .. }) {
            if let Some(b) = best_ball(detections) {
                let clipped = ball_bottom_clipped(b, image_h);
                let raw = ball_area_ratio(b, image_w, image_h);
                if robot.backoff_discarded < BACKOFF_DISCARD_FRAMES {
                    robot.backoff_discarded = robot.backoff_discarded.saturating_add(1);
                    robot.ball_clipped = false;
                    if servo_log() {
                        eprintln!(
                            "[grab] discard stale frame {}/{} phase={:?} raw={:.3} clipped={clipped}",
                            robot.backoff_discarded, BACKOFF_DISCARD_FRAMES, robot.grab_phase, raw
                        );
                    }
                } else {
                    robot.ball_clipped = clipped;
                    robot.gate.observe(raw, &cfg);
                    robot.backoff_observed = robot.backoff_observed.saturating_add(1);
                    if servo_log() {
                        eprintln!(
                            "[grab] observe phase={:?} raw={:.3} ema={:.3} clipped={} frames={}",
                            robot.grab_phase, raw, robot.gate.ema, robot.ball_clipped, robot.backoff_observed
                        );
                    }
                }
            } else {
                robot.ball_clipped = false;
            }
        }
        advance_grab(robot, motor, arm, bucket_enabled());
        return None;
    }

    let Some(best) = best_ball(detections) else {
        robot.steer_phase = SteerPhase::Straight;
        robot.miss_count += 1;

        if robot.miss_count <= cfg.grab.lost_grace_frames {
            // 宽限期内:刚才还看得到球,先停住等它重现,别急着盲搜;
            // 同时只暂停驻留计时而保留 ema/engaged,避免单帧偶发漏检把车踢回前进撞球。
            robot.gate.pause_dwell();
            robot.search_stall.reset();
            robot.chase_stall.reset();
            eprintln!(
                "[detect] missed {}/{} frames, holding",
                robot.miss_count, cfg.grab.lost_grace_frames
            );
            if robot.gate.engaged {
                motor.brake();
            } else {
                motor.standby();
            }
        } else {
            // 真丢了:朝球最后出现的一侧转,而不是固定方向盲搜。极性与追球
            // 共用 `[chassis] turn_reverse`,保证通道反接的底盘仍朝正确一侧搜索。
            // 连续旋转不停顿,一帧都不刹停;转完一圈还没找到就放慢(见 `SearchLap`)。
            // 若低 PWM 落入静摩擦死区(画面连续静止),自动以 34% 实效 PWM 脱困助推。
            robot.gate.reset();
            robot.status = RobotStatus::ChaseTennis;
            robot.chase_stall.reset();
            let now = Instant::now();
            let min_lap = Duration::from_millis(cfg.chassis.search_lap_min_ms);
            let max_lap = Duration::from_millis(cfg.chassis.search_lap_max_ms);
            let searched = robot
                .search_lap
                .started
                .map_or(0.0, |t| now.saturating_duration_since(t).as_secs_f32());
            match robot.search_lap.step(frame_pixels, now, min_lap, max_lap) {
                LapOutcome::ViewReturned => eprintln!(
                    "[search] full turn done without a ball ({searched:.1}s) -> slow turn about the inner wheel"
                ),
                LapOutcome::TimedOut => eprintln!(
                    "[search] no full turn recognised within {searched:.1}s -> slow turn about the inner wheel anyway"
                ),
                LapOutcome::None => {}
            }
            // 第一圈:两轮对转的原地转。转完一圈还没找到:改为绕内侧轮转(见 `search_wheels`)。
            let (base_speed, _) = search_command(&robot.search_lap, &cfg.chassis);
            let mut speed = base_speed;
            let kick = frame_pixels.and_then(|(px, pw, ph)| {
                robot
                    .search_stall
                    .step(px, pw, ph, speed, speed, STALL_FRAMES_TRIGGER, motor, now)
            });
            if robot.search_lap.note_kick(kick.is_some()) {
                eprintln!(
                    "[search] slow turn stalled (static friction) -> back to spinning in place"
                );
            }
            let pivot = robot.search_lap.pivots();
            if let Some(kick_speed) = kick {
                speed = kick_speed;
                eprintln!(
                    "[search] ball lost: stalled (static friction) -> kick speed={speed} (pwm={}%)",
                    motor.effective_pwm(speed)
                );
            }
            let last_offset = robot.ball_cx - image_w / 2;
            let to_right = last_offset >= 0;
            let side = if to_right { "right" } else { "left" };
            let tag = match (robot.search_lap.slow, pivot) {
                (false, _) => "",
                (true, true) => "; slow turn",
                (true, false) => "; slow turn failed, in place",
            };
            eprintln!("[detect] ball lost, searching {side} (last seen {side}{tag})");
            let (left, right) = search_wheels(speed, to_right, pivot, cfg.chassis.turn_reverse);
            motor.drive(left, right);
        }
        return None;
    };
    if robot.miss_count > 0 {
        robot.chase_stall.reset();
    }
    robot.miss_count = 0;
    robot.search_stall.reset();
    // 确凿看到球(置信度够):搜索圈数清零,下次丢球从常速的第一圈重新扫起。低置信度的候选
    // 不清 —— 它多半就是那颗难认的远球,再丢球时接着用慢速找。
    if best.score >= CONFIDENT_SCORE {
        robot.search_lap.restart();
    }

    let area_ratio = ball_area_ratio(best, image_w, image_h);
    let ball_cx = best.bbox.x as i32;
    let center = image_w / 2;

    // 滤波先于居中判定:近距离放大用的裕度也吃 ema,两者同一时刻口径一致。
    let prev_ema = robot.gate.ema;
    robot.gate.observe(area_ratio, &cfg);
    robot.ema_rate = if prev_ema > 0.0 {
        (robot.gate.ema - prev_ema).max(0.0)
    } else {
        0.0
    };
    let center_margin = proximity_center_margin(image_w, robot.gate.ema);
    let offset = ball_cx - center;
    let centered = offset.abs() <= center_margin;

    robot.area_ratio = area_ratio;
    robot.ball_cx = ball_cx;

    let clipped = ball_bottom_clipped(best, image_h);
    robot.ball_clipped = clipped;
    let y2 = best.bbox.y + best.bbox.h / 2.0;
    eprintln!(
        "[detect] area={area_ratio:.3} ema={:.3} cx={ball_cx} box=({:.0}x{:.0},y2={y2:.0}) conf={:.3} engaged={} centered={centered} clipped={clipped}",
        robot.gate.ema, best.bbox.w, best.bbox.h, best.score, robot.gate.engaged
    );

    let now = Instant::now();
    let relaxed_margin = relaxed_grab_margin(image_w);
    // 对准超时兜底:已 engaged 但持续未居中达 GRAB_ALIGN_TIMEOUT_MS(前 600ms 已升档至 34% 脱困 PWM):
    // 1) 若偏差已在放宽边界内(如 cx=284 仅偏 36px),直接进抓球,避免原地死锁 45s;
    // 2) 若偏差很大且球已贴底,转 Backoff 脱离,打破"disengage → 下帧立刻 re-engage"的无限循环。
    if robot.gate.engaged && !centered {
        if let Some(elapsed) = robot.gate.unaligned_elapsed(now) {
            if elapsed >= Duration::from_millis(GRAB_ALIGN_TIMEOUT_MS) {
                if offset.abs() <= relaxed_margin {
                    eprintln!(
                        "[grab] align timeout after {}ms with near-center ball (offset={offset} <= {relaxed_margin}, ema={:.3}) -> set the distance for the claw",
                        GRAB_ALIGN_TIMEOUT_MS, robot.gate.ema
                    );
                    robot.status = RobotStatus::GrabTennis;
                    robot.steer_phase = SteerPhase::Straight;
                    motor.brake();
                    start_grab(robot, area_ratio, now, arm);
                    return Some(offset);
                } else if clipped {
                    eprintln!(
                        "[grab] align timeout after {}ms while clipped and far off-center (offset={offset} > {relaxed_margin}) -> backoff",
                        GRAB_ALIGN_TIMEOUT_MS
                    );
                    robot.status = RobotStatus::GrabTennis;
                    robot.steer_phase = SteerPhase::Straight;
                    motor.brake();
                    begin_backoff(robot);
                    return Some(offset);
                }
            }
        }
    }

    // 调整角度/确认抓球前先检测是否距离过近:只要 ema ≥ grab_area_max(例如 0.46),
    // 无论是否居中、是否 engaged,一律先直线慢速倒车拉开余量,避免贴着球原地转向把球踢飞。
    // 若慢退速度落入静摩擦死区导致画面不动,通过 chase_stall 自动以 34% 实效 PWM 脱困倒车。
    if robot.gate.ema >= cfg.grab.grab_area_max {
        let now = Instant::now();
        robot.gate.pause_dwell();
        if robot.too_close_frames == 0 {
            robot.steer_phase = SteerPhase::Straight;
            robot.chase_stall.reset();
        }
        reset_stall_watch(robot);
        robot.too_close_frames = robot.too_close_frames.saturating_add(1);
        let slow = cfg.chassis.backward_speed.clamp(1, PRE_ALIGN_BACKOFF_SPEED);
        let base_back = if robot.too_close_frames >= TOO_CLOSE_BOOST_FRAMES {
            slow.max(cfg.chassis.backward_speed)
        } else {
            slow
        };
        let kick = frame_pixels.and_then(|(px, pw, ph)| {
            robot.chase_stall.step(
                px,
                pw,
                ph,
                base_back,
                slow,
                TOO_CLOSE_BOOST_FRAMES,
                motor,
                now,
            )
        });
        let back_spd = kick.unwrap_or(base_back);
        if let Some(k) = kick {
            eprintln!(
                "[grab] too-close backoff stalled (ema={:.3}, pwm={}%) -> kick -{k}",
                robot.gate.ema,
                motor.effective_pwm(k)
            );
        } else if robot.too_close_frames == 1 || robot.too_close_frames.is_multiple_of(10) {
            eprintln!(
                "[grab] too close before align (ema={:.3} >= {:.3}, offset={offset}) -> slow backoff at -{back_spd}",
                robot.gate.ema, cfg.grab.grab_area_max
            );
        }
        motor.drive(-back_spd, -back_spd);
        return Some(offset);
    }
    robot.too_close_frames = 0;

    // 球底出镜头:
    // 1) 若面积已达 grab_area * CLIPPED_ENGAGE_RATIO(例如当前俯角下 0.31 即触底而
    //    grab_area=0.39),直接进抓取门控(刹停/对准/驻留确认/抓球),不再一脚踢进 Backoff
    //    导致"前进 1cm 贴底后退 → 退回低于 grab_area 放弃 → 再前进"的无限前后拉锯;
    // 2) 仅当面积还远未到抓球区却异常触底时,才按贴脸后退脱离。
    if clipped && !robot.gate.engaged {
        if robot.gate.ema >= cfg.grab.grab_area * CLIPPED_ENGAGE_RATIO {
            eprintln!(
                "[grab] ball bottom clipped near grab zone (ema={:.3} >= {:.3}, box={:.0}x{:.0},y2={y2:.0}) -> engage instead of backoff",
                robot.gate.ema,
                cfg.grab.grab_area * CLIPPED_ENGAGE_RATIO,
                best.bbox.w,
                best.bbox.h
            );
            robot.gate.force_engage_clipped();
        } else {
            eprintln!(
                "[grab] ball bottom clipped (ema={:.3} < {:.3}, box={:.0}x{:.0},y2={y2:.0}), backing off",
                robot.gate.ema,
                cfg.grab.grab_area * CLIPPED_ENGAGE_RATIO,
                best.bbox.w,
                best.bbox.h
            );
            robot.status = RobotStatus::GrabTennis;
            robot.steer_phase = SteerPhase::Straight;
            motor.brake();
            begin_backoff(robot);
            return Some(offset);
        }
    }

    // 确认驻留:时间窗到点才交接抓取状态机,单帧抖动由 EMA+滞回吸收,
    // 不再像旧硬计数那样被一帧清零。驻留期间主动刹车:CMD_STOP 会滑行,
    // 过冲随入停速度和地面摩擦漂,是"同阈值距离却飘"的主项之一。
    // 交给 `start_grab` 的是这一帧的原始面积,不是 EMA:驻留期间车一直在刹车,停稳后的原始
    // 面积就是当前距离;EMA 还拖着刹车前的读数,会把"其实已经太近"量小。
    let fired = robot.gate.step(centered, &cfg, now);
    if robot.gate.engaged && centered {
        robot.status = RobotStatus::GrabTennis;
        robot.steer_phase = SteerPhase::Straight; // 已站定,滞环状态跟着复位
        robot.chase_stall.reset();
        motor.brake();
        if fired {
            start_grab(robot, area_ratio, now, arm);
        }
        return Some(offset);
    }

    robot.status = RobotStatus::ChaseTennis;
    // servo_step 吃的是 ema;engage 后直线段停前进(见 straight_forward)。
    servo_step(
        offset,
        prev_offset,
        frame_pixels,
        image_w,
        robot.gate.ema,
        robot.gate.engaged,
        centered,
        robot,
        motor,
        chase_pwm_scale(robot.gate.ema, &cfg.chassis, motor),
    );
    Some(offset)
}

/// 每帧一次的转向决策,三个阶段:
/// - **Straight**:两轮同值 → 严格直线走,一个差速都不给;
/// - **Correcting**:跑偏了,发一个定幅值的修正脉冲,时长正比于偏差;
/// - **Settling**:脉冲后静置,只走直线,等转动惯性停稳再回去评估(相位裕度)。
/// 追球远、中距段用的 PWM 满量程缩放(见 [`servo_step`]):`[chassis] chase_speed_scale` 给了
/// 正数、且面积比还没到 `chase_mid_area`(近距档)时用它,否则沿用电机全局缩放。
fn chase_pwm_scale(area_ratio: f32, chassis: &config::ChassisConfig, motor: &Motor) -> i32 {
    match chassis.chase_speed_scale {
        Some(scale) if scale > 0 && area_ratio < chassis.chase_mid_area => scale.clamp(1, 100),
        _ => motor.speed_scale(),
    }
}

/// 每帧一次的转向决策,三个阶段:
/// - **Straight**:两轮同值 → 严格直线走,一个差速都不给;
/// - **Correcting**:跑偏了,发一个定幅值的修正脉冲,时长正比于偏差;
/// - **Settling**:脉冲后静置,只走直线,等转动惯性停稳再回去评估(相位裕度)。
///
/// 远、中距段按 `pwm_scale` 放大输出(见 [`chase_pwm_scale`]):逻辑速度最大只能到 100,在
/// 全局缩放下远距档加上修正差速正好顶到上限,光调大速度数字提不动。近距档和下爪对准段
/// 传进来的是电机全局缩放,和原来一模一样。
#[allow(clippy::too_many_arguments)]
fn servo_step(
    offset: i32,
    prev_offset: Option<i32>,
    frame_pixels: Option<(&[u8], i32, i32)>,
    image_w: i32,
    area_ratio: f32,
    engaged: bool,
    centered: bool,
    robot: &mut RobotState,
    motor: &mut Motor,
    pwm_scale: i32,
) {
    if pwm_scale == motor.speed_scale() {
        servo_step_at_scale(
            offset, prev_offset, frame_pixels, image_w, area_ratio, engaged, centered, robot, motor,
        );
    } else {
        servo_step_at_scale(
            offset,
            prev_offset,
            frame_pixels,
            image_w,
            area_ratio,
            engaged,
            centered,
            robot,
            &mut motor.scaled(pwm_scale),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn servo_step_at_scale(
    offset: i32,
    prev_offset: Option<i32>,
    frame_pixels: Option<(&[u8], i32, i32)>,
    image_w: i32,
    area_ratio: f32,
    engaged: bool,
    centered: bool,
    robot: &mut RobotState,
    motor: &mut Motor,
) {
    let now = Instant::now();
    advance_steer_phase(robot, offset, prev_offset, image_w, area_ratio, now);

    let cfg = config::get();
    let forward = straight_forward(area_ratio, engaged);
    // 脉冲的前进分量:远处边走边修,近了归零 → 两轮等幅反向,原地转。
    let bias = turn_forward_bias(forward, area_ratio);
    // 全局转向极性:`[chassis] turn_reverse` 置 true 时镜像左右,追球/搜索/追桶共用。
    let polarity = if cfg.chassis.turn_reverse { -1 } else { 1 };
    let align_boosted = engaged && !centered && engaged_align_boosted(robot, now);
    let (turn_dir, base_turn_amp, turn) = match robot.steer_phase {
        SteerPhase::Correcting { dir, .. } => {
            let base_amp = turn_amplitude(area_ratio);
            let amp = if align_boosted {
                motor.breakaway_speed(base_amp, ALIGN_BOOST_PWM)
            } else {
                // 预测刹车收油:接近中心时按 brake_scale(0..=1) 平滑降低转向幅值,减轻近距过冲摆动。
                let scale = brake_scale(offset, prev_offset);
                ((base_amp as f32 * scale).round() as i32).max(if base_amp > 0 { 1 } else { 0 })
            };
            (dir, base_amp, steer_turn(dir, amp, polarity))
        }
        SteerPhase::Straight | SteerPhase::Settling { .. } => (0, 0, 0),
    };

    // 追球静摩擦卡滞兜底(两路协同):
    // 1) 直线/静置段(`turn == 0 && forward > 0 && !engaged`,无论是否居中):
    //    先看 EMA 面积进展,若画面有亮度监测再叠加 chase_stall(连续静止 10 帧触发 34% 脱困助推);
    // 2) 转向修正段(`turn != 0 && !align_boosted`):
    //    转向时 EMA 不涨,用 chase_stall 监测画面是否完全静止,静摩擦卡死时以脱困速度+转向差速拉出。
    let min_kick = cfg.chassis.crawl_speed;
    let (drive_speed, turn_kick_spd) = if turn == 0 && forward > 0 && !engaged {
        let target_kick = if min_kick > 0 {
            motor.breakaway_speed(min_kick.max(forward), BREAKAWAY_TARGET_PWM)
        } else {
            0
        };
        if let Some(kick_speed) = update_stall_kick(robot, area_ratio, forward, target_kick, now) {
            robot.chase_stall.reset();
            (kick_speed, None)
        } else {
            let luma_kick = frame_pixels.and_then(|(px, pw, ph)| {
                robot.chase_stall.step(
                    px,
                    pw,
                    ph,
                    forward,
                    min_kick.max(forward),
                    STALL_FRAMES_TRIGGER,
                    motor,
                    now,
                )
            });
            if let Some(k) = luma_kick {
                eprintln!(
                    "[chase] straight/settle stalled (centered={centered}, offset={offset}, ema={area_ratio:.3}, fwd={forward}) -> kick {k} (pwm={}%)",
                    motor.effective_pwm(k)
                );
                (k, None)
            } else {
                (forward, None)
            }
        }
    } else if turn != 0 {
        reset_stall_watch(robot);
        if align_boosted {
            robot.chase_stall.reset();
            (forward, None)
        } else {
            let cmd_mag = bias.abs().max(turn.abs());
            let kick_floor = min_kick.max(base_turn_amp);
            let luma_kick = frame_pixels.and_then(|(px, pw, ph)| {
                robot.chase_stall.step(
                    px,
                    pw,
                    ph,
                    cmd_mag,
                    kick_floor,
                    STALL_FRAMES_TRIGGER,
                    motor,
                    now,
                )
            });
            if let Some(k) = luma_kick {
                let kick_turn = if bias == 0 {
                    steer_turn(turn_dir, k, polarity)
                } else {
                    steer_turn(turn_dir, base_turn_amp.min(k / 2).max(1), polarity)
                };
                let kick_bias = if bias > 0 { k } else { 0 };
                eprintln!(
                    "[chase] turn stalled (offset={offset}, ema={area_ratio:.3}, cmd_mag={cmd_mag}) -> kick L={} R={} (pwm={}%)",
                    kick_bias + kick_turn,
                    kick_bias - kick_turn,
                    motor.effective_pwm(k)
                );
                (kick_bias, Some(kick_turn))
            } else {
                (forward, None)
            }
        }
    } else {
        reset_stall_watch(robot);
        robot.chase_stall.reset();
        (forward, None)
    };

    if servo_log() || align_boosted && turn != 0 {
        let (log_l, log_r) = match turn_kick_spd {
            Some(kt) => (drive_speed + kt, drive_speed - kt),
            None => (bias + turn, bias - turn),
        };
        eprintln!(
            "[servo] offset={offset} phase={:?} turn={turn} fwd={drive_speed} bias={bias} brake={:.2} L={log_l} R={log_r} boosted={align_boosted}",
            robot.steer_phase,
            brake_scale(offset, prev_offset),
        );
    }

    if let Some(kt) = turn_kick_spd {
        motor.drive(drive_speed + kt, drive_speed - kt);
        return;
    }

    if turn == 0 {
        // 非脉冲段不看 bias:直线段该走还得走,不然近处永远靠不上去。
        if drive_speed == 0 {
            // 只有已居中(等待确认驻留)才硬刹钉死位置;未居中时的脉冲间 Settling 用 standby,
            // 避免 100ms 硬刹把原本用于克服静摩擦的转向脉冲彻底刹死。
            if engaged && centered {
                motor.brake();
            } else {
                motor.standby();
            }
        } else {
            // 逼近预测点刹:球已接近抓球区且当前帧 EMA 涨势很快、3 帧内即将冲过 grab_area 时
            // 主动点刹卸掉惯性,防止冲进 grab_area_max 变得过近。
            let closing_too_fast = !engaged
                && centered
                && area_ratio >= cfg.grab.grab_area * APPROACH_BRAKE_MIN_FRAC
                && robot.ema_rate >= APPROACH_BRAKE_EMA_RATE
                && area_ratio + 3.0 * robot.ema_rate >= cfg.grab.grab_area;
            if closing_too_fast {
                robot.chase_stall.reset();
                eprintln!(
                    "[chase] approaching fast (ema={area_ratio:.3}, rate={:.3}) -> predictive brake",
                    robot.ema_rate
                );
                motor.brake();
            } else {
                // 同值下发 = 严格直线。
                motor.drive(drive_speed, drive_speed);
            }
        }
        return;
    }
    // 远处保留前进分量:两轮同向滚动,不会因为"原地转那点力矩过不了静摩擦"而卡住;
    // 近处(bias = 0)等幅反向 = 原地转,转完由直线段负责往前靠。
    motor.drive(bias + turn, bias - turn);
}

fn reset_stall_watch(robot: &mut RobotState) {
    robot.stall_anchor_ema = 0.0;
    robot.stall_frames = 0;
}

/// 推进直行/静置段静摩擦卡滞检测;返回 `Some(speed)` 表示本帧应下发脱困助推速度。
fn update_stall_kick(
    robot: &mut RobotState,
    area_ratio: f32,
    forward: i32,
    crawl_speed: i32,
    now: Instant,
) -> Option<i32> {
    if let Some(until) = robot.stall_kick_until {
        if now < until && crawl_speed > forward {
            return Some(crawl_speed);
        }
        robot.stall_kick_until = None;
    }
    if let Some(cooldown) = robot.stall_cooldown_until {
        if now < cooldown {
            reset_stall_watch(robot);
            return None;
        }
        robot.stall_cooldown_until = None;
    }
    if crawl_speed <= forward {
        reset_stall_watch(robot);
        return None;
    }
    if robot.stall_anchor_ema <= 0.0 || area_ratio >= robot.stall_anchor_ema + STALL_EMA_PROGRESS {
        robot.stall_anchor_ema = area_ratio;
        robot.stall_frames = 1;
        // 面积确实在推进 → 车在动,同步清零亮度静止计数,避免纯色地面误判静止。
        robot.chase_stall.clear_stall_count();
        return None;
    }
    robot.stall_frames = robot.stall_frames.saturating_add(1);
    if robot.stall_frames >= STALL_FRAMES_TRIGGER {
        eprintln!(
            "[crawl] stalled while chasing (ema={area_ratio:.3}, fwd={forward}) -> kick at {crawl_speed} for {STALL_KICK_MS}ms"
        );
        reset_stall_watch(robot);
        robot.stall_kick_until = Some(now + Duration::from_millis(STALL_KICK_MS));
        robot.stall_cooldown_until =
            Some(now + Duration::from_millis(STALL_KICK_MS + STALL_COOLDOWN_MS));
        return Some(crawl_speed);
    }
    None
}

/// `engaged && !centered` 是否已持续超过 `GRAB_ALIGN_ESCALATE_MS` 需要升档脱困转向。
fn engaged_align_boosted(robot: &RobotState, now: Instant) -> bool {
    robot
        .gate
        .unaligned_elapsed(now)
        .is_some_and(|d| d >= Duration::from_millis(GRAB_ALIGN_ESCALATE_MS))
}

/// 对准超时后仍允许直接下爪的放宽偏差上限(按帧宽等比缩放,默认 640 宽下 90px)。
fn relaxed_grab_margin(image_w: i32) -> i32 {
    let base = (GRAB_ALIGN_RELAXED_MARGIN_PX as f32 * image_w as f32
        / config::get().chassis.reference_frame_width)
        .round() as i32;
    base.max(scaled_center_margin(image_w) * 2)
}

/// 把名义转向 `dir`(±1)与全局极性 `polarity`(±1)合成轮用的转向量。
/// `polarity` 来自 `[chassis] turn_reverse`:通道与物理左右反接的底盘用它把
/// 追球 / 搜索两条闭回路一起翻回正确方向(见 servo_step / handle_detections)。
/// 抓取盲转不接本极性,方向由 `[grab] grab_turn_direction` 单独指定。
fn steer_turn(dir: i32, amplitude: i32, polarity: i32) -> i32 {
    dir * amplitude * polarity
}

/// 直线段的前进速度:正常追球按面积分档;抓取门控已 engage 时归零。
/// engage 意味着"距离已经够了",剩下只差居中 —— 那应该原地转去等,
/// 边等边蹭会把触发距离变成"等居中的时长"的函数,和 grab_area 脱钩。
fn straight_forward(area_ratio: f32, engaged: bool) -> i32 {
    if engaged {
        0
    } else {
        approach_speed(area_ratio)
    }
}

/// 修正脉冲里保留多少前进分量:远处给全量(边走边修的差速),近处归零(原地转)。
fn turn_forward_bias(forward: i32, area_ratio: f32) -> i32 {
    if area_ratio >= config::get().chassis.turn_inplace_area {
        0
    } else {
        forward
    }
}

/// 修正脉冲的转向幅值,与 `turn_forward_bias` 同一个分界:近处原地转用实测过的
/// `TURN_PULSE_SPEED`,远处差速段用小一档的 `TURN_PULSE_SPEED_DIFF`。
fn turn_amplitude(area_ratio: f32) -> i32 {
    let chassis = config::get().chassis;
    if area_ratio >= chassis.turn_inplace_area {
        chassis.turn_pulse_speed
    } else {
        chassis.turn_pulse_speed_diff
    }
}

/// 调参开关:AKARS_SERVO_LOG=1 时每帧打印转向决策(默认关,省串口带宽)。
fn servo_log() -> bool {
    std::env::var("AKARS_SERVO_LOG").is_ok()
}

/// 功能开关：「抓起来 → 追桶 → 放进桶」流程，由配置文件
/// `[bucket] chase_bucket` 决定（缺省开）；临时调试还可用 `AKARS_NO_BUCKET`
/// 环境变量强制关掉，不必改卡上的配置。
fn bucket_enabled() -> bool {
    config::get().bucket.chase_bucket && std::env::var("AKARS_NO_BUCKET").is_err()
}

/// 推进转向阶段。
fn advance_steer_phase(
    robot: &mut RobotState,
    offset: i32,
    prev_offset: Option<i32>,
    image_w: i32,
    area_ratio: f32,
    now: Instant,
) {
    match robot.steer_phase {
        SteerPhase::Straight => {
            // 正常追球按 max(lane_break_px, proximity_center_margin) 判定:
            // 避免配置里 lane_break_px < center_margin 时,球已居中却仍触发原地转导致左右摇摆。
            let center_px = proximity_center_margin(image_w, robot.gate.ema);
            let break_px = if robot.gate.engaged {
                center_px
            } else {
                scaled_px(config::get().chassis.lane_break_px, image_w).max(center_px)
            };
            if offset.abs() > break_px {
                let dir = if offset >= 0 { 1 } else { -1 };
                let raw_ms = pulse_ms(offset, image_w, area_ratio);
                let dur_ms = if robot.gate.engaged {
                    let floor = if engaged_align_boosted(robot, now) {
                        ENGAGED_ALIGN_BOOST_PULSE_MS
                    } else {
                        ENGAGED_ALIGN_MIN_PULSE_MS
                    };
                    raw_ms.max(floor)
                } else {
                    raw_ms
                };
                robot.steer_phase = SteerPhase::Correcting {
                    until: now + Duration::from_millis(dur_ms),
                    dir,
                };
            }
        }
        SteerPhase::Correcting { until, .. } => {
            // 提前结束脉冲的两种情况:预测刹车说到位了,或者偏差已经翻号(转过头)。
            let braked = brake_scale(offset, prev_offset) <= 0.0;
            let flipped = matches!(
                prev_offset,
                Some(prev) if prev != 0 && offset != 0 && prev.signum() != offset.signum()
            );
            if braked || flipped || now >= until {
                robot.steer_phase = SteerPhase::Settling {
                    until: now + Duration::from_millis(config::get().chassis.correct_settle_ms),
                };
            }
        }
        SteerPhase::Settling { until } => {
            if now >= until {
                robot.steer_phase = SteerPhase::Straight;
            }
        }
    }
}

/// 修正脉冲时长:幅值恒定,时长正比于偏差(时间平均 = 细修正),夹在实测区间内。
/// 进入近距原地转区(`area_ratio >= turn_inplace_area`)后单次脉冲上限额外压到 ≤160ms,
/// 避免近处角放大倍数高导致一次甩过头、陷入左右摇摆。
fn pulse_ms(offset: i32, image_w: i32, area_ratio: f32) -> u64 {
    let chassis = config::get().chassis;
    let half_width = (image_w / 2).max(1) as f32;
    let norm = (offset.abs() as f32 / half_width).min(1.0);
    let damp = (1.0 - area_ratio.max(0.0)).clamp(chassis.proximity_damp_min, 1.0);
    let max_ms = if area_ratio >= chassis.turn_inplace_area {
        chassis.turn_pulse_max_ms.min(160) as f32
    } else {
        chassis.turn_pulse_max_ms as f32
    };
    (chassis.turn_pulse_gain_ms * norm * damp)
        .round()
        .clamp(chassis.turn_pulse_min_ms as f32, max_ms.max(chassis.turn_pulse_min_ms as f32))
        as u64
}

/// 按参考帧宽等比缩放一个像素阈值。
fn scaled_px(px: i32, image_w: i32) -> i32 {
    ((px as f32) * image_w as f32 / config::get().chassis.reference_frame_width)
        .round()
        .max(1.0) as i32
}

/// 预测刹车系数:1.0 = 全速转,0.0 = 停止转向。
///
/// 两帧之间偏差缩小的量,就是"转一帧能划掉多少像素"的实测值(`travel`)——不用标定
/// 焦距或轮径。剩余偏差不足一帧行程时继续全速转,下一帧必然读到过冲,而修正永远迟到
/// 一帧,这就是远处的转过头。所以在 `travel × BRAKE_TRAVEL_MARGIN` 处开始收油、
/// 到 `travel` 处完全停转,让本体惯性把它停在中心附近。
///
/// 上一帧没看到球时没有可靠的行程量,返回 1.0(退回纯比例控制)。
fn brake_scale(offset: i32, prev_offset: Option<i32>) -> f32 {
    let Some(prev) = prev_offset else {
        return 1.0;
    };
    let travel = (prev.abs() - offset.abs()) as f32;
    if travel <= 0.0 {
        // 没在收敛(还没转起来,或被前进带来的方位变化抵消)→ 不刹车。
        return 1.0;
    }
    let margin = config::get().chassis.brake_travel_margin;
    let room = offset.abs() as f32;
    ((room - travel) / (travel * (margin - 1.0))).clamp(0.0, 1.0)
}

/// 接近速度分级:远处快跑,近了减速。进入抓取距离(≥ GRAB_AREA)后返回 0,
/// 那时只该对准、不该再往前顶。
fn approach_speed(area_ratio: f32) -> i32 {
    let cfg = config::get();
    if area_ratio >= cfg.grab.grab_area {
        0
    } else if area_ratio < cfg.chassis.chase_far_area {
        cfg.chassis.chase_speed_far
    } else if area_ratio < cfg.chassis.chase_mid_area {
        cfg.chassis.chase_speed_mid
    } else {
        cfg.chassis.chase_speed_near
    }
}

/// 后退脉冲结束后的静止观测窗(ms):车已刹停,等抓取序列期间持续观测的
/// EMA 吃进几帧新读数再复判。没有这段窗,复判用的还是后退前的贴脸读数,
/// 就会一段接一段无限退。
const BACKOFF_SETTLE_MS: u64 = 200;

/// 一段精调脉冲:墙钟定时跑满 `ms` 后立即刹车。`dir` 为 -1 直线后退(速度
/// `backward_speed`),为 1 直线前进(速度 `chase_speed_near`)。
///
/// 旧实现由逐帧状态机推进(每帧发一次后退、下一帧才判断到期),而 ESP32 锁存
/// 目标速度 —— 帧一卡轮子就跟着多转一段,"偶尔大幅后退"就是这么来的。
fn adjust_pulse(motor: &mut Motor, dir: i32, ms: u64) {
    let chassis = &config::get().chassis;
    let speed = if dir < 0 {
        chassis.backward_speed
    } else {
        chassis.chase_speed_near
    };
    drive_for(motor, dir * speed, dir * speed, ms.max(1));
    motor.brake();
}

/// 精调脉冲跑完:清空门控与裁切标志,保证观测窗只采集车停稳后的新鲜帧。
fn begin_settle(robot: &mut RobotState) {
    robot.gate.reset();
    robot.ball_clipped = false;
    robot.backoff_discarded = 0;
    robot.backoff_observed = 0;
    let settled_at = Instant::now();
    robot.grab_phase = GrabPhase::BackoffSettle {
        until: settled_at + Duration::from_millis(BACKOFF_SETTLE_MS),
        max_until: settled_at + Duration::from_millis(BACKOFF_SETTLE_MAX_MS),
    };
}

/// 距离代理:球越远面积比越小,距离 ∝ 1/√面积。
fn dist_proxy(area: f32) -> f32 {
    1.0 / area.max(1e-4).sqrt()
}

/// 下爪带:车停稳后球的面积比落在 `grab_area × (1 ± grab_area_tol)` 之内才下爪。
fn grab_band(cfg: &config::Config) -> (f32, f32) {
    let tol = cfg.grab.grab_area_tol.clamp(0.0, 0.5);
    (
        cfg.grab.grab_area * (1.0 - tol),
        cfg.grab.grab_area * (1.0 + tol),
    )
}

/// 车已停稳、量到面积比 `area`:离下爪带还差什么。
fn adjust_dir(area: f32, clipped: bool, cfg: &config::Config) -> Option<i32> {
    let (lo, hi) = grab_band(cfg);
    if area <= 0.0 || (lo..=hi).contains(&area) {
        return None;
    }
    // 球底被画面底边切掉时框变小、面积比失真:面积低于下爪带还被切,不是"太远",
    // 恰恰是贴得太近 —— 一律按太近退。
    Some(if area > hi || clipped { -1 } else { 1 })
}

/// 下一段精调脉冲走多久:上一段实测"每毫秒走多远"(距离代理的变化 ÷ 脉冲时长),按到带中心
/// 还差的路程定;上一段没动(静摩擦没过去)就把时长加倍。
fn plan_next_adjust(robot: &mut RobotState, cfg: &config::Config) {
    let before = dist_proxy(robot.adjust_area_before);
    let now = dist_proxy(robot.gate.ema);
    let travelled = (now - before).abs();
    if robot.adjust_ms > 0 && travelled >= 0.02 * before {
        robot.adjust_gain = travelled / robot.adjust_ms as f32;
    }
    let need = (dist_proxy(cfg.grab.grab_area) - now).abs();
    robot.adjust_ms = if robot.adjust_gain > 0.0 {
        (need / robot.adjust_gain).round() as u64
    } else {
        robot.adjust_ms.saturating_mul(2)
    }
    .clamp(GRAB_ADJUST_MIN_MS, GRAB_ADJUST_MAX_MS);
    robot.adjust_area_before = robot.gate.ema;
}

/// 直接进入一段后退脉冲(球底出镜头时的贴脸脱离路径;内部重置门控,把
/// 这轮当全新的"太近"处理)。分段节奏与 start_grab 的太近分支一致。
fn begin_backoff(robot: &mut RobotState) {
    robot.adjust_area_before = robot.gate.ema;
    robot.adjust_ms = config::get().grab.grab_backoff_ms.max(GRAB_ADJUST_MIN_MS);
    robot.adjust_gain = 0.0;
    robot.gate.reset();
    robot.backoff_retries = 0;
    robot.backoff_discarded = 0;
    robot.backoff_observed = 0;
    robot.too_close_frames = 0;
    robot.ema_rate = 0.0;
    reset_stall_watch(robot);
    robot.stall_kick_until = None;
    robot.stall_cooldown_until = None;
    robot.chase_stall.reset();
    robot.steer_phase = SteerPhase::Straight;
    robot.grab_phase = GrabPhase::Backoff;
}

/// 确认够近且居中后进入抓取序列。
/// 若启用了 `pre_grab_claw_cycles`(默认 0),先保持底盘刹停做指定次数的爪子开合调试,
/// 结束后再根据 `area_ratio` 进入后退(太近)或盲转下爪(Turn)。
fn start_grab(robot: &mut RobotState, area_ratio: f32, now: Instant, arm: &mut Arm) {
    let cfg = config::get();
    robot.gate.reset();
    robot.backoff_retries = 0;
    robot.backoff_discarded = 0;
    robot.backoff_observed = 0;
    robot.too_close_frames = 0;
    robot.ema_rate = 0.0;
    reset_stall_watch(robot);
    robot.stall_kick_until = None;
    robot.stall_cooldown_until = None;
    robot.chase_stall.reset();
    robot.steer_phase = SteerPhase::Straight;
    robot.area_ratio = area_ratio;

    if cfg.grab.pre_grab_claw_cycles > 0 {
        let cycles = cfg.grab.pre_grab_claw_cycles.min(u8::MAX as i32) as u8;
        let hold = Duration::from_millis(cfg.grab.pre_grab_claw_hold_ms);
        eprintln!(
            "[grab] ChaseTennis done (ema={area_ratio:.3}, max={:.3}) -> pre-grab claw debug x{cycles}",
            cfg.grab.grab_area_max
        );
        arm.set_angle(
            CLAW_SERVO_ID,
            cfg.arm.id2_angle_close,
            cfg.arm.grab_move_time_ms,
        );
        robot.grab_phase = GrabPhase::PreGrabClaw {
            remaining: cycles,
            until: now + hold,
            closing: true,
        };
        return;
    }

    plan_grab_distance(robot, area_ratio, arm);
}

/// 车已停稳、这一帧量到面积比 `area`:在下爪带里就直接盲转下爪;太近/太远先精调。
/// 停稳后的原始面积比就是"球离爪子多远",它对了,爪子才落在球心而不是球的前/后半截。
///
/// 抓取序列一开始就让夹爪合拢:合拢用的时间就是 `grab_move_time_ms`,距离微调加盲转差不多就是
/// 这段时间。待命时张着的
/// 爪子(放球没确认松开、网页端点了“预备”)从这里起也和放完球回来一样 —— 下爪时合拢着随手臂
/// 下沉、在行程里才张开。已经合拢的(启动、放完球、空合之后)这条指令不产生动作。
fn plan_grab_distance(robot: &mut RobotState, area: f32, arm: &mut Arm) {
    arm.close_claw();
    let cfg = config::get();
    let (lo, hi) = grab_band(&cfg);
    // 球贴脸(面积低于下爪带还被切):用整段 grab_backoff_ms 先退开。其余情况用短脉冲微调。
    let rammed = robot.ball_clipped && area < lo;
    robot.adjust_ms = if rammed {
        cfg.grab.grab_backoff_ms.max(GRAB_ADJUST_MIN_MS)
    } else {
        cfg.grab.grab_adjust_ms.max(GRAB_ADJUST_MIN_MS)
    };
    robot.adjust_gain = 0.0;
    robot.adjust_area_before = area;
    robot.grab_phase = GrabPhase::Turn;
    let Some(dir) = adjust_dir(area, robot.ball_clipped, &cfg) else {
        return;
    };
    // 单帧框抖动有一两个百分点:刚出带边不到 2% 不折腾,免得为噪声白走一段。
    if (lo * 0.98..=hi * 1.02).contains(&area) {
        return;
    }
    let (what, how) = if dir < 0 {
        ("too close", "back off")
    } else {
        ("too far", "creep forward")
    };
    eprintln!(
        "[grab] {what} for the claw (area={area:.3}, want {lo:.3}..={hi:.3}) -> {how} {}ms",
        robot.adjust_ms
    );
    robot.grab_phase = if dir < 0 {
        GrabPhase::Backoff
    } else {
        GrabPhase::Creep
    };
}

/// 抓取序列走完最后一格之后的去向。
///
/// `verdict` 是抬臂结束时读回的夹爪判定:`Missed`(空合)时球根本不在爪上,不能往下走 ——
/// 去追桶就是抱着空爪跑一圈。空合之后爪子已经合拢、手臂已在待抓位(抬臂结束),没有东西要松、
/// 也没有位要归:不进桶流程,也不走松爪收尾,直接回追球重新逼近,和放完球回来的球同一条路径。
///
/// 夹到了球(`Held`,或读不到角度的 `Unknown`)且 `bucket_mode`:球在手上,不进放开的收尾,
/// 而是直接转入“追蓝桶 → 放进桶”流程(`robot.bucket.start()`),由主循环的
/// `bucket.is_active()` 分支接管。`bucket_mode` 为假(旧行为):回初始位置 → 原地松爪 →
/// 合爪 → 继续追球。
///
/// 单独抽出来是因为 `arm.grab()` 要阻塞到三段运动和等待走完(见 `arm.rs` 的 `grab_steps`),
/// 想验证这一段就得绕开它。
fn finish_grab(robot: &mut RobotState, now: Instant, bucket_mode: bool, verdict: GrabVerdict) {
    if matches!(verdict, GrabVerdict::Missed { .. }) {
        // 空合:爪子里没有球,本来就已经合拢在待抓位 —— 不必再开爪归位,直接回追球重新走一轮
        // 追球 → 抓球,不进桶流程。夹爪保持合拢,下一次下爪和放完球之后的球是同一条路径。
        eprintln!("[grab] empty claw -> resume chase (claw stays closed), not the next stage");
        robot.grab_phase = GrabPhase::Idle;
        robot.status = RobotStatus::ChaseTennis;
        robot.gate.reset();
        robot.miss_count = 0;
        robot.steer_phase = SteerPhase::Straight;
        return;
    }
    if bucket_mode {
        // 与桶流程唯一的分岔点:不松爪,夹着球去找桶。
        eprintln!("[bucket] ball held -> searching for bucket");
        robot.grab_phase = GrabPhase::Idle;
        robot.status = RobotStatus::ChaseTennis;
        robot.gate.reset();
        robot.miss_count = 0;
        robot.steer_phase = SteerPhase::Straight;
        robot.bucket.start();
        return;
    }
    robot.grab_phase = GrabPhase::Closing {
        until: now + Duration::from_millis(config::get().grab.grab_close_ms),
    };
}

/// 停稳复判的结论。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackoffNext {
    /// 仍然太近:再退一段。
    ReBackoff,
    /// 退过头了:再进一段。
    Advance,
    /// 落在下爪带内:进盲转。
    Turn,
    /// 球丢了,或调满次数仍不在带内:取消本次抓取,回追球重新逼近。
    Abort,
}

/// 停稳后量到面积比 `area`,下一步:落在下爪带内就盲转下爪;太近再退、太远再进,
/// 各最多 `GRAB_BACKOFF_RETRY_MAX` 次;调满了还不在带内,或球丢了,就取消这次抓取。
///
/// 球底被画面底边切掉时框变小、面积比失真:面积低于下爪带还被切,不是"太远",
/// 恰恰是贴得太近 —— 一律按太近退。
fn backoff_next(area: f32, clipped: bool, cfg: &config::Config, retries: u32) -> BackoffNext {
    let Some(dir) = adjust_dir(area, clipped, cfg) else {
        return if area <= 0.0 {
            BackoffNext::Abort
        } else {
            BackoffNext::Turn
        };
    };
    if retries >= GRAB_BACKOFF_RETRY_MAX {
        // 调满了仍不在带内:盲转硬抓比放弃危险得多,回追球重新逼近。
        return BackoffNext::Abort;
    }
    if dir < 0 {
        BackoffNext::ReBackoff
    } else {
        BackoffNext::Advance
    }
}

/// 推进抓取状态机:每段只在进入时发一次指令,到期后切换下一段。
/// 底盘指令按帧重发(ESP32 锁存目标转速,重发只是保险,不会叠加)。
///
/// `bucket_mode` 决定抓完这一格球后的去向:真 → 转入追桶/放桶;假 → 原地松爪回追球。
fn advance_grab(robot: &mut RobotState, motor: &mut Motor, arm: &mut Arm, bucket_mode: bool) {
    let now = Instant::now();
    let cfg = config::get();

    match robot.grab_phase {
        GrabPhase::Idle => {}

        GrabPhase::PreGrabClaw {
            remaining,
            until,
            closing,
        } => {
            motor.brake();
            if now < until {
                return;
            }
            let hold = Duration::from_millis(cfg.grab.pre_grab_claw_hold_ms);
            let total = cfg.grab.pre_grab_claw_cycles.max(0);
            if closing {
                let done = total - remaining as i32 + 1;
                eprintln!("[grab] pre-grab claw debug {done}/{total}: open");
                arm.set_angle(
                    CLAW_SERVO_ID,
                    cfg.arm.id2_angle_open,
                    cfg.arm.grab_move_time_ms,
                );
                robot.grab_phase = GrabPhase::PreGrabClaw {
                    remaining,
                    until: now + hold,
                    closing: false,
                };
            } else if remaining > 1 {
                let next_rem = remaining - 1;
                let next_idx = total - next_rem as i32 + 1;
                eprintln!("[grab] pre-grab claw debug {next_idx}/{total}: close");
                arm.set_angle(
                    CLAW_SERVO_ID,
                    cfg.arm.id2_angle_close,
                    cfg.arm.grab_move_time_ms,
                );
                robot.grab_phase = GrabPhase::PreGrabClaw {
                    remaining: next_rem,
                    until: now + hold,
                    closing: true,
                };
            } else {
                eprintln!("[grab] pre-grab claw debug complete");
                plan_grab_distance(robot, robot.area_ratio, arm);
            }
        }

        GrabPhase::Backoff => {
            // 脉冲必须按墙钟跑完:位移是硬输出,不能由帧节奏决定。
            adjust_pulse(motor, -1, robot.adjust_ms);
            begin_settle(robot);
        }

        GrabPhase::Creep => {
            adjust_pulse(motor, 1, robot.adjust_ms);
            begin_settle(robot);
        }

        GrabPhase::BackoffSettle { until, max_until } => {
            if now < until || (robot.backoff_observed == 0 && now < max_until) {
                motor.brake();
                return;
            }
            // 车已静止:用这几帧观测到的 ema 复判距离。
            motor.brake();
            let (lo, hi) = grab_band(&cfg);
            match backoff_next(
                robot.gate.ema,
                robot.ball_clipped,
                &cfg,
                robot.backoff_retries,
            ) {
                BackoffNext::ReBackoff | BackoffNext::Advance => {
                    robot.backoff_retries += 1;
                    plan_next_adjust(robot, &cfg);
                    // 和复判同一个方向判定:仍高于带(或球底仍被切)→ 退;退过头 → 进。
                    let back = adjust_dir(robot.gate.ema, robot.ball_clipped, &cfg) != Some(1);
                    let (what, how) = if back {
                        ("still too close", "back off")
                    } else {
                        ("overshot, too far", "creep forward")
                    };
                    eprintln!(
                        "[grab] settled at {:.3} (want {lo:.3}..={hi:.3}): {what} -> {how} {}ms ({}/{})",
                        robot.gate.ema,
                        robot.adjust_ms,
                        robot.backoff_retries,
                        GRAB_BACKOFF_RETRY_MAX
                    );
                    robot.grab_phase = if back {
                        GrabPhase::Backoff
                    } else {
                        GrabPhase::Creep
                    };
                }
                BackoffNext::Turn => {
                    eprintln!(
                        "[grab] settled at {:.3} (band {lo:.3}..={hi:.3}) -> grab",
                        robot.gate.ema
                    );
                    robot.grab_phase = GrabPhase::Turn;
                }
                BackoffNext::Abort => {
                    // 球丢了、或调满次数仍不在带内:别硬抓,回追球重新逼近。
                    eprintln!(
                        "[grab] distance adjust gave up (area={:.3}, clipped={}, band {lo:.3}..={hi:.3}) -> re-approach",
                        robot.gate.ema, robot.ball_clipped
                    );
                    robot.gate.reset();
                    robot.grab_phase = GrabPhase::Idle;
                    robot.status = RobotStatus::ChaseTennis;
                    robot.steer_phase = SteerPhase::Straight;
                }
            }
        }

        GrabPhase::Turn => {
            // 盲转是开环的:转多少全看脉冲跑满多少毫秒,所以整段必须由墙钟定时。
            // 旧实现把"转 grab_turn_ms / 停 grab_turn_gap_ms"交给逐帧状态机推进,
            // 而帧周期(~60ms,相机卡顿时更久)直接量化了脉冲长度 —— 同一条命令
            // 有时只转半截、有时一股脑转过去,落爪位置跟着漂。
            blind_turn_sequence(motor);
            // arm.grab() 走完三段运动和等待才返回,结束时夹爪闭合、机械臂停在 LIFT 位。
            // 返回值是抬臂后读回的夹爪角度:夹到球才会走向桶/放球,空合(含抬臂
            // 途中掉球)则回追球重来。
            let verdict = arm.grab();
            // 上面两段都是阻塞的,`now` 已过期,收尾计时从当前重新起算。
            finish_grab(robot, Instant::now(), bucket_mode, verdict);
        }

        GrabPhase::Closing { until } => {
            if now < until {
                return;
            }
            // 先回初始位置。抓取结束时机械臂停在 LIFT 位,而 LIFT 与 READY 是同
            // 一组角度(舵机0/1 均为 150/185,见 arm.rs 的标定表),所以这一步不产生
            // 位移;grab_pos() 会把爪子一起置为 OPEN —— 球就是在这里放开的。
            arm.grab_pos();
            robot.grab_phase = GrabPhase::Releasing {
                until: now + Duration::from_millis(cfg.grab.grab_release_ms),
            };
        }

        GrabPhase::Releasing { until } => {
            if now < until {
                return;
            }
            // 爪子在上一步已经张开,这里是幂等重发,确保夹爪确实松开。
            arm.release();
            // 至少等夹爪走完张开的行程再合拢,否则球还没松开就又被夹回去。
            let home_ms = grab_wait_ms(&cfg.arm, cfg.grab.grab_home_ms);
            robot.grab_phase = GrabPhase::Homing {
                until: now + Duration::from_millis(home_ms),
            };
        }

        GrabPhase::Homing { until } => {
            if now < until {
                return;
            }
            // 松完合拢:下一次下爪从合拢的夹爪起,和放完球回来的球同一条路径。
            arm.close_claw();
            eprintln!("[grab] ball released, resuming chase");
            robot.grab_phase = GrabPhase::Idle;
            robot.status = RobotStatus::ChaseTennis;
            robot.gate.reset();
            robot.miss_count = 0;
        }
    }
}

/// 抓取盲转阶段左右轮的目标转速:方向直接由 `[grab] grab_turn_direction` 给出,
/// `Left` 为左轮回退、右轮前进(前-后/后-前),`Right` 镜像成左轮前进、右轮回退。
/// 不叠加底盘接线极性(那是追球/搜索的事)。
fn grab_turn_wheels(speed: i32, direction: config::GrabTurnDirection) -> (i32, i32) {
    match direction {
        config::GrabTurnDirection::Right => (speed, -speed),
        config::GrabTurnDirection::Left => (-speed, speed),
    }
}

/// 盲转微调的一步:按当前方向转 `ms`,或者静置 `ms` 等惯性停稳。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TurnStep {
    Drive(u64),
    Settle(u64),
}

/// 盲转微调的时间表。纯数据,单元测试直接钉住段序与时长。
///
/// 每段都是固定时长,而不是"转到看不见球为止"之类的闭环:爪子与相机之间有
/// 装配常量偏心,补的就是这个常量。末尾多留一段静置,停稳后再下爪。
fn blind_turn_plan(cfg: &config::Config) -> Vec<TurnStep> {
    let turns = cfg.grab.grab_turn_count.max(1);
    let mut plan = Vec::with_capacity(turns as usize * 2);
    for i in 0..turns {
        if i > 0 {
            plan.push(TurnStep::Settle(cfg.grab.grab_turn_gap_ms));
        }
        plan.push(TurnStep::Drive(cfg.grab.grab_turn_ms));
    }
    plan.push(TurnStep::Settle(cfg.grab.grab_turn_gap_ms));
    plan
}

/// 按墙钟驱动一段,期间按固定节奏重发目标速度。结束点由 deadline 决定,
/// 而不是"下一次调用时再判断"——脉冲长度因此与主循环帧节奏无关。
/// 若中途收到 SIGINT/SIGTERM 则提前结束并返回 `false`。
fn drive_for(motor: &mut Motor, left: i32, right: i32, ms: u64) -> bool {
    let deadline = Instant::now() + Duration::from_millis(ms);
    loop {
        if stop_requested() {
            return false;
        }
        motor.drive(left, right);
        let now = Instant::now();
        if now >= deadline {
            return true;
        }
        let step = (deadline - now).min(Duration::from_millis(BLIND_TURN_RESEND_MS));
        if sleep_interruptible(step) {
            return false;
        }
    }
}

/// 可被 SIGINT/SIGTERM 打断的睡眠;收到停止信号时立即返回 `true`。
fn sleep_interruptible(duration: Duration) -> bool {
    let deadline = Instant::now() + duration;
    loop {
        if stop_requested() {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        thread::sleep((deadline - now).min(Duration::from_millis(BLIND_TURN_RESEND_MS)));
    }
}

/// 判断启动爪子开合是否启用:次数 ≤ 0 时跳过。
fn should_startup_claw_cycles(cfg: &config::ArmConfig) -> bool {
    cfg.startup_claw_cycles > 0
}

/// 进入追球主循环前的待命姿态:机械臂回待抓位、夹爪合拢。
///
/// 待命时夹爪必须合拢(见 `arm.rs` 开头):第一颗球下爪前夹爪的状态要和放完球回来的球一致。
/// 启动开合(默认关闭)做完会自己合拢,不会把张开的爪子留给第一颗球。
fn standby_pose(arm: &mut Arm) {
    arm.tuck_pos();
    startup_claw_cycles(arm);
}

/// 初始化完成后先将爪子(舵机2)开合几次再进入追球主循环。
///
/// 每次开合先闭合到 `id2_angle_close`、等待 `startup_claw_hold_ms`,
/// 再张开到 `id2_angle_open`、等待 `startup_claw_hold_ms`;全部做完后再合拢一次,
/// 回到待命的合拢位(调用方先 `tuck_pos()` 了,开合不能把张开的爪子留给第一颗球)。
/// 全程响应 SIGINT/SIGTERM,`startup_claw_cycles <= 0` 时跳过。
pub fn startup_claw_cycles(arm: &mut Arm) {
    let cfg = config::get().arm;
    let cycles = cfg.startup_claw_cycles;
    if !should_startup_claw_cycles(&cfg) {
        eprintln!("[startup] claw cycles skipped (cycles={cycles})");
        return;
    }
    if stop_requested() {
        return;
    }
    let move_ms = cfg.grab_move_time_ms;
    let hold = Duration::from_millis(cfg.startup_claw_hold_ms);
    let open_angle = cfg.id2_angle_open;
    let close_angle = cfg.id2_angle_close;
    eprintln!(
        "[startup] claw open/close {cycles} time(s) (open={open_angle}°, close={close_angle}°, move={move_ms}ms, hold={}ms)",
        cfg.startup_claw_hold_ms
    );
    // 先等 arm.tuck_pos() 归位就绪后再开始第一次闭合。
    if sleep_interruptible(hold) {
        eprintln!("[startup] claw cycles interrupted by signal");
        return;
    }
    for i in 1..=cycles {
        eprintln!("[startup] claw cycle {i}/{cycles}: close");
        arm.set_angle(CLAW_SERVO_ID, close_angle, move_ms);
        if sleep_interruptible(hold) {
            eprintln!("[startup] claw cycles interrupted by signal");
            return;
        }
        eprintln!("[startup] claw cycle {i}/{cycles}: open");
        arm.set_angle(CLAW_SERVO_ID, open_angle, move_ms);
        if sleep_interruptible(hold) {
            eprintln!("[startup] claw cycles interrupted by signal");
            return;
        }
    }
    arm.close_claw();
    eprintln!("[startup] claw cycles complete");
}

/// 执行整段盲转微调。每段结束主动 brake 而不是 standby 滑行:滑行会把上一段的
/// 残余角动量带进下一段,每段实际转量就随"上一段结束时轮子转多快"漂。
fn blind_turn_sequence(motor: &mut Motor) {
    let cfg = config::get();
    let (left, right) = grab_turn_wheels(cfg.grab.grab_turn_speed, cfg.grab.grab_turn_direction);
    for step in blind_turn_plan(&cfg) {
        match step {
            TurnStep::Drive(ms) => {
                drive_for(motor, left, right, ms);
                motor.brake();
            }
            TurnStep::Settle(ms) => thread::sleep(Duration::from_millis(ms)),
        }
    }
}

fn scaled_center_margin(image_w: i32) -> i32 {
    let chassis = config::get().chassis;
    ((chassis.center_margin as f32) * image_w as f32 / chassis.reference_frame_width)
        .round()
        .max(1.0) as i32
}

fn proximity_center_margin(image_w: i32, area_ratio: f32) -> i32 {
    let base = scaled_center_margin(image_w) as f32;
    let gain = config::get().chassis.margin_proximity_gain;
    (base * (1.0 + gain * area_ratio.max(0.0))).round().max(1.0) as i32
}

fn sleep_us(us: u64) {
    thread::sleep(Duration::from_micros(us));
}

#[cfg(test)]
mod tests {
    use super::{
        adjust_dir, advance_grab, advance_steer_phase, approach_speed, backoff_next,
        ball_area_ratio, ball_bottom_clipped, ball_obstacle, begin_backoff, best_ball,
        blind_turn_plan, blind_turn_sequence, brake_scale, chase_pwm_scale, confirm_weak_candidate,
        dist_proxy, drive_for, engaged_align_boosted, finish_grab, grab_band, grab_turn_wheels,
        handle_detections, plan_grab_distance, plan_next_adjust, proximity_center_margin, pulse_ms,
        relaxed_grab_margin, scaled_center_margin, scaled_px, search_command, search_wheels,
        servo_step, should_startup_claw_cycles, slow_turn_speed, standby_pose, start_grab,
        steer_turn, straight_forward, turn_amplitude, turn_forward_bias, update_stall_kick,
        BackoffNext, GrabGate, GrabPhase, LapOutcome, RobotState, RobotStatus, SearchLap,
        SteerPhase, TurnStep, BACKOFF_DISCARD_FRAMES, BACKOFF_SETTLE_MAX_MS, CHASE_SPEED_FAR,
        CHASE_SPEED_MID, CHASE_SPEED_NEAR, CLAW_SERVO_ID, CLIPPED_ENGAGE_RATIO, CORRECT_SETTLE_MS,
        ENGAGED_ALIGN_BOOST_PULSE_MS, ENGAGED_ALIGN_MIN_PULSE_MS, GRAB_ADJUST_MAX_MS,
        GRAB_ADJUST_MIN_MS, GRAB_ADJUST_MS, GRAB_ALIGN_ESCALATE_MS, GRAB_ALIGN_TIMEOUT_MS,
        GRAB_AREA, GRAB_BACKOFF_RETRY_MAX, LANE_BREAK_PX, NO_RECENT_CANDIDATE, SEARCH_LAP_MAX_MS,
        SEARCH_LAP_MIN_MS, STALL_COOLDOWN_MS, STALL_FRAMES_TRIGGER, STALL_KICK_MS,
        TURN_INPLACE_AREA, TURN_PULSE_GAIN_MS, TURN_PULSE_MAX_MS, TURN_PULSE_MIN_MS,
        TURN_PULSE_SPEED, TURN_PULSE_SPEED_DIFF,
    };
    use crate::arm::{angle_to_pulse, format_move_command, Arm, GrabVerdict};
    use crate::bucket::MotionStallKick;
    use crate::config::{self, GrabTurnDirection};
    use crate::detector::{Box2d, Detection};
    use crate::motor::{Motor, MotorConfig};
    use std::time::{Duration, Instant};

    const W: i32 = 640;

    /// 推进一帧转向阶段(无历史偏差)。
    fn step(robot: &mut RobotState, offset: i32, area_ratio: f32, now: Instant) {
        advance_steer_phase(robot, offset, None, W, area_ratio, now);
    }

    #[test]
    fn scales_center_margin() {
        assert_eq!(scaled_center_margin(640), 50);
        assert_eq!(scaled_center_margin(320), 25);
    }

    #[test]
    fn margin_widens_with_proximity() {
        // Far away (tiny ball) stays near the base margin.
        assert_eq!(proximity_center_margin(640, 0.0), 50);
        // Close up (big ball) widens the dead zone to stop hunting.
        assert!(proximity_center_margin(640, 0.4) > scaled_center_margin(640));
    }

    #[test]
    fn scales_pixel_thresholds_with_frame_width() {
        assert_eq!(scaled_px(LANE_BREAK_PX, 640), LANE_BREAK_PX);
        assert_eq!(scaled_px(LANE_BREAK_PX, 320), LANE_BREAK_PX / 2);
    }

    #[test]
    fn small_drift_never_starts_a_correction() {
        // 车道内的偏差(含检测抖动)一律不修正 —— 这是不"摇头"的第一道保证。
        let now = Instant::now();
        let mut robot = RobotState::default();
        step(&mut robot, 0, 0.05, now);
        step(&mut robot, LANE_BREAK_PX / 2, 0.05, now);
        step(&mut robot, -LANE_BREAK_PX, 0.05, now);
        assert!(matches!(robot.steer_phase, SteerPhase::Straight));
    }

    #[test]
    fn drifting_out_starts_a_pulse_towards_the_ball() {
        let now = Instant::now();
        let mut robot = RobotState::default();
        step(&mut robot, -LANE_BREAK_PX - 1, 0.05, now);
        match robot.steer_phase {
            SteerPhase::Correcting { dir, .. } => assert_eq!(dir, -1, "球在左 → 左转"),
            other => panic!("expected Correcting, got {other:?}"),
        }

        let mut robot = RobotState::default();
        step(&mut robot, LANE_BREAK_PX + 1, 0.05, now);
        match robot.steer_phase {
            SteerPhase::Correcting { dir, .. } => assert_eq!(dir, 1, "球在右 → 右转"),
            other => panic!("expected Correcting, got {other:?}"),
        }
    }

    #[test]
    fn pulse_ends_then_settles_then_straightens() {
        let now = Instant::now();
        let mut robot = RobotState::default();
        step(&mut robot, 300, 0.05, now);
        let SteerPhase::Correcting { until, .. } = robot.steer_phase else {
            panic!("expected Correcting");
        };

        // 脉冲未到点:继续修,不能中途改主意。
        step(&mut robot, 300, 0.05, now + Duration::from_millis(1));
        assert!(matches!(robot.steer_phase, SteerPhase::Correcting { .. }));

        // 到点 → 静置(这段时间只走直线,等惯性停稳)。
        step(&mut robot, 300, 0.05, until);
        let SteerPhase::Settling {
            until: settle_until,
        } = robot.steer_phase
        else {
            panic!("expected Settling, got {:?}", robot.steer_phase);
        };
        assert_eq!(
            settle_until - until,
            Duration::from_millis(CORRECT_SETTLE_MS)
        );

        // 静置中即使偏差还很大也不修 —— 这就是相位裕度,防止边转边测导致左右摆。
        step(&mut robot, 300, 0.05, until + Duration::from_millis(1));
        assert!(matches!(robot.steer_phase, SteerPhase::Settling { .. }));

        // 静置结束 → 回到直线段(下一帧再决定要不要补一枪)。
        step(&mut robot, 300, 0.05, settle_until);
        assert!(matches!(robot.steer_phase, SteerPhase::Straight));
    }

    #[test]
    fn pulse_ends_early_when_braked_or_overshot() {
        // 预测刹车说"下一帧就要过线了" → 立刻收,别转满。
        let now = Instant::now();
        let mut robot = RobotState::default();
        robot.steer_phase = SteerPhase::Correcting {
            until: now + Duration::from_millis(250),
            dir: 1,
        };
        // 上一帧偏差 300、这一帧 100(travel 200 ≥ room 100)→ 刹车到 0 → 结束脉冲。
        advance_steer_phase(&mut robot, 100, Some(300), W, 0.05, now);
        assert!(matches!(robot.steer_phase, SteerPhase::Settling { .. }));

        // 偏差翻号(转过头)→ 同样立刻收。
        let mut robot = RobotState::default();
        robot.steer_phase = SteerPhase::Correcting {
            until: now + Duration::from_millis(250),
            dir: 1,
        };
        advance_steer_phase(&mut robot, -40, Some(120), W, 0.05, now);
        assert!(matches!(robot.steer_phase, SteerPhase::Settling { .. }));
    }

    #[test]
    fn pulse_ms_is_proportional_and_clamped() {
        // 偏差越大脉冲越长。
        let small = pulse_ms(100, W, 0.0);
        let big = pulse_ms(300, W, 0.0);
        assert!(big > small);
        // 拉满半屏 = 增益值,且不超上限。
        assert_eq!(pulse_ms(1000, W, 0.0), TURN_PULSE_MAX_MS);
        assert!((pulse_ms(W / 2, W, 0.0) as f32 - TURN_PULSE_GAIN_MS).abs() < 1.0);
        // 下限:极小的偏差也不会短到"来不及克服静摩擦"。
        assert_eq!(pulse_ms(1, W, 0.0), TURN_PULSE_MIN_MS);
    }

    #[test]
    fn pulse_shrinks_near_the_ball() {
        // 同一个偏差,球越近(area 越大)脉冲越短 —— 近处画面的角速度更快,容易过冲。
        let far = pulse_ms(300, W, 0.0);
        let near = pulse_ms(300, W, 0.5);
        assert!(near < far);
    }

    #[test]
    fn brake_scale_eases_off_as_the_ball_arrives() {
        // travel = 100px/帧:还剩 200px(2 个行程)→ 继续转。
        assert_eq!(brake_scale(200, Some(300)), 1.0);
        // 只剩 100px(1 个行程)→ 收油,交给惯性。
        assert_eq!(brake_scale(100, Some(200)), 0.0);
        // 更少 → 仍是 0(不会反向)。
        assert_eq!(brake_scale(40, Some(200)), 0.0);
        // 两者之间线性过渡。
        let mid = brake_scale(150, Some(250)); // travel 100, room 150
        assert!(mid > 0.0 && mid < 1.0);
    }

    #[test]
    fn brake_scale_needs_two_consecutive_sightings() {
        // 上一帧没看到球 → 没有可靠行程量,不刹车。
        assert_eq!(brake_scale(100, None), 1.0);
        // 偏差在变大(还没转起来 / 被前进带来的方位变化抵消)→ 不刹车。
        assert_eq!(brake_scale(120, Some(60)), 1.0);
    }

    #[test]
    fn brake_engages_earlier_when_turning_faster() {
        // 同一个剩余偏差,慢转(行程小)不刹车、快转(行程大)已经该停了 —— 远处转得快,
        // 于是自动更早收油,不用为远近各调一套参数。
        let slow = brake_scale(100, Some(110)); // travel 10
        let fast = brake_scale(100, Some(200)); // travel 100
        assert_eq!(slow, 1.0);
        assert_eq!(fast, 0.0);
    }

    #[test]
    fn turn_pulse_keeps_forward_bias_far_away() {
        // 远处:边走边修,前进分量照给 —— 两轮同向,只是快慢不同。
        assert_eq!(turn_forward_bias(CHASE_SPEED_FAR, 0.10), CHASE_SPEED_FAR);
        assert_eq!(
            turn_forward_bias(CHASE_SPEED_MID, TURN_INPLACE_AREA - 0.01),
            CHASE_SPEED_MID
        );
    }

    #[test]
    fn turn_pulse_turns_in_place_from_the_threshold_on() {
        // 0.2 起(含 0.2~0.4 整段)丢掉前进分量 → 两轮等幅反向 = 原地转。
        for area in [TURN_INPLACE_AREA, 0.25, 0.30, 0.35, GRAB_AREA] {
            let bias = turn_forward_bias(approach_speed(area), area);
            assert_eq!(bias, 0, "area={area} 应该原地转");
            assert_eq!(
                (bias + TURN_PULSE_SPEED, bias - TURN_PULSE_SPEED),
                (TURN_PULSE_SPEED, -TURN_PULSE_SPEED)
            );
        }
    }

    #[test]
    fn differential_turn_is_gentler_than_in_place() {
        // 差速段(远处)单独用小一档幅值,原地转那档不受影响。
        assert_eq!(turn_amplitude(0.10), TURN_PULSE_SPEED_DIFF);
        assert_eq!(
            turn_amplitude(TURN_INPLACE_AREA - 0.01),
            TURN_PULSE_SPEED_DIFF
        );
        assert_eq!(turn_amplitude(TURN_INPLACE_AREA), TURN_PULSE_SPEED);
        assert_eq!(turn_amplitude(0.30), TURN_PULSE_SPEED);
        assert!(
            TURN_PULSE_SPEED_DIFF < TURN_PULSE_SPEED,
            "差速段要比原地转轻"
        );
        assert!(TURN_PULSE_SPEED_DIFF > 0);
    }

    #[test]
    fn differential_turn_keeps_both_wheels_rolling_forward() {
        // 差速段的整个意义就是两轮同向滚动(不靠静摩擦硬顶),幅值不能大到让内轮反转。
        for area in [0.0, 0.10, 0.15, 0.19] {
            let forward = approach_speed(area);
            let bias = turn_forward_bias(forward, area);
            let turn = turn_amplitude(area);
            assert!(bias - turn > 0, "area={area} 内轮反转了:{bias} - {turn}");
            assert!(bias + turn > 0);
        }
    }

    #[test]
    fn in_place_turn_does_not_slow_the_rotation() {
        // 原地转和带前进分量的差速转,两轮之差同为 2×turn —— 角速度一样,少的只是前冲。
        let area = 0.25;
        let bias = turn_forward_bias(approach_speed(area), area);
        let (l, r) = (bias + TURN_PULSE_SPEED, bias - TURN_PULSE_SPEED);
        assert_eq!(l - r, 2 * TURN_PULSE_SPEED);
        assert_eq!(l + r, 0, "原地转:两轮等幅反向,没有净前进");
        // 阈值必须落在抓取距离之内,否则"近了原地转"永远不会发生。
        assert!(TURN_INPLACE_AREA < GRAB_AREA);
    }

    /// `arm.grab()` 之后的收尾:进入 Closing,再由 Closing→Releasing→Homing 把球放开
    /// 并回到追球。这条链路是"抓完回到初始位置后放开,然后继续抓"的唯一实现。
    #[test]
    fn grab_tail_goes_home_then_releases() {
        let mut robot = RobotState::default();
        let now = Instant::now();
        finish_grab(&mut robot, now, false, GrabVerdict::Held { pulse: 1200 });

        // 不松爪、也不停在 Idle:先走归位/放开的三段。
        assert!(matches!(robot.grab_phase, GrabPhase::Closing { .. }));
    }

    /// 桶流程开启时,抓完最后一格不原地松爪:球保持在手上,直接交接给追桶状态机。
    #[test]
    fn finish_grab_hands_off_to_bucket_when_enabled() {
        let mut robot = RobotState::default();
        finish_grab(
            &mut robot,
            Instant::now(),
            true,
            GrabVerdict::Held { pulse: 1200 },
        );
        // 不进 Closing/Releasing:抓取状态机复位,球夹着,交给桶流程。
        assert!(matches!(robot.grab_phase, GrabPhase::Idle));
        assert!(robot.bucket.is_active());
    }

    /// 空合(夹爪一路闭合到位):球没夹住,不能去追桶,直接回追球重新走一轮。桶模式、非桶模式
    /// 一视同仁:爪子里没有球、本来就合拢在待抓位,所以不走开爪归位的收尾 —— 下一次下爪仍从
    /// 合拢起,和放完球回来的球同一条路径,也不再多等收尾三段。
    #[test]
    fn empty_claw_skips_the_bucket_and_rechases() {
        for bucket_mode in [true, false] {
            let mut robot = RobotState {
                status: RobotStatus::GrabTennis,
                grab_phase: GrabPhase::Turn,
                miss_count: 3,
                steer_phase: SteerPhase::Settling {
                    until: Instant::now(),
                },
                gate: GrabGate {
                    ema: 0.5,
                    engaged: true,
                    since: Some(Instant::now()),
                    ..GrabGate::default()
                },
                ..RobotState::default()
            };
            // 这条路径不碰 `arm`:爪子保持闭合,没有任何开爪指令可发。
            finish_grab(
                &mut robot,
                Instant::now(),
                bucket_mode,
                GrabVerdict::Missed { pulse: 790 },
            );

            assert!(!robot.bucket.is_active(), "空合不能进桶流程");
            assert!(
                matches!(robot.grab_phase, GrabPhase::Idle),
                "bucket_mode={bucket_mode}: 直接回追球,不走松爪收尾"
            );
            assert!(matches!(robot.status, RobotStatus::ChaseTennis));
            assert!(
                !robot.gate.engaged && robot.gate.since.is_none(),
                "门控应复位"
            );
            assert_eq!(robot.miss_count, 0);
            assert!(matches!(robot.steer_phase, SteerPhase::Straight));
        }
    }

    /// 非桶模式夹到球(或判定不了)才走松爪收尾:空合直达追球,不能把这条也短路掉。
    #[test]
    fn non_bucket_grab_still_releases_the_ball() {
        for verdict in [GrabVerdict::Held { pulse: 1200 }, GrabVerdict::Unknown] {
            let mut robot = RobotState {
                status: RobotStatus::GrabTennis,
                ..RobotState::default()
            };
            finish_grab(&mut robot, Instant::now(), false, verdict);
            assert!(
                matches!(robot.grab_phase, GrabPhase::Closing { .. }),
                "{verdict:?}: 应进入松爪收尾,实得 {:?}",
                robot.grab_phase
            );
            assert!(!robot.bucket.is_active());
        }
    }

    /// 收尾三段走完必须回到追球状态 —— 否则抓一次就停机,不再抓下一个球。
    #[test]
    fn grab_release_tail_resumes_chase() {
        let mut robot = RobotState {
            status: RobotStatus::GrabTennis,
            miss_count: 5,
            // 残留的确认态:门控已 engage 且驻留计时已起头。
            gate: GrabGate {
                ema: 0.5,
                engaged: true,
                since: Some(Instant::now()),
                ..GrabGate::default()
            },
            ..RobotState::default()
        };
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());

        // 每个阶段都把 until 设成已过期,一次调用推进一步。
        robot.grab_phase = GrabPhase::Closing {
            until: Instant::now() - Duration::from_millis(1),
        };
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        assert!(matches!(robot.grab_phase, GrabPhase::Releasing { .. }));

        robot.grab_phase = GrabPhase::Releasing {
            until: Instant::now() - Duration::from_millis(1),
        };
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        let GrabPhase::Homing { until } = robot.grab_phase else {
            panic!("期望 Homing,实得 {:?}", robot.grab_phase);
        };
        // 归位等待至少覆盖夹爪张开的行程:球还没松开就合拢会把它重新夹住。
        let arm_cfg = config::Config::default().arm;
        assert!(
            until
                >= Instant::now()
                    + Duration::from_millis(arm_cfg.grab_move_time_ms.max(0) as u64 - 5),
            "归位等待应不短于夹爪行程"
        );

        robot.grab_phase = GrabPhase::Homing {
            until: Instant::now() - Duration::from_millis(1),
        };
        advance_grab(&mut robot, &mut motor, &mut arm, false);

        assert!(
            matches!(robot.grab_phase, GrabPhase::Idle),
            "应回到空闲,准备抓下一个球"
        );
        // 松完球合拢:下一次下爪从合拢的夹爪起,和放完球回来的球同一条路径。
        let close = format_move_command(
            CLAW_SERVO_ID,
            angle_to_pulse(arm_cfg.id2_angle_close),
            arm_cfg.grab_move_time_ms,
        );
        assert_eq!(arm.sent_commands().last(), Some(&close));
        assert!(
            matches!(robot.status, RobotStatus::ChaseTennis),
            "应恢复追球"
        );
        assert_eq!(robot.miss_count, 0);
        assert!(
            !robot.gate.engaged && robot.gate.since.is_none() && robot.gate.ema == 0.0,
            "门控应整体复位,带新球重新计时/滤波"
        );
    }

    /// 精调脉冲一次调用跑满 `adjust_ms`,然后进入静止观测窗。旧实现单次调用只驱动 0ms、
    /// 停在 Backoff 等下一帧,帧一卡就多退一段(现场表现为"偶尔大幅后退")。
    #[test]
    fn adjust_pulse_runs_whole_duration_in_one_call() {
        let cfg = config::Config::default();
        let (mut motor, mut arm) = (Motor::mock_with_scale(100, 0), Arm::mock());
        let mut robot = RobotState {
            grab_phase: GrabPhase::Backoff,
            status: RobotStatus::GrabTennis,
            adjust_ms: cfg.grab.grab_backoff_ms,
            ..RobotState::default()
        };
        let start = Instant::now();
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        assert!(
            start.elapsed() >= Duration::from_millis(cfg.grab.grab_backoff_ms),
            "一次调用应把后退脉冲跑满,实际 {:?}",
            start.elapsed()
        );
        assert!(
            matches!(robot.grab_phase, GrabPhase::BackoffSettle { .. }),
            "退完先进观测窗,不该同一帧就去复判"
        );
        let back = motor.effective_pwm(cfg.chassis.backward_speed);
        assert_eq!(motor.last_pwm, Some((-back, -back)), "太近:两轮同速后退");

        // 太远:两轮同速前进,时长同样一次跑满。
        let mut robot = RobotState {
            grab_phase: GrabPhase::Creep,
            status: RobotStatus::GrabTennis,
            adjust_ms: 90,
            ..RobotState::default()
        };
        let start = Instant::now();
        advance_grab(&mut robot, &mut motor, &mut arm, false);
        assert!(start.elapsed() >= Duration::from_millis(90));
        let fwd = motor.effective_pwm(cfg.chassis.chase_speed_near);
        assert_eq!(motor.last_pwm, Some((fwd, fwd)), "太远:两轮同速前进");
        assert!(matches!(robot.grab_phase, GrabPhase::BackoffSettle { .. }));
    }

    /// 下爪带 = grab_area × (1 ± grab_area_tol)。车停稳后:带内直接下爪;太近退、太远进;
    /// 球底被画面底边切掉时面积偏小,面积小不是“太远”而是贴得太近,照样退。
    #[test]
    fn grab_band_decides_back_or_forward() {
        let mut cfg = gate_cfg(); // grab_area = 0.30
        cfg.grab.grab_area_tol = 0.10;
        let (lo, hi) = grab_band(&cfg);
        assert!(
            (lo - 0.27).abs() < 1e-5 && (hi - 0.33).abs() < 1e-5,
            "实得 {lo}..={hi}"
        );
        assert_eq!(adjust_dir(0.30, false, &cfg), None, "带内");
        assert_eq!(adjust_dir(0.27, false, &cfg), None, "贴着带边");
        assert_eq!(adjust_dir(0.33, false, &cfg), None);
        assert_eq!(adjust_dir(0.40, false, &cfg), Some(-1), "太近 → 退");
        assert_eq!(adjust_dir(0.20, false, &cfg), Some(1), "太远 → 进");
        assert_eq!(
            adjust_dir(0.20, true, &cfg),
            Some(-1),
            "面积小但球底被切:是贴得太近,不是太远"
        );
        assert_eq!(
            adjust_dir(0.30, true, &cfg),
            None,
            "下爪带内被切一点是常态(相机俯角低),照常下爪"
        );
        assert_eq!(adjust_dir(0.0, false, &cfg), None, "没看到球:没有方向可言");

        cfg.grab.grab_area_tol = 2.0;
        let (lo, hi) = grab_band(&cfg);
        assert!(lo >= 0.0 && lo < 0.30 && hi > 0.30, "容差再大也夹在 0~50%");
    }

    /// 停稳复判:带内下爪;太近/太远各最多重试 GRAB_BACKOFF_RETRY_MAX 次,调满仍不在带内、
    /// 或没看到球,就取消抓取回追球 —— 硬抓比放弃危险。
    #[test]
    fn backoff_next_decision_table() {
        let cfg = gate_cfg(); // grab_area = 0.30,带 0.27..=0.33
        assert_eq!(backoff_next(0.32, false, &cfg, 0), BackoffNext::Turn);
        assert_eq!(
            backoff_next(0.28, false, &cfg, GRAB_BACKOFF_RETRY_MAX),
            BackoffNext::Turn
        );
        assert_eq!(
            backoff_next(0.42, false, &cfg, 0),
            BackoffNext::ReBackoff,
            "太近 → 再退"
        );
        assert_eq!(
            backoff_next(0.10, true, &cfg, 0),
            BackoffNext::ReBackoff,
            "贴脸(框被切小)→ 再退"
        );
        assert_eq!(
            backoff_next(0.20, false, &cfg, 0),
            BackoffNext::Advance,
            "退过头 → 再进"
        );
        assert_eq!(
            backoff_next(0.42, false, &cfg, GRAB_BACKOFF_RETRY_MAX),
            BackoffNext::Abort,
            "调满仍太近:回追球重新逼近,不盲抓"
        );
        assert_eq!(
            backoff_next(0.10, true, &cfg, GRAB_BACKOFF_RETRY_MAX),
            BackoffNext::Abort,
            "调满仍贴脸也不得硬抓"
        );
        assert_eq!(
            backoff_next(0.20, false, &cfg, GRAB_BACKOFF_RETRY_MAX),
            BackoffNext::Abort,
            "调满仍太远:够不着,回追球重新逼近"
        );
        assert_eq!(
            backoff_next(0.0, false, &cfg, 0),
            BackoffNext::Abort,
            "没看到球(未观测)不得硬抓"
        );
    }

    /// 车停稳、量到面积比之后:带内直接盲转下爪(不多花时间);太近用短脉冲退、太远用短脉冲进;
    /// 球贴脸(面积低于下爪带还被切)才用整段 grab_backoff_ms 退开。
    #[test]
    fn start_grab_sets_the_distance_for_the_claw() {
        let cfg = config::Config::default(); // grab_area = 0.40
        let (lo, hi) = grab_band(&cfg);
        let t0 = Instant::now();
        let mut arm = Arm::mock();

        let mut robot = RobotState::default();
        start_grab(&mut robot, 0.40, t0, &mut arm);
        assert!(matches!(robot.grab_phase, GrabPhase::Turn), "带内:直接下爪");
        // 抓取序列一开始就合拢夹爪(已合拢则不产生动作):下爪时爪子随手臂下沉才张开。
        let close = format_move_command(
            CLAW_SERVO_ID,
            angle_to_pulse(cfg.arm.id2_angle_close),
            cfg.arm.grab_move_time_ms,
        );
        assert_eq!(arm.sent_commands().last(), Some(&close));

        // 单帧抖动:刚出带边不到 2% 不折腾。
        let mut robot = RobotState::default();
        start_grab(&mut robot, hi * 1.01, t0, &mut arm);
        assert!(
            matches!(robot.grab_phase, GrabPhase::Turn),
            "贴着带边不白走一段"
        );

        let mut robot = RobotState::default();
        start_grab(&mut robot, hi * 1.05, t0, &mut arm);
        assert!(matches!(robot.grab_phase, GrabPhase::Backoff), "太近:先退");
        assert_eq!(robot.adjust_ms, GRAB_ADJUST_MS, "用短脉冲微调,不是整段后退");
        assert_eq!(robot.adjust_area_before, hi * 1.05);

        let mut robot = RobotState::default();
        start_grab(&mut robot, lo * 0.95, t0, &mut arm);
        assert!(matches!(robot.grab_phase, GrabPhase::Creep), "太远:先进");
        assert_eq!(robot.adjust_ms, GRAB_ADJUST_MS);

        // 球贴脸:面积低于下爪带、球底被切 → 整段后退先退开。
        let mut robot = RobotState {
            ball_clipped: true,
            ..RobotState::default()
        };
        plan_grab_distance(&mut robot, lo * 0.8, &mut arm);
        assert!(matches!(robot.grab_phase, GrabPhase::Backoff));
        assert_eq!(
            robot.adjust_ms, cfg.grab.grab_backoff_ms,
            "贴脸要用整段后退才退得开"
        );

        // 贴脸路径的起点(begin_backoff):同样用整段后退,并把当前读数留给步长估算。
        let mut robot = RobotState {
            gate: GrabGate {
                ema: 0.22,
                ..GrabGate::default()
            },
            ..RobotState::default()
        };
        begin_backoff(&mut robot);
        assert!(matches!(robot.grab_phase, GrabPhase::Backoff));
        assert_eq!(robot.adjust_ms, cfg.grab.grab_backoff_ms);
        assert_eq!(robot.adjust_area_before, 0.22);
        assert_eq!(robot.gate.ema, 0.0, "观测窗只采后退之后的新帧");
    }

    /// 启动待命姿态必须是合爪:第一颗球下爪前夹爪的状态要和放完球回来的球一致
    /// (之前启动走 grab_pos(),第一颗球是张着爪子下沉的)。
    #[test]
    fn standby_pose_leaves_the_claw_closed() {
        let cfg = config::Config::default().arm;
        let mut arm = Arm::mock();
        standby_pose(&mut arm);
        let close = format_move_command(
            CLAW_SERVO_ID,
            angle_to_pulse(cfg.id2_angle_close),
            cfg.grab_move_time_ms,
        );
        assert_eq!(
            arm.sent_commands().last(),
            Some(&close),
            "待命时夹爪应合拢,实得 {:?}",
            arm.sent_commands()
        );
    }

    /// 下一段脉冲的时长按实测来:上一段 120ms 让面积比从 0.50 退到 0.44,距离 ∝ 1/√面积,
    /// 由此算出每毫秒走多远,再按到 grab_area 还差的路程定下一段;上一段没动就加倍;
    /// 夹在 [GRAB_ADJUST_MIN_MS, GRAB_ADJUST_MAX_MS]。
    #[test]
    fn next_adjust_pulse_sized_from_measured_travel() {
        let cfg = config::Config::default(); // grab_area = 0.40
        let mut robot = RobotState {
            adjust_ms: GRAB_ADJUST_MS,
            adjust_area_before: 0.50,
            gate: GrabGate {
                ema: 0.44,
                ..GrabGate::default()
            },
            ..RobotState::default()
        };
        plan_next_adjust(&mut robot, &cfg);
        let gain = (dist_proxy(0.44) - dist_proxy(0.50)) / GRAB_ADJUST_MS as f32;
        let want = ((dist_proxy(0.40) - dist_proxy(0.44)) / gain).round() as u64;
        assert_eq!(robot.adjust_ms, want, "按到带中心还差的路程定时长");
        assert!((50..150).contains(&want), "实测值应在合理范围,实得 {want}");
        assert_eq!(robot.adjust_area_before, 0.44, "下一段从这次的读数起算");

        // 上一段没动(静摩擦没过去):加倍,方向不变。
        let mut robot = RobotState {
            adjust_ms: GRAB_ADJUST_MS,
            adjust_area_before: 0.44,
            gate: GrabGate {
                ema: 0.445,
                ..GrabGate::default()
            },
            ..RobotState::default()
        };
        plan_next_adjust(&mut robot, &cfg);
        assert_eq!(robot.adjust_ms, GRAB_ADJUST_MS * 2, "没动就加倍");

        // 差得远:封顶;差一点点:保底(太短的脉冲根本推不动车)。
        let mut robot = RobotState {
            adjust_ms: GRAB_ADJUST_MAX_MS,
            adjust_area_before: 0.90,
            gate: GrabGate {
                ema: 0.85,
                ..GrabGate::default()
            },
            ..RobotState::default()
        };
        plan_next_adjust(&mut robot, &cfg);
        assert_eq!(robot.adjust_ms, GRAB_ADJUST_MAX_MS, "封顶");
        let mut robot = RobotState {
            adjust_ms: GRAB_ADJUST_MIN_MS,
            adjust_area_before: 0.52,
            gate: GrabGate {
                ema: 0.402,
                ..GrabGate::default()
            },
            ..RobotState::default()
        };
        plan_next_adjust(&mut robot, &cfg);
        assert_eq!(robot.adjust_ms, GRAB_ADJUST_MIN_MS, "保底");
    }

    /// 观测窗到期后的走向:仍太近 → 再退(步长已按实测更新);退过头 → 再进;
    /// 调满仍不在带内 / 没看到球 → 取消抓取回追球;带内 → 盲转。
    #[test]
    fn settle_rejudges_with_fresh_frames_and_replans() {
        // 缺省 grab_area = 0.40,下爪带 0.36..=0.44。
        let (mut motor, mut arm) = (Motor::mock_with_scale(100, 0), Arm::mock());
        let settled = |ema, retries, observed| RobotState {
            grab_phase: GrabPhase::BackoffSettle {
                until: Instant::now() - Duration::from_millis(1),
                max_until: Instant::now() - Duration::from_millis(1),
            },
            status: RobotStatus::GrabTennis,
            gate: GrabGate {
                ema,
                ..GrabGate::default()
            },
            backoff_retries: retries,
            backoff_observed: observed,
            adjust_ms: GRAB_ADJUST_MS,
            adjust_area_before: 0.52,
            ..RobotState::default()
        };

        let mut still_close = settled(0.46, 1, 3);
        advance_grab(&mut still_close, &mut motor, &mut arm, false);
        assert!(
            matches!(still_close.grab_phase, GrabPhase::Backoff),
            "仍太近:再退"
        );
        assert_eq!(still_close.backoff_retries, 2);
        assert_ne!(
            still_close.adjust_ms, GRAB_ADJUST_MS,
            "步长按这一段实测走了多远更新"
        );

        let mut overshot = settled(0.30, 1, 3);
        advance_grab(&mut overshot, &mut motor, &mut arm, false);
        assert!(
            matches!(overshot.grab_phase, GrabPhase::Creep),
            "退过头:再进"
        );

        let mut in_band = settled(0.41, 1, 3);
        advance_grab(&mut in_band, &mut motor, &mut arm, false);
        assert!(
            matches!(in_band.grab_phase, GrabPhase::Turn),
            "带内:盲转下爪"
        );

        let mut gave_up = settled(0.50, GRAB_BACKOFF_RETRY_MAX, 3);
        advance_grab(&mut gave_up, &mut motor, &mut arm, false);
        assert!(
            matches!(gave_up.grab_phase, GrabPhase::Idle),
            "调满仍太近:取消抓取"
        );
        assert!(matches!(gave_up.status, RobotStatus::ChaseTennis), "回追球");

        // 观测窗(含兜底时长)过了还是一帧球都没看到:不得硬抓。
        let mut lost = settled(0.0, 0, 0);
        advance_grab(&mut lost, &mut motor, &mut arm, false);
        assert!(
            matches!(lost.grab_phase, GrabPhase::Idle),
            "没看到球:取消抓取"
        );
    }

    /// 驻留到点交给抓取时,看的是这一帧的原始面积(车已停稳):已经滑进下爪带以内 → 先短退,
    /// 而不是带着刹车前的 EMA 读数直接下爪;落在带内 → 直接盲转,不多花时间。
    #[test]
    fn dwell_handoff_sets_the_distance_from_the_settled_raw_area() {
        let cfg = config::Config::default(); // grab_area = 0.40
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());
        let mut run = |area: f32, robot: &mut RobotState| {
            // 居中的正方形框,面积比 = area,完整在画面内。
            let side = (area * 640.0 * 360.0).sqrt();
            let det = Detection {
                bbox: Box2d {
                    x: 320.0,
                    y: 120.0,
                    w: side,
                    h: side,
                },
                score: 0.95,
                ..Detection::default()
            };
            handle_detections(&[det], None, 640, 360, None, robot, &mut motor, &mut arm);
        };
        let dwelling = |ema| RobotState {
            gate: GrabGate {
                ema,
                engaged: true,
                // 驻留早已计时到点。
                since: Some(Instant::now() - Duration::from_millis(cfg.grab.grab_confirm_ms + 50)),
                ..GrabGate::default()
            },
            ..RobotState::default()
        };

        // 车滑过了头:原始面积 0.46,EMA 还停在刹车前的 0.41(看起来“在带里”)。
        let mut robot = dwelling(0.41);
        run(cfg.grab.grab_area * 1.15, &mut robot);
        assert!(
            matches!(robot.grab_phase, GrabPhase::Backoff),
            "太近:先短退再下爪,实得 {:?}",
            robot.grab_phase
        );
        assert_eq!(robot.adjust_ms, GRAB_ADJUST_MS);

        let mut robot = dwelling(0.40);
        run(cfg.grab.grab_area, &mut robot);
        assert!(
            matches!(robot.grab_phase, GrabPhase::Turn),
            "停在下爪带内:直接盲转,实得 {:?}",
            robot.grab_phase
        );

        // 球贴脸:框被画面底边切小(面积比 0.17),低于下爪带却是太近 —— 用整段后退先退开,
        // 而不是当成“太远”往前顶。
        let mut robot = RobotState {
            gate: GrabGate {
                ema: 0.55,
                engaged: true,
                clipped_engaged: true,
                since: Some(Instant::now() - Duration::from_millis(cfg.grab.grab_confirm_ms + 50)),
                ..GrabGate::default()
            },
            ..RobotState::default()
        };
        let squashed = Detection {
            bbox: Box2d {
                x: 320.0,
                y: 258.0,
                w: 200.0,
                h: 200.0, // y2 = 358,贴到画面底边
            },
            score: 0.95,
            ..Detection::default()
        };
        handle_detections(
            &[squashed],
            None,
            640,
            360,
            None,
            &mut robot,
            &mut motor,
            &mut arm,
        );
        assert!(
            matches!(robot.grab_phase, GrabPhase::Backoff),
            "贴脸:先后退,实得 {:?}",
            robot.grab_phase
        );
        assert_eq!(robot.adjust_ms, cfg.grab.grab_backoff_ms, "贴脸用整段后退");
    }

    /// 观测窗内不推进(车静止,只累积新读数);到期才按 ema 复判。
    #[test]
    fn backoff_settle_waits_for_fresh_frames_then_rejudges() {
        let cfg = config::Config::default();
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());
        // 落在下爪带内(grab_area 附近)才算到位。
        let band = cfg.grab.grab_area;

        let mut waiting = RobotState {
            grab_phase: GrabPhase::BackoffSettle {
                until: Instant::now() + Duration::from_secs(60),
                max_until: Instant::now() + Duration::from_secs(60),
            },
            gate: GrabGate {
                ema: band,
                ..GrabGate::default()
            },
            ..RobotState::default()
        };
        advance_grab(&mut waiting, &mut motor, &mut arm, false);
        assert!(
            matches!(waiting.grab_phase, GrabPhase::BackoffSettle { .. }),
            "观测窗未到期不该推进"
        );

        let mut expired = RobotState {
            grab_phase: GrabPhase::BackoffSettle {
                until: Instant::now() - Duration::from_millis(1),
                max_until: Instant::now() + Duration::from_secs(60),
            },
            gate: GrabGate {
                ema: band,
                ..GrabGate::default()
            },
            backoff_observed: 2,
            ..RobotState::default()
        };
        advance_grab(&mut expired, &mut motor, &mut arm, false);
        assert!(
            matches!(expired.grab_phase, GrabPhase::Turn),
            "落在可抓带内应进盲转"
        );

        // 观测窗到期但尚未采到任何新帧且未超 max_until:继续刹停等待,不盲目 Abort。
        let mut waiting_fresh = RobotState {
            grab_phase: GrabPhase::BackoffSettle {
                until: Instant::now() - Duration::from_millis(1),
                max_until: Instant::now() + Duration::from_millis(BACKOFF_SETTLE_MAX_MS),
            },
            ..RobotState::default()
        };
        advance_grab(&mut waiting_fresh, &mut motor, &mut arm, false);
        assert!(
            matches!(waiting_fresh.grab_phase, GrabPhase::BackoffSettle { .. }),
            "尚未看到新帧且未超 max_until 时不应提前误判 Abort"
        );
    }

    /// 盲转时间表:每段固定时长,段间静置,末尾留一段停稳再下爪。
    /// 旧实现把这套时序交给逐帧状态机推进,帧周期(~60ms,相机卡顿更久)
    /// 直接量化了脉冲长度 —— 同样的配置有时只转半截、有时一股脑转过去。
    #[test]
    fn blind_turn_plan_uses_fixed_duration_segments() {
        let cfg = config::Config::default();
        let plan = blind_turn_plan(&cfg);

        // 段序固定:转-停-转-停…-停。首段必须是转(否则先空等),末段必须是静置。
        assert_eq!(plan.first(), Some(&TurnStep::Drive(cfg.grab.grab_turn_ms)));
        assert_eq!(
            plan.last(),
            Some(&TurnStep::Settle(cfg.grab.grab_turn_gap_ms))
        );
        // 每段时长都取配置值,不掺任何"上一帧/下一帧"的量化。
        for step in &plan {
            match step {
                TurnStep::Drive(ms) => assert_eq!(*ms, cfg.grab.grab_turn_ms),
                TurnStep::Settle(ms) => assert_eq!(*ms, cfg.grab.grab_turn_gap_ms),
            }
        }
        // 有 count 次转就有 count 次停(段间 + 末尾各一次)。
        let count = cfg.grab.grab_turn_count.max(1) as usize;
        assert_eq!(plan.len(), count * 2);

        // 段数跟着 grab_turn_count 走。
        let mut more = cfg;
        more.grab.grab_turn_count = 4;
        assert_eq!(blind_turn_plan(&more).len(), 8);

        // 0 / 负数退化成一次:不能"转了但不抓"。
        let mut zero = cfg;
        zero.grab.grab_turn_count = 0;
        assert_eq!(
            blind_turn_plan(&zero),
            vec![
                TurnStep::Drive(cfg.grab.grab_turn_ms),
                TurnStep::Settle(cfg.grab.grab_turn_gap_ms),
            ]
        );
    }

    /// 整段盲转一次调用跑满全部计划时长 —— 脉冲长度由墙钟决定,
    /// 不随调用频次(帧节奏)伸缩。
    #[test]
    fn blind_turn_sequence_runs_whole_plan_in_one_call() {
        let cfg = config::Config::default();
        let turns = cfg.grab.grab_turn_count.max(1) as u64;
        let expected =
            Duration::from_millis(turns * (cfg.grab.grab_turn_ms + cfg.grab.grab_turn_gap_ms));
        let mut motor = Motor::mock();
        let start = Instant::now();
        blind_turn_sequence(&mut motor);
        assert!(
            start.elapsed() >= expected,
            "盲转必须一次性跑满 {expected:?},实际 {:?}",
            start.elapsed()
        );
    }

    /// RobotState 必须保持 Copy:主循环把它当值传递。
    #[test]
    fn robot_state_stays_copy() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<RobotState>();
    }

    #[test]
    fn approach_speed_grades_with_distance() {
        assert_eq!(approach_speed(0.05), CHASE_SPEED_FAR);
        assert_eq!(approach_speed(0.20), CHASE_SPEED_MID);
        assert_eq!(approach_speed(0.35), CHASE_SPEED_NEAR);
        // 已进入抓取距离:只对准,不再前进。
        assert_eq!(approach_speed(GRAB_AREA), 0);
        assert!(CHASE_SPEED_FAR > CHASE_SPEED_MID && CHASE_SPEED_MID > CHASE_SPEED_NEAR);
        // 最低档不能低于实测能推得动整车的量级(老 CHASE_SPEED = 20)。
        assert!(CHASE_SPEED_NEAR >= 20);
    }

    /// 抓取盲转方向把两轮目标镜像:`Left` 左转、`Right` 右转。
    #[test]
    fn grab_turn_direction_mirrors_wheels() {
        // Left:左轮回退、右轮前进 = 左转。
        assert_eq!(grab_turn_wheels(18, GrabTurnDirection::Left), (-18, 18));
        // Right:左右互换 = 右转。
        assert_eq!(grab_turn_wheels(18, GrabTurnDirection::Right), (18, -18));
        // 两种方向互为镜像,幅值不变(角速度大小不受方向影响)。
        let (l, r) = grab_turn_wheels(18, GrabTurnDirection::Left);
        let (rl, rr) = grab_turn_wheels(18, GrabTurnDirection::Right);
        assert_eq!((rl, rr), (r, l));
    }

    /// `[chassis] turn_reverse` 镜像所有闭环差的接线极性(追球/搜索/追桶,
    /// 见 `bucket.rs`);抓取盲转方向独立,由 `[grab] grab_turn_direction` 决定。
    #[test]
    fn turn_reverse_mirrors_closed_loops_not_blind_grab() {
        // 追球:球在左 (dir=-1)。默认极性不翻转 → 名义左转。
        assert_eq!(steer_turn(-1, TURN_PULSE_SPEED, 1), -TURN_PULSE_SPEED);
        // 通道反接 (polarity=-1) → 转向量镜像,经反接接线后物理仍朝球一侧。
        assert_eq!(steer_turn(-1, TURN_PULSE_SPEED, -1), TURN_PULSE_SPEED);
        // 幅值与极性无关,只改方向。
        assert_eq!(steer_turn(1, 12, -1).abs(), 12);
        // 抓取盲转不吃 turn_reverse:同一方向给出固定两轮目标,与极性开关无关。
        assert_eq!(grab_turn_wheels(18, GrabTurnDirection::Left), (-18, 18));
        assert_eq!(grab_turn_wheels(18, GrabTurnDirection::Right), (18, -18));
    }

    // ── 抓取门控:EMA + 滞回 + 时间窗 ────────────────────────────────

    /// 门控类测试的公共配置:触发线 0.30,带宽 10%(退出线 0.27),驻留 300ms。
    /// 不用全局默认值,免被常量调参带走。
    fn gate_cfg() -> config::Config {
        let mut cfg = config::Config::default();
        cfg.grab.grab_area = 0.30;
        cfg.grab.grab_area_max = 0.35;
        cfg.grab.grab_hysteresis_frac = 0.1;
        cfg.grab.grab_confirm_ms = 300;
        cfg.grab.area_filter_alpha = 0.4;
        cfg
    }

    /// 面积在阈值线 ±0.01 交替抖动:旧的"连续 5 帧原始面积 ≥ grab_area"硬计数永远
    /// 被抖动帧清零、永不抓取;EMA+滞回+时间窗驻留仍能在驻留到点后触发。
    /// 这条对旧计数实现是必失败回归。
    #[test]
    fn grab_gate_hysteresis_survives_area_jitter() {
        let cfg = gate_cfg();
        let t0 = Instant::now();
        let mut gate = GrabGate::default();
        let mut fired = false;
        for i in 0..16u64 {
            let raw = if i % 2 == 0 { 0.29 } else { 0.31 };
            gate.observe(raw, &cfg);
            if gate.step(true, &cfg, t0 + Duration::from_millis(i * 50)) {
                fired = true;
                break;
            }
        }
        assert!(fired, "面积交替抖动不应无限复位驻留计时");
        assert!(gate.engaged);
    }

    /// 驻留窗按时间不按帧数:同一面积序列,10fps 与 20fps 的触发时刻相对首次
    /// engage 都是 300ms 墙钟(旧帧数计数在 10fps 要 500ms、20fps 只要 250ms)。
    #[test]
    fn grab_gate_dwell_is_time_not_frame_based() {
        let cfg = gate_cfg();
        let t0 = Instant::now();
        for step_ms in [100u64, 50] {
            let mut gate = GrabGate::default();
            let mut fired_at = None;
            for i in 0..12u64 {
                gate.observe(0.35, &cfg);
                if gate.step(true, &cfg, t0 + Duration::from_millis(i * step_ms)) {
                    fired_at = Some(i * step_ms);
                    break;
                }
            }
            assert_eq!(
                fired_at,
                Some(300),
                "step={step_ms}ms 都应在 engage 后 300ms 触发"
            );
        }
    }

    /// 滞回:ema 跌不过 `grab_area - band` 就不退出 engage;跌出带宽才退出并清计时。
    #[test]
    fn grab_gate_disengages_below_hysteresis_band() {
        let cfg = gate_cfg();
        let t0 = Instant::now();
        let mut gate = GrabGate::default();
        gate.observe(0.31, &cfg);
        gate.step(true, &cfg, t0);
        assert!(gate.engaged);
        // 带内回落(0.29 > 0.27):仍 engaged。
        gate.observe(0.29, &cfg);
        gate.step(true, &cfg, t0 + Duration::from_millis(100));
        assert!(gate.engaged, "阈值带内抖动靠滞回保持 engage");
        // 持续低于退出线:退出并清掉驻留计时。
        for i in 0..3 {
            gate.observe(0.10, &cfg);
            gate.step(true, &cfg, t0 + Duration::from_millis(200 + i * 50));
        }
        assert!(!gate.engaged, "ema 跌过 grab_area - band 应退出");
        assert!(gate.since.is_none(), "退出后驻留计时应清零");
    }

    /// 门控已 engage 但还没居中时,直线段应停止前进:原地转等居中,
    /// 不能边等边蹭近,否则触发距离不再对应 grab_area。
    #[test]
    fn engaged_straight_holds_forward() {
        // 正常追球:直线段按面积分档前进。
        assert_eq!(straight_forward(0.10, false), approach_speed(0.10));
        assert_eq!(straight_forward(0.30, false), approach_speed(0.30));
        // engage 后,不管面积多大,直线段停住。
        assert_eq!(straight_forward(0.30, true), 0);
        assert_eq!(straight_forward(0.10, true), 0);
    }

    /// 球底贴出画面底边即判裁切;余量 BOTTOM_CLIP_PX 内算贴边。
    #[test]
    fn ball_bottom_clipped_boundary() {
        let mut d = Detection {
            bbox: Box2d {
                x: 320.0,
                y: 150.0,
                w: 300.0,
                h: 300.0,
            },
            ..Detection::default()
        }; // y2 = 300
        assert!(
            !ball_bottom_clipped(&d, 360),
            "框底远离底边、长宽等形不算裁切"
        );
        d.bbox.y = 208.0; // y2 = 358 = 360 - BOTTOM_CLIP_PX
        assert!(ball_bottom_clipped(&d, 360), "贴到余量线即算裁切");
        d.bbox.y = 207.0; // y2 = 357 < 358
        assert!(ball_bottom_clipped(&d, 360), "探进余量线以内同样算裁切");
        d.bbox.y = 205.0; // y2 = 355,距底边 5px > 4px 余量
        assert!(
            !ball_bottom_clipped(&d, 360),
            "余量外不判裁切,避免边缘抖动误触发"
        );
    }

    /// 长宽差信号:框被削矮(w−h 超 20px)时即使没贴到画面底边也算出镜头;
    /// 实测锚点:全框 303×295(差 8)不触发,裁切帧 395×339(差 56)触发。
    #[test]
    fn ball_clipped_by_aspect_distortion() {
        let mut d = Detection {
            bbox: Box2d {
                x: 320.0,
                y: 132.5,
                w: 303.0,
                h: 295.0,
            },
            ..Detection::default()
        }; // y2 = 280,armtest 最佳爪位,完整在框内
        assert!(
            !ball_bottom_clipped(&d, 360),
            "全框贴脸(差 8px)不该误触裁切判定"
        );
        d.bbox = Box2d {
            x: 320.0,
            y: 150.0,
            w: 395.0,
            h: 339.0,
        }; // y2 = 319,未贴底边,但 w−h = 56 > 20
        assert!(ball_bottom_clipped(&d, 360), "削矮畸变单独构成出镜头判定");
        d.bbox = Box2d {
            x: 320.0,
            y: 150.0,
            w: 300.0,
            h: 279.0,
        }; // w−h = 21,刚过阈值
        assert!(ball_bottom_clipped(&d, 360));
        d.bbox = Box2d {
            x: 320.0,
            y: 150.0,
            w: 300.0,
            h: 281.0,
        }; // w−h = 19,阈值内不触发
        assert!(!ball_bottom_clipped(&d, 360));
    }

    /// 启动爪子开合门控:默认关闭(0),显式设为正数才启用;`drive_for` 无中断跑满返回 true。
    #[test]
    fn startup_claw_gate_and_drive_for_complete() {
        let mut cfg = config::Config::default().arm;
        assert_eq!(cfg.startup_claw_cycles, 0);
        assert!(!should_startup_claw_cycles(&cfg));
        cfg.startup_claw_cycles = 3;
        assert!(should_startup_claw_cycles(&cfg));
        cfg.startup_claw_cycles = -1;
        assert!(!should_startup_claw_cycles(&cfg));

        let mut motor = Motor::mock();
        assert!(
            drive_for(&mut motor, -30, 30, 60),
            "无停止信号时 drive_for 应跑满时长并返回 true"
        );
    }

    /// 调试爪子开合默认关闭(直接进 Turn),显式开启 pre_grab_claw_cycles=2 时依次闭→开 × 2 后交接 Turn。
    #[test]
    fn pre_grab_claw_debug_runs_twice_then_hands_off() {
        let cfg = config::Config::default();
        assert_eq!(cfg.grab.pre_grab_claw_cycles, 0, "默认应关闭下爪前爪子调试开合");

        let mut robot = RobotState::default();
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());
        let t0 = Instant::now();
        start_grab(&mut robot, cfg.grab.grab_area, t0, &mut arm);
        assert!(
            matches!(robot.grab_phase, GrabPhase::Turn),
            "默认配置应跳过 PreGrabClaw 直接进 Turn,实得 {:?}",
            robot.grab_phase
        );

        // 验证开启 2 次时状态机仍能正确跑完并交接 Turn。
        let mut debug_robot = RobotState {
            area_ratio: cfg.grab.grab_area,
            grab_phase: GrabPhase::PreGrabClaw {
                remaining: 2,
                until: t0 + Duration::from_secs(1),
                closing: true,
            },
            ..RobotState::default()
        };
        let expire = |phase: &mut GrabPhase| {
            *phase = match *phase {
                GrabPhase::PreGrabClaw {
                    remaining, closing, ..
                } => GrabPhase::PreGrabClaw {
                    remaining,
                    until: Instant::now() - Duration::from_millis(10),
                    closing,
                },
                other => other,
            };
        };

        for (expected_rem, expected_closing) in [(2u8, false), (1u8, true), (1u8, false)] {
            expire(&mut debug_robot.grab_phase);
            advance_grab(&mut debug_robot, &mut motor, &mut arm, false);
            assert!(
                matches!(
                    debug_robot.grab_phase,
                    GrabPhase::PreGrabClaw {
                        remaining,
                        closing,
                        ..
                    } if remaining == expected_rem && closing == expected_closing
                ),
                "expected remaining={expected_rem} closing={expected_closing}, got {:?}",
                debug_robot.grab_phase
            );
        }
        expire(&mut debug_robot.grab_phase);
        advance_grab(&mut debug_robot, &mut motor, &mut arm, false);
        assert!(matches!(debug_robot.grab_phase, GrabPhase::Turn));
    }

    /// 已进入抓取距离(engaged)但球偏出 center_margin、仍落在 lane_break_px 以内时,
    /// 必须立即起修正脉冲转向,不能原地刹停死锁在 (center_margin, lane_break_px] 死区。
    #[test]
    fn engaged_unaligned_starts_correcting_inside_lane_break_deadzone() {
        // 滞回带内 ema=0.25 仍保持 engaged,此时 proximity_center_margin(640, 0.25)=75 < LANE_BREAK_PX(80)。
        let ema = 0.25;
        let margin = proximity_center_margin(W, ema);
        let offset = margin + 2;
        assert!(offset > margin && offset <= LANE_BREAK_PX);

        let mut robot = RobotState {
            gate: GrabGate {
                ema,
                engaged: true,
                ..GrabGate::default()
            },
            ..RobotState::default()
        };
        advance_steer_phase(&mut robot, offset, None, W, ema, Instant::now());
        assert!(
            matches!(robot.steer_phase, SteerPhase::Correcting { dir: 1, .. }),
            "engaged 且未居中时应立即转向对准,避免死区卡死"
        );
    }

    /// 门控已 engaged 但长时间未居中(如原地转静摩擦拧不动):超过 GRAB_ALIGN_TIMEOUT_MS
    /// 自动解除 engaged,允许车恢复带前进分量的差速对准,避免永久原地僵死。
    #[test]
    fn grab_gate_disengages_after_align_timeout() {
        let cfg = gate_cfg();
        let t0 = Instant::now();
        let mut gate = GrabGate::default();
        gate.observe(0.31, &cfg);
        assert!(!gate.step(false, &cfg, t0));
        assert!(gate.engaged);
        assert!(
            !gate.step(
                false,
                &cfg,
                t0 + Duration::from_millis(GRAB_ALIGN_TIMEOUT_MS - 100)
            )
        );
        assert!(gate.engaged, "超时前仍保持 engaged 对准");
        assert!(
            !gate.step(
                false,
                &cfg,
                t0 + Duration::from_millis(GRAB_ALIGN_TIMEOUT_MS)
            )
        );
        assert!(!gate.engaged, "超时后应主动解除 engaged 打破原地死锁");
        assert!(gate.unaligned_since.is_none());
    }

    /// 球框位于画面中上部时即使略扁(w−h > 20px)也不应误判为贴底裁切而触发后退。
    #[test]
    fn ball_bottom_clipped_ignores_squashed_box_high_in_frame() {
        let d = Detection {
            bbox: Box2d {
                x: 320.0,
                y: 100.0,
                w: 160.0,
                h: 120.0,
            },
            ..Detection::default()
        }; // y2 = 160 < 360 * 0.75 = 270, w - h = 40
        assert!(
            !ball_bottom_clipped(&d, 360),
            "远离底边时检测框略扁不应误触发贴脸后退"
        );
    }

    /// 近距居中直行连续停滞(静摩擦卡住)时触发温和助推,助推结束后进入冷却期;
    /// 正常前进(面积持续上涨)或 crawl_speed<=forward 时不得误触发。
    #[test]
    fn stall_kick_triggers_after_stalled_frames_and_respects_cooldown() {
        let mut robot = RobotState::default();
        let t0 = Instant::now();
        let fwd = 22;
        let crawl = 35;
        let area = 0.28; // >= 0.40 * 0.45

        // 正常面积上涨时不触发;若随后连续停滞 STALL_FRAMES_TRIGGER 帧则触发助推。
        assert_eq!(update_stall_kick(&mut robot, 0.22, fwd, crawl, t0), None);
        assert_eq!(
            update_stall_kick(
                &mut robot,
                0.26,
                fwd,
                crawl,
                t0 + Duration::from_millis(50)
            ),
            None
        );

        let mut now = t0 + Duration::from_millis(100);
        assert_eq!(update_stall_kick(&mut robot, area, fwd, crawl, now), None);
        for _ in 2..STALL_FRAMES_TRIGGER {
            now += Duration::from_millis(50);
            assert_eq!(update_stall_kick(&mut robot, area, fwd, crawl, now), None);
        }
        now += Duration::from_millis(50);
        assert_eq!(
            update_stall_kick(&mut robot, area, fwd, crawl, now),
            Some(crawl),
            "连续停滞达阈值应触发温和助推"
        );

        // 助推窗口内保持返回 crawl,窗口结束后进入冷却期返回 None。
        assert_eq!(
            update_stall_kick(
                &mut robot,
                area,
                fwd,
                crawl,
                now + Duration::from_millis(STALL_KICK_MS / 2)
            ),
            Some(crawl)
        );
        assert_eq!(
            update_stall_kick(
                &mut robot,
                area,
                fwd,
                crawl,
                now + Duration::from_millis(STALL_KICK_MS + 10)
            ),
            None
        );
        // 冷却期满后重新开始监测。
        assert_eq!(
            update_stall_kick(
                &mut robot,
                area,
                fwd,
                crawl,
                now + Duration::from_millis(STALL_KICK_MS + STALL_COOLDOWN_MS + 10)
            ),
            None
        );
        assert!(robot.stall_anchor_ema > 0.0);
    }

    /// 回归 logs/1215-2211.log 死循环:当相机视角导致球在 area=0.31(< grab_area=0.39)就触底裁切时,
    /// 居中球应直接通过 clipped_engaged 进入抓取确认并交接 PreGrabClaw → Turn 下爪,
    /// 而不是被踢进 Backoff 后退再 Abort 无限拉锯。
    #[test]
    fn clipped_centered_ball_engages_instead_of_backoff_loop() {
        let mut robot = RobotState::default();
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());
        // 模拟 640x360 中 area=0.31 且底边触底的网球(w=340, h=210 -> area=0.310, y2=358)。
        let det = Detection {
            bbox: Box2d {
                x: 300.0,
                y: 253.0,
                w: 340.0,
                h: 210.0,
            },
            score: 0.96,
            ..Detection::default()
        };
        let area = ball_area_ratio(&det, 640, 360);
        assert!(area > 0.30 && area < 0.32);
        assert!(area >= config::Config::default().grab.grab_area * CLIPPED_ENGAGE_RATIO);
        assert!(ball_bottom_clipped(&det, 360));

        // 第 1 帧:触发 clipped_engaged 并刹停,不得进入 GrabPhase::Backoff。
        handle_detections(&[det], None, 640, 360, None, &mut robot, &mut motor, &mut arm);
        assert!(robot.gate.engaged && robot.gate.clipped_engaged);
        assert!(matches!(robot.grab_phase, GrabPhase::Idle));

        // 持续居中刹停超过 grab_confirm_ms(默认 300ms):触发 start_grab 直接进 Turn。
        let cfg = config::Config::default();
        let t0 = Instant::now();
        assert!(!robot.gate.step(true, &cfg, t0));
        assert!(
            robot.gate.step(
                true,
                &cfg,
                t0 + Duration::from_millis(cfg.grab.grab_confirm_ms)
            ),
            "贴底居中球在滞回下沿(0.70*grab_area)之上应保持 engaged 并按时触发抓球"
        );
    }

    /// BackoffSettle 初始丢弃前 BACKOFF_DISCARD_FRAMES 帧惯性滞后旧帧,防止后退刹停瞬间误判仍太近。
    #[test]
    fn backoff_settle_discards_initial_stale_frames() {
        const { assert!(BACKOFF_DISCARD_FRAMES >= 1) };
        let mut robot = RobotState {
            grab_phase: GrabPhase::BackoffSettle {
                until: Instant::now() + Duration::from_secs(60),
                max_until: Instant::now() + Duration::from_secs(60),
            },
            ..RobotState::default()
        };
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());
        let stale_close = Detection {
            bbox: Box2d {
                x: 320.0,
                y: 200.0,
                w: 500.0,
                h: 300.0,
            },
            score: 0.95,
            ..Detection::default()
        };
        for _ in 0..BACKOFF_DISCARD_FRAMES {
            handle_detections(
                &[stale_close],
                None,
                640,
                360,
                None,
                &mut robot,
                &mut motor,
                &mut arm,
            );
        }
        assert_eq!(robot.backoff_discarded, BACKOFF_DISCARD_FRAMES);
        assert_eq!(robot.backoff_observed, 0);
        assert_eq!(robot.gate.ema, 0.0, "丢弃的惯性滞后旧帧不得污染 gate.ema");
        assert!(!robot.ball_clipped);

        // 第 BACKOFF_DISCARD_FRAMES + 1 帧开始正式观测。
        let fresh = Detection {
            bbox: Box2d {
                x: 320.0,
                y: 120.0,
                w: 200.0,
                h: 200.0,
            },
            score: 0.95,
            ..Detection::default()
        };
        handle_detections(
            &[fresh],
            None,
            640,
            360,
            None,
            &mut robot,
            &mut motor,
            &mut arm,
        );
        assert_eq!(robot.backoff_observed, 1);
        assert!(robot.gate.ema > 0.0);
        let _ = best_ball(&[stale_close]);
    }

    /// 回归 logs/akars-2026-12-15T22-35-00Z.log Run 2:远距 area=0.146 停滞也应触发静摩擦助推,
    /// 且 boost 脉冲在 engaged 未居中超过 600ms 后拉长到至少 220ms。
    #[test]
    fn far_chase_stall_and_engaged_align_escalation_break_deadlocks() {
        let mut robot = RobotState::default();
        let t0 = Instant::now();
        let area = 0.146; // 远小于旧版 0.45 * grab_area 门槛
        let fwd = CHASE_SPEED_FAR;
        let crawl = 80;
        assert_eq!(update_stall_kick(&mut robot, area, fwd, crawl, t0), None);
        let mut now = t0;
        for _ in 2..STALL_FRAMES_TRIGGER {
            now += Duration::from_millis(50);
            assert_eq!(update_stall_kick(&mut robot, area, fwd, crawl, now), None);
        }
        now += Duration::from_millis(50);
        assert_eq!(
            update_stall_kick(&mut robot, area, fwd, crawl, now),
            Some(crawl),
            "远距 area=0.146 连续停滞也必须触发脱困助推"
        );

        // engaged 未居中时的转向脉冲下限与 600ms 升档。
        let mut align_robot = RobotState::default();
        let base_t = Instant::now();
        align_robot.gate.engaged = true;
        align_robot.gate.ema = 0.39;
        // 模拟偏出 center_margin 但仍在车道死区内的偏差(旧版 pulse_ms=55ms 被硬刹卡死 45s)。
        let small_unaligned = -(proximity_center_margin(W, 0.39) + 5);
        advance_steer_phase(&mut align_robot, small_unaligned, None, W, 0.39, base_t);
        match align_robot.steer_phase {
            SteerPhase::Correcting { until, dir } => {
                assert_eq!(dir, -1);
                assert!(
                    until.saturating_duration_since(base_t)
                        >= Duration::from_millis(ENGAGED_ALIGN_MIN_PULSE_MS),
                    "engaged 对准脉冲不得退化为 55ms 短抽搐"
                );
            }
            other => panic!("期望 Correcting, 实得 {other:?}"),
        }

        // 超过 600ms 仍未居中:进入升档状态,下一段新起的对准脉冲下限升至 220ms。
        align_robot.steer_phase = SteerPhase::Straight;
        align_robot.gate.unaligned_since =
            Some(base_t - Duration::from_millis(GRAB_ALIGN_ESCALATE_MS + 50));
        assert!(engaged_align_boosted(&align_robot, base_t));
        let boost_start = Instant::now();
        advance_steer_phase(&mut align_robot, small_unaligned, None, W, 0.39, boost_start);
        match align_robot.steer_phase {
            SteerPhase::Correcting { until, .. } => {
                // advance_steer_phase 内部取 Instant::now() 略晚于 boost_start,允许 10ms 调度余量。
                assert!(
                    until.saturating_duration_since(boost_start)
                        + Duration::from_millis(10)
                        >= Duration::from_millis(ENGAGED_ALIGN_BOOST_PULSE_MS)
                );
            }
            other => panic!("期望升档 Correcting, 实得 {other:?}"),
        }
    }

    /// 回归 logs/akars-2026-12-15T22-35-00Z.log:1670-3365:
    /// 已 engaged 且未居中超过 GRAB_ALIGN_TIMEOUT_MS 时:
    /// - 偏差在放宽边界内(未居中但 <= relaxed_grab_margin)直接进入 Turn 抓球,打破 45s 死循环;
    /// - 偏差极大且贴底时转 Backoff 脱离,不再下帧立刻 re-engage。
    #[test]
    fn align_timeout_grabs_near_center_or_backs_off_far_clipped() {
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());
        let center_margin = proximity_center_margin(W, 0.394);
        let relaxed = relaxed_grab_margin(W);
        let near_cx = 320 - (center_margin + relaxed) / 2; // 严格大于 center_margin 且 <= relaxed
        let det_near = Detection {
            bbox: Box2d {
                x: near_cx as f32,
                y: 215.0,
                w: 312.0,
                h: 290.0, // y2 = 360 -> clipped
            },
            score: 0.94,
            ..Detection::default()
        };
        let mut robot = RobotState {
            gate: GrabGate {
                ema: 0.394,
                engaged: true,
                clipped_engaged: true,
                since: None,
                unaligned_since: Some(
                    Instant::now() - Duration::from_millis(GRAB_ALIGN_TIMEOUT_MS + 50),
                ),
            },
            ..RobotState::default()
        };
        handle_detections(
            &[det_near],
            None,
            640,
            360,
            None,
            &mut robot,
            &mut motor,
            &mut arm,
        );
        assert!(
            matches!(robot.grab_phase, GrabPhase::Turn),
            "近中心对准超时应直接进 Turn 抓球,实得 {:?}",
            robot.grab_phase
        );

        // 偏差极大(cx=120 -> offset=-200 > relaxed)且贴底:转 Backoff 而不是原地死循环。
        let det_far = Detection {
            bbox: Box2d {
                x: 120.0,
                y: 215.0,
                w: 312.0,
                h: 290.0,
            },
            score: 0.94,
            ..Detection::default()
        };
        let mut far_robot = RobotState {
            gate: GrabGate {
                ema: 0.394,
                engaged: true,
                clipped_engaged: true,
                since: None,
                unaligned_since: Some(
                    Instant::now() - Duration::from_millis(GRAB_ALIGN_TIMEOUT_MS + 50),
                ),
            },
            search_stall: MotionStallKick::default(),
            ..RobotState::default()
        };
        assert!(relaxed < 200);
        handle_detections(
            &[det_far],
            None,
            640,
            360,
            None,
            &mut far_robot,
            &mut motor,
            &mut arm,
        );
        assert!(
            matches!(far_robot.grab_phase, GrabPhase::Backoff),
            "大偏心贴底对准超时应 Backoff 脱离,实得 {:?}",
            far_robot.grab_phase
        );
        let _ = MotorConfig::default();
        let _ = STALL_KICK_MS;
        let _ = STALL_COOLDOWN_MS;
    }

    /// 调整角度前先检测是否过近:当 ema >= grab_area_max 且未居中时,不得起转向脉冲,
    /// 应保持 SteerPhase::Straight 先直线慢速倒车拉开距离。
    #[test]
    fn too_close_before_align_backs_off_slowly_instead_of_turning() {
        let mut robot = RobotState::default();
        let (mut motor, mut arm) = (Motor::mock(), Arm::mock());
        let det = Detection {
            bbox: Box2d {
                x: 200.0, // offset = -120(未居中,原本会触发左转调角)
                y: 210.0,
                w: 380.0,
                h: 350.0, // area = 0.578 > grab_area_max(0.55)
            },
            score: 0.96,
            ..Detection::default()
        };
        handle_detections(
            &[det],
            None,
            640,
            360,
            None,
            &mut robot,
            &mut motor,
            &mut arm,
        );
        assert!(
            matches!(robot.steer_phase, SteerPhase::Straight),
            "过近时应先直线慢退,不得进入 Correcting 转向"
        );
        assert_eq!(robot.too_close_frames, 1);
        assert!(!robot.gate.engaged);
    }

    /// 回归 logs/akars-2026-12-16T02-55-40Z.log:
    /// 中距追球且未居中(area=0.117, cx=402, offset=+82, engaged=false, centered=false)时,
    /// 若底盘落入静摩擦死区导致画面连续静止,即使未居中也必须触发 chase_stall 脱困助推,
    /// 不得永远停在 Correcting(L=33,R=13)↔Settling(L=23,R=23) 里不动。
    #[test]
    fn unaligned_chase_and_turn_stall_kicks_via_luma() {
        let mut robot = RobotState::default();
        let (mut motor, mut arm) = (Motor::mock_with_scale(50, 22), Arm::mock());
        let det = Detection {
            bbox: Box2d {
                x: 402.0, // offset = +82 > break_px
                y: 205.0,
                w: 170.0,
                h: 158.0, // area ≈ 0.117 (中距)
            },
            score: 0.94,
            ..Detection::default()
        };
        // 构造带水平条纹的静止帧与水平平移帧(640x360 Y 平面,避免对角平移整周期重合)。
        let make_frame = |shift_x: usize| -> Vec<u8> {
            let mut px = vec![80u8; 640 * 360];
            for y in 0..360 {
                for x in 0..640 {
                    let stripe = ((x + shift_x) / 40).is_multiple_of(2);
                    px[y * 640 + x] = if stripe { 210 } else { 30 };
                }
            }
            px
        };
        let static_frame = make_frame(0);
        let moving_frame = make_frame(40);

        // 1) 画面持续变化(车在动)时不得误触发 chase_stall 助推。
        for i in 0..(STALL_FRAMES_TRIGGER + 4) {
            let f = if i % 2 == 0 {
                &static_frame
            } else {
                &moving_frame
            };
            handle_detections(
                &[det],
                Some((&f[..], 640, 360)),
                640,
                360,
                Some(82),
                &mut robot,
                &mut motor,
                &mut arm,
            );
        }
        assert!(
            !robot.chase_stall.is_kicking(),
            "画面在动时不应误触发 chase_stall 助推"
        );

        // 2) 画面连续静止(未居中且在 Correcting/Settling/Straight 间循环)必须触发 chase_stall 助推。
        let mut kicked = false;
        for _ in 0..(STALL_FRAMES_TRIGGER + 6) {
            handle_detections(
                &[det],
                Some((&static_frame[..], 640, 360)),
                640,
                360,
                Some(82),
                &mut robot,
                &mut motor,
                &mut arm,
            );
            if robot.chase_stall.is_kicking() {
                kicked = true;
                break;
            }
        }
        assert!(
            kicked,
            "未居中追球连续静止帧必须触发 chase_stall 脱困助推,实得 {:?}",
            robot.chase_stall
        );
    }

    // ── 低置信度候选(识别门槛调低后) ────────────────────────────────────────

    /// 2m 远球:框只有 14×20 像素(logs/akars-2026-12-19T23:47:26Z.log)。
    fn far_ball(score: f32, x: f32) -> Detection {
        Detection {
            bbox: Box2d {
                x,
                y: 190.0,
                w: 14.0,
                h: 20.0,
            },
            score,
            ..Detection::default()
        }
    }

    /// 回归:搜索旋转中偶发的单帧低置信度噪声不能让车停下来等 8 帧(否则搜索转一段停一段);
    /// 两帧内再看到才采纳。
    #[test]
    fn weak_candidate_needs_to_be_seen_twice_within_three_frames() {
        let mut age = NO_RECENT_CANDIDATE;
        assert!(!confirm_weak_candidate(&mut age, true), "单帧不采纳");
        assert!(!confirm_weak_candidate(&mut age, false));
        assert!(!confirm_weak_candidate(&mut age, false));
        assert!(
            confirm_weak_candidate(&mut age, true),
            "前两帧内也见过 → 采纳"
        );
        // 中间空三帧就过期,要重新凑两帧。
        for _ in 0..3 {
            assert!(!confirm_weak_candidate(&mut age, false));
        }
        assert!(
            !confirm_weak_candidate(&mut age, true),
            "隔了三帧的单帧不采纳"
        );
        assert!(
            confirm_weak_candidate(&mut age, true),
            "紧接着再看到 → 采纳"
        );
    }

    /// 置信度够的检测照旧优先:一个又大又弱的误检挤不掉确凿的真球。
    #[test]
    fn confident_ball_wins_over_a_bigger_weak_candidate() {
        let confident = far_ball(0.6, 100.0);
        let weak_big = Detection {
            bbox: Box2d {
                x: 400.0,
                y: 100.0,
                w: 200.0,
                h: 200.0,
            },
            score: 0.4,
            ..Detection::default()
        };
        let both = [confident, weak_big];
        assert_eq!(best_ball(&both).unwrap().bbox.x, 100.0);
        assert_eq!(best_ball(&[weak_big]).unwrap().bbox.x, 400.0);
    }

    #[test]
    fn weak_ball_needs_two_frames_before_the_search_is_interrupted() {
        let mut robot = RobotState::default();
        let (mut motor, mut arm) = (Motor::mock_with_scale(100, 0), Arm::mock());
        let grace = config::Config::default().grab.lost_grace_frames;
        for _ in 0..=grace {
            handle_detections(&[], None, 640, 360, None, &mut robot, &mut motor, &mut arm);
        }
        assert!(robot.miss_count > grace, "已进入搜索");

        let weak = [far_ball(0.4, 516.0)];
        handle_detections(
            &weak, None, 640, 360, None, &mut robot, &mut motor, &mut arm,
        );
        assert!(robot.miss_count > grace, "单帧低置信度候选不打断搜索");

        handle_detections(
            &weak, None, 640, 360, None, &mut robot, &mut motor, &mut arm,
        );
        assert_eq!(robot.miss_count, 0, "两帧内再看到 → 采纳");
        assert!(
            motor.last_pwm.is_some_and(|(l, r)| l > 0 && r > 0),
            "采纳后起跑追球,实得 {:?}",
            motor.last_pwm
        );
    }

    // ── 搜索转完一圈后放慢 ───────────────────────────────────────────────────

    /// 搜索帧的间隔:实车约 19fps(logs/akars-2026-12-19T23:47:26Z.log)。
    const FRAME_MS: u64 = 52;
    /// 测试用全景的宽度:车转一圈,画面横向滚过这么多像素。
    const PANORAMA_W: usize = 4096;
    const PAN_H: usize = 64;
    /// 车每帧横移的像素(实车常速旋转一帧几十像素)。
    const PAN_STEP: usize = 60;

    /// 车转一圈看到的“全景”:每 4 像素一列随机亮度再做 12 像素的滑动平均(模糊过的墙和
    /// 物体),各行的对比度不同(远处亮、近处暗)。
    fn panorama() -> Vec<u8> {
        let mut x: u32 = 0x9E37_79B9;
        let mut rand = move || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            x >> 24
        };
        let blocks: Vec<u32> = (0..PANORAMA_W / 4).map(|_| rand()).collect();
        let mut pan = vec![0u8; PAN_H * PANORAMA_W];
        for y in 0..PAN_H {
            let gain = 60 + (y as u32 * 80) / PAN_H as u32;
            for i in 0..PANORAMA_W {
                let avg: u32 = (0..3)
                    .map(|b| blocks[(i / 4 + b) % blocks.len()])
                    .sum::<u32>()
                    / 3;
                pan[y * PANORAMA_W + i] = (40 + avg * gain / 100).min(255) as u8;
            }
        }
        pan
    }

    /// 车转过 `shift` 像素时相机看到的 640 宽画面。`blur` 是运动模糊的半宽(像素):车转起来
    /// 之后一帧的曝光里画面横移几十像素,就糊成这么宽的一道。
    fn pan_frame(pan: &[u8], shift: usize, blur: isize) -> Vec<u8> {
        let mut f = vec![0u8; PAN_H * 640];
        for y in 0..PAN_H {
            for x in 0..640 {
                let sum: u32 = (-blur..=blur)
                    .map(|d| {
                        let col =
                            ((x + shift) as isize + d).rem_euclid(PANORAMA_W as isize) as usize;
                        u32::from(pan[y * PANORAMA_W + col])
                    })
                    .sum();
                f[y * 640 + x] = (sum / (2 * blur as u32 + 1)) as u8;
            }
        }
        f
    }

    /// 起手头几帧车还没转开,画面不糊;之后每帧横移 [`PAN_STEP`] 像素,带运动模糊。
    fn search_frame(pan: &[u8], k: usize) -> Vec<u8> {
        let blur = if k < 3 { 0 } else { 6 };
        pan_frame(pan, k * PAN_STEP, blur)
    }

    fn pan_at(t0: Instant, frame: u64) -> Instant {
        t0 + Duration::from_millis(frame * FRAME_MS)
    }

    /// 车转回之前看过的朝向 = 转完一圈 → 放慢,只报一次;一圈之内(哪怕转了大半圈)不放慢。
    /// 回来时不一定正好有一帧落在起手的朝向上(一圈 68.3 帧),所以靠的是和一圈里的每一帧比。
    #[test]
    fn search_lap_counts_a_turn_when_the_view_returns() {
        let pan = panorama();
        let min_lap = Duration::from_millis(SEARCH_LAP_MIN_MS);
        let max_lap = Duration::from_millis(SEARCH_LAP_MAX_MS);
        let t0 = Instant::now();
        let mut lap = SearchLap::default();
        let lap_frames = (PANORAMA_W / PAN_STEP) as u64;
        let mut detected = None;
        for k in 0..lap_frames + 6 {
            let frame = search_frame(&pan, k as usize);
            let outcome = lap.step(
                Some((&frame, 640, PAN_H as i32)),
                pan_at(t0, k),
                min_lap,
                max_lap,
            );
            assert_ne!(outcome, LapOutcome::TimedOut, "第 {k} 帧远没到兜底时长");
            if outcome == LapOutcome::ViewReturned {
                detected = Some(k);
                break;
            }
            assert!(
                !lap.slow,
                "第 {k} 帧还没转完一圈(共 {lap_frames} 帧)就放慢了"
            );
        }
        let k = detected.expect("转回起手朝向应认出一圈");
        assert!(
            (lap_frames - 3..=lap_frames + 3).contains(&k),
            "应在转完一圈时认出,实得第 {k} 帧(一圈 {lap_frames} 帧)"
        );
        assert!(lap.slow);
        assert_eq!(lap.seen_len, 0, "认出来之后不用再记画面");

        let frame = search_frame(&pan, k as usize + 1);
        assert_eq!(
            lap.step(
                Some((&frame, 640, PAN_H as i32)),
                pan_at(t0, k + 1),
                min_lap,
                max_lap
            ),
            LapOutcome::None,
            "已经放慢,不再报"
        );
    }

    /// 碰巧和某一帧很像的孤立画面不算转完一圈:要前后连续两帧依次对上之前的前后两帧。
    #[test]
    fn search_lap_ignores_a_single_look_alike_frame() {
        let pan = panorama();
        let min_lap = Duration::from_millis(SEARCH_LAP_MIN_MS);
        let max_lap = Duration::from_millis(SEARCH_LAP_MAX_MS);
        let t0 = Instant::now();
        let mut lap = SearchLap::default();
        let n = 45;
        for k in 0..n {
            let frame = search_frame(&pan, k);
            let outcome = lap.step(
                Some((&frame, 640, PAN_H as i32)),
                pan_at(t0, k as u64),
                min_lap,
                max_lap,
            );
            assert_eq!(outcome, LapOutcome::None);
        }
        // 当前画面和第 15 帧一模一样,但它的前一帧(第 44 帧)对不上第 14 帧。
        let look_alike = search_frame(&pan, 15);
        assert_eq!(
            lap.step(
                Some((&look_alike, 640, PAN_H as i32)),
                pan_at(t0, n as u64),
                min_lap,
                max_lap
            ),
            LapOutcome::None,
            "孤立的一帧对上不算"
        );
        assert!(!lap.slow);
        // 紧接着又一帧对上(第 16 帧):前后两帧依次对上 → 认出一圈。
        let next = search_frame(&pan, 16);
        assert_eq!(
            lap.step(
                Some((&next, 640, PAN_H as i32)),
                pan_at(t0, n as u64 + 1),
                min_lap,
                max_lap
            ),
            LapOutcome::ViewReturned
        );
        assert!(lap.slow);
    }

    /// 车没转(画面静止)时即使和 1.5s 前一模一样也不算一圈 —— 那是卡住了,不是转回来了;
    /// 到兜底时长才按一圈算。
    #[test]
    fn search_lap_falls_back_to_time_when_the_car_is_stuck() {
        let pan = panorama();
        let frame = search_frame(&pan, 0);
        let min_lap = Duration::from_millis(SEARCH_LAP_MIN_MS);
        let max_lap = Duration::from_millis(SEARCH_LAP_MAX_MS);
        let t0 = Instant::now();
        let mut lap = SearchLap::default();
        let frames = SEARCH_LAP_MAX_MS / FRAME_MS;
        for k in 0..frames {
            assert_eq!(
                lap.step(
                    Some((&frame, 640, PAN_H as i32)),
                    pan_at(t0, k),
                    min_lap,
                    max_lap
                ),
                LapOutcome::None,
                "第 {k} 帧车没动,不能认圈"
            );
        }
        assert!(!lap.slow);
        assert_eq!(
            lap.step(
                Some((&frame, 640, PAN_H as i32)),
                t0 + max_lap,
                min_lap,
                max_lap
            ),
            LapOutcome::TimedOut
        );
        assert!(lap.slow);
    }

    /// 拿不到画面像素的帧(取帧失败)同样按兜底时长认圈。
    #[test]
    fn search_lap_falls_back_to_time_without_pixels() {
        let min_lap = Duration::from_millis(SEARCH_LAP_MIN_MS);
        let max_lap = Duration::from_millis(SEARCH_LAP_MAX_MS);
        let t0 = Instant::now();
        let mut lap = SearchLap::default();
        assert_eq!(lap.step(None, t0, min_lap, max_lap), LapOutcome::None);
        assert_eq!(
            lap.step(
                None,
                t0 + max_lap - Duration::from_millis(1),
                min_lap,
                max_lap
            ),
            LapOutcome::None
        );
        assert_eq!(
            lap.step(None, t0 + max_lap, min_lap, max_lap),
            LapOutcome::TimedOut
        );
        assert!(lap.slow);
    }

    #[test]
    fn slow_turn_speed_is_clamped_to_the_first_lap_speed() {
        let mut chassis = config::ChassisConfig::default();
        assert_eq!(
            slow_turn_speed(&chassis),
            chassis.idle_speed,
            "缺省 = 第一圈速度:外侧轮照原速,靠绕内侧轮转把整体转速放慢"
        );
        chassis.search_slow_speed = 0;
        assert_eq!(slow_turn_speed(&chassis), 1, "至少给一点速度");
        chassis.search_slow_speed = chassis.idle_speed + 50;
        assert_eq!(
            slow_turn_speed(&chassis),
            chassis.idle_speed,
            "慢速圈不该比第一圈快"
        );
    }

    #[test]
    fn search_command_switches_to_the_slow_pivot_after_the_first_lap() {
        let mut chassis = config::ChassisConfig::default();
        chassis.idle_speed = 42;
        chassis.search_slow_speed = 38;
        let mut lap = SearchLap::default();
        assert_eq!(
            search_command(&lap, &chassis),
            (42, false),
            "第一圈:原地转,常速"
        );
        lap.slow = true;
        assert_eq!(
            search_command(&lap, &chassis),
            (38, true),
            "慢速圈:绕内侧轮转,外侧轮 38"
        );
        lap.pivot_failed = true;
        assert_eq!(
            search_command(&lap, &chassis),
            (42, false),
            "绕轮转放弃后:原地转,常速"
        );
    }

    #[test]
    fn search_wheels_pivot_about_the_inner_wheel_in_the_slow_lap() {
        // 第一圈:两轮对转,与原来的“速度 × 极性”一致。
        assert_eq!(search_wheels(42, true, false, false), (42, -42));
        assert_eq!(search_wheels(42, false, false, false), (-42, 42));
        assert_eq!(search_wheels(42, true, false, true), (-42, 42));
        assert_eq!(search_wheels(42, false, false, true), (42, -42));
        // 慢速圈:内侧轮停住,外侧轮照原速。
        assert_eq!(
            search_wheels(42, true, true, false),
            (42, 0),
            "右转:左轮(外侧)转,右轮停"
        );
        assert_eq!(
            search_wheels(42, false, true, false),
            (0, 42),
            "左转:右轮(外侧)转,左轮停"
        );
        // 左右通道反接:要停的是物理上的内侧轮,所以是交换两个通道而不是变号。
        assert_eq!(search_wheels(42, true, true, true), (0, 42));
        assert_eq!(search_wheels(42, false, true, true), (42, 0));
    }

    /// 第一圈(两轮对转)也触发过脱困助推 = 画面没特征或地面涩,慢速圈助推不怪绕轮转;
    /// 第一圈一次都没助推、慢速圈却助推了,才是绕内侧轮转转不动 —— 放弃它,改回原地转,
    /// 并且之后(确凿看到球后重新搜)也不再试。
    #[test]
    fn slow_turn_is_given_up_only_when_the_first_lap_did_not_need_kicks() {
        let mut lap = SearchLap::default();
        assert!(!lap.note_kick(true));
        assert!(!lap.note_kick(true), "同一次助推的后几帧不重复计数");
        assert!(!lap.note_kick(false));
        assert!(!lap.note_kick(true));
        assert!(!lap.note_kick(false));
        assert_eq!(lap.first_lap_kicks, 2);
        assert!(!lap.pivots(), "还在第一圈");
        lap.slow = true;
        assert!(lap.pivots());
        assert!(!lap.note_kick(true), "第一圈也助推过:不怪绕轮转");
        assert!(lap.pivots());

        let mut lap = SearchLap::default();
        lap.slow = true;
        assert!(lap.pivots());
        assert!(lap.note_kick(true), "绕轮转转不动:这一刻改回原地转");
        assert!(!lap.pivots());
        assert!(!lap.note_kick(true), "只报一次");

        lap.restart();
        assert!(!lap.slow, "确凿看到球后重新丢:从常速第一圈扫起");
        assert_eq!(lap.first_lap_kicks, 0);
        lap.slow = true;
        assert!(!lap.pivots(), "绕轮转转不动过:下次也不再试");
        assert!(!lap.note_kick(true));
    }

    /// 回归 logs/akars-2026-12-19T23:46:24Z.log:搜索必须连续旋转,一帧都不刹停;
    /// 转完一圈还没找到 → 之后绕内侧轮慢慢转;绕轮转卡住 → 改回原地转;确凿看到球才清回常速。
    #[test]
    fn lost_search_spins_every_frame_and_slows_after_a_full_turn() {
        let mut robot = RobotState::default();
        let (mut motor, mut arm) = (Motor::mock_with_scale(100, 0), Arm::mock());
        // ball_cx = 0:球最后出现在左边 → 向左搜。
        let idle = config::Config::default().chassis.idle_speed;
        let pwm = motor.effective_pwm(idle) as i16;
        let pan = panorama();
        let search = |robot: &mut RobotState, motor: &mut Motor, arm: &mut Arm, frame: &[u8]| {
            handle_detections(
                &[],
                Some((frame, 640, PAN_H as i32)),
                640,
                PAN_H as i32,
                None,
                robot,
                motor,
                arm,
            )
        };
        let grace = config::Config::default().grab.lost_grace_frames;
        let first = search_frame(&pan, 0);
        for _ in 0..=grace {
            search(&mut robot, &mut motor, &mut arm, &first);
        }
        assert!(robot.miss_count > grace, "已进入搜索");

        // 第一圈:每一帧都在两轮对转,没有任何一帧刹停。
        let lap_frames = PANORAMA_W / PAN_STEP;
        for k in 0..lap_frames - 2 {
            let frame = search_frame(&pan, k);
            search(&mut robot, &mut motor, &mut arm, &frame);
            assert_eq!(motor.last_pwm, Some((-pwm, pwm)), "第 {k} 帧");
            assert!(!robot.search_lap.slow, "第一圈常速");
        }
        // 测试里帧来得比实车快得多:把起手时刻往前挪,记下的画面就算成 2s 前的了。
        let backdate = Duration::from_millis(SEARCH_LAP_MIN_MS + 500);
        robot.search_lap.started = robot.search_lap.started.map(|t| t - backdate);
        // 转回起手朝向:认出一圈 → 之后绕内侧轮转,照样每帧都在转。
        for k in lap_frames - 2..lap_frames + 4 {
            let frame = search_frame(&pan, k);
            search(&mut robot, &mut motor, &mut arm, &frame);
            let expected = if robot.search_lap.slow {
                (0, pwm)
            } else {
                (-pwm, pwm)
            };
            assert_eq!(motor.last_pwm, Some(expected), "第 {k} 帧");
        }
        assert!(robot.search_lap.slow, "转完一圈应放慢");
        assert_eq!(
            motor.last_pwm,
            Some((0, pwm)),
            "向左搜:左轮(内侧)停,右轮照原速"
        );

        // 慢速圈里车卡住(画面连续静止)→ 脱困助推,并判定绕轮转转不动:改回两轮对转。
        let stuck = search_frame(&pan, 0);
        let mut gave_up_at = None;
        for i in 0..STALL_FRAMES_TRIGGER as usize + 2 {
            search(&mut robot, &mut motor, &mut arm, &stuck);
            if !robot.search_lap.pivots() {
                gave_up_at = Some(i);
                break;
            }
        }
        let i = gave_up_at.expect("画面静止应触发脱困助推并放弃绕轮转");
        assert!(i > 0, "静止若干帧后才助推,实得第 {i} 帧");
        let (l, r) = motor.last_pwm.unwrap();
        assert!(
            l < 0 && r > pwm,
            "这一帧两轮对转、且是助推速度,实得 {l}/{r}(常速 {pwm})"
        );
        assert!(robot.search_lap.slow, "仍在慢速圈(只是不再绕轮转)");

        // 低置信度候选不清圈数(多半就是那颗难认的远球);置信度够的球才清。
        let weak = [far_ball(0.4, 516.0)];
        handle_detections(
            &weak, None, 640, 360, None, &mut robot, &mut motor, &mut arm,
        );
        handle_detections(
            &weak, None, 640, 360, None, &mut robot, &mut motor, &mut arm,
        );
        assert!(robot.search_lap.slow);
        let confident = [far_ball(0.9, 300.0)];
        handle_detections(
            &confident, None, 640, 360, None, &mut robot, &mut motor, &mut arm,
        );
        assert!(
            !robot.search_lap.slow,
            "确凿看到球:下次丢球从常速第一圈扫起"
        );
        assert!(robot.search_lap.pivot_failed, "绕轮转转不动过:下次也不再试");
    }

    // ── 持球趋近时看路上的球 ─────────────────────────────────────────────

    fn ball_at(x: f32, y: f32, w: f32, h: f32, score: f32) -> Detection {
        Detection {
            bbox: Box2d { x, y, w, h },
            cls: 0,
            score,
            batch_idx: 0,
        }
    }

    /// 持球趋近时挑路上的球:取最近的(面积最大)、置信度够的那颗。爪里那颗(画面底部正中、
    /// 又大,框底贴着画面底边)和太远的都不算。
    #[test]
    fn ball_obstacle_is_the_nearest_ball_that_is_not_the_carried_one() {
        let far = ball_at(100.0, 150.0, 30.0, 30.0, 0.9);
        let near = ball_at(200.0, 150.0, 60.0, 60.0, 0.7);
        let carried = ball_at(330.0, 330.0, 300.0, 90.0, 0.9); // 框底在画面外
        let want = crate::bucket::BallObstacle {
            area_ratio: 60.0 * 60.0 / (640.0 * 360.0),
            cx: 200,
        };
        assert_eq!(ball_obstacle(&[carried, far, near], 640, 360), Some(want));
        assert_eq!(ball_obstacle(&[carried], 640, 360), None, "只剩爪里那颗");

        // 置信度不够、或者太远(1.5m 外)的不算。
        let weak = ball_at(300.0, 150.0, 40.0, 40.0, 0.4);
        let tiny = ball_at(300.0, 150.0, 10.0, 10.0, 0.9);
        assert_eq!(ball_obstacle(&[weak, tiny], 640, 360), None);

        // 又大又居中、框底没贴底(球被抬起来了一点):也是爪里那颗。同样大小偏在一边才是路上的球。
        let lifted = ball_at(325.0, 190.0, 300.0, 250.0, 0.9); // 框底 315,离底边 45px
        assert_eq!(ball_obstacle(&[lifted], 640, 360), None);
        let beside = ball_at(80.0, 190.0, 300.0, 250.0, 0.9);
        assert!(ball_obstacle(&[beside], 640, 360).is_some());
    }

    // ── 往球走:远、中距段放大 PWM 满量程 ─────────────────────────────────

    /// 远、中距段用追球专用的 PWM 缩放;近距档(最后一段)和下爪对准段不动。
    #[test]
    fn chase_pwm_scale_applies_to_far_and_mid_only() {
        let mut chassis = config::ChassisConfig::default(); // 远 < 0.15 ≤ 中 < 0.30
        let motor = Motor::mock_with_scale(50, 22);
        assert_eq!(
            chase_pwm_scale(0.05, &chassis, &motor),
            50,
            "没配:沿用全局缩放"
        );
        chassis.chase_speed_scale = Some(60);
        assert_eq!(chase_pwm_scale(0.05, &chassis, &motor), 60, "远距档放大");
        assert_eq!(chase_pwm_scale(0.20, &chassis, &motor), 60, "中距档放大");
        assert_eq!(chase_pwm_scale(0.35, &chassis, &motor), 50, "近距档原样");
        assert_eq!(
            chase_pwm_scale(chassis.chase_mid_area, &chassis, &motor),
            50,
            "刚进近距档就不再放大"
        );
        assert_eq!(
            chase_pwm_scale(0.45, &chassis, &motor),
            50,
            "下爪对准段原样"
        );
        chassis.chase_speed_scale = Some(0);
        assert_eq!(chase_pwm_scale(0.05, &chassis, &motor), 50, "0 = 不放大");
        chassis.chase_speed_scale = Some(-3);
        assert_eq!(chase_pwm_scale(0.05, &chassis, &motor), 50, "负数 = 不放大");
        chassis.chase_speed_scale = Some(250);
        assert_eq!(chase_pwm_scale(0.05, &chassis, &motor), 100, "最多 100%");
    }

    /// 远距段真按放大的缩放输出。
    #[test]
    fn servo_step_outputs_more_pwm_in_the_far_zone() {
        let mut robot = RobotState::default();
        let mut motor = Motor::mock_with_scale(50, 22);
        // 缺省远距档速度 40 → 映射 52:全局缩放 50% 下是 26%,满量程放大到 60% 就是 31%。
        servo_step(
            0, None, None, 640, 0.05, false, true, &mut robot, &mut motor, 60,
        );
        assert_eq!(motor.last_pwm, Some((31, 31)));
        servo_step(
            0, None, None, 640, 0.05, false, true, &mut robot, &mut motor, 50,
        );
        assert_eq!(motor.last_pwm, Some((26, 26)), "换回全局缩放就是原来的输出");
    }

    // ── 搜索第一圈:最短一圈 ───────────────────────────────────────────────

    /// 第一圈转得比 `search_lap_min_ms` 还快时:认圈只拿“至少这么久之前”的画面来比,所以要等
    /// 第二圈转回来才认得出;把 `search_lap_min_ms` 调小,第一圈转回来就认。
    #[test]
    fn fast_first_lap_is_recognised_on_its_first_return_only_if_min_lap_allows() {
        // 一帧横移 160px(实车常速是几十像素):一圈 25.6 帧 × 52ms ≈ 1.33s,比缺省的
        // 最短一圈 1.5s 还短。
        const FAST_STEP: usize = 160;
        let pan = panorama();
        let max_lap = Duration::from_millis(SEARCH_LAP_MAX_MS);
        let lap_frames = PANORAMA_W / FAST_STEP;
        let first_return = |min_lap: Duration| {
            let mut lap = SearchLap::default();
            let t0 = Instant::now();
            for k in 0..3 * lap_frames {
                let blur = if k < 3 { 0 } else { 8 };
                let frame = pan_frame(&pan, k * FAST_STEP, blur);
                let outcome = lap.step(
                    Some((&frame, 640, PAN_H as i32)),
                    pan_at(t0, k as u64),
                    min_lap,
                    max_lap,
                );
                if outcome == LapOutcome::ViewReturned {
                    return k;
                }
                assert_ne!(outcome, LapOutcome::TimedOut, "第 {k} 帧远没到兜底时长");
            }
            panic!("三圈之内应认出一圈(一圈 {lap_frames} 帧)");
        };
        let soon = first_return(Duration::from_millis(600));
        assert!(
            (lap_frames - 2..=lap_frames + 3).contains(&soon),
            "最短一圈 0.6s:第一圈转回来就认,实得第 {soon} 帧(一圈 {lap_frames} 帧)"
        );
        let late = first_return(Duration::from_millis(SEARCH_LAP_MIN_MS));
        assert!(
            (2 * lap_frames - 1..=2 * lap_frames + 4).contains(&late),
            "最短一圈 1.5s:要等第二圈转回来才认,实得第 {late} 帧(一圈 {lap_frames} 帧)"
        );
    }
}
