//! 运行时控制参数:底盘运动、抓取时序、机械臂姿势、电机映射。
//!
//! 这些参数过去写死在 `robot.rs` / `arm.rs` 的 `const` 上,改一次就得重新编译。
//! 现在把它们外置到一份 TOML 配置(板端默认 `/root/akars.toml`),启动时读一次并
//! 装进全局 [`OnceLock`];调参只改配置文件、不用重编译。
//!
//! 设计要点:
//! - 默认值直接取自 `robot.rs` / `arm.rs` / `bucket.rs` 里原来的 `const`(单一真值来
//!   源),所以文件缺失、解析失败或字段缺省时逐项回退,行为与旧版本完全一致。
//! - 目标桶色只暴露颜色名(`[bucket] bucket_color = "blue"`);色相窗口、饱和度/亮度
//!   下限这些检测内情留在 `bucket.rs` 的预设表里,不摆到配置文件上。
//! - 控制函数通过 [`get`] 读取,不改签名;[`get`] 在未 [`init`] 时返回默认值,
//!   因此单元测试无需初始化即可确定性地跑到默认参数上。

use crate::arm::{
    ANGLE_MAX, GRAB_CLOSE_TOLERANCE_DEG, GRAB_VERIFY, ID2_ANGLE_CLOSE, ID2_ANGLE_OPEN, PULSE_MAX,
    PULSE_MIN, SERVO0_GRAB, SERVO0_LIFT, SERVO0_READY, SERVO1_GRAB, SERVO1_LIFT, SERVO1_READY,
    STARTUP_CLAW_CYCLES, STARTUP_CLAW_HOLD_MS,
};
use crate::bucket::{
    BUCKET_APPROACH_SPD, BUCKET_APPROACH_SPD_FAR, BUCKET_AREA_BRAKE, BUCKET_AREA_DEPOSIT,
    BUCKET_AVOID_CLEARANCE_CM, BUCKET_AVOID_HOLD_MS, BUCKET_AVOID_MAX_MS, BUCKET_BRAKE_MS,
    BUCKET_BRAKE_SPD, BUCKET_CENTER_DEAD_ZONE, BUCKET_CONFIRM_CNT, BUCKET_DEPOSIT_BACKOFF_MS,
    BUCKET_DEPOSIT_MS, BUCKET_HOME_MS, BUCKET_K_TURN, BUCKET_LOST_FRAMES, BUCKET_MAX_BIAS,
    BUCKET_MIN_AREA_FULLRES, BUCKET_SEARCH_SPD, BUCKET_WALL_BACKOFF_MS, BUCKET_WALL_CRASH_MS,
};
use crate::motor::MotorConfig;
use crate::robot::{
    AREA_FILTER_ALPHA, BACKWARD_SPEED, BRAKE_TRAVEL_MARGIN, CENTER_MARGIN, CHASE_FAR_AREA,
    CHASE_MID_AREA, CHASE_SPEED_FAR, CHASE_SPEED_MID, CHASE_SPEED_NEAR, CORRECT_SETTLE_MS,
    CRAWL_SPEED, GRAB_ADJUST_MS, GRAB_AREA, GRAB_AREA_MAX, GRAB_AREA_TOL, GRAB_BACKOFF_MS,
    GRAB_CLOSE_MS, GRAB_CONFIRM_MS, GRAB_HOME_MS, GRAB_HYSTERESIS_FRAC, GRAB_RELEASE_MS,
    GRAB_TURN_COUNT, GRAB_TURN_GAP_MS, GRAB_TURN_MS, GRAB_TURN_SPEED, IDLE_SPEED, LANE_BREAK_PX,
    LOST_GRACE_FRAMES, MARGIN_PROXIMITY_GAIN, PRE_GRAB_CLAW_CYCLES, PRE_GRAB_CLAW_HOLD_MS,
    PROXIMITY_DAMP_MIN, REFERENCE_FRAME_WIDTH, SEARCH_LAP_MAX_MS, SEARCH_LAP_MIN_MS,
    TURN_INPLACE_AREA, TURN_PULSE_GAIN_MS, TURN_PULSE_MAX_MS, TURN_PULSE_MIN_MS, TURN_PULSE_SPEED,
    TURN_PULSE_SPEED_DIFF,
};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::OnceLock;

/// 底盘运动参数:直线锁定、修正脉冲、接近速度分级、搜索/后退等。
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct ChassisConfig {
    /// 参考帧宽度,像素类阈值以此为基准按分辨率缩放。
    pub reference_frame_width: f32,
    /// 基础中心死区(像素,基于 reference_frame_width)。
    pub center_margin: i32,
    /// 中心死区随接近放大的系数。
    pub margin_proximity_gain: f32,
    /// 车道滞环的跑偏判定阈值(像素)。
    pub lane_break_px: i32,
    /// 原地转修正脉冲的转向幅值(角速度)。
    pub turn_pulse_speed: i32,
    /// 差速段(远处)修正脉冲的转向幅值,比原地转轻一档。
    pub turn_pulse_speed_diff: i32,
    /// 修正脉冲时长增益:时长 = 增益 × 归一化偏差 × 接近阻尼。
    pub turn_pulse_gain_ms: f32,
    /// 修正脉冲时长下限(克服静摩擦的最短时长)。
    pub turn_pulse_min_ms: u64,
    /// 修正脉冲时长上限。
    pub turn_pulse_max_ms: u64,
    /// 脉冲后的静置时长(相位裕度,等转动惯性停稳)。
    pub correct_settle_ms: u64,
    /// 预测刹车的收油余量(以“一帧行程”为单位)。
    pub brake_travel_margin: f32,
    /// 接近阻尼下限:球越近脉冲压得越短,此处为下限。
    pub proximity_damp_min: f32,
    /// 原地转的面积阈值:area_ratio ≥ 此值时丢掉前进分量。
    pub turn_inplace_area: f32,
    /// 远/中分级的面积阈值:小于此值用 FAR 档。
    pub chase_far_area: f32,
    /// 中/近分级的面积阈值:小于此值用 MID 档。
    pub chase_mid_area: f32,
    /// 远处接近速度。
    pub chase_speed_far: i32,
    /// 中处接近速度。
    pub chase_speed_mid: i32,
    /// 近处接近速度(实测能推得动整车的最低档以上)。
    pub chase_speed_near: i32,
    /// 追球远、中距段专用的 PWM 满量程缩放(百分比)。逻辑速度最大只能到 100,在全局
    /// `[motor] speed_scale`(如 50%)下远距档加上修正差速正好顶到上限,光调大速度数字提不动;
    /// 单独给远、中距段一个更大的缩放就能继续提速。只在面积比还没到 `chase_mid_area` 时
    /// 生效:近距档、下爪对准、后退、搜索都还是全局缩放 —— 那些是按它标定的。
    /// 缺省(不写)沿用全局缩放。
    pub chase_speed_scale: Option<i32>,
    /// 丢球后原地慢转搜索的速度。
    pub idle_speed: i32,
    /// 太近时的后退速度。
    pub backward_speed: i32,
    /// 全局转向极性:轮子通道与物理左右反接的底盘置 true。
    ///
    /// 一个开关同时翻转所有闭环差的左右方向:追球修正、丢球搜索、追桶趋近、
    /// 找桶旋转(接线反接补偿),让同一种补偿一致生效;正常接线保持 false。
    /// 抓取盲转方向由 `[grab] grab_turn_direction` 单独指定,不随本开关走。
    pub turn_reverse: bool,
    /// 近距居中直行被静摩擦卡住时的温和助推速度(0 表示禁用助推)。
    pub crawl_speed: i32,
    /// 丢球搜索转完一圈还没找到球时,慢速圈里外侧轮的速度:内侧轮停住,车绕内侧轮转。
    ///
    /// 搜索是连续旋转、不停顿;远处的小球常速下带运动模糊识别不到,所以转完一圈放慢再扫。
    /// 放慢靠的是绕内侧轮转(整体转速约为两轮对转的一半),不是压低 PWM —— 那会掉进静摩擦死区。
    /// 缺省等于 `idle_speed`:外侧轮照第一圈的速度转。实际值夹在 1 到 `idle_speed` 之间。
    /// 绕内侧轮转要是转不动(触发了脱困助推而第一圈没有),自动改回两轮对转。
    pub search_slow_speed: i32,
    /// 搜索起手后这么久之内不认"转完一圈":只拿至少这么久之前的画面来比,免得把刚转开的
    /// 画面当成转回来。第一圈转得比它还快时,认圈要等到第二圈转回来才发生 —— 第一圈提速后
    /// 可以把它调小(不要低于几百毫秒:车起步那一下还没转开,画面和起手时几乎一样)。
    pub search_lap_min_ms: u64,
    /// 搜索兜底:搜了这么久还没认出"转完一圈"(对着白墙、空地,画面没特征),也按一圈算并放慢。
    pub search_lap_max_ms: u64,
}

impl Default for ChassisConfig {
    fn default() -> Self {
        Self {
            reference_frame_width: REFERENCE_FRAME_WIDTH,
            center_margin: CENTER_MARGIN,
            margin_proximity_gain: MARGIN_PROXIMITY_GAIN,
            lane_break_px: LANE_BREAK_PX,
            turn_pulse_speed: TURN_PULSE_SPEED,
            turn_pulse_speed_diff: TURN_PULSE_SPEED_DIFF,
            turn_pulse_gain_ms: TURN_PULSE_GAIN_MS,
            turn_pulse_min_ms: TURN_PULSE_MIN_MS,
            turn_pulse_max_ms: TURN_PULSE_MAX_MS,
            correct_settle_ms: CORRECT_SETTLE_MS,
            brake_travel_margin: BRAKE_TRAVEL_MARGIN,
            proximity_damp_min: PROXIMITY_DAMP_MIN,
            turn_inplace_area: TURN_INPLACE_AREA,
            chase_far_area: CHASE_FAR_AREA,
            chase_mid_area: CHASE_MID_AREA,
            chase_speed_far: CHASE_SPEED_FAR,
            chase_speed_mid: CHASE_SPEED_MID,
            chase_speed_near: CHASE_SPEED_NEAR,
            chase_speed_scale: None,
            idle_speed: IDLE_SPEED,
            backward_speed: BACKWARD_SPEED,
            turn_reverse: false,
            crawl_speed: CRAWL_SPEED,
            search_slow_speed: IDLE_SPEED,
            search_lap_min_ms: SEARCH_LAP_MIN_MS,
            search_lap_max_ms: SEARCH_LAP_MAX_MS,
        }
    }
}

/// 抓取盲转阶段的转向。机械臂/爪子相对相机的偏心方向随装配而变,不同小车需要
/// 不同的方向,故做成显式的 left/right,而不是跟着底盘接线极性走。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum GrabTurnDirection {
    /// 盲转阶段左转(左轮回退、右轮前进)。
    #[default]
    Left,
    /// 盲转阶段右转(左轮前进、右轮回退)。
    Right,
}

/// 抓取状态机各段的阈值与时长。
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct GrabConfig {
    /// 下爪时球应有的面积比(爪子正好夹在球心时,车停稳后量到的值)。追球时它同时是
    /// 刹车线;车滑行停稳后,程序按实测面积比把距离收回它的附近(见 `grab_area_tol`)。
    pub grab_area: f32,
    /// “贴脸了”的面积阈值:追球中面积比一到这条线就先直线慢退,须大于 grab_area。
    /// 下爪距离不由它决定 —— 那是停稳后按 `grab_area` 精调出来的。
    pub grab_area_max: f32,
    /// 下爪带的容差:车停稳后面积比落在 `grab_area × (1 ± 此值)` 之内才下爪,
    /// 偏大(太近)短退、偏小(太远)短进。10% 约等于距离上 ±5%。
    pub grab_area_tol: f32,
    /// 下爪前精调第一段脉冲的时长(毫秒);之后按上一段实际走了多远自动定步长。
    pub grab_adjust_ms: u64,
    /// 抓取前盲转微调的次数(补偿爪子偏心)。
    pub grab_turn_count: i32,
    /// 抓取前盲转微调的速度。
    pub grab_turn_speed: i32,
    /// 抓取前盲转微调的转向:left 左转、right 右转,按爪子相对相机的偏心方向选。
    pub grab_turn_direction: GrabTurnDirection,
    /// 面积比 EMA 系数(0~1):越小越平滑,单帧框抖动不直接碰阈值线。
    pub area_filter_alpha: f32,
    /// “够近”触发线的滞回带宽(占 grab_area 的比例):带内抖动不清驻留计时。
    pub grab_hysteresis_frac: f32,
    /// “够近且居中”须连续保持的驻留时长(毫秒)。用时间不用帧数,
    /// 否则确认窗随帧率跑(旧 grab_confirm_threshold 帧数口径已废弃)。
    pub grab_confirm_ms: u64,
    /// 丢失宽限帧数,超过才判定真丢并开始搜索。
    pub lost_grace_frames: i32,
    /// 太近时后退的时长。
    pub grab_backoff_ms: u64,
    /// 每次盲转微调的时长。
    pub grab_turn_ms: u64,
    /// 两次盲转之间的停稳间隔。
    pub grab_turn_gap_ms: u64,
    /// 爪子闭合后等待伺服到位的时长。
    pub grab_close_ms: u64,
    /// 松开后等待伺服到位的时长。
    pub grab_release_ms: u64,
    /// 爪子归位后回到追球前的等待时长。
    pub grab_home_ms: u64,
    /// ChaseTennis 结束触发抓球前的调试爪子开合次数(0 表示跳过)。
    pub pre_grab_claw_cycles: i32,
    /// 调试爪子每次开合动作后的等待时长(毫秒)。
    pub pre_grab_claw_hold_ms: u64,
}

impl Default for GrabConfig {
    fn default() -> Self {
        Self {
            grab_area: GRAB_AREA,
            grab_area_max: GRAB_AREA_MAX,
            grab_area_tol: GRAB_AREA_TOL,
            grab_adjust_ms: GRAB_ADJUST_MS,
            grab_turn_count: GRAB_TURN_COUNT,
            grab_turn_speed: GRAB_TURN_SPEED,
            grab_turn_direction: GrabTurnDirection::default(),
            area_filter_alpha: AREA_FILTER_ALPHA,
            grab_hysteresis_frac: GRAB_HYSTERESIS_FRAC,
            grab_confirm_ms: GRAB_CONFIRM_MS,
            lost_grace_frames: LOST_GRACE_FRAMES,
            grab_backoff_ms: GRAB_BACKOFF_MS,
            grab_turn_ms: GRAB_TURN_MS,
            grab_turn_gap_ms: GRAB_TURN_GAP_MS,
            grab_close_ms: GRAB_CLOSE_MS,
            grab_release_ms: GRAB_RELEASE_MS,
            grab_home_ms: GRAB_HOME_MS,
            pre_grab_claw_cycles: PRE_GRAB_CLAW_CYCLES,
            pre_grab_claw_hold_ms: PRE_GRAB_CLAW_HOLD_MS,
        }
    }
}

/// 找桶阶段原地旋转方向。因场地布局不同可能需要优先向左或向右扫桶，
/// 缺省向左；旧配置文件缺省该字段时自动回退到 Left。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BucketSearchDirection {
    /// 原地向左旋转找桶（左轮后退、右轮前进，经 `[chassis] turn_reverse` 镜像）。
    #[default]
    Left,
    /// 原地向右旋转找桶（左轮前进、右轮后退，经 `[chassis] turn_reverse` 镜像）。
    Right,
}

impl BucketSearchDirection {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }
}

/// 目标桶色。配置文件里只写颜色名(`bucket_color = "blue"`)。
///
/// 色相窗口、饱和度/亮度下限是实现细节,放在 `bucket.rs` 的预设表里,由本枚举去查表 ——
/// 让使用者去调 H/S/V 只会调坏:窗口得盖住真实的深蓝/浅蓝,还被网球的黄绿挡着。
///
/// 只提供与网球(H 约 55~70)分得开的颜色:黄色正好压在球身上,选了会把手里那颗球当
/// 成桶,所以刻意不提供。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BucketColor {
    /// 蓝色(默认)。
    #[default]
    Blue,
    /// 红色。
    Red,
    /// 绿色。
    Green,
}

/// 追桶/放桶参数:是否追桶、目标颜色、两级趋近速度、中心死区、找桶与放球时序。
///
/// 闭环比追球简单得多(桶是静止大目标),所以这里的值大多沿用参考实现;换颜色、
/// 换桶尺寸都是改这里,不用重编译。
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct BucketConfig {
    /// 抓到球后是否进入“追桶 → 放球”循环;false 退回旧行为(抓完原地松爪再追球)。
    pub chase_bucket: bool,
    /// 目标桶色:只写颜色名,色相窗口那种内情不进配置文件。
    pub bucket_color: BucketColor,
    /// 连通域最小面积(全分辨率像素数,色度网格上按采样率折算)。
    pub min_area_fullres: i32,
    /// 连续多少帧看到桶才确认(防抖)。
    pub confirm_frames: i32,
    /// 趋近中连续多少帧看不到桶 → 退回搜索。
    pub lost_frames: i32,
    /// 找不到桶时原地旋转搜索的速度。
    pub search_speed: i32,
    /// 找不到桶时原地旋转搜索的方向：left 左转（默认）、right 右转。
    pub search_direction: BucketSearchDirection,
    /// 趋近速度(远距快速档,面积 `< area_brake * 0.5`)。
    pub approach_speed_far: i32,
    /// 趋近速度(中距档)。
    pub approach_speed: i32,
    /// 制动区(面积 ≥ area_brake)的蠕行速度。须高于“下单但车不动”的下限,且不高于
    /// approach_speed;加载时会被钳到合法区间(见 bucket.rs 的 `approach_speeds`)。
    pub brake_speed: i32,
    /// 追桶趋近专用的 PWM 满量程缩放(百分比)。三档趋近速度都是逻辑值、最大 100,
    /// 在全局 `[motor] speed_scale` 下远距档的输出就此封顶;单独设一个更大的缩放即可
    /// 继续提速,而追球/搜索/后退等其它动作仍按全局缩放走。缺省(不写)沿用全局缩放。
    pub approach_speed_scale: Option<i32>,
    /// 进入制动区的面积比(降到蠕行速度,避免撞桶)。
    pub area_brake: f32,
    /// 够近可放球的面积比。
    pub area_deposit: f32,
    /// 比例转向增益:bias = k_turn × 偏差 / 半宽。
    pub k_turn: f32,
    /// 转向 bias 的上限(单轮加减的最大幅值)。
    pub max_bias: i32,
    /// 中心死区(全分辨率像素),偏差在此内不转。
    pub center_dead_zone: i32,
    /// 放球前的硬刹时长(ms)。
    pub brake_ms: u64,
    /// 松爪放球阶段的最长等待(ms);运动走完一半(不超过 550ms)后开始读回夹爪角度,
    /// 一旦读到张开到位就提前结束。
    pub deposit_ms: u64,
    /// 倒车后机械臂回待抓位的最长等待(ms);运动走完一半(不超过 450ms)后开始读回舵机1角度,
    /// 一旦读到到位就提前收工。
    pub home_ms: u64,
    /// 放完球后的倒退时长(ms),排在动爪之前:松爪确认后手臂保持持球位、爪子张开
    /// 直线退出桶沿,退完才让机械臂回待抓位、合爪(贴着桶抬臂/合爪会把爪子挂在桶沿上)。
    /// 退开后下一个动作是原地旋转找球,不退会蹭到桶壁。
    /// 只求退开、不求停准,所以按帧推进即可(不是抓球那个跑满墙钟的后退脉冲)。
    /// 0 = 不退(机械臂在桶口原地回位)。速度沿用 `[chassis] backward_speed`。
    pub deposit_backoff_ms: u64,
    /// 持球趋近桶时绕开路上的其他球(不绕的话车会一路推着它们走到桶边)。
    pub avoid_balls: bool,
    /// 绕行时车身中线离挡道球心至少多远(厘米)。越大让得越开,也绕得越远。
    pub avoid_clearance_cm: f32,
    /// 挡道的球从画面里消失(已经并到车头旁边)之后,照原指令再直走这么久才回头对准桶:
    /// 车头刚到球旁边就转回去,车头会扫到它。
    pub avoid_hold_ms: u64,
    /// 单次绕行的时长上限:过了还没绕过去(多半是把别的东西认成了球,或者球并不在靠近),
    /// 就放弃这一次,照常对准桶,并有一段时间不再理球。
    pub avoid_max_ms: u64,
    /// 撞墙脱困:找桶旋转被挡住(画面持续静止、这一轮找桶里确实转过、面前没有桶)时,
    /// 先倒车一小段再回头旋转找桶。
    pub wall_escape: bool,
    /// 连续静止多久(毫秒)判为撞墙。静摩擦助推约每 1.3s 一次,这段时间里已试过仍无效。
    pub wall_crash_ms: u64,
    /// 脱困倒车的时长(毫秒)。
    pub wall_backoff_ms: u64,
}

impl Default for BucketConfig {
    fn default() -> Self {
        Self {
            chase_bucket: true,
            bucket_color: BucketColor::default(),
            min_area_fullres: BUCKET_MIN_AREA_FULLRES,
            confirm_frames: BUCKET_CONFIRM_CNT,
            lost_frames: BUCKET_LOST_FRAMES,
            search_speed: BUCKET_SEARCH_SPD,
            search_direction: BucketSearchDirection::default(),
            approach_speed_far: BUCKET_APPROACH_SPD_FAR,
            approach_speed: BUCKET_APPROACH_SPD,
            brake_speed: BUCKET_BRAKE_SPD,
            approach_speed_scale: None,
            area_brake: BUCKET_AREA_BRAKE,
            area_deposit: BUCKET_AREA_DEPOSIT,
            k_turn: BUCKET_K_TURN,
            max_bias: BUCKET_MAX_BIAS,
            center_dead_zone: BUCKET_CENTER_DEAD_ZONE,
            brake_ms: BUCKET_BRAKE_MS,
            deposit_ms: BUCKET_DEPOSIT_MS,
            home_ms: BUCKET_HOME_MS,
            deposit_backoff_ms: BUCKET_DEPOSIT_BACKOFF_MS,
            avoid_balls: true,
            avoid_clearance_cm: BUCKET_AVOID_CLEARANCE_CM,
            avoid_hold_ms: BUCKET_AVOID_HOLD_MS,
            avoid_max_ms: BUCKET_AVOID_MAX_MS,
            wall_escape: true,
            wall_crash_ms: BUCKET_WALL_CRASH_MS,
            wall_backoff_ms: BUCKET_WALL_BACKOFF_MS,
        }
    }
}

/// 机械臂舵机姿势、脉标定与抓取动作时序。
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct ArmConfig {
    /// 爪子张开角度(舵机2)。
    pub id2_angle_open: f32,
    /// 爪子闭合角度(舵机2)。球顶住爪口时舵机会一直朝这个角度压,所以它也决定夹持力:
    /// 收得越紧夹得越用力,上限是舵机自身的扭矩。收紧它时同步放宽
    /// `grab_close_tolerance_deg`,让“空合/夹住”的分界线留在原处。
    pub id2_angle_close: f32,
    /// 舵机全量程角度,用于角度→脉宽映射。
    pub angle_max: f32,
    /// 脉宽下限(对应 0°)。
    pub pulse_min: i32,
    /// 脉宽上限(对应 angle_max)。
    pub pulse_max: i32,
    /// 舵机0 待抓/归位角度。
    pub servo0_ready: f32,
    /// 舵机1 待抓/归位角度。
    pub servo1_ready: f32,
    /// 舵机0 伸到最低(抓取)角度。
    pub servo0_grab: f32,
    /// 舵机1 伸到最低(抓取)角度。
    pub servo1_grab: f32,
    /// 舵机0 抬起(持球)角度。
    pub servo0_lift: f32,
    /// 舵机1 抬起(持球)角度。
    pub servo1_lift: f32,
    /// 抓取完成后是否读回夹爪闭合角度,据此判断有没有真的夹到球。
    pub grab_verify: bool,
    /// 空合判定容差(度):读回角度在闭合角以上此值以内仍算"空合"。
    /// 分界线是“闭合角 + 此值”,会跟着闭合角走 —— 收紧闭合角时要把这里放大同样的度数。
    pub grab_close_tolerance_deg: f32,
    /// 手臂、夹爪每条运动指令的时长(毫秒):越小动作越快。抓球的三段运动和放球的松爪、
    /// 回位、合爪都用它,是机械臂快慢的唯一旋钮。
    pub grab_move_time_ms: i32,
    /// grab() 第 1 步(伸到最低、张爪)后的等待,含运动本身;实际不会短于 `grab_move_time_ms`。
    pub grab_settle_pre_close_ms: u64,
    /// grab() 第 2 步(闭爪)后的等待,含运动本身;实际不会短于 `grab_move_time_ms`。
    pub grab_settle_close_ms: u64,
    /// grab() 第 3 步(抬起)后的等待,含运动本身;实际不会短于 `grab_move_time_ms`。
    pub grab_settle_lift_ms: u64,
    /// 程序启动初始化完成后爪子开合的次数(0 或负数时跳过)。
    pub startup_claw_cycles: i32,
    /// 启动爪子每次开合动作后的等待时长(毫秒)。
    pub startup_claw_hold_ms: u64,
}

impl Default for ArmConfig {
    fn default() -> Self {
        Self {
            id2_angle_open: ID2_ANGLE_OPEN,
            id2_angle_close: ID2_ANGLE_CLOSE,
            angle_max: ANGLE_MAX,
            pulse_min: PULSE_MIN,
            pulse_max: PULSE_MAX,
            servo0_ready: SERVO0_READY,
            servo1_ready: SERVO1_READY,
            servo0_grab: SERVO0_GRAB,
            servo1_grab: SERVO1_GRAB,
            servo0_lift: SERVO0_LIFT,
            servo1_lift: SERVO1_LIFT,
            grab_verify: GRAB_VERIFY,
            grab_close_tolerance_deg: GRAB_CLOSE_TOLERANCE_DEG,
            grab_move_time_ms: 500,
            grab_settle_pre_close_ms: 800,
            grab_settle_close_ms: 600,
            grab_settle_lift_ms: 700,
            startup_claw_cycles: STARTUP_CLAW_CYCLES,
            startup_claw_hold_ms: STARTUP_CLAW_HOLD_MS,
        }
    }
}

/// 电机映射参数(`MotorConfig` 的可外置子集,`device` 仍走命令行)。
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct MotorFileConfig {
    /// PWM 满量程缩放(百分比)。
    pub speed_scale: i32,
    /// 死区映射的速度下限。
    pub min_speed: i32,
    /// 编码器每转脉冲数。
    pub ppr: u16,
    /// PWM 频率。
    pub pwm_freq: u16,
}

impl Default for MotorFileConfig {
    fn default() -> Self {
        let motor = MotorConfig::default();
        Self {
            speed_scale: motor.speed_scale,
            min_speed: motor.min_speed,
            ppr: motor.ppr,
            pwm_freq: motor.pwm_freq,
        }
    }
}

/// 网球识别的采纳门槛。
///
/// 识别路径里只有这一道门槛(没有大小/半径阈值)。约 2m 的球在画面里只有十几个像素,
/// 模型给的置信度贴着缺省的 0.5,位置稍变或带点运动模糊就掉到门槛之下;调低它能把这类球
/// 捞回来,代价是误检变多。调低后置信度不足 0.5 的候选要连续两帧看到才采纳(见 `robot.rs`
/// 的 `CONFIDENT_SCORE`)。
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct DetectConfig {
    /// 置信度高于它的检测才算球。不写则沿用命令行 `--conf`(缺省 0.5)。
    pub conf_threshold: Option<f32>,
}

impl Default for DetectConfig {
    fn default() -> Self {
        Self {
            conf_threshold: None,
        }
    }
}

/// 顶层配置:TOML 的六个 section。整份及每个 section 都允许缺省,缺省即回退到
/// 内置默认值。
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct Config {
    pub chassis: ChassisConfig,
    pub grab: GrabConfig,
    pub arm: ArmConfig,
    pub bucket: BucketConfig,
    pub motor: MotorFileConfig,
    pub detect: DetectConfig,
}

static CONFIG: OnceLock<Config> = OnceLock::new();

/// 板端默认配置路径,与二进制 `/root/akars` 同目录。
pub const DEFAULT_CONFIG_PATH: &str = "/root/akars.toml";

/// 把加载好的配置装进全局,供各控制函数读取。仅第一次调用生效。
pub fn init(cfg: Config) {
    let _ = CONFIG.set(cfg);
}

/// 读取当前配置;未 [`init`] 时返回默认值(单元测试走这条路径)。
pub fn get() -> Config {
    CONFIG.get().copied().unwrap_or_default()
}

/// 从 `path` 加载 TOML 配置。
///
/// 文件不存在、读取失败或解析失败都不 panic,而是打印提示并回退到 [`Config::default`],
/// 保证程序总能起来。解析成功时,缺省字段由 `#[serde(default)]` 逐项填回默认值。
pub fn load(path: &Path) -> Config {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) => {
            if err.kind() == std::io::ErrorKind::NotFound {
                eprintln!(
                    "[config] no config file at {}, using built-in defaults",
                    path.display()
                );
            } else {
                eprintln!(
                    "[config] failed to read {}: {err}; using built-in defaults",
                    path.display()
                );
            }
            return Config::default();
        }
    };

    match toml::from_str::<Config>(&text) {
        Ok(cfg) => {
            eprintln!("[config] loaded {}", path.display());
            cfg
        }
        Err(err) => {
            eprintln!(
                "[config] failed to parse {}: {err}; using built-in defaults",
                path.display()
            );
            Config::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{get, BucketColor, BucketConfig, BucketSearchDirection, Config, GrabTurnDirection};
    use crate::robot::{CONFIDENT_SCORE, SEARCH_LAP_MAX_MS, SEARCH_LAP_MIN_MS};

    /// 缺省字段回退到内置默认,给出的字段生效。
    #[test]
    fn partial_override_keeps_defaults() {
        let toml = r#"
[chassis]
turn_pulse_speed = 33
"#;
        // 只给 chassis.turn_pulse_speed,其它 chassis 字段以及 grab/arm/motor 整段都缺省。
        let cfg: Config = toml::from_str(toml).unwrap();
        assert_eq!(cfg.chassis.turn_pulse_speed, 33);
        assert_eq!(
            cfg.chassis.turn_pulse_speed_diff,
            Config::default().chassis.turn_pulse_speed_diff
        );
        assert_eq!(cfg.grab, Config::default().grab);
        assert_eq!(cfg.arm, Config::default().arm);
    }

    /// 未 init 时 get() 走默认值,保证控制函数的单测确定性。
    #[test]
    fn get_returns_default_before_init() {
        assert_eq!(get(), Config::default());
    }

    /// `[bucket]` 段:给出的字段生效,其余逐项回退默认 —— 追桶参数改配置文件即可。
    #[test]
    fn bucket_section_overrides_defaults() {
        let cfg: Config = toml::from_str(
            "[bucket]\nbucket_color = \"red\"\napproach_speed = 30\narea_deposit = 0.85\n",
        )
        .unwrap();
        assert_eq!(cfg.bucket.bucket_color, BucketColor::Red);
        assert_eq!(cfg.bucket.approach_speed, 30);
        assert_eq!(cfg.bucket.area_deposit, 0.85);
        assert_eq!(
            cfg.bucket.search_speed,
            BucketConfig::default().search_speed
        );
        assert_eq!(cfg.bucket.home_ms, BucketConfig::default().home_ms);
    }

    /// 目标色只认颜色名,缺省是蓝。
    #[test]
    fn bucket_colour_parses_and_defaults() {
        assert_eq!(Config::default().bucket.bucket_color, BucketColor::Blue);
        let cfg: Config = toml::from_str("[bucket]\nbucket_color = \"green\"\n").unwrap();
        assert_eq!(cfg.bucket.bucket_color, BucketColor::Green);
    }

    /// 拼错的颜色名会让整份文件解析失败(加载器打印警告后全走默认),而不是静默
    /// 挑一个别的窗口 —— 挑错了车会对着一面墙追很久。
    #[test]
    fn unknown_bucket_colour_is_rejected() {
        assert!(toml::from_str::<Config>("[bucket]\nbucket_color = \"purple\"\n").is_err());
    }

    /// 仓库里的 `akars.example.toml` 必须能整份解析:serde 会静默忽略拼错的键名,
    /// 只有真解析一次才能发现(例如把 min_area_fullres 打成 trl_min_area_fullres)。
    #[test]
    fn example_toml_parses_and_keeps_bucket_values() {
        let cfg: Config = toml::from_str(include_str!("../akars.example.toml"))
            .expect("akars.example.toml 解析失败");
        // 抽几个键确认确实落进了结构体(改示例里的标定值时同步更新这里)。
        assert_eq!(cfg.bucket.bucket_color, BucketColor::Blue);
        assert_eq!(cfg.bucket.min_area_fullres, 1000);
        assert_eq!(cfg.bucket.k_turn, 20.0);
        // 只写部分键的文件仍应保留其它 section 的默认值。
        assert!(cfg.bucket.chase_bucket);
    }

    /// chase_bucket 在 `[bucket]` 段,缺省为开,TOML 显式写 false 才关掉追桶循环。
    #[test]
    fn chase_bucket_parses_and_defaults() {
        assert!(Config::default().bucket.chase_bucket);
        let cfg: Config = toml::from_str("[bucket]\nchase_bucket = false\n").unwrap();
        assert!(!cfg.bucket.chase_bucket);
    }

    /// grab_turn_direction 接受 "left"/"right",缺省回退到 Left。
    #[test]
    fn grab_turn_direction_parses_and_defaults() {
        let cfg: Config = toml::from_str("[grab]\ngrab_turn_direction = \"right\"\n").unwrap();
        assert_eq!(cfg.grab.grab_turn_direction, GrabTurnDirection::Right);
        assert_eq!(
            Config::default().grab.grab_turn_direction,
            GrabTurnDirection::Left
        );
    }

    /// bucket.search_direction 接受 "left"/"right",缺省回退到 Left；仓库内两份 TOML 均可正常解析。
    #[test]
    fn bucket_search_direction_parses_and_defaults() {
        assert_eq!(
            Config::default().bucket.search_direction,
            BucketSearchDirection::Left
        );
        let right_cfg: Config =
            toml::from_str("[bucket]\nsearch_direction = \"right\"\n").unwrap();
        assert_eq!(
            right_cfg.bucket.search_direction,
            BucketSearchDirection::Right
        );
        assert!(toml::from_str::<Config>("[bucket]\nsearch_direction = \"clockwise\"\n").is_err());

        let local_cfg: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 解析失败");
        assert_eq!(
            local_cfg.bucket.search_direction,
            BucketSearchDirection::Left
        );
        // 起步/中距逐级减速到近距慢档，且近距阈值留足提前量防止冲过球。
        assert!(local_cfg.chassis.chase_speed_far > local_cfg.chassis.chase_speed_mid);
        assert!(local_cfg.chassis.chase_speed_mid > local_cfg.chassis.chase_speed_near);
        // 远距档的修正差速是 `forward ± turn_pulse_speed_diff`,而逻辑速度封顶 100:
        // 远距档再高就会把外轮削平,差速被吃掉一截,边跑边修的转向力跟着变弱。
        assert!(
            local_cfg.chassis.chase_speed_far + local_cfg.chassis.turn_pulse_speed_diff <= 100,
            "chase_speed_far 超过 100 - turn_pulse_speed_diff,远距修正差速的外轮会被削平"
        );
        assert!(local_cfg.chassis.chase_far_area < local_cfg.chassis.chase_mid_area);
        assert!(local_cfg.chassis.chase_mid_area < local_cfg.chassis.turn_inplace_area);
        assert!(local_cfg.chassis.turn_inplace_area < local_cfg.grab.grab_area);
        // 追桶速度远→中→近逐级递减;按追桶专用缩放换算成实效 PWM 后仍然递减,
        // 且近桶制动档高于 26% 静摩擦下限(低于它车"下单但不动")。
        let scale = local_cfg
            .bucket
            .approach_speed_scale
            .unwrap_or(local_cfg.motor.speed_scale);
        let motor = crate::motor::Motor::mock_with_scale(scale, local_cfg.motor.min_speed);
        let (far, mid, brake) = (
            local_cfg.bucket.approach_speed_far,
            local_cfg.bucket.approach_speed,
            local_cfg.bucket.brake_speed,
        );
        assert!(far > mid && mid > brake);
        let (far_pwm, mid_pwm, brake_pwm) = (
            motor.effective_pwm(far),
            motor.effective_pwm(mid),
            motor.effective_pwm(brake),
        );
        assert!(far_pwm > mid_pwm && mid_pwm > brake_pwm);
        assert!(
            brake_pwm >= 26,
            "制动档实效 PWM={brake_pwm}%,低于静摩擦下限"
        );
        assert!(local_cfg.bucket.area_brake < local_cfg.bucket.area_deposit);
        let example_cfg: Config = toml::from_str(include_str!("../akars.example.toml"))
            .expect("akars.example.toml 解析失败");
        assert_eq!(
            example_cfg.bucket.search_direction,
            BucketSearchDirection::Left
        );
    }

    /// `[bucket] approach_speed_scale` 是可选项:缺省沿用 `[motor] speed_scale`,
    /// 写了正数则只对追桶趋近生效。
    #[test]
    fn bucket_approach_speed_scale_parses_and_defaults() {
        assert_eq!(Config::default().bucket.approach_speed_scale, None);
        let cfg: Config = toml::from_str("[bucket]\napproach_speed_scale = 60\n").unwrap();
        assert_eq!(cfg.bucket.approach_speed_scale, Some(60));
        // 示例文件只注释说明、不启用这一项:照抄示例的车行为与旧版本一致。
        let example: Config = toml::from_str(include_str!("../akars.example.toml"))
            .expect("akars.example.toml 解析失败");
        assert_eq!(example.bucket.approach_speed_scale, None);
    }

    /// `[detect] conf_threshold` 缺省沿用命令行 `--conf`;慢速圈外侧轮的速度缺省等于第一圈速度。
    /// 本车的 `akars.toml` 调低了识别门槛(2m 的球置信度贴着 0.5)。
    #[test]
    fn detect_threshold_and_search_slowdown_parse_and_default() {
        let defaults = Config::default();
        assert_eq!(
            defaults.detect.conf_threshold, None,
            "不写则沿用命令行 --conf"
        );
        assert_eq!(
            defaults.chassis.search_slow_speed, defaults.chassis.idle_speed,
            "缺省外侧轮照第一圈速度转"
        );
        assert_eq!(defaults.chassis.search_lap_max_ms, SEARCH_LAP_MAX_MS);

        let cfg: Config = toml::from_str(
            "[detect]\nconf_threshold = 0.3\n[chassis]\nsearch_slow_speed = 40\nsearch_lap_max_ms = 4000\n",
        )
        .unwrap();
        assert_eq!(cfg.detect.conf_threshold, Some(0.3));
        assert_eq!(cfg.chassis.search_slow_speed, 40);
        assert_eq!(cfg.chassis.search_lap_max_ms, 4000);

        let local: Config =
            toml::from_str(include_str!("../akars.toml")).expect("akars.toml 解析失败");
        let threshold = local
            .detect
            .conf_threshold
            .expect("本车 akars.toml 应写明识别门槛");
        assert!(
            threshold < CONFIDENT_SCORE,
            "本车应调低识别门槛才能认出 2m 的球,实得 {threshold}"
        );
        assert!(
            (0.0..=1.0).contains(&threshold),
            "置信度门槛应在 0~1 之间,实得 {threshold}"
        );
        let (slow, idle) = (local.chassis.search_slow_speed, local.chassis.idle_speed);
        assert!(
            slow > 0 && slow <= idle,
            "慢速圈外侧轮的速度应不高于第一圈速度,实得 search_slow_speed={slow} idle_speed={idle}"
        );
        assert!(local.chassis.search_lap_max_ms > 0, "兜底时长必须为正");
    }

    /// 放错 section 的键会被 serde 静默忽略,写了也不生效。这份文件里就出过:
    /// `grab_verify` / `grab_close_tolerance_deg` 是 `[arm]` 的参数,却写在 `[grab]` 下面。
    /// 这里把每个 section 的键和 `Config` 的字段对一遍:本 section 不认识、却认识于别的
    /// section 的键,就是放错了。两边都不认识的键(别的版本的参数,如 `lift_area`)不在此列。
    #[test]
    fn toml_files_have_no_key_in_the_wrong_section() {
        fn check(text: &str, name: &str) {
            let file: toml::Table =
                toml::from_str(text).unwrap_or_else(|err| panic!("{name} 解析失败: {err}"));
            let schema = toml::Value::try_from(Config::default()).expect("Config 应能序列化");
            let schema = schema.as_table().expect("Config 应序列化成 table");
            let known: Vec<&str> = schema
                .values()
                .filter_map(toml::Value::as_table)
                .flat_map(|table| table.keys())
                .map(String::as_str)
                .collect();
            for (section, value) in &file {
                let (Some(keys), Some(fields)) = (
                    value.as_table(),
                    schema.get(section).and_then(toml::Value::as_table),
                ) else {
                    continue;
                };
                for key in keys.keys() {
                    assert!(
                        fields.contains_key(key) || !known.contains(&key.as_str()),
                        "{name}: `[{section}] {key}` 不属于这一段(它是别的 section 的参数),写在这里不会生效"
                    );
                }
            }
        }
        check(include_str!("../akars.toml"), "akars.toml");
        check(include_str!("../akars.example.toml"), "akars.example.toml");
    }

    /// 收紧闭合角(增大夹持力)不能挪动“空合/夹住”的分界线:这台车验证过的分界线是
    /// 闭合角 40° + 容差 15° = 55°。现在的闭合角是 35°,容差相应放到 20°,分界线不变 ——
    /// 空爪闭到闭合角、球顶在 65~110° 的判定都与收紧前一致。
    #[test]
    fn local_toml_keeps_the_empty_claw_boundary_at_55_deg() {
        use crate::arm::{angle_to_pulse, claw_verdict_from_pulse, GrabVerdict};

        let arm = toml::from_str::<Config>(include_str!("../akars.toml"))
            .expect("akars.toml 解析失败")
            .arm;
        let verdict_at = |angle: f32| claw_verdict_from_pulse(Some(angle_to_pulse(angle)), &arm);
        for angle in [arm.id2_angle_close, 50.0, 55.0] {
            assert_eq!(
                verdict_at(angle),
                GrabVerdict::Missed {
                    pulse: angle_to_pulse(angle)
                },
                "{angle}° 不高于分界线,应判空合"
            );
        }
        for angle in [56.0, 65.0, 110.0] {
            assert_eq!(
                verdict_at(angle),
                GrabVerdict::Held {
                    pulse: angle_to_pulse(angle)
                },
                "{angle}° 高于分界线,应判夹住"
            );
        }
    }

    /// 启动爪子开合参数:缺省关闭(0),TOML 覆盖可按需启用并调次数与等待时长。
    #[test]
    fn startup_claw_config_parses_and_defaults() {
        let def = Config::default().arm;
        assert_eq!(def.startup_claw_cycles, 0);
        assert_eq!(def.startup_claw_hold_ms, 1000);
        assert_eq!(Config::default().grab.pre_grab_claw_cycles, 0);

        let cfg: Config = toml::from_str(
            "[arm]\nstartup_claw_cycles = 5\nstartup_claw_hold_ms = 600\n",
        )
        .unwrap();
        assert_eq!(cfg.arm.startup_claw_cycles, 5);
        assert_eq!(cfg.arm.startup_claw_hold_ms, 600);

        let example: Config = toml::from_str(include_str!("../akars.example.toml"))
            .expect("akars.example.toml 解析失败");
        assert_eq!(example.arm.startup_claw_cycles, 0);
        assert_eq!(example.arm.startup_claw_hold_ms, 1000);
        assert_eq!(example.grab.pre_grab_claw_cycles, 0);
        assert_eq!(example.grab.pre_grab_claw_hold_ms, 1000);
        assert_eq!(example.bucket.approach_speed_far, 75);
        assert_eq!(example.bucket.brake_ms, 200);
        assert_eq!(example.bucket.deposit_ms, 950);
        assert_eq!(example.bucket.home_ms, 900);
    }

    /// 机械臂快慢只有一个旋钮 `grab_move_time_ms`;抓球三段的等待是含运动的总时长,
    /// 不能比运动还短,否则手臂还没落到底夹爪就开始合。内置默认、示例配置、本车的
    /// akars.toml 三份都不能自带这种自相矛盾的组合。
    #[test]
    fn arm_waits_never_shorter_than_the_move() {
        for (name, cfg) in [
            ("default", Config::default()),
            (
                "akars.example.toml",
                toml::from_str(include_str!("../akars.example.toml")).unwrap(),
            ),
            (
                "akars.toml",
                toml::from_str(include_str!("../akars.toml")).unwrap(),
            ),
        ] {
            let arm = cfg.arm;
            let (pre, close, lift) = (
                arm.grab_settle_pre_close_ms,
                arm.grab_settle_close_ms,
                arm.grab_settle_lift_ms,
            );
            assert!(arm.grab_move_time_ms > 0, "{name}: 运动时长应为正");
            assert!(
                pre > arm.grab_move_time_ms as u64,
                "{name}: 下爪后的等待 {pre} 应留出余量"
            );
            assert!(
                close > arm.grab_move_time_ms as u64,
                "{name}: 闭爪后的等待 {close} 应留出余量"
            );
            assert!(
                lift > arm.grab_move_time_ms as u64,
                "{name}: 抬起后的等待 {lift} 应留出余量"
            );
            eprintln!(
                "{name}: move {}ms, wait {pre}/{close}/{lift}ms",
                arm.grab_move_time_ms
            );
        }
        assert_eq!(Config::default().arm.grab_move_time_ms, 500);

        let cfg: Config = toml::from_str(
            "[arm]\ngrab_move_time_ms = 350\ngrab_settle_pre_close_ms = 700\n\
             grab_settle_close_ms = 450\ngrab_settle_lift_ms = 550\n",
        )
        .unwrap();
        assert_eq!(cfg.arm.grab_move_time_ms, 350);
        assert_eq!(cfg.arm.grab_settle_pre_close_ms, 700);
        assert_eq!(cfg.arm.grab_settle_close_ms, 450);
        assert_eq!(cfg.arm.grab_settle_lift_ms, 550);
    }

    /// 追球专用 PWM 缩放、搜索最短一圈、持球避让:缺省值与配置覆盖。
    #[test]
    fn speed_and_avoidance_keys_parse_and_default() {
        let def = Config::default();
        assert_eq!(
            def.chassis.chase_speed_scale, None,
            "不写 = 沿用电机全局缩放"
        );
        assert_eq!(def.chassis.search_lap_min_ms, SEARCH_LAP_MIN_MS);
        assert!(def.bucket.avoid_balls);
        assert_eq!(def.bucket.avoid_clearance_cm, 18.0);
        assert_eq!(def.bucket.avoid_hold_ms, 350);
        assert_eq!(def.bucket.avoid_max_ms, 4000);
        assert!(def.bucket.wall_escape);
        assert_eq!(def.bucket.wall_crash_ms, 2000);
        assert_eq!(def.bucket.wall_backoff_ms, 400);

        let cfg: Config = toml::from_str(
            "[chassis]\nchase_speed_scale = 70\nsearch_lap_min_ms = 600\n\
             [bucket]\navoid_balls = false\navoid_clearance_cm = 22.5\n\
             avoid_hold_ms = 500\navoid_max_ms = 3000\n\
             wall_escape = false\nwall_crash_ms = 1500\nwall_backoff_ms = 250\n",
        )
        .unwrap();
        assert_eq!(cfg.chassis.chase_speed_scale, Some(70));
        assert_eq!(cfg.chassis.search_lap_min_ms, 600);
        assert!(!cfg.bucket.avoid_balls);
        assert_eq!(cfg.bucket.avoid_clearance_cm, 22.5);
        assert_eq!(cfg.bucket.avoid_hold_ms, 500);
        assert_eq!(cfg.bucket.avoid_max_ms, 3000);
        assert!(!cfg.bucket.wall_escape);
        assert_eq!(cfg.bucket.wall_crash_ms, 1500);
        assert_eq!(cfg.bucket.wall_backoff_ms, 250);
    }
}
