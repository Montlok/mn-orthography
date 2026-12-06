//! UTN #57 / GB/T 25914—2023 传统蒙古文字形引擎（并入自 mongol-norm）。
//!
//! 本模块源自 Satsrag Borzood 的 [mongol-norm](https://github.com/Satsrag/mongol-norm)
//! v0.5.0（上游提交 `72b282d`，MIT License），核心规则移植自 mongfontbuilder（MIT License）。
//! 版权声明与许可证全文见同目录 `LICENSE-MIT` 与 `NOTICE`。
//!
//! 本模块与正字法引擎直接耦合：`shaping`、`robust` 与 `model` 通过内部 API 调用
//! [`Shaper`] 计算书写单元序列、判定字形等价并清理冗余控制符。
//!
//! * [`Shaper::shape`]：文本 → 书写单元序列（重复字形展开 E1–E9 后执行控制符规范化：
//!   删除冗余 `ZWJ`/`ZWNJ`，合并连续相同的 `ZWJ`/`ZWNJ`/`MVS`，保留全部 `Nirugu`）。
//! * [`Shaper::same_shape`]：判定两种编码是否渲染为同一字形。
//! * [`Shaper::normalize`] / [`Shaper::normalize_text`]：按字形输出规范、FVS 固定的 Unicode。
//! * [`Shaper::trace`]：逐规则条件迁移轨迹，用于调试。
//!
//! 在内置规则表覆盖范围内，`shape(x) == shape(y)` 蕴含 `normalize(x) == normalize(y)`，
//! 且 `shape(normalize(x)) == shape(x)`。生成表位于 `generated/`，源 JSON 位于仓库
//! `data/norm/`。

#![deny(missing_docs)]

mod controls;
mod duplicates;
mod error;
// clippy::all silences style lints on generated code (see the design doc).
#[allow(clippy::all)]
mod generated;
mod normalize;
mod redundant_zwj;
mod redundant_zwnj;
mod rules;
mod shaper;
mod tables;
mod token;
mod unicode;
mod written_units;

pub use error::Error;
pub use generated::enums::{Alias, Condition, WrittenUnit};
pub use shaper::{ConditionChange, RuleTransition, ShapeTrace, Shaper, TokenDetail};
pub use tables::{Fvs, Locale, Position, UnitPosition};
pub use unicode::{is_mongolian_letter, is_mongolian_word_char};
pub use written_units::{PositionedWrittenUnit, MAX_POSITIONED_RECORDS};

/// 并入的上游 mongol-norm 版本号。
pub const UPSTREAM_VERSION: &str = "0.5.0";
