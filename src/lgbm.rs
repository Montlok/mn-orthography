//! 原生纯 Rust 实现的 LightGBM 梯度提升决策树（GBDT）二分类推理器。

use std::io::{self, ErrorKind};

/// 决策树内部节点，按 `feature <= threshold` 分支，缺失值（`NaN`）按 `default_left` 路由。
#[derive(Clone, Copy, Debug)]
pub struct InternalNode {
    pub split_feature: u16,
    pub default_left: bool,
    pub threshold: f64,
    /// 子节点引用：`>= 0` 表示内部节点下标，`< 0` 表示叶子节点编码 `-(leaf_index + 1)`。
    pub left_child: i32,
    pub right_child: i32,
}

/// 单棵回归决策树结构。
#[derive(Clone, Debug)]
pub struct Tree {
    pub root: i32,
    pub internals: Vec<InternalNode>,
    pub leaves: Vec<f64>,
}

impl Tree {
    /// 计算输入特征向量在当前决策树上的叶子输出值。
    #[inline]
    pub fn eval(&self, features: &[f64]) -> f64 {
        let mut cur = self.root;
        while cur >= 0 {
            let node = &self.internals[cur as usize];
            let val = features
                .get(node.split_feature as usize)
                .copied()
                .unwrap_or(f64::NAN);
            if val.is_nan() {
                cur = if node.default_left {
                    node.left_child
                } else {
                    node.right_child
                };
            } else if val <= node.threshold {
                cur = node.left_child;
            } else {
                cur = node.right_child;
            }
        }
        self.leaves[(-cur - 1) as usize]
    }
}

/// LightGBM 决策树集成模型，累加各树对数几率并通过 Sigmoid 映射为后验概率。
#[derive(Clone, Debug)]
pub struct LgbmEnsemble {
    pub sigmoid: f64,
    pub trees: Vec<Tree>,
}

impl LgbmEnsemble {
    /// 计算正类后验概率 `P(y = 1 | features)`。
    #[inline]
    pub fn predict_proba(&self, features: &[f64]) -> f64 {
        let mut sum = 0.0_f64;
        for tree in &self.trees {
            sum += tree.eval(features);
        }
        1.0 / (1.0 + (-self.sigmoid * sum).exp())
    }

    pub fn num_trees(&self) -> usize {
        self.trees.len()
    }

    pub fn decode(bytes: &[u8], cursor: &mut usize) -> io::Result<Self> {
        let n_trees = read_u32(bytes, cursor)? as usize;
        let sigmoid = read_f64(bytes, cursor)?;
        let mut trees = Vec::with_capacity(n_trees);
        for _ in 0..n_trees {
            let root = read_i32(bytes, cursor)?;
            let n_int = read_u32(bytes, cursor)? as usize;
            let n_leaf = read_u32(bytes, cursor)? as usize;
            let mut internals = Vec::with_capacity(n_int);
            for _ in 0..n_int {
                let split_feature = read_u16(bytes, cursor)?;
                let default_left = read_u8(bytes, cursor)? != 0;
                let threshold = read_f64(bytes, cursor)?;
                let left_child = read_i32(bytes, cursor)?;
                let right_child = read_i32(bytes, cursor)?;
                internals.push(InternalNode {
                    split_feature,
                    default_left,
                    threshold,
                    left_child,
                    right_child,
                });
            }
            let mut leaves = Vec::with_capacity(n_leaf);
            for _ in 0..n_leaf {
                leaves.push(read_f64(bytes, cursor)?);
            }
            trees.push(Tree {
                root,
                internals,
                leaves,
            });
        }
        Ok(Self { sigmoid, trees })
    }
}

pub(crate) fn read_u8(bytes: &[u8], cursor: &mut usize) -> io::Result<u8> {
    let b = *bytes
        .get(*cursor)
        .ok_or_else(|| io::Error::new(ErrorKind::UnexpectedEof, "truncated u8"))?;
    *cursor += 1;
    Ok(b)
}

pub(crate) fn read_u16(bytes: &[u8], cursor: &mut usize) -> io::Result<u16> {
    let slice = bytes
        .get(*cursor..*cursor + 2)
        .ok_or_else(|| io::Error::new(ErrorKind::UnexpectedEof, "truncated u16"))?;
    *cursor += 2;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

pub(crate) fn read_u32(bytes: &[u8], cursor: &mut usize) -> io::Result<u32> {
    let slice = bytes
        .get(*cursor..*cursor + 4)
        .ok_or_else(|| io::Error::new(ErrorKind::UnexpectedEof, "truncated u32"))?;
    *cursor += 4;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

pub(crate) fn read_i32(bytes: &[u8], cursor: &mut usize) -> io::Result<i32> {
    let slice = bytes
        .get(*cursor..*cursor + 4)
        .ok_or_else(|| io::Error::new(ErrorKind::UnexpectedEof, "truncated i32"))?;
    *cursor += 4;
    Ok(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

pub(crate) fn read_u64(bytes: &[u8], cursor: &mut usize) -> io::Result<u64> {
    let slice = bytes
        .get(*cursor..*cursor + 8)
        .ok_or_else(|| io::Error::new(ErrorKind::UnexpectedEof, "truncated u64"))?;
    *cursor += 8;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

pub(crate) fn read_f64(bytes: &[u8], cursor: &mut usize) -> io::Result<f64> {
    let bits = read_u64(bytes, cursor)?;
    Ok(f64::from_bits(bits))
}
