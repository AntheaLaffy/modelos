// SPDX-License-Identifier: MIT
//! Admitted Qwen matrix entry tables. Shape and Op select the original entry;
//! argument factories retain its ABI, and the Image registry checks its actual
//! module/entry before a Program can be posted. No model-size dispatch lives here.
use super::{
    gemm::WmmaVariant,
    model::Role,
    tensor_gemm::Variant,
    Error, Result,
};

/// Parameter factory of an original native matrix entry.
#[derive(Clone, Copy)]
pub enum Factory {
    Wmma(WmmaVariant),
    Tensor(Variant),
}
/// One original entry's semantic role and argument factory.
#[derive(Clone, Copy)]
pub struct Matmul {
    pub role: Role,
    pub factory: Factory,
}
impl Matmul {
    /// Tile rows, columns and threads from the same factory used for Params.
    pub fn tile(self) -> (u32, u32, u32) {
        match self.factory {
            Factory::Wmma(v) => {
                let (m, n, _, _, _, _, threads, _) = v.layout();
                (m, n, threads)
            }
            Factory::Tensor(v) => {
                let (n, m, _, _, _, _, threads, _) = v.layout();
                (m, n, threads)
            }
        }
    }
}
/// Original candidate order and factories; the existing library work rule
/// chooses among them using current M/N/K, real compute units and partial budget.
pub const NATIVE_MATMUL: [Matmul; 14] = [
    Matmul {
        role: Role::Gemm,
        factory: Factory::Wmma(WmmaVariant::Tile16K128TwoStage),
    },
    Matmul {
        role: Role::Wmma32K128,
        factory: Factory::Wmma(WmmaVariant::Tile32K128TwoStage),
    },
    Matmul {
        role: Role::Wmma32K64,
        factory: Factory::Wmma(WmmaVariant::Tile32K64TwoStage),
    },
    Matmul {
        role: Role::Wmma16OneStage,
        factory: Factory::Wmma(WmmaVariant::Tile16K128OneStage),
    },
    Matmul {
        role: Role::PrefillQkv,
        factory: Factory::Tensor(Variant::Tile128x128K32FourStage),
    },
    Matmul {
        role: Role::PrefillOutput,
        factory: Factory::Tensor(Variant::Tile64x64K32TenStage),
    },
    Matmul {
        role: Role::PrefillGateUp,
        factory: Factory::Tensor(Variant::Tile256x128K32ThreeStage),
    },
    Matmul {
        role: Role::PrefillDown,
        factory: Factory::Tensor(Variant::Tile64x64K64SixStage),
    },
    Matmul {
        role: Role::Tensor64K32SixStage,
        factory: Factory::Tensor(Variant::Tile64x64K32SixStage),
    },
    Matmul {
        role: Role::Tensor128x64K64,
        factory: Factory::Tensor(Variant::Tile128x64K64ThreeStage),
    },
    Matmul {
        role: Role::Tensor128x64K32,
        factory: Factory::Tensor(Variant::Tile128x64K32SixStage),
    },
    Matmul {
        role: Role::Tensor64x128K64,
        factory: Factory::Tensor(Variant::Tile64x128K64ThreeStage),
    },
    Matmul {
        role: Role::Tensor128x256K32,
        factory: Factory::Tensor(Variant::Tile128x256K32ThreeStage),
    },
    Matmul {
        role: Role::Tensor64x256K32FourStage,
        factory: Factory::Tensor(Variant::Tile64x256K32FourStage),
    },
];
/// Resolve a selected role back to that table's exact parameter factory.
pub fn native(role: Role) -> Result<Matmul> {
    NATIVE_MATMUL
        .iter()
        .copied()
        .find(|entry| entry.role == role)
        .ok_or(Error::Unsupported)
}
