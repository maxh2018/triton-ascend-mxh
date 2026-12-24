//===- MaterializeSimtScopes.cpp - Materialize local SIMT scopes --------===//
//
// Materialization consumes the immutable SimtAnchorPlan produced by the Route
// Model and creates SSA-safe scope.scope regions.  No per-operation selection
// marker is written or read.  The compatibility pass below only validates that
// an admitted mixed decision already carries its local scope contract.
//
//===----------------------------------------------------------------------===//

#include "AscendModel/Analysis/SimtAnchorAnalysis.h"
#include "AscendModel/Transforms/Passes.h"
#include "AscendModel/Transforms/SimtSelection.h"
#include "ascend/include/Utils/SuperBlockFactor.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <utility>

namespace mlir {
namespace ascend {

#define GEN_PASS_DEF_MATERIALIZESIMTSCOPESPASS
#include "AscendModel/Transforms/Passes.h.inc"

namespace {

using namespace simt_selection;

static bool isMaterializable(Operation *op) {
  return op->getBlock() && !isa<ModuleOp>(op) &&
         !op->hasTrait<OpTrait::IsIsolatedFromAbove>() &&
         !op->hasTrait<OpTrait::IsTerminator>() &&
         op->getName().getStringRef() != "scope.scope" &&
         op->getName().getStringRef() != "scope.return";
}

/// Wrap one anchor operation and thread all of its SSA results through
/// scope.return.
///
/// Scope regions are not isolated from above, so operands remain legal
/// captures.  Moving only the planned operation keeps SIMD producers and
/// consumers outside the SIMT region.
inline constexpr llvm::StringLiteral kScopeSuperblockFactorAttr =
    "ascend.scope_superblock.factor";

static void setScopeExecutionAttrs(Operation *scopeOp, OpBuilder &builder,
                                   int64_t superblockFactor) {
  scopeOp->setAttr(kVectorModeAttr, builder.getStringAttr("simt"));
  scopeOp->setAttr(kScopeSuperblockFactorAttr,
                   builder.getI64IntegerAttr(superblockFactor));
}

static Operation *createGenericOp(OpBuilder &builder, Location loc,
                                  llvm::StringRef name, TypeRange results,
                                  ValueRange operands,
                                  ArrayRef<NamedAttribute> attrs = {}) {
  OperationState state(loc, name);
  state.addTypes(results);
  state.addOperands(operands);
  state.addAttributes(attrs);
  return builder.create(state);
}

struct DecomposedPtrChain {
  Value rawScalarPtr;
  SmallVector<Value, 4> scalarOffsets;
  SmallVector<Value, 4> tensorOffsets;
  bool valid = false;
};

static DecomposedPtrChain decomposePtrChain(Value ptr) {
  DecomposedPtrChain info;
  auto ptrTensorTy = dyn_cast<RankedTensorType>(ptr.getType());
  if (!ptrTensorTy || !ptrTensorTy.hasStaticShape())
    return info;
  Type scalarPtrTy = ptrTensorTy.getElementType();
  Value cur = ptr;
  for (unsigned step = 0; step < 32; ++step) {
    Operation *def = cur.getDefiningOp();
    if (!def)
      break;
    llvm::StringRef name = def->getName().getStringRef();
    if (name == "tt.addptr" && def->getNumOperands() == 2) {
      if (isa<RankedTensorType>(cur.getType()))
        info.tensorOffsets.push_back(def->getOperand(1));
      else
        info.scalarOffsets.push_back(def->getOperand(1));
      cur = def->getOperand(0);
      continue;
    }
    if ((name == "tt.broadcast" || name == "tt.expand_dims" ||
         name == "tt.splat") &&
        def->getNumOperands() == 1) {
      cur = def->getOperand(0);
      continue;
    }
    break;
  }
  if (!isa<RankedTensorType>(cur.getType()) && cur.getType() == scalarPtrTy) {
    info.rawScalarPtr = cur;
    info.valid = true;
  }
  return info;
}

static bool isSplatConstantOne(Value value) {
  Operation *def = value.getDefiningOp();
  if (!def || def->getName().getStringRef() != "arith.constant")
    return false;
  if (auto dense = def->getAttrOfType<DenseElementsAttr>("value");
      dense && dense.isSplat()) {
    if (isa<IntegerType>(dense.getElementType()))
      return dense.getSplatValue<APInt>() == 1;
  }
  if (auto intAttr = def->getAttrOfType<IntegerAttr>("value"))
    return intAttr.getInt() == 1;
  return false;
}

/// If `off` is a 2D tensor derived from `make_range(start, end)` expanded
/// along one axis (with optional broadcast/extsi/unit-multiply), return the
/// axis along which the range varies (0 or 1); otherwise return -1.
static int detectUnitMakeRangeAxis2D(Value off, int64_t &start, int64_t &end) {
  Value cur = off;
  for (unsigned step = 0; step < 12; ++step) {
    Operation *def = cur.getDefiningOp();
    if (!def)
      return -1;
    llvm::StringRef name = def->getName().getStringRef();
    if ((name == "tt.broadcast" || name == "arith.extsi" ||
         name == "arith.extui") &&
        def->getNumOperands() == 1) {
      cur = def->getOperand(0);
      continue;
    }
    if (name == "arith.muli" && def->getNumOperands() == 2) {
      if (isSplatConstantOne(def->getOperand(1))) {
        cur = def->getOperand(0);
        continue;
      }
      if (isSplatConstantOne(def->getOperand(0))) {
        cur = def->getOperand(1);
        continue;
      }
      return -1;
    }
    if (name == "tt.reshape" && def->getNumOperands() == 1) {
      auto outTy = dyn_cast<RankedTensorType>(cur.getType());
      Value inner = def->getOperand(0);
      while (Operation *innerDef = inner.getDefiningOp()) {
        llvm::StringRef innerName = innerDef->getName().getStringRef();
        if ((innerName == "arith.extsi" || innerName == "arith.extui" ||
             innerName == "tt.expand_dims") &&
            innerDef->getNumOperands() == 1) {
          inner = innerDef->getOperand(0);
          continue;
        }
        if (innerName == "tt.make_range" && outTy && outTy.getRank() == 2) {
          auto sAttr = innerDef->getAttrOfType<IntegerAttr>("start");
          auto eAttr = innerDef->getAttrOfType<IntegerAttr>("end");
          if (!sAttr || !eAttr)
            return -1;
          start = sAttr.getInt();
          end = eAttr.getInt();
          if (outTy.getDimSize(1) == 1 && outTy.getDimSize(0) == (end - start))
            return 0;
          if (outTy.getDimSize(0) == 1 && outTy.getDimSize(1) == (end - start))
            return 1;
        }
        return -1;
      }
      return -1;
    }
    if (name == "tt.expand_dims" && def->getNumOperands() == 1) {
      auto axisAttr = def->getAttrOfType<IntegerAttr>("axis");
      if (!axisAttr)
        return -1;
      int64_t expandedAxis = axisAttr.getInt();
      Value inner = def->getOperand(0);
      while (Operation *innerDef = inner.getDefiningOp()) {
        llvm::StringRef innerName = innerDef->getName().getStringRef();
        if ((innerName == "arith.extsi" || innerName == "arith.extui") &&
            innerDef->getNumOperands() == 1) {
          inner = innerDef->getOperand(0);
          continue;
        }
        if (innerName == "tt.make_range") {
          auto sAttr = innerDef->getAttrOfType<IntegerAttr>("start");
          auto eAttr = innerDef->getAttrOfType<IntegerAttr>("end");
          if (!sAttr || !eAttr)
            return -1;
          start = sAttr.getInt();
          end = eAttr.getInt();
          if (expandedAxis == 1)
            return 0;
          if (expandedAxis == 0)
            return 1;
        }
        return -1;
      }
      return -1;
    }
    return -1;
  }
  return -1;
}

static Value ensureIntType(OpBuilder &b, Location loc, Value val,
                           IntegerType targetIntTy) {
  Type curTy = val.getType();
  if (auto tensorTy = dyn_cast<RankedTensorType>(curTy)) {
    auto elemInt = dyn_cast<IntegerType>(tensorTy.getElementType());
    if (!elemInt || elemInt == targetIntTy)
      return val;
    auto dstTy = RankedTensorType::get(tensorTy.getShape(), targetIntTy);
    if (elemInt.getWidth() < targetIntTy.getWidth()) {
      if (Operation *def = val.getDefiningOp();
          def && def->getName().getStringRef() == "arith.trunci" &&
          def->getNumOperands() == 1 && def->getOperand(0).getType() == dstTy)
        return def->getOperand(0);
      return createGenericOp(b, loc, "arith.extsi", dstTy, val)->getResult(0);
    }
    return createGenericOp(b, loc, "arith.trunci", dstTy, val)->getResult(0);
  }
  if (auto elemInt = dyn_cast<IntegerType>(curTy)) {
    if (elemInt == targetIntTy)
      return val;
    if (elemInt.getWidth() < targetIntTy.getWidth()) {
      if (Operation *def = val.getDefiningOp();
          def && def->getName().getStringRef() == "arith.trunci" &&
          def->getNumOperands() == 1 &&
          def->getOperand(0).getType() == targetIntTy)
        return def->getOperand(0);
      if (Operation *def = val.getDefiningOp();
          def && def->getName().getStringRef() == "arith.index_cast" &&
          def->getNumOperands() == 1 && def->getOperand(0).getType().isIndex())
        return createGenericOp(b, loc, "arith.index_cast", targetIntTy,
                               def->getOperand(0))
            ->getResult(0);
      return createGenericOp(b, loc, "arith.extsi", targetIntTy, val)
          ->getResult(0);
    }
    return createGenericOp(b, loc, "arith.trunci", targetIntTy, val)
        ->getResult(0);
  }
  return val;
}

static Value ensureBroadcastToShape(OpBuilder &b, Location loc, Value val,
                                    ArrayRef<int64_t> targetShape) {
  auto tensorTy = dyn_cast<RankedTensorType>(val.getType());
  if (!tensorTy) {
    auto dstTy = RankedTensorType::get(targetShape, val.getType());
    return createGenericOp(b, loc, "tt.splat", dstTy, val)->getResult(0);
  }
  if (tensorTy.getShape() == targetShape)
    return val;
  auto dstTy = RankedTensorType::get(targetShape, tensorTy.getElementType());
  return createGenericOp(b, loc, "tt.broadcast", dstTy, val)->getResult(0);
}

static bool isDefinedInsideBlock(Value v, Block *block) {
  Operation *def = v.getDefiningOp();
  return def && def->getBlock() == block;
}

/// Rebuild a pure offset/mask tensor expression inside `scopeBody`, optionally
/// swapping axes 0 and 1 for 2D transposed-gather canonicalization.
static Value rebuildPureTensorExprInScope(
    OpBuilder &b, Location loc, Value origVal, Block *scopeBody,
    bool swapAxes2D, DenseMap<Value, Value> &cache) {
  if (auto it = cache.find(origVal); it != cache.end())
    return it->second;

  auto origTensorTy = dyn_cast<RankedTensorType>(origVal.getType());
  if (!origTensorTy || !origTensorTy.hasStaticShape())
    return origVal;

  auto mapShape = [&](ArrayRef<int64_t> shape) -> SmallVector<int64_t, 4> {
    SmallVector<int64_t, 4> res(shape.begin(), shape.end());
    if (swapAxes2D && res.size() == 2)
      std::swap(res[0], res[1]);
    return res;
  };

  Operation *def = origVal.getDefiningOp();
  if (!def)
    return origVal;

  llvm::StringRef name = def->getName().getStringRef();

  // Splat constant -> fresh constant inside scope.
  if (name == "arith.constant") {
    if (auto dense = def->getAttrOfType<DenseElementsAttr>("value");
        dense && dense.isSplat()) {
      auto newShape = mapShape(origTensorTy.getShape());
      auto newTy =
          RankedTensorType::get(newShape, origTensorTy.getElementType());
      auto newDense = DenseElementsAttr::get(newTy, dense.getSplatValue<Attribute>());
      Value res = createGenericOp(
                      b, loc, "arith.constant", newTy, {},
                      {b.getNamedAttr("value", newDense)})
                      ->getResult(0);
      cache[origVal] = res;
      return res;
    }
  }

  // Fresh make_range inside scope so it never relies on an external hoisted range.
  if (name == "tt.make_range") {
    Value res = createGenericOp(b, loc, "tt.make_range", origTensorTy, {},
                                def->getAttrs())
                    ->getResult(0);
    cache[origVal] = res;
    return res;
  }

  // expand_dims from 1D -> 2D: keep 1D input external (or rebuilt if make_range)
  // and flip axis 0 <-> 1 when transposing.
  if (name == "tt.expand_dims" && def->getNumOperands() == 1) {
    auto axisAttr = def->getAttrOfType<IntegerAttr>("axis");
    if (axisAttr) {
      int64_t axis = axisAttr.getInt();
      Value inner = def->getOperand(0);
      if (Operation *innerDef = inner.getDefiningOp();
          innerDef &&
          (innerDef->getName().getStringRef() == "tt.make_range" ||
           isDefinedInsideBlock(inner, scopeBody))) {
        inner = rebuildPureTensorExprInScope(b, loc, inner, scopeBody,
                                             /*swapAxes2D=*/false, cache);
      }
      int64_t newAxis =
          (swapAxes2D && origTensorTy.getRank() == 2) ? (1 - axis) : axis;
      auto newShape = mapShape(origTensorTy.getShape());
      auto newTy =
          RankedTensorType::get(newShape, origTensorTy.getElementType());
      Value res = createGenericOp(
                      b, loc, "tt.expand_dims", newTy, inner,
                      {b.getNamedAttr("axis", b.getI32IntegerAttr(newAxis))})
                      ->getResult(0);
      cache[origVal] = res;
      return res;
    }
  }

  if (name == "tt.broadcast" && def->getNumOperands() == 1) {
    Value src = rebuildPureTensorExprInScope(b, loc, def->getOperand(0),
                                             scopeBody, swapAxes2D, cache);
    auto newShape = mapShape(origTensorTy.getShape());
    auto newTy = RankedTensorType::get(newShape, origTensorTy.getElementType());
    if (src.getType() == newTy) {
      cache[origVal] = src;
      return src;
    }
    Value res =
        createGenericOp(b, loc, "tt.broadcast", newTy, src)->getResult(0);
    cache[origVal] = res;
    return res;
  }

  if (name == "tt.splat" && def->getNumOperands() == 1) {
    auto newShape = mapShape(origTensorTy.getShape());
    auto newTy = RankedTensorType::get(newShape, origTensorTy.getElementType());
    Value res = createGenericOp(b, loc, "tt.splat", newTy, def->getOperand(0))
                    ->getResult(0);
    cache[origVal] = res;
    return res;
  }

  if ((name == "tt.reshape" || name == "tt.trans") &&
      def->getNumOperands() == 1) {
    // Eliminate [1, N] <-> [N, 1] reshapes/transposes (e.g. from ImplicitPermute)
    // by rebuilding the producer directly in the target singleton orientation.
    // BiShengIR HIVMToTritonGPU crashes on tt.reshape inside outlined SIMT scopes
    // when the enclosing tile is non-square (e.g. 128x64 or 64x256).
    auto srcTy = dyn_cast<RankedTensorType>(def->getOperand(0).getType());
    if (srcTy && srcTy.hasStaticShape() && srcTy.getRank() == 2 &&
        origTensorTy.getRank() == 2 &&
        srcTy.getDimSize(0) == origTensorTy.getDimSize(1) &&
        srcTy.getDimSize(1) == origTensorTy.getDimSize(0) &&
        (srcTy.getDimSize(0) == 1 || srcTy.getDimSize(1) == 1)) {
      Value res = rebuildPureTensorExprInScope(b, loc, def->getOperand(0),
                                               scopeBody, !swapAxes2D, cache);
      cache[origVal] = res;
      return res;
    }
    Value src = rebuildPureTensorExprInScope(b, loc, def->getOperand(0),
                                             scopeBody, /*swapAxes2D=*/false,
                                             cache);
    auto newShape = mapShape(origTensorTy.getShape());
    auto newTy = RankedTensorType::get(newShape, origTensorTy.getElementType());
    Value res =
        createGenericOp(b, loc, name, newTy, src, def->getAttrs())->getResult(0);
    cache[origVal] = res;
    return res;
  }

  // Pure elementwise integer/index/boolean ops.
  if (name == "arith.addi" || name == "arith.subi" || name == "arith.muli" ||
      name == "arith.extsi" || name == "arith.extui" ||
      name == "arith.trunci" || name == "arith.maxsi" ||
      name == "arith.minsi" || name == "arith.andi" || name == "arith.ori") {
    SmallVector<Value, 2> newOperands;
    for (Value operand : def->getOperands())
      newOperands.push_back(rebuildPureTensorExprInScope(
          b, loc, operand, scopeBody, swapAxes2D, cache));
    auto newShape = mapShape(origTensorTy.getShape());
    auto newTy = RankedTensorType::get(newShape, origTensorTy.getElementType());
    Value res =
        createGenericOp(b, loc, name, newTy, newOperands, def->getAttrs())
            ->getResult(0);
    cache[origVal] = res;
    return res;
  }

  // Fallback for arbitrary 2D tensor when transposing.
  if (swapAxes2D && origTensorTy.getRank() == 2) {
    auto newShape = mapShape(origTensorTy.getShape());
    auto newTy = RankedTensorType::get(newShape, origTensorTy.getElementType());
    Value res = createGenericOp(
                    b, loc, "tt.trans", newTy, origVal,
                    {b.getNamedAttr("order", b.getDenseI32ArrayAttr({1, 0}))})
                    ->getResult(0);
    cache[origVal] = res;
    return res;
  }
  return origVal;
}

/// Canonicalize tt.load / tt.store ops inside a materialized SIMT scope so:
/// 1. Raw scalar root pointers enter the scope and all address arithmetic is
///    rebuilt inside with a single tt.addptr (required by TritonToLinalg
///    pointer bridge and BiShengIR AxisInfo contiguity).
/// 2. Fresh tt.make_range is placed inside the scope so LICM/outline never
///    materializes the contiguous axis through SMEM.
/// 3. Transposed 2D gathers ([D, N] where dim 0 is unit-stride make_range and
///    dim 1 is discrete) are rewritten into row-contiguous [N, D] loads inside
///    the scope plus tt.trans immediately outside the scope.
static Operation *canonicalizeSimtScopeMemoryOps(Operation *scopeOp) {
  if (!scopeOp || scopeOp->getNumRegions() != 1 || scopeOp->getRegion(0).empty())
    return scopeOp;
  Block &body = scopeOp->getRegion(0).front();
  Operation *returnOp = body.empty() ? nullptr : &body.back();
  if (!returnOp || returnOp->getName().getStringRef() != "scope.return")
    return scopeOp;

  SmallVector<Operation *, 4> memOps;
  for (Operation &op : body) {
    llvm::StringRef name = op.getName().getStringRef();
    if (name == "tt.load" || name == "tt.store")
      memOps.push_back(&op);
  }
  if (memOps.empty())
    return scopeOp;

  // Track which scope.return operand indices were transposed from [D0, D1] to
  // [D1, D0] so we can update scopeOp's result types and insert tt.trans after.
  DenseMap<unsigned, RankedTensorType> transposedReturnOrigTypes;
  SmallVector<Operation *, 4> opsToErase;

  // Unify offset integer bitwidth across all memory ops inside the same fused
  // SIMT scope so shared row/column offsets CSE cleanly instead of materializing
  // duplicate i32 + i64 offset tensors (which increases register pressure and
  // causes stack spills on wide tiles like 64x256).
  unsigned scopeMaxWidth = 32;
  for (Operation *memOp : memOps) {
    if (memOp->getNumOperands() < 1)
      continue;
    DecomposedPtrChain preChain = decomposePtrChain(memOp->getOperand(0));
    if (!preChain.valid)
      continue;
    for (Value sOff : preChain.scalarOffsets)
      if (auto intTy = dyn_cast<IntegerType>(sOff.getType()))
        scopeMaxWidth = std::max(scopeMaxWidth, intTy.getWidth());
    for (Value tOff : preChain.tensorOffsets)
      if (auto tTy = dyn_cast<RankedTensorType>(tOff.getType()))
        if (auto intTy = dyn_cast<IntegerType>(tTy.getElementType()))
          scopeMaxWidth = std::max(scopeMaxWidth, intTy.getWidth());
  }

  for (Operation *memOp : memOps) {
    llvm::StringRef name = memOp->getName().getStringRef();
    bool isLoad = (name == "tt.load");
    if (memOp->getNumOperands() < 1)
      continue;
    Value origPtr = memOp->getOperand(0);
    auto origPtrTy = dyn_cast<RankedTensorType>(origPtr.getType());
    if (!origPtrTy || !origPtrTy.hasStaticShape())
      continue;

    DecomposedPtrChain chain = decomposePtrChain(origPtr);
    if (!chain.valid)
      continue;

    // Flatten top-level arith.addi inside tensorOffsets (e.g. ImplicitPermute
    // folds two addptrs into addptr(base, addi(range_bcast, row_bcast))).
    SmallVector<Value, 4> flatTensorOffsets;
    SmallVector<Value, 4> offsetWorklist(chain.tensorOffsets.rbegin(),
                                         chain.tensorOffsets.rend());
    while (!offsetWorklist.empty()) {
      Value off = offsetWorklist.pop_back_val();
      Operation *def = off.getDefiningOp();
      if (def && def->getName().getStringRef() == "arith.addi" &&
          def->getNumOperands() == 2) {
        offsetWorklist.push_back(def->getOperand(1));
        offsetWorklist.push_back(def->getOperand(0));
        continue;
      }
      if (def && def->getName().getStringRef() == "tt.splat" &&
          def->getNumOperands() == 1 &&
          !isa<RankedTensorType>(def->getOperand(0).getType())) {
        chain.scalarOffsets.push_back(def->getOperand(0));
        continue;
      }
      flatTensorOffsets.push_back(off);
    }
    chain.tensorOffsets = std::move(flatTensorOffsets);

    SmallVector<int64_t, 4> origShape(origPtrTy.getShape().begin(),
                                      origPtrTy.getShape().end());
    int rangeAxis = -1;
    int64_t rangeStart = 0, rangeEnd = 0;
    int rangeOffsetIdx = -1;
    bool hasAxis1Range = false;
    if (origShape.size() == 2) {
      for (size_t idx = 0; idx < chain.tensorOffsets.size(); ++idx) {
        int64_t s = 0, e = 0;
        int axis = detectUnitMakeRangeAxis2D(chain.tensorOffsets[idx], s, e);
        if (axis == 1)
          hasAxis1Range = true;
        if (axis == 0 && rangeAxis < 0) {
          rangeAxis = 0;
          rangeStart = s;
          rangeEnd = e;
          rangeOffsetIdx = static_cast<int>(idx);
        }
      }
    }

    // Check if this 2D load is a transposed gather whose only uses are via
    // scope.return.
    SmallVector<unsigned, 2> returnOperandIndices;
    bool canTranspose = isLoad && origShape.size() == 2 && rangeAxis == 0 &&
                        !hasAxis1Range && memOp->getNumResults() == 1;
    if (canTranspose) {
      Value res = memOp->getResult(0);
      for (OpOperand &use : res.getUses()) {
        if (use.getOwner() != returnOp) {
          canTranspose = false;
          break;
        }
        returnOperandIndices.push_back(use.getOperandNumber());
      }
      if (returnOperandIndices.empty())
        canTranspose = false;
    }

    SmallVector<int64_t, 4> loadShape = origShape;
    if (canTranspose)
      std::swap(loadShape[0], loadShape[1]);

    // Use the scope-unified integer offset bitwidth (i64 if any op in the
    // fused scope uses i64, else i32) so shared offsets CSE across loads.
    unsigned maxWidth = scopeMaxWidth;
    for (Value sOff : chain.scalarOffsets)
      if (auto intTy = dyn_cast<IntegerType>(sOff.getType()))
        maxWidth = std::max(maxWidth, intTy.getWidth());
    for (Value tOff : chain.tensorOffsets)
      if (auto tTy = dyn_cast<RankedTensorType>(tOff.getType()))
        if (auto intTy = dyn_cast<IntegerType>(tTy.getElementType()))
          maxWidth = std::max(maxWidth, intTy.getWidth());
    OpBuilder b(memOp);
    Location loc = memOp->getLoc();
    IntegerType offIntTy = b.getIntegerType(maxWidth);

    // 1. Sum scalar offsets (e.g. seq_start * sk_n + group * sk_h).
    Value scalarOffSum;
    for (Value sOff : chain.scalarOffsets) {
      Value promoted = ensureIntType(b, loc, sOff, offIntTy);
      scalarOffSum =
          scalarOffSum
              ? createGenericOp(b, loc, "arith.addi", offIntTy,
                                {scalarOffSum, promoted})
                    ->getResult(0)
              : promoted;
    }

    // 2. Rebuild non-range tensor offsets and keep them at row-vector shape
    //    [loadShape[0], 1] before broadcasting to [loadShape[0], loadShape[1]]
    //    so AxisInfo sees constancy=[1, D] + contiguity=[1, D] -> [1, D].
    DenseMap<Value, Value> rebuildCache;
    Value rowOrGeneralOff;
    Value trailingRangeOff;

    for (size_t idx = 0; idx < chain.tensorOffsets.size(); ++idx) {
      int64_t s = 0, e = 0;
      int detectedAxis =
          origShape.size() == 2
              ? detectUnitMakeRangeAxis2D(chain.tensorOffsets[idx], s, e)
              : -1;
      bool isTrailingUnitRange =
          origShape.size() == 2 &&
          ((canTranspose && static_cast<int>(idx) == rangeOffsetIdx) ||
           (!canTranspose && detectedAxis == 1));
      if (isTrailingUnitRange) {
        int64_t rs = canTranspose ? rangeStart : s;
        int64_t re = canTranspose ? rangeEnd : e;
        auto range1DTy = RankedTensorType::get({re - rs}, b.getI32Type());
        Value range1D =
            createGenericOp(
                b, loc, "tt.make_range", range1DTy, {},
                {b.getNamedAttr("start", b.getI32IntegerAttr(rs)),
                 b.getNamedAttr("end", b.getI32IntegerAttr(re))})
                ->getResult(0);
        range1D = ensureIntType(b, loc, range1D, offIntTy);
        auto expTy = RankedTensorType::get({1, re - rs}, offIntTy);
        Value exp = createGenericOp(
                        b, loc, "tt.expand_dims", expTy, range1D,
                        {b.getNamedAttr("axis", b.getI32IntegerAttr(0))})
                        ->getResult(0);
        Value bcast = ensureBroadcastToShape(b, loc, exp, loadShape);
        trailingRangeOff =
            trailingRangeOff
                ? createGenericOp(b, loc, "arith.addi", bcast.getType(),
                                  {trailingRangeOff, bcast})
                      ->getResult(0)
                : bcast;
        continue;
      }

      // Peel an outer tt.broadcast on 2D offsets so we keep [N, 1] shape
      // while combining with scalarOffSum.
      Value rawOff = chain.tensorOffsets[idx];
      if (origShape.size() == 2) {
        if (Operation *offDef = rawOff.getDefiningOp();
            offDef && offDef->getName().getStringRef() == "tt.broadcast" &&
            offDef->getNumOperands() == 1) {
          rawOff = offDef->getOperand(0);
        }
      }
      Value rebuilt = rebuildPureTensorExprInScope(
          b, loc, rawOff, &body, /*swapAxes2D=*/canTranspose, rebuildCache);
      rebuilt = ensureIntType(b, loc, rebuilt, offIntTy);
      if (!rowOrGeneralOff) {
        rowOrGeneralOff = rebuilt;
      } else {
        auto lhsTy = cast<RankedTensorType>(rowOrGeneralOff.getType());
        auto rhsTy = cast<RankedTensorType>(rebuilt.getType());
        if (lhsTy.getShape() != rhsTy.getShape()) {
          rowOrGeneralOff =
              ensureBroadcastToShape(b, loc, rowOrGeneralOff, loadShape);
          rebuilt = ensureBroadcastToShape(b, loc, rebuilt, loadShape);
        }
        rowOrGeneralOff = createGenericOp(b, loc, "arith.addi",
                                          rowOrGeneralOff.getType(),
                                          {rowOrGeneralOff, rebuilt})
                              ->getResult(0);
      }
    }

    if (scalarOffSum) {
      if (rowOrGeneralOff) {
        auto rTy = cast<RankedTensorType>(rowOrGeneralOff.getType());
        Value sSplat =
            createGenericOp(b, loc, "tt.splat", rTy, scalarOffSum)->getResult(0);
        rowOrGeneralOff = createGenericOp(b, loc, "arith.addi", rTy,
                                          {sSplat, rowOrGeneralOff})
                              ->getResult(0);
      } else {
        auto dstTy = RankedTensorType::get(loadShape, offIntTy);
        rowOrGeneralOff =
            createGenericOp(b, loc, "tt.splat", dstTy, scalarOffSum)
                ->getResult(0);
      }
    }

    Value totalOffset;
    if (rowOrGeneralOff)
      totalOffset = ensureBroadcastToShape(b, loc, rowOrGeneralOff, loadShape);
    if (trailingRangeOff) {
      totalOffset =
          totalOffset
              ? createGenericOp(b, loc, "arith.addi", totalOffset.getType(),
                                {totalOffset, trailingRangeOff})
                    ->getResult(0)
              : trailingRangeOff;
    }
    if (!totalOffset)
      continue;

    auto newPtrTensorTy =
        RankedTensorType::get(loadShape, origPtrTy.getElementType());
    Value splatPtr =
        createGenericOp(b, loc, "tt.splat", newPtrTensorTy, chain.rawScalarPtr)
            ->getResult(0);
    Value singleAddPtr =
        createGenericOp(b, loc, "tt.addptr", newPtrTensorTy,
                        {splatPtr, totalOffset})
            ->getResult(0);

    // Rebuild mask/other (if present) inside scope so constants and 1D->2D
    // mask broadcasts don't cross the scope boundary as 2D tensors.
    SmallVector<Value, 4> newOperands;
    newOperands.push_back(singleAddPtr);
    for (unsigned opIdx = 1; opIdx < memOp->getNumOperands(); ++opIdx) {
      Value opVal = memOp->getOperand(opIdx);
      if (isa<RankedTensorType>(opVal.getType())) {
        // For tt.store operand 1 is the stored value tensor, not a mask.
        if (!isLoad && opIdx == 1) {
          newOperands.push_back(opVal);
        } else {
          newOperands.push_back(rebuildPureTensorExprInScope(
              b, loc, opVal, &body, /*swapAxes2D=*/canTranspose, rebuildCache));
        }
      } else {
        newOperands.push_back(opVal);
      }
    }

    if (!canTranspose) {
      for (unsigned opIdx = 0; opIdx < newOperands.size(); ++opIdx)
        memOp->setOperand(opIdx, newOperands[opIdx]);
      memOp->removeAttr("ImplicitPermuteHandled");
      memOp->removeAttr("SimdDiscreteMask");
    } else {
      auto origResTy = cast<RankedTensorType>(memOp->getResult(0).getType());
      auto newResTy =
          RankedTensorType::get(loadShape, origResTy.getElementType());
      Operation *newLoad = createGenericOp(b, loc, "tt.load", newResTy,
                                           newOperands, memOp->getAttrs());
      newLoad->removeAttr("ImplicitPermuteHandled");
      newLoad->removeAttr("SimdDiscreteMask");
      for (unsigned retIdx : returnOperandIndices) {
        returnOp->setOperand(retIdx, newLoad->getResult(0));
        transposedReturnOrigTypes[retIdx] = origResTy;
      }
      opsToErase.push_back(memOp);
    }
  }

  for (Operation *deadLoad : opsToErase)
    deadLoad->erase();

  // Erase now-dead pure intermediate ops inside scope body in reverse order.
  for (Operation &op : llvm::make_early_inc_range(llvm::reverse(body))) {
    if (&op == returnOp)
      continue;
    llvm::StringRef name = op.getName().getStringRef();
    if (name == "tt.load" || name == "tt.store" || name == "tt.atomic_rmw" ||
        name == "tt.atomic_cas" || op.getNumRegions() != 0)
      continue;
    if (op.use_empty())
      op.erase();
  }

  if (transposedReturnOrigTypes.empty())
    return scopeOp;

  // Rebuild scopeOp with updated result types for transposed loads, and insert
  // tt.trans immediately after the scope to restore the original [D0, D1] type.
  OpBuilder outerBuilder(scopeOp);
  OperationState newScopeState(scopeOp->getLoc(), "scope.scope");
  SmallVector<Type, 4> newResultTypes;
  newResultTypes.reserve(returnOp->getNumOperands());
  for (Value retVal : returnOp->getOperands())
    newResultTypes.push_back(retVal.getType());
  newScopeState.addTypes(newResultTypes);
  newScopeState.addAttributes(scopeOp->getAttrs());
  newScopeState.addRegion();
  Operation *newScopeOp = outerBuilder.create(newScopeState);
  newScopeOp->getRegion(0).takeBody(scopeOp->getRegion(0));

  outerBuilder.setInsertionPointAfter(newScopeOp);
  for (unsigned idx = 0; idx < scopeOp->getNumResults(); ++idx) {
    Value oldRes = scopeOp->getResult(idx);
    Value newRes = newScopeOp->getResult(idx);
    if (auto it = transposedReturnOrigTypes.find(idx);
        it != transposedReturnOrigTypes.end()) {
      Value transposed =
          createGenericOp(
              outerBuilder, newScopeOp->getLoc(), "tt.trans", it->second,
              newRes,
              {outerBuilder.getNamedAttr(
                  "order", outerBuilder.getDenseI32ArrayAttr({1, 0}))})
              ->getResult(0);
      oldRes.replaceAllUsesWith(transposed);
    } else {
      oldRes.replaceAllUsesWith(newRes);
    }
  }
  scopeOp->erase();
  return newScopeOp;
}

static LogicalResult wrapAnchorOperation(Operation *op,
                                         int64_t superblockFactor) {
  OpBuilder builder(op);
  OperationState scopeState(op->getLoc(), "scope.scope");
  scopeState.addTypes(op->getResultTypes());
  scopeState.addRegion();
  Operation *scopeOp = builder.create(scopeState);
  setScopeExecutionAttrs(scopeOp, builder, superblockFactor);

  Region &scopeRegion = scopeOp->getRegion(0);
  auto *scopeBody = new Block();
  scopeRegion.push_back(scopeBody);

  SmallVector<Value> originalResults(op->getResults());
  op->moveBefore(scopeBody, scopeBody->end());

  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(scopeBody);
  OperationState returnState(op->getLoc(), "scope.return");
  returnState.addOperands(originalResults);
  Operation *returnOp = bodyBuilder.create(returnState);

  if (scopeOp->getNumResults() != originalResults.size())
    return op->emitError("SIMT scope result count does not match anchor op");

  for (auto [original, replacement] :
       llvm::zip_equal(originalResults, scopeOp->getResults())) {
    original.replaceAllUsesExcept(replacement, returnOp);
  }
  canonicalizeSimtScopeMemoryOps(scopeOp);
  return success();
}

/// Wrap an exact planned operation set and thread only values that escape it.
/// `insertionPoint` lets solve_tril move pure mask setup across the initial
/// loads while keeping those loads outside, matching the hand-written scope.
static LogicalResult wrapAnchorRange(ArrayRef<Operation *> ops,
                                     Operation *insertionPoint,
                                     int64_t superblockFactor) {
  if (ops.empty())
    return success();
  Block *parent = insertionPoint ? insertionPoint->getBlock() : nullptr;
  if (!parent)
    return failure();

  DenseSet<Operation *> planned;
  for (Operation *op : ops) {
    if (!op || op->getBlock() != parent || !isMaterializable(op))
      return failure();
    planned.insert(op);
  }

  auto isInsideRange = [&](Operation *user) {
    for (Operation *owner = user; owner; owner = owner->getParentOp())
      if (planned.contains(owner))
        return true;
    return false;
  };

  SmallVector<Value> escaping;
  DenseSet<Value> seen;
  for (Operation *op : ops)
    for (Value result : op->getResults())
      for (OpOperand &use : result.getUses())
        if (!isInsideRange(use.getOwner()) && seen.insert(result).second) {
          escaping.push_back(result);
          break;
        }

  OpBuilder builder(insertionPoint);
  OperationState scopeState(insertionPoint->getLoc(), "scope.scope");
  SmallVector<Type> escapingTypes;
  escapingTypes.reserve(escaping.size());
  for (Value value : escaping)
    escapingTypes.push_back(value.getType());
  scopeState.addTypes(escapingTypes);
  scopeState.addRegion();
  Operation *scopeOp = builder.create(scopeState);
  setScopeExecutionAttrs(scopeOp, builder, superblockFactor);

  Region &scopeRegion = scopeOp->getRegion(0);
  auto *scopeBody = new Block();
  scopeRegion.push_back(scopeBody);
  for (Operation *op : ops)
    op->moveBefore(scopeBody, scopeBody->end());

  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(scopeBody);
  OperationState returnState(insertionPoint->getLoc(), "scope.return");
  returnState.addOperands(escaping);
  Operation *returnOp = bodyBuilder.create(returnState);

  if (scopeOp->getNumResults() != escaping.size())
    return failure();
  for (auto [original, replacement] :
       llvm::zip_equal(escaping, scopeOp->getResults())) {
    for (OpOperand &use : llvm::make_early_inc_range(original.getUses()))
      if (use.getOwner() != returnOp && !isInsideRange(use.getOwner()))
        use.set(replacement);
  }
  canonicalizeSimtScopeMemoryOps(scopeOp);
  return success();
}

} // namespace

LogicalResult materializeSimtAnchorPlan(ModuleOp module,
                                        const SimtAnchorPlan &plan,
                                        int64_t superblockFactor) {
  if (!isSupportedSuperBlockFactor(superblockFactor))
    return module.emitError("SIMT scope superblock factor must be one of ")
           << kSupportedSuperBlockFactorsDescription;
  struct PlannedRange {
    SmallVector<Operation *> operations;
    Operation *insertionPoint = nullptr;
  };
  SmallVector<Operation *> anchorOps;
  SmallVector<PlannedRange> anchorRanges;
  DenseSet<Operation *> coveredByRange;

  for (const SimtAnchorDescriptor &anchor : plan.anchors) {
    Operation *op = anchor.operation;
    if (!anchor.materializable || !op || coveredByRange.contains(op))
      continue;
    if (hasEnclosingVectorMode(op, "simt"))
      continue;

    if (anchor.scopeOperations.size() > 1) {
      for (Operation *rangeOp : anchor.scopeOperations)
        coveredByRange.insert(rangeOp);
      PlannedRange range;
      llvm::append_range(range.operations, anchor.scopeOperations);
      range.insertionPoint = anchor.scopeInsertionPoint;
      anchorRanges.push_back(std::move(range));
      continue;
    }

    if (!isMaterializable(op))
      return op->emitError(
          "SIMT anchor is not materializable as a local scope");
    anchorOps.push_back(op);
  }

  int64_t materialized = 0;
  for (const PlannedRange &range : anchorRanges) {
    if (failed(wrapAnchorRange(range.operations, range.insertionPoint,
                               superblockFactor)))
      return failure();
    ++materialized;
  }
  for (Operation *op : anchorOps) {
    if (failed(wrapAnchorOperation(op, superblockFactor)))
      return failure();
    ++materialized;
  }

  if (materialized == 0)
    return module.emitError(
        "mixed_simd_simt has no materializable local SIMT scope");

  // Fuse consecutive local SIMT scopes in the same block separated only by
  // independent pure ops (e.g. tt.trans emitted by ImplicitPermute between K
  // and V gathers), moving those pure ops right after the fused scope.
  auto isLocalSimtScopeOp = [](Operation *op) -> bool {
    if (!op || op->getName().getStringRef() != "scope.scope" ||
        op->getNumRegions() != 1 || op->getRegion(0).empty())
      return false;
    auto mode = getVectorMode(op);
    return mode && mode.getValue() == "simt";
  };
  auto isPurePostScopeOp = [](Operation *op) -> bool {
    if (!op || op->getNumRegions() != 0 ||
        op->hasTrait<OpTrait::IsTerminator>())
      return false;
    llvm::StringRef n = op->getName().getStringRef();
    return n == "tt.trans" || n == "tt.reshape" || n == "tt.expand_dims" ||
           n == "tt.broadcast" || n == "tt.splat" || n == "arith.constant" ||
           n == "arith.extsi" || n == "arith.extui" || n == "arith.trunci" ||
           n == "arith.addi" || n == "arith.subi" || n == "arith.muli" ||
           n == "tt.addptr";
  };
  auto opDependsOnSet = [](Operation *root,
                           const DenseSet<Operation *> &producers) -> bool {
    bool depends = false;
    root->walk([&](Operation *nested) {
      for (Value operand : nested->getOperands()) {
        if (Operation *def = operand.getDefiningOp();
            def && producers.contains(def)) {
          depends = true;
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    return depends;
  };

  module.walk([&](Block *block) {
    bool changed = true;
    while (changed) {
      changed = false;
      for (Operation &op : *block) {
        if (!isLocalSimtScopeOp(&op))
          continue;
        Operation *scopeA = &op;
        auto factorA =
            scopeA->getAttrOfType<IntegerAttr>(kScopeSuperblockFactorAttr);
        SmallVector<Operation *, 8> between;
        Operation *scopeB = nullptr;
        for (Operation *cur = scopeA->getNextNode(); cur;
             cur = cur->getNextNode()) {
          if (isLocalSimtScopeOp(cur)) {
            auto factorB =
                cur->getAttrOfType<IntegerAttr>(kScopeSuperblockFactorAttr);
            if (factorA == factorB)
              scopeB = cur;
            break;
          }
          if (!isPurePostScopeOp(cur))
            break;
          between.push_back(cur);
        }
        if (!scopeB)
          continue;

        DenseSet<Operation *> priorOps;
        priorOps.insert(scopeA);
        for (Operation *bOp : between)
          priorOps.insert(bOp);
        if (opDependsOnSet(scopeB, priorOps))
          continue;

        // Sink intervening pure ops (e.g. tt.trans of scopeA) right after
        // scopeB, then merge scopeA + scopeB into one scope.scope.
        Block &bodyA = scopeA->getRegion(0).front();
        Block &bodyB = scopeB->getRegion(0).front();
        Operation *retA = &bodyA.back();
        Operation *retB = &bodyB.back();
        if (retA->getName().getStringRef() != "scope.return" ||
            retB->getName().getStringRef() != "scope.return")
          continue;

        SmallVector<Value, 4> combinedReturns;
        SmallVector<Type, 4> combinedTypes;
        for (Value v : retA->getOperands()) {
          combinedReturns.push_back(v);
          combinedTypes.push_back(v.getType());
        }
        for (Value v : retB->getOperands()) {
          combinedReturns.push_back(v);
          combinedTypes.push_back(v.getType());
        }

        OpBuilder builder(scopeA);
        OperationState fusedState(scopeA->getLoc(), "scope.scope");
        fusedState.addTypes(combinedTypes);
        fusedState.addAttributes(scopeA->getAttrs());
        fusedState.addRegion();
        Operation *fused = builder.create(fusedState);
        Block *fusedBody = new Block();
        fused->getRegion(0).push_back(fusedBody);

        for (Operation &inner : llvm::make_early_inc_range(bodyA))
          if (&inner != retA)
            inner.moveBefore(fusedBody, fusedBody->end());
        for (Operation &inner : llvm::make_early_inc_range(bodyB))
          if (&inner != retB)
            inner.moveBefore(fusedBody, fusedBody->end());

        OpBuilder retBuilder = OpBuilder::atBlockEnd(fusedBody);
        createGenericOp(retBuilder, scopeA->getLoc(), "scope.return", {},
                        combinedReturns);

        const unsigned numA = scopeA->getNumResults();
        for (unsigned idx = 0; idx < numA; ++idx)
          scopeA->getResult(idx).replaceAllUsesWith(fused->getResult(idx));
        for (unsigned idx = 0; idx < scopeB->getNumResults(); ++idx)
          scopeB->getResult(idx).replaceAllUsesWith(
              fused->getResult(numA + idx));

        Operation *insertAfter = fused;
        for (Operation *bOp : between) {
          bOp->moveAfter(insertAfter);
          insertAfter = bOp;
        }
        scopeB->erase();
        scopeA->erase();
        canonicalizeSimtScopeMemoryOps(fused);
        changed = true;
        break;
      }
    }
  });

  return success();
}

namespace {

static bool containsLocalSimtScope(ModuleOp module) {
  bool found = false;
  module.walk([&](Operation *op) {
    if (op->getName().getStringRef() != "scope.scope")
      return WalkResult::advance();
    auto mode = getVectorMode(op);
    if (!mode || mode.getValue() != "simt")
      return WalkResult::advance();
    found = true;
    return WalkResult::interrupt();
  });
  return found;
}

struct MaterializeSimtScopesPass
    : public impl::MaterializeSimtScopesPassBase<MaterializeSimtScopesPass> {
  using MaterializeSimtScopesPassBase::MaterializeSimtScopesPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!isMixedModelDecision(module))
      return;
    if (containsLocalSimtScope(module))
      return;
    module.emitError(
        "mixed_simd_simt requires a materialized scope.scope<simt> contract");
    signalPassFailure();
  }
};

} // namespace
} // namespace ascend
} // namespace mlir
