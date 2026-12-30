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
  // A 2-D pointer chain can have only one 1-D -> 2-D expansion. Remember
  // its axis rather than inferring it from possibly equal extents.
  Operation *pointerExpansion = nullptr;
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
    if (name == "tt.expand_dims" && ptrTensorTy.getRank() == 2 &&
        cast<RankedTensorType>(cur.getType()).getRank() == 2) {
      auto axis = def->getAttrOfType<IntegerAttr>("axis");
      if (!axis || (axis.getInt() != 0 && axis.getInt() != 1))
        return info;
      info.pointerExpansion = def;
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

// A sibling SIMD load can still use the same expanded pointer. Its lowering
// cannot consume expand_dims on pointers. Keep the scalar base and expand
// the integer offset instead, without moving the load or its mask.
static void normalizeSharedPointerExpansion(Operation *expand) {
  if (expand->use_empty())
    return;
  Operation *add = expand->getOperand(0).getDefiningOp();
  if (!add || add->getName().getStringRef() != "tt.addptr")
    return;
  Operation *splat = add->getOperand(0).getDefiningOp();
  if (!splat || splat->getName().getStringRef() != "tt.splat")
    return;
  auto ptrTy = cast<RankedTensorType>(expand->getResult(0).getType());
  Value offset = add->getOperand(1);
  auto offTy = dyn_cast<RankedTensorType>(offset.getType());
  if (!offTy || offTy.getRank() != 1 || offTy.getEncoding() ||
      ptrTy.getEncoding())
    return;
  OpBuilder b(expand);
  Location loc = expand->getLoc();
  auto expandedTy =
      RankedTensorType::get(ptrTy.getShape(), offTy.getElementType());
  Value base = createGenericOp(b, loc, "tt.splat", ptrTy, splat->getOperand(0))
                   ->getResult(0);
  Value off = createGenericOp(b, loc, "tt.expand_dims", expandedTy, offset,
                              {b.getNamedAttr("axis", expand->getAttr("axis"))})
                  ->getResult(0);
  Value ptr =
      createGenericOp(b, loc, "tt.addptr", ptrTy, {base, off})->getResult(0);
  expand->getResult(0).replaceAllUsesWith(ptr);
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

static std::optional<int64_t> getSplatIntConstantValue(Value value) {
  Operation *def = value.getDefiningOp();
  if (!def || def->getName().getStringRef() != "arith.constant")
    return std::nullopt;
  if (auto dense = def->getAttrOfType<DenseElementsAttr>("value");
      dense && dense.isSplat() && isa<IntegerType>(dense.getElementType()))
    return dense.getSplatValue<APInt>().getSExtValue();
  if (auto intAttr = def->getAttrOfType<IntegerAttr>("value"))
    return intAttr.getInt();
  return std::nullopt;
}

/// If `off` is a 2D tensor derived from `make_range(start, end) + constShift`
/// expanded along one axis (with optional broadcast/extsi/unit-multiply),
/// return the axis along which the range varies (0 or 1); otherwise return -1.
static int detectUnitMakeRangeAxis2D(Value off, int64_t &start, int64_t &end,
                                     int64_t *constShiftOut = nullptr) {
  int64_t constShift = 0;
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
    if (name == "arith.addi" && def->getNumOperands() == 2) {
      if (auto c = getSplatIntConstantValue(def->getOperand(1))) {
        constShift += *c;
        cur = def->getOperand(0);
        continue;
      }
      if (auto c = getSplatIntConstantValue(def->getOperand(0))) {
        constShift += *c;
        cur = def->getOperand(1);
        continue;
      }
      return -1;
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
        if (innerName == "arith.addi" && innerDef->getNumOperands() == 2) {
          if (auto c = getSplatIntConstantValue(innerDef->getOperand(1))) {
            constShift += *c;
            inner = innerDef->getOperand(0);
            continue;
          }
          if (auto c = getSplatIntConstantValue(innerDef->getOperand(0))) {
            constShift += *c;
            inner = innerDef->getOperand(1);
            continue;
          }
          return -1;
        }
        if (innerName == "tt.make_range" && outTy && outTy.getRank() == 2) {
          auto sAttr = innerDef->getAttrOfType<IntegerAttr>("start");
          auto eAttr = innerDef->getAttrOfType<IntegerAttr>("end");
          if (!sAttr || !eAttr)
            return -1;
          start = sAttr.getInt();
          end = eAttr.getInt();
          if (constShiftOut)
            *constShiftOut = constShift;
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
        if (innerName == "arith.addi" && innerDef->getNumOperands() == 2) {
          if (auto c = getSplatIntConstantValue(innerDef->getOperand(1))) {
            constShift += *c;
            inner = innerDef->getOperand(0);
            continue;
          }
          if (auto c = getSplatIntConstantValue(innerDef->getOperand(0))) {
            constShift += *c;
            inner = innerDef->getOperand(1);
            continue;
          }
          return -1;
        }
        if (innerName == "tt.make_range") {
          auto sAttr = innerDef->getAttrOfType<IntegerAttr>("start");
          auto eAttr = innerDef->getAttrOfType<IntegerAttr>("end");
          if (!sAttr || !eAttr)
            return -1;
          start = sAttr.getInt();
          end = eAttr.getInt();
          if (constShiftOut)
            *constShiftOut = constShift;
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
    if (Operation *def = val.getDefiningOp();
        def &&
        (def->getName().getStringRef() == "arith.extsi" ||
         def->getName().getStringRef() == "arith.extui") &&
        def->getNumOperands() == 1 && def->getOperand(0).getType() == dstTy)
      return def->getOperand(0);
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
    if (Operation *def = val.getDefiningOp();
        def &&
        (def->getName().getStringRef() == "arith.extsi" ||
         def->getName().getStringRef() == "arith.extui") &&
        def->getNumOperands() == 1 &&
        def->getOperand(0).getType() == targetIntTy)
      return def->getOperand(0);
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

/// Extract a 1D i1 predicate when `mask2D` is purely a broadcast of a 1D
/// predicate along the non-row axis (row-only mask).
/// When `expectAxis0Expand` is false ([N, D] load): expects expand_dims axis=1.
/// When `expectAxis0Expand` is true ([D, N] transposed load or [M, N] scores):
/// expects expand_dims axis=0.
static Value extractRowBroadcastPredicate1D(Value mask2D,
                                            bool expectAxis0Expand) {
  if (!mask2D)
    return Value();
  auto maskTy = dyn_cast<RankedTensorType>(mask2D.getType());
  if (!maskTy || maskTy.getRank() != 2 || !maskTy.getElementType().isInteger(1))
    return Value();
  Value cur = mask2D;
  if (Operation *def = cur.getDefiningOp();
      def && def->getName().getStringRef() == "tt.broadcast" &&
      def->getNumOperands() == 1)
    cur = def->getOperand(0);
  Operation *def = cur.getDefiningOp();
  if (!def || def->getNumOperands() != 1)
    return Value();
  llvm::StringRef name = def->getName().getStringRef();
  auto curTy = dyn_cast<RankedTensorType>(cur.getType());
  if (!curTy || curTy.getRank() != 2)
    return Value();
  Value inner = def->getOperand(0);
  auto innerTy = dyn_cast<RankedTensorType>(inner.getType());
  if (!innerTy || innerTy.getRank() != 1 ||
      !innerTy.getElementType().isInteger(1))
    return Value();
  if (name == "tt.expand_dims") {
    auto axisAttr = def->getAttrOfType<IntegerAttr>("axis");
    if (!axisAttr)
      return Value();
    int64_t expectedAxis = expectAxis0Expand ? 0 : 1;
    if (axisAttr.getInt() == expectedAxis)
      return inner;
    return Value();
  }
  if (name == "tt.reshape") {
    if (expectAxis0Expand && curTy.getDimSize(0) == 1 &&
        curTy.getDimSize(1) == innerTy.getDimSize(0))
      return inner;
    if (!expectAxis0Expand && curTy.getDimSize(1) == 1 &&
        curTy.getDimSize(0) == innerTy.getDimSize(0))
      return inner;
  }
  return Value();
}

static bool isNegLargeSplatFloat(Value v) {
  if (!v)
    return false;
  Operation *def = v.getDefiningOp();
  if (!def || def->getName().getStringRef() != "arith.constant")
    return false;
  auto checkAPFloat = [](const llvm::APFloat &fp) -> bool {
    if (fp.isInfinity() && fp.isNegative())
      return true;
    return fp.convertToDouble() <= -1.0e20;
  };
  if (auto dense = def->getAttrOfType<DenseElementsAttr>("value");
      dense && dense.isSplat() && isa<FloatType>(dense.getElementType()))
    return checkAPFloat(dense.getSplatValue<llvm::APFloat>());
  if (auto flt = def->getAttrOfType<FloatAttr>("value"))
    return checkAPFloat(flt.getValue());
  return false;
}

static bool isSplatIntConstant(Value val, int64_t expected) {
  Operation *def = val.getDefiningOp();
  if (!def || def->getName().getStringRef() != "arith.constant")
    return false;
  if (auto dense = def->getAttrOfType<DenseElementsAttr>("value");
      dense && dense.isSplat() && isa<IntegerType>(dense.getElementType()))
    return dense.getSplatValue<APInt>().getSExtValue() == expected;
  if (auto iAttr = def->getAttrOfType<IntegerAttr>("value"))
    return iAttr.getInt() == expected;
  return false;
}

/// If `pred1D` is `tok >= 0` (`sge 0` or `sgt -1`), return the 1D integer
/// token tensor `tok`; otherwise return null.
static Value extractNonNegativeToken1D(Value pred1D) {
  Operation *def = pred1D.getDefiningOp();
  if (!def || def->getName().getStringRef() != "arith.cmpi" ||
      def->getNumOperands() != 2)
    return Value();
  auto predAttr = def->getAttrOfType<IntegerAttr>("predicate");
  if (!predAttr)
    return Value();
  // arith::CmpIPredicate: sge = 5, sgt = 4.
  const int64_t pred = predAttr.getInt();
  Value lhs = def->getOperand(0);
  Value rhs = def->getOperand(1);
  auto lhsTy = dyn_cast<RankedTensorType>(lhs.getType());
  if (!lhsTy || lhsTy.getRank() != 1 || !isa<IntegerType>(lhsTy.getElementType()))
    return Value();
  if ((pred == 5 && isSplatIntConstant(rhs, 0)) ||
      (pred == 4 && isSplatIntConstant(rhs, -1)))
    return lhs;
  return Value();
}

static bool usesCachedValue(Value val, const DenseMap<Value, Value> &cache,
                            unsigned depth = 0) {
  if (cache.count(val))
    return true;
  if (depth >= 4)
    return false;
  Operation *def = val.getDefiningOp();
  if (!def)
    return false;
  llvm::StringRef n = def->getName().getStringRef();
  if (n != "arith.addi" && n != "arith.subi" && n != "arith.muli" &&
      n != "arith.extsi" && n != "arith.extui" && n != "arith.trunci")
    return false;
  for (Value op : def->getOperands())
    if (usesCachedValue(op, cache, depth + 1))
      return true;
  return false;
}

/// Return true if `val` (or a pure integer/expand/mul/add expression feeding
/// it) is already clamped to 0 when `!pred1D` via `arith.select(pred1D, _, 0)`.
static bool isAlreadyZeroClampedByPred(Value val, Value pred1D,
                                       unsigned depth = 0) {
  if (!val || depth >= 8)
    return false;
  Operation *def = val.getDefiningOp();
  if (!def)
    return false;
  llvm::StringRef n = def->getName().getStringRef();
  if (n == "arith.select" && def->getNumOperands() == 3) {
    if (def->getOperand(0) == pred1D && isSplatIntConstant(def->getOperand(2), 0))
      return true;
  }
  if ((n == "tt.expand_dims" || n == "tt.broadcast" || n == "arith.extsi" ||
       n == "arith.extui" || n == "arith.trunci") &&
      def->getNumOperands() == 1)
    return isAlreadyZeroClampedByPred(def->getOperand(0), pred1D, depth + 1);
  if ((n == "arith.muli" || n == "arith.addi") && def->getNumOperands() == 2)
    return isAlreadyZeroClampedByPred(def->getOperand(0), pred1D, depth + 1) ||
           isAlreadyZeroClampedByPred(def->getOperand(1), pred1D, depth + 1);
  return false;
}

struct CvAttentionScopeInfo {
  bool matched = false;
  Value loopIV;
  DenseSet<Value> scoreMaskedPreds;
};

/// Detect whether `scopeOp` is a 2D indirect-gather SIMT scope inside a
/// CV-attention scf.for loop (2+ tt.dot + softmax exp/exp2 + tt.reduce +
/// valid-masked QK score select to -inf/-large). Strictly scoped so non-GQA /
/// non-attention operators are completely untouched.
static CvAttentionScopeInfo detectCvAttentionScope(Operation *scopeOp) {
  CvAttentionScopeInfo info;
  if (!scopeOp || scopeOp->getNumRegions() != 1 || scopeOp->getRegion(0).empty())
    return info;
  Operation *parentLoop = scopeOp->getParentOp();
  if (!parentLoop || parentLoop->getName().getStringRef() != "scf.for" ||
      parentLoop->getNumRegions() < 1 || parentLoop->getRegion(0).empty())
    return info;
  Block &loopBody = parentLoop->getRegion(0).front();
  if (loopBody.getNumArguments() < 1)
    return info;

  // Scope body must contain only 2D tt.load memory ops (no stores/atomics).
  Block &scopeBody = scopeOp->getRegion(0).front();
  int64_t loadCount = 0;
  for (Operation &op : scopeBody) {
    llvm::StringRef n = op.getName().getStringRef();
    if (n == "tt.store" || n == "tt.atomic_rmw" || n == "tt.atomic_cas")
      return info;
    if (n == "tt.load") {
      if (op.getNumResults() != 1)
        return info;
      auto resTy = dyn_cast<RankedTensorType>(op.getResult(0).getType());
      if (!resTy || resTy.getRank() != 2 || !resTy.hasStaticShape())
        return info;
      ++loadCount;
    }
  }
  if (loadCount == 0)
    return info;

  int64_t dotCount = 0;
  bool hasSoftmaxExp = false;
  bool hasReduce = false;
  auto collectScorePred = [&](Value cond) {
    if (Value p = extractRowBroadcastPredicate1D(cond, /*expectAxis0Expand=*/true)) {
      info.scoreMaskedPreds.insert(p);
      return;
    }
    if (Operation *cDef = cond.getDefiningOp();
        cDef && cDef->getName().getStringRef() == "arith.andi" &&
        cDef->getNumOperands() == 2) {
      if (Value p0 = extractRowBroadcastPredicate1D(cDef->getOperand(0), true))
        info.scoreMaskedPreds.insert(p0);
      if (Value p1 = extractRowBroadcastPredicate1D(cDef->getOperand(1), true))
        info.scoreMaskedPreds.insert(p1);
    }
  };

  for (Operation &op : loopBody) {
    if (&op == scopeOp)
      continue;
    llvm::StringRef n = op.getName().getStringRef();
    if (n == "tt.dot")
      ++dotCount;
    else if (n == "math.exp2" || n == "math.exp")
      hasSoftmaxExp = true;
    else if (n == "tt.reduce")
      hasReduce = true;
    else if (n == "arith.select" && op.getNumOperands() == 3) {
      auto resTy = dyn_cast<RankedTensorType>(op.getResult(0).getType());
      if (resTy && resTy.getRank() == 2 && isa<FloatType>(resTy.getElementType())) {
        if (isNegLargeSplatFloat(op.getOperand(2)))
          collectScorePred(op.getOperand(0));
      }
    }
  }

  if (dotCount >= 2 && hasSoftmaxExp && hasReduce &&
      !info.scoreMaskedPreds.empty()) {
    info.matched = true;
    info.loopIV = loopBody.getArgument(0);
  }
  return info;
}

/// Rebuild a pure offset/mask tensor expression inside `scopeBody`, optionally
/// swapping axes 0 and 1 for 2D transposed-gather canonicalization and
/// optionally narrowing i64 integer arithmetic to i32 (for CV-attention LDG.b128).
static Value rebuildPureTensorExprInScope(
    OpBuilder &b, Location loc, Value origVal, Block *scopeBody,
    bool swapAxes2D, DenseMap<Value, Value> &cache,
    bool narrowI64ToI32 = false, Value antiHoistIV = Value()) {
  if (auto it = cache.find(origVal); it != cache.end())
    return it->second;

  auto origTensorTy = dyn_cast<RankedTensorType>(origVal.getType());
  if (!origTensorTy || !origTensorTy.hasStaticShape())
    return origVal;

  auto mapElemType = [&](Type elemTy) -> Type {
    if (narrowI64ToI32 && elemTy.isInteger(64))
      return b.getI32Type();
    return elemTy;
  };

  auto mapShape = [&](ArrayRef<int64_t> shape) -> SmallVector<int64_t, 4> {
    SmallVector<int64_t, 4> res(shape.begin(), shape.end());
    if (swapAxes2D && res.size() == 2)
      std::swap(res[0], res[1]);
    return res;
  };

  Operation *def = origVal.getDefiningOp();
  if (!def) {
    if (narrowI64ToI32 && origTensorTy.getElementType().isInteger(64)) {
      Value res = ensureIntType(b, loc, origVal, b.getI32Type());
      cache[origVal] = res;
      return res;
    }
    return origVal;
  }

  llvm::StringRef name = def->getName().getStringRef();

  // When narrowing i64->i32, peel extsi/extui from i32 directly.
  if (narrowI64ToI32 && (name == "arith.extsi" || name == "arith.extui") &&
      def->getNumOperands() == 1 && origTensorTy.getElementType().isInteger(64)) {
    auto srcTy = dyn_cast<RankedTensorType>(def->getOperand(0).getType());
    if (srcTy && srcTy.getElementType().isInteger(32)) {
      Value res = rebuildPureTensorExprInScope(b, loc, def->getOperand(0),
                                               scopeBody, swapAxes2D, cache,
                                               narrowI64ToI32, antiHoistIV);
      cache[origVal] = res;
      return res;
    }
  }

  // Splat constant -> fresh constant inside scope.
  if (name == "arith.constant") {
    if (auto dense = def->getAttrOfType<DenseElementsAttr>("value");
        dense && dense.isSplat()) {
      auto newShape = mapShape(origTensorTy.getShape());
      Type newElemTy = mapElemType(origTensorTy.getElementType());
      auto newTy = RankedTensorType::get(newShape, newElemTy);
      Attribute splatVal = dense.getSplatValue<Attribute>();
      if (narrowI64ToI32 && origTensorTy.getElementType().isInteger(64)) {
        int32_t v32 = static_cast<int32_t>(dense.getSplatValue<APInt>().getSExtValue());
        splatVal = b.getI32IntegerAttr(v32);
      }
      auto newDense = DenseElementsAttr::get(newTy, splatVal);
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
    if (antiHoistIV) {
      Value iv32 = antiHoistIV;
      if (iv32.getType().isIndex())
        iv32 = createGenericOp(b, loc, "arith.index_cast", b.getI32Type(), iv32)
                   ->getResult(0);
      else
        iv32 = ensureIntType(b, loc, iv32, b.getI32Type());
      Value ivSplat =
          createGenericOp(b, loc, "tt.splat", origTensorTy, iv32)->getResult(0);
      Value rAdd =
          createGenericOp(b, loc, "arith.addi", origTensorTy, {res, ivSplat})
              ->getResult(0);
      res = createGenericOp(b, loc, "arith.subi", origTensorTy, {rAdd, ivSplat})
                ->getResult(0);
    }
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
      if (cache.count(inner) || usesCachedValue(inner, cache)) {
        inner = rebuildPureTensorExprInScope(b, loc, inner, scopeBody,
                                             /*swapAxes2D=*/false, cache,
                                             narrowI64ToI32, antiHoistIV);
      } else if (Operation *innerDef = inner.getDefiningOp();
                 innerDef &&
                 (innerDef->getName().getStringRef() == "tt.make_range" ||
                  isDefinedInsideBlock(inner, scopeBody) ||
                  (narrowI64ToI32 &&
                   isa<RankedTensorType>(inner.getType()) &&
                   cast<RankedTensorType>(inner.getType())
                       .getElementType()
                       .isInteger(64)))) {
        inner = rebuildPureTensorExprInScope(b, loc, inner, scopeBody,
                                             /*swapAxes2D=*/false, cache,
                                             narrowI64ToI32, antiHoistIV);
      }
      int64_t newAxis =
          (swapAxes2D && origTensorTy.getRank() == 2) ? (1 - axis) : axis;
      auto newShape = mapShape(origTensorTy.getShape());
      Type innerElemTy = cast<RankedTensorType>(inner.getType()).getElementType();
      auto newTy = RankedTensorType::get(newShape, innerElemTy);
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
                                             scopeBody, swapAxes2D, cache,
                                             narrowI64ToI32, antiHoistIV);
    auto newShape = mapShape(origTensorTy.getShape());
    Type srcElemTy = cast<RankedTensorType>(src.getType()).getElementType();
    auto newTy = RankedTensorType::get(newShape, srcElemTy);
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
    Value scalarOp = def->getOperand(0);
    if (narrowI64ToI32 && scalarOp.getType().isInteger(64))
      scalarOp = ensureIntType(b, loc, scalarOp, b.getI32Type());
    auto newTy = RankedTensorType::get(newShape, scalarOp.getType());
    Value res = createGenericOp(b, loc, "tt.splat", newTy, scalarOp)
                    ->getResult(0);
    cache[origVal] = res;
    return res;
  }

  if ((name == "tt.reshape" || name == "tt.trans") &&
      def->getNumOperands() == 1) {
    auto srcTy = dyn_cast<RankedTensorType>(def->getOperand(0).getType());
    if (srcTy && srcTy.hasStaticShape() && srcTy.getRank() == 2 &&
        origTensorTy.getRank() == 2 &&
        srcTy.getDimSize(0) == origTensorTy.getDimSize(1) &&
        srcTy.getDimSize(1) == origTensorTy.getDimSize(0) &&
        (srcTy.getDimSize(0) == 1 || srcTy.getDimSize(1) == 1)) {
      Value res = rebuildPureTensorExprInScope(b, loc, def->getOperand(0),
                                               scopeBody, !swapAxes2D, cache,
                                               narrowI64ToI32, antiHoistIV);
      cache[origVal] = res;
      return res;
    }
    Value src = rebuildPureTensorExprInScope(b, loc, def->getOperand(0),
                                             scopeBody, /*swapAxes2D=*/false,
                                             cache, narrowI64ToI32, antiHoistIV);
    auto newShape = mapShape(origTensorTy.getShape());
    Type srcElemTy = cast<RankedTensorType>(src.getType()).getElementType();
    auto newTy = RankedTensorType::get(newShape, srcElemTy);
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
    for (Value operand : def->getOperands()) {
      Value rebuiltOp = rebuildPureTensorExprInScope(
          b, loc, operand, scopeBody, swapAxes2D, cache, narrowI64ToI32,
          antiHoistIV);
      if (narrowI64ToI32 &&
          isa<RankedTensorType>(rebuiltOp.getType()) &&
          cast<RankedTensorType>(rebuiltOp.getType()).getElementType().isInteger(64))
        rebuiltOp = ensureIntType(b, loc, rebuiltOp, b.getI32Type());
      newOperands.push_back(rebuiltOp);
    }
    auto newShape = mapShape(origTensorTy.getShape());
    Type newElemTy = mapElemType(origTensorTy.getElementType());
    auto newTy = RankedTensorType::get(newShape, newElemTy);
    // Avoid no-op ext/trunc after narrowing.
    if ((name == "arith.extsi" || name == "arith.extui" ||
         name == "arith.trunci") &&
        newOperands.size() == 1 && newOperands[0].getType() == newTy) {
      cache[origVal] = newOperands[0];
      return newOperands[0];
    }
    Value res =
        createGenericOp(b, loc, name, newTy, newOperands, def->getAttrs())
            ->getResult(0);
    cache[origVal] = res;
    return res;
  }

  // Fallback for arbitrary 2D tensor when transposing or narrowing.
  Value fallback = origVal;
  if (narrowI64ToI32 && origTensorTy.getElementType().isInteger(64))
    fallback = ensureIntType(b, loc, fallback, b.getI32Type());
  if (swapAxes2D && origTensorTy.getRank() == 2) {
    auto fbTy = cast<RankedTensorType>(fallback.getType());
    auto newShape = mapShape(fbTy.getShape());
    auto newTy = RankedTensorType::get(newShape, fbTy.getElementType());
    Value res = createGenericOp(
                    b, loc, "tt.trans", newTy, fallback,
                    {b.getNamedAttr("order", b.getDenseI32ArrayAttr({1, 0}))})
                    ->getResult(0);
    cache[origVal] = res;
    return res;
  }
  cache[origVal] = fallback;
  return fallback;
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
/// Lightweight local CSE for pure scalar/tensor address ops inside a single
/// scope.scope block so fused sibling loads (e.g. K and V in GQA/Chunk-GQA or
/// K_nope/V in Sparse-MLA) share one identical 2D offset tensor -> minimal
/// register pressure.
static void csePureOpsInScopeBlock(Block &body) {
  auto isPureCseOp = [](Operation *op) -> bool {
    if (!op || op->getNumRegions() != 0 || op->getNumResults() != 1)
      return false;
    llvm::StringRef n = op->getName().getStringRef();
    return n == "arith.constant" || n == "arith.trunci" || n == "arith.extsi" ||
           n == "arith.extui" || n == "arith.index_cast" || n == "arith.addi" ||
           n == "arith.subi" || n == "arith.muli" || n == "arith.maxsi" ||
           n == "arith.minsi" || n == "arith.andi" || n == "arith.ori" ||
           n == "arith.select" || n == "tt.make_range" || n == "tt.splat" ||
           n == "tt.expand_dims" || n == "tt.broadcast" || n == "tt.trans" ||
           n == "tt.reshape";
  };
  auto isCommutative = [](llvm::StringRef n) -> bool {
    return n == "arith.addi" || n == "arith.muli" || n == "arith.maxsi" ||
           n == "arith.minsi" || n == "arith.andi" || n == "arith.ori";
  };
  auto sameOp = [&](Operation *a, Operation *b) -> bool {
    if (a->getName() != b->getName() ||
        a->getNumOperands() != b->getNumOperands() ||
        a->getResult(0).getType() != b->getResult(0).getType() ||
        a->getAttrDictionary() != b->getAttrDictionary())
      return false;
    if (a->getNumOperands() == 2 && isCommutative(a->getName().getStringRef())) {
      Value a0 = a->getOperand(0), a1 = a->getOperand(1);
      Value b0 = b->getOperand(0), b1 = b->getOperand(1);
      return (a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0);
    }
    for (unsigned i = 0; i < a->getNumOperands(); ++i)
      if (a->getOperand(i) != b->getOperand(i))
        return false;
    return true;
  };

  SmallVector<Operation *, 32> seen;
  for (Operation &op : llvm::make_early_inc_range(body)) {
    if (!isPureCseOp(&op))
      continue;
    Operation *match = nullptr;
    for (Operation *prev : seen) {
      if (sameOp(prev, &op)) {
        match = prev;
        break;
      }
    }
    if (match) {
      op.getResult(0).replaceAllUsesWith(match->getResult(0));
      op.erase();
    } else {
      seen.push_back(&op);
    }
  }
}

/// Flatten a scalar offset (peeling index_cast / trunci / extsi / extui and
/// splitting arith.addi) into canonical leaf terms so sibling loads whose
/// scalar bases were lowered differently (e.g. index_cast(addi(index_cast(a),
/// index_cast(b))) from ImplicitPermute vs addi(trunci(a), b)) normalize to
/// the exact same leaf set and CSE into one shared 2D offset tensor.
static void flattenScalarOffsetTerms(Value v, SmallVectorImpl<Value> &terms,
                                     unsigned depth = 0) {
  if (!v || depth >= 16) {
    if (v)
      terms.push_back(v);
    return;
  }
  Operation *def = v.getDefiningOp();
  if (!def) {
    terms.push_back(v);
    return;
  }
  llvm::StringRef n = def->getName().getStringRef();
  if ((n == "arith.index_cast" || n == "arith.trunci" || n == "arith.extsi" ||
       n == "arith.extui") &&
      def->getNumOperands() == 1) {
    flattenScalarOffsetTerms(def->getOperand(0), terms, depth + 1);
    return;
  }
  if (n == "arith.addi" && def->getNumOperands() == 2) {
    flattenScalarOffsetTerms(def->getOperand(0), terms, depth + 1);
    flattenScalarOffsetTerms(def->getOperand(1), terms, depth + 1);
    return;
  }
  terms.push_back(v);
}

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

  // Detect CV-attention indirect-gather loops (GQA / Chunk-GQA / Sparse-MLA)
  // so we can apply LDG.b128-enabling i32 narrowing, loop-IV make_range
  // anti-hoist, and safe row-mask elimination strictly to those loops.
  const CvAttentionScopeInfo cvAttn = detectCvAttentionScope(scopeOp);
  if (cvAttn.matched) {
    scopeOp->setAttr("ascend.cv_attn_localize",
                     UnitAttr::get(scopeOp->getContext()));
  }

  // Per-scope deduplication caches so sibling loads inside the same fused
  // scope (e.g. K and V in GQA/Chunk-GQA or K_nope/V in MLA) share identical
  // clamped tokens, scalar offset sums, and trailing ranges -> minimal
  // register pressure (matching hand-written single-offset scopes).
  DenseMap<Value, Value> scopeClampedTokCache;
  SmallVector<std::pair<SmallVector<Value, 4>, Value>, 4> scopeScalarSumCache;
  struct TrailingRangeKey {
    int64_t rs = 0;
    int64_t re = 0;
    int64_t rows = 0;
    int64_t cols = 0;
    unsigned width = 32;
    bool operator==(const TrailingRangeKey &o) const {
      return rs == o.rs && re == o.re && rows == o.rows && cols == o.cols &&
             width == o.width;
    }
  };
  SmallVector<std::pair<TrailingRangeKey, Value>, 4> scopeTrailingRangeCache;

  ModuleOp parentMod = scopeOp->getParentOfType<ModuleOp>();
  const bool allowNarrowI32 =
      cvAttn.matched &&
      !(parentMod && parentMod->hasAttr("ascend.cv_attn_i32_unsafe"));

  // Unify offset integer bitwidth across all memory ops inside the same fused
  // SIMT scope so shared row/column offsets CSE cleanly instead of materializing
  // duplicate i32 + i64 offset tensors. For CV-attention scopes whose runtime
  // tensor arguments fit in signed 32-bit element range, keep pure i32 offsets
  // so BiShengIR AxisInfo preserves contiguity=[1, D] -> LDG.b128.
  unsigned scopeMaxWidth = 32;
  if (!allowNarrowI32) {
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

    // Use the scope-unified integer offset bitwidth (pure i32 for CV-attention
    // scopes proven within signed i32 element range; i64 otherwise).
    unsigned maxWidth = scopeMaxWidth;
    if (!allowNarrowI32) {
      for (Value sOff : chain.scalarOffsets)
        if (auto intTy = dyn_cast<IntegerType>(sOff.getType()))
          maxWidth = std::max(maxWidth, intTy.getWidth());
      for (Value tOff : chain.tensorOffsets)
        if (auto tTy = dyn_cast<RankedTensorType>(tOff.getType()))
          if (auto intTy = dyn_cast<IntegerType>(tTy.getElementType()))
            maxWidth = std::max(maxWidth, intTy.getWidth());
    }
    OpBuilder b(memOp);
    Location loc = memOp->getLoc();
    IntegerType offIntTy = b.getIntegerType(maxWidth);
    const bool narrowI32 = allowNarrowI32;

    // 1. Sum scalar offsets (e.g. seq_start * sk_n + group * sk_h), flattening
    //    index_cast / trunci / addi into canonical sorted leaf terms for
    //    CV-attention scopes so K and V always CSE into ONE shared 2D offset!
    Value scalarOffSum;
    if (!chain.scalarOffsets.empty()) {
      SmallVector<Value, 4> flatScalars;
      if (cvAttn.matched) {
        for (Value sOff : chain.scalarOffsets)
          flattenScalarOffsetTerms(sOff, flatScalars);
        llvm::sort(flatScalars, [](Value a, Value b) {
          return a.getAsOpaquePointer() < b.getAsOpaquePointer();
        });
      } else {
        flatScalars = chain.scalarOffsets;
      }
      for (const auto &[keyVec, cachedSum] : scopeScalarSumCache) {
        if (keyVec == flatScalars && cachedSum.getType() == offIntTy) {
          scalarOffSum = cachedSum;
          break;
        }
      }
      if (!scalarOffSum) {
        for (Value sOff : flatScalars) {
          Value promoted = ensureIntType(b, loc, sOff, offIntTy);
          scalarOffSum =
              scalarOffSum
                  ? createGenericOp(b, loc, "arith.addi", offIntTy,
                                    {scalarOffSum, promoted})
                        ->getResult(0)
                  : promoted;
        }
        scopeScalarSumCache.push_back({flatScalars, scalarOffSum});
      }
    }

    // Check early whether this CV-attention load has a provably redundant
    // row-only `valid` mask:
    //  - If row offset is already clamped via `select(pred1D, _, 0)` (MLA),
    //    drop the mask directly without capturing `pred1D`!
    //  - If `pred1D` is `tok >= 0` (GQA / Chunk-GQA), clamp `tok` via
    //    `arith.maxsi(tok, 0)` directly inside the scope (no i1 SMEM capture).
    //  - Otherwise fall back to `arith.select(predCol, rowOrGeneralOff, 0)`.
    DenseMap<Value, Value> rebuildCache;
    Value droppedRowMaskPred1D;
    Value deferredSelectMaskPred1D;
    if (isLoad && cvAttn.matched && memOp->getNumOperands() >= 2 &&
        origShape.size() == 2) {
      Value pred1D =
          extractRowBroadcastPredicate1D(memOp->getOperand(1), canTranspose);
      if (pred1D && cvAttn.scoreMaskedPreds.contains(pred1D)) {
        bool alreadyClamped = llvm::any_of(
            chain.tensorOffsets, [&](Value tOff) {
              return isAlreadyZeroClampedByPred(tOff, pred1D);
            });
        if (alreadyClamped) {
          droppedRowMaskPred1D = pred1D;
        } else if (Value nonNegTok = extractNonNegativeToken1D(pred1D)) {
          Value clampedTok = scopeClampedTokCache.lookup(nonNegTok);
          if (!clampedTok) {
            auto tokTy = cast<RankedTensorType>(nonNegTok.getType());
            auto zeroDense = DenseElementsAttr::get(
                tokTy, b.getIntegerAttr(tokTy.getElementType(), 0));
            Value zeroTok =
                createGenericOp(b, loc, "arith.constant", tokTy, {},
                                {b.getNamedAttr("value", zeroDense)})
                    ->getResult(0);
            clampedTok = createGenericOp(b, loc, "arith.maxsi", tokTy,
                                         {nonNegTok, zeroTok})
                             ->getResult(0);
            scopeClampedTokCache[nonNegTok] = clampedTok;
          }
          rebuildCache[nonNegTok] = clampedTok;
          droppedRowMaskPred1D = pred1D;
        } else {
          deferredSelectMaskPred1D = pred1D;
        }
      }
    }

    // 2. Rebuild non-range tensor offsets and keep them at row-vector shape
    //    [loadShape[0], 1] before broadcasting to [loadShape[0], loadShape[1]]
    //    so AxisInfo sees constancy=[1, D] + contiguity=[1, D] -> [1, D].
    Value rowOrGeneralOff;
    Value trailingRangeOff;

    int64_t trailingConstShift = 0;
    for (size_t idx = 0; idx < chain.tensorOffsets.size(); ++idx) {
      int64_t s = 0, e = 0, shift = 0;
      int detectedAxis =
          origShape.size() == 2
              ? detectUnitMakeRangeAxis2D(chain.tensorOffsets[idx], s, e,
                                          &shift)
              : -1;
      bool isTrailingUnitRange =
          origShape.size() == 2 &&
          ((canTranspose && static_cast<int>(idx) == rangeOffsetIdx) ||
           (!canTranspose && detectedAxis == 1));
      if (isTrailingUnitRange) {
        trailingConstShift += shift;
        int64_t rs = canTranspose ? rangeStart : s;
        int64_t re = canTranspose ? rangeEnd : e;
        TrailingRangeKey rKey{rs, re, loadShape[0], loadShape[1], maxWidth};
        Value bcast;
        for (const auto &[k, v] : scopeTrailingRangeCache) {
          if (k == rKey) {
            bcast = v;
            break;
          }
        }
        if (!bcast) {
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
          bcast = ensureBroadcastToShape(b, loc, exp, loadShape);
          scopeTrailingRangeCache.push_back({rKey, bcast});
        }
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
          b, loc, rawOff, &body, /*swapAxes2D=*/canTranspose, rebuildCache,
          narrowI32, cvAttn.matched ? cvAttn.loopIV : Value());
      rebuilt = ensureIntType(b, loc, rebuilt, offIntTy);
      // Moving addptr past expand_dims must also expand the integer offset.
      // tt.broadcast changes extents but cannot change the operand rank.
      auto rebuiltTy = cast<RankedTensorType>(rebuilt.getType());
      if (chain.pointerExpansion && rebuiltTy.getRank() == 1) {
        int64_t axis =
            chain.pointerExpansion->getAttrOfType<IntegerAttr>("axis").getInt();
        if (canTranspose)
          axis = 1 - axis;
        SmallVector<int64_t, 2> shape(2, 1);
        shape[1 - axis] = rebuiltTy.getDimSize(0);
        auto expandedTy = RankedTensorType::get(shape, offIntTy);
        rebuilt =
            createGenericOp(b, loc, "tt.expand_dims", expandedTy, rebuilt,
                            {b.getNamedAttr("axis", b.getI32IntegerAttr(axis))})
                ->getResult(0);
        scopeOp->setAttr(kLocalizeGatherRangesAttr, b.getUnitAttr());
        normalizeSharedPointerExpansion(chain.pointerExpansion);
      }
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

    // Fallback for non-`tok >= 0` row masks (e.g. `idx < kv_len`): clamp
    // invalid row offsets to 0 via arith.select and emit an unmasked tt.load.
    if (deferredSelectMaskPred1D && rowOrGeneralOff) {
      auto rTy = cast<RankedTensorType>(rowOrGeneralOff.getType());
      if (rTy.getRank() == 2 && rTy.getDimSize(0) == loadShape[0]) {
        auto colMaskTy = RankedTensorType::get({loadShape[0], 1}, b.getI1Type());
        Value predCol =
            createGenericOp(b, loc, "tt.expand_dims", colMaskTy,
                            deferredSelectMaskPred1D,
                            {b.getNamedAttr("axis", b.getI32IntegerAttr(1))})
                ->getResult(0);
        Value clampMask = ensureBroadcastToShape(b, loc, predCol, rTy.getShape());
        auto zeroDense = DenseElementsAttr::get(
            rTy, b.getIntegerAttr(rTy.getElementType(), 0));
        Value zeroTensor =
            createGenericOp(b, loc, "arith.constant", rTy, {},
                            {b.getNamedAttr("value", zeroDense)})
                ->getResult(0);
        rowOrGeneralOff =
            createGenericOp(b, loc, "arith.select", rTy,
                            {clampMask, rowOrGeneralOff, zeroTensor})
                ->getResult(0);
        droppedRowMaskPred1D = deferredSelectMaskPred1D;
      }
    }

    if (trailingConstShift != 0) {
      Value shiftCst =
          createGenericOp(
              b, loc, "arith.constant", offIntTy, {},
              {b.getNamedAttr("value",
                              b.getIntegerAttr(offIntTy, trailingConstShift))})
              ->getResult(0);
      scalarOffSum =
          scalarOffSum
              ? createGenericOp(b, loc, "arith.addi", offIntTy,
                                {scalarOffSum, shiftCst})
                    ->getResult(0)
              : shiftCst;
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

    // Rebuild mask/other (if present and not safely dropped) inside scope so
    // constants and 1D->2D mask broadcasts don't cross the scope boundary.
    SmallVector<Value, 4> newOperands;
    newOperands.push_back(singleAddPtr);
    if (!droppedRowMaskPred1D) {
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
    }

    auto buildLoadAttrs = [&](size_t numOps) -> SmallVector<NamedAttribute, 8> {
      SmallVector<NamedAttribute, 8> attrs;
      for (NamedAttribute attr : memOp->getAttrs()) {
        llvm::StringRef an = attr.getName().getValue();
        if (an == "operandSegmentSizes" || an == "SimdDiscreteMask" ||
            an == "ImplicitPermuteHandled")
          continue;
        attrs.push_back(attr);
      }
      int32_t hasMask = numOps >= 2 ? 1 : 0;
      int32_t hasOther = numOps >= 3 ? 1 : 0;
      attrs.push_back(b.getNamedAttr(
          "operandSegmentSizes",
          b.getDenseI32ArrayAttr({1, hasMask, hasOther})));
      return attrs;
    };

    if (!canTranspose && newOperands.size() == memOp->getNumOperands()) {
      for (unsigned opIdx = 0; opIdx < newOperands.size(); ++opIdx)
        memOp->setOperand(opIdx, newOperands[opIdx]);
      memOp->removeAttr("ImplicitPermuteHandled");
      memOp->removeAttr("SimdDiscreteMask");
    } else if (!canTranspose) {
      // Operand count shrank (row mask eliminated): recreate clean 1-op tt.load.
      auto origResTy = cast<RankedTensorType>(memOp->getResult(0).getType());
      auto loadAttrs = buildLoadAttrs(newOperands.size());
      Operation *newLoad = createGenericOp(b, loc, "tt.load", origResTy,
                                           newOperands, loadAttrs);
      memOp->getResult(0).replaceAllUsesWith(newLoad->getResult(0));
      opsToErase.push_back(memOp);
    } else {
      auto origResTy = cast<RankedTensorType>(memOp->getResult(0).getType());
      auto newResTy =
          RankedTensorType::get(loadShape, origResTy.getElementType());
      auto loadAttrs = buildLoadAttrs(newOperands.size());
      Operation *newLoad = createGenericOp(b, loc, "tt.load", newResTy,
                                           newOperands, loadAttrs);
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

  // Deduplicate identical pure address arithmetic inside the scope so sibling
  // loads (e.g. K and V in GQA/Chunk-GQA) share a single 2D offset tensor.
  if (cvAttn.matched)
    csePureOpsInScopeBlock(body);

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

  // For CV-attention multi-gather ranges with >= 4 independent 2D tt.load
  // outputs (e.g. Sparse-MLA 5-tensor kv0..kv3 + kv_tail), emit each 2D load
  // as its own initial scope so the fusion pass packs them into <= 3-output /
  // <= 48 KB scopes (matching BiShengIR hivm-bind-sub-block capacity).
  SmallVector<Operation *, 8> multiDimLoads;
  for (Value v : escaping) {
    Operation *def = v.getDefiningOp();
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    if (def && def->getName().getStringRef() == "tt.load" && ty &&
        ty.getRank() >= 2)
      multiDimLoads.push_back(def);
  }
  if (multiDimLoads.size() >= 4 && multiDimLoads.size() == escaping.size()) {
    for (Operation *loadOp : multiDimLoads) {
      if (failed(wrapAnchorOperation(loadOp, superblockFactor)))
        return failure();
    }
    return success();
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
  auto isPureHoistablePrepOp = [](Operation *op) -> bool {
    if (!op || op->getNumRegions() != 0 ||
        op->hasTrait<OpTrait::IsTerminator>())
      return false;
    llvm::StringRef n = op->getName().getStringRef();
    if (n.starts_with("arith."))
      return true;
    return n == "tt.trans" || n == "tt.reshape" || n == "tt.expand_dims" ||
           n == "tt.broadcast" || n == "tt.splat" || n == "tt.addptr" ||
           n == "tt.make_range" || n == "tt.bitcast" || n == "tt.fp_to_fp" ||
           n == "tt.int_to_ptr" || n == "tt.ptr_to_int";
  };
  auto isReadOnlySimtScope = [](Operation *scopeOp) -> bool {
    if (!scopeOp || scopeOp->getNumRegions() != 1)
      return false;
    bool readOnly = true;
    scopeOp->getRegion(0).walk([&](Operation *nested) {
      llvm::StringRef n = nested->getName().getStringRef();
      if (n == "tt.store" || n == "tt.atomic_rmw" || n == "tt.atomic_cas" ||
          n == "memref.store" || n == "memref.atomic_rmw" ||
          n == "linalg.copy" || n == "func.call" || n == "tt.call" ||
          (n.starts_with("hivm.") && n.contains("store"))) {
        readOnly = false;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    return readOnly;
  };
  auto isSafeToHoistReadOnlyScopeAcross = [](Operation *op) -> bool {
    if (!op || op->hasTrait<OpTrait::IsTerminator>())
      return false;
    bool safe = true;
    op->walk([&](Operation *nested) {
      llvm::StringRef n = nested->getName().getStringRef();
      if (n == "scope.scope") {
        safe = false;
        return WalkResult::interrupt();
      }
      if (n.starts_with("arith.") || n.starts_with("math.") ||
          n == "annotation.mark" || n == "tt.dot" || n == "tt.trans" ||
          n == "tt.reshape" || n == "tt.expand_dims" || n == "tt.broadcast" ||
          n == "tt.splat" || n == "tt.addptr" || n == "tt.make_range" ||
          n == "tt.reduce" || n == "tt.reduce.return" || n == "tt.fp_to_fp" ||
          n == "tt.bitcast" || n == "tt.int_to_ptr" || n == "tt.ptr_to_int" ||
          n == "tt.load" || n == "tt.clampf" || n == "tt.precise_divf" ||
          n == "tt.precise_sqrt")
        return WalkResult::advance();
      safe = false;
      return WalkResult::interrupt();
    });
    return safe;
  };
  auto collectHoistableDepsInBetween =
      [&](Operation *scopeA, Operation *scopeB,
          const SmallVectorImpl<Operation *> &between,
          DenseSet<Operation *> &hoistDepsOut) -> bool {
    DenseSet<Operation *> betweenSet(between.begin(), between.end());
    SmallVector<Operation *, 8> worklist;
    bool ok = true;
    scopeB->walk([&](Operation *nested) {
      for (Value operand : nested->getOperands()) {
        Operation *def = operand.getDefiningOp();
        if (!def)
          continue;
        if (def == scopeA) {
          ok = false;
          return WalkResult::interrupt();
        }
        if (betweenSet.contains(def) && hoistDepsOut.insert(def).second)
          worklist.push_back(def);
      }
      return WalkResult::advance();
    });
    if (!ok)
      return false;
    while (!worklist.empty()) {
      Operation *cur = worklist.pop_back_val();
      if (!isPureHoistablePrepOp(cur))
        return false;
      for (Value operand : cur->getOperands()) {
        Operation *def = operand.getDefiningOp();
        if (!def)
          continue;
        if (def == scopeA)
          return false;
        if (betweenSet.contains(def) && hoistDepsOut.insert(def).second)
          worklist.push_back(def);
      }
    }
    return true;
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
        auto scopeOutMetrics = [](Operation *s) -> std::pair<int64_t, int64_t> {
          int64_t multiDim = 0;
          int64_t totalBytes = 0;
          for (Type t : s->getResultTypes()) {
            if (auto st = dyn_cast<RankedTensorType>(t);
                st && st.hasStaticShape()) {
              if (st.getRank() >= 2)
                ++multiDim;
              int64_t elemBits = st.getElementType().getIntOrFloatBitWidth();
              totalBytes += st.getNumElements() * ((elemBits + 7) / 8);
            }
          }
          return {multiDim, totalBytes};
        };
        auto [multiDimA, bytesA] = scopeOutMetrics(scopeA);
        SmallVector<Operation *, 32> between;
        Operation *scopeB = nullptr;
        bool crossedNonTrivial = false;
        for (Operation *cur = scopeA->getNextNode(); cur;
             cur = cur->getNextNode()) {
          if (isLocalSimtScopeOp(cur)) {
            auto factorB =
                cur->getAttrOfType<IntegerAttr>(kScopeSuperblockFactorAttr);
            auto [multiDimB, bytesB] = scopeOutMetrics(cur);
            if (factorA == factorB && (multiDimA + multiDimB) <= 3 &&
                (bytesA + bytesB) <= 65536 &&
                (!crossedNonTrivial || isReadOnlySimtScope(cur)))
              scopeB = cur;
            break;
          }
          if (!isPurePostScopeOp(cur)) {
            if (!isSafeToHoistReadOnlyScopeAcross(cur))
              break;
            crossedNonTrivial = true;
          }
          between.push_back(cur);
        }
        if (!scopeB)
          continue;

        DenseSet<Operation *> hoistDeps;
        if (!collectHoistableDepsInBetween(scopeA, scopeB, between, hoistDeps))
          continue;

        // Hoist pure address/mask prep ops needed by scopeB right before
        // scopeA (preserving relative order), then merge scopeA + scopeB into
        // one fused scope.scope while keeping remaining intervening ops after.
        Block &bodyA = scopeA->getRegion(0).front();
        Block &bodyB = scopeB->getRegion(0).front();
        Operation *retA = &bodyA.back();
        Operation *retB = &bodyB.back();
        if (retA->getName().getStringRef() != "scope.return" ||
            retB->getName().getStringRef() != "scope.return")
          continue;

        SmallVector<Operation *, 32> remainingBetween;
        for (Operation *bOp : between) {
          if (hoistDeps.contains(bOp))
            bOp->moveBefore(scopeA);
          else
            remainingBetween.push_back(bOp);
        }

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
        if (scopeB->hasAttr(kLocalizeGatherRangesAttr))
          fused->setAttr(kLocalizeGatherRangesAttr, builder.getUnitAttr());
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
        for (Operation *bOp : remainingBetween) {
          bOp->moveAfter(insertAfter);
          insertAfter = bOp;
        }
        scopeB->erase();
        scopeA->erase();
        csePureOpsInScopeBlock(fused->getRegion(0).front());
        canonicalizeSimtScopeMemoryOps(fused);
        changed = true;
        break;
      }
    }
  });

  // Erase stale SIMD `hivm.enable_l1_gather` hints attached to tensors whose
  // producer load was offloaded to a local SIMT scope (or a direct fp cast of
  // it), since SIMT scopes bypass the SIMD MTE2 GM-to-L1 row-gather path.
  SmallVector<Operation *, 4> staleL1GatherMarks;
  module.walk([&](Operation *op) {
    if (op->getName().getStringRef() != "annotation.mark" ||
        !op->hasAttr("hivm.enable_l1_gather") || op->getNumOperands() < 1)
      return;
    Value target = op->getOperand(0);
    for (int depth = 0; depth < 3; ++depth) {
      Operation *def = target.getDefiningOp();
      if (!def)
        break;
      if (isLocalSimtScopeOp(def)) {
        staleL1GatherMarks.push_back(op);
        return;
      }
      llvm::StringRef n = def->getName().getStringRef();
      if ((n == "arith.extf" || n == "arith.truncf" || n == "tt.fp_to_fp" ||
           n == "tt.bitcast" || n == "tt.trans") &&
          def->getNumOperands() >= 1) {
        target = def->getOperand(0);
        continue;
      }
      break;
    }
  });
  for (Operation *mark : staleL1GatherMarks)
    mark->erase();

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
