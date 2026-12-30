// RUN: triton-opt %s --triton-to-linalg='compile-on-910-95=true compile-mode=simd_simt' | FileCheck %s

// Keep the outer SIMD use, but give the SIMT index its own local layout.
// CHECK-LABEL: func.func @gather_range
// CHECK: linalg.generic
// CHECK: scope.scope
// CHECK: %[[COLS:.*]] = tt.make_range {end = 64 : i32, start = 0 : i32}
// CHECK: tt.expand_dims %[[COLS]] {axis = 0 : i32}
// CHECK-NOT: ascend.localize_gather_ranges
tt.func public @gather_range(%dst: !tt.ptr<i32>, %extra: !tt.ptr<i32>) {
  %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %base = tt.splat %extra : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
  %o = tt.addptr %base, %r : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
  tt.store %o, %r : tensor<64x!tt.ptr<i32>>
  scope.scope : () -> () {
    %exp = tt.expand_dims %r {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %s = tt.splat %dst : !tt.ptr<i32> -> tensor<1x64x!tt.ptr<i32>>
    %addr = tt.addptr %s, %exp : tensor<1x64x!tt.ptr<i32>>, tensor<1x64xi32>
    tt.store %addr, %exp : tensor<1x64x!tt.ptr<i32>>
    scope.return
  } {ascend.localize_gather_ranges, vector_mode = "simt"}
  tt.return
}
