module {
  func.func @linalg_mm(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    "linalg.matmul"(%arg0, %arg1, %arg2) : (memref<4x4xi32>, memref<4x4xi32>, memref<4x4xi32>) -> ()
    return
  }
}
