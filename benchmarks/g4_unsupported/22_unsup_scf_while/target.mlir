module {
  func.func @while_loop(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    "scf.while"() : () -> ()
    return
  }
}
