module {
  func.func @dist_expr(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c2 = arith.constant 2 : i32
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %b = memref.load %arg1[%i, %j] : memref<4x4xi32>
        %p = arith.muli %a, %c2 : i32
        %s = arith.addi %p, %b : i32
        memref.store %s, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
