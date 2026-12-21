module {
  func.func @ew_minmax(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %b = memref.load %arg1[%i, %j] : memref<4x4xi32>
        %mn = arith.minsi %a, %b : i32
        %mx = arith.maxsi %a, %b : i32
        %v = arith.addi %mx, %mn : i32
        memref.store %v, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
