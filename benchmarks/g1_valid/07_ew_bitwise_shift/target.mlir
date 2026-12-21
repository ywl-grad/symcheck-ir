module {
  func.func @ew_bitwise(%arg0: memref<4x4xi32>, %arg1: memref<4x4xi32>, %arg2: memref<4x4xi32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c1_i32 = arith.constant 1 : i32
    scf.for %i = %c0 to %c4 step %c1 {
      scf.for %j = %c0 to %c4 step %c1 {
        %a = memref.load %arg0[%i, %j] : memref<4x4xi32>
        %b = memref.load %arg1[%i, %j] : memref<4x4xi32>
        %t1 = arith.andi %b, %a : i32
        %t2 = arith.shli %a, %c1_i32 : i32
        %v = arith.xori %t2, %t1 : i32
        memref.store %v, %arg2[%i, %j] : memref<4x4xi32>
      }
    }
    return
  }
}
